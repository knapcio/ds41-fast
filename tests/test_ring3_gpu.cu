// tests/test_ring3_gpu.cu: the three ranks of a Direct-MR ring on one GB10
//
//   make test-ring3-gpu
//
// Each rank has its own slab, proxy thread and CUDA stream, as in the engine. Only the NIC is replaced:
// a "RDMA write" is a memcpy into the slab of the other rank, followed by its flag. The launch chains
// are those of src/engine/06_cluster_mesh.cuh and src/runtime/33_verify.cuh. No network, no pack.
//
//   FP32 AR, BF16 AR, RSAG     every consumer kernel against (r0 + r1) + r2 on the host, bit for bit
//   BF16 and byte all-gathers  all unpack kernels, also with two chunks in flight
//   wo_b into the send slot    the Direct-MR sink with 3072, 3072 and 2048 columns, 1 to 64 rows, one hop and RSAG
//   argmax merges              LM head and DSpark, with negative scores only and a fourth row that would win
//   block verify               both GPU merge rounds against the CPU reference
//   fused mHC epilogues        against the four-rank kernels with a fourth operand of -0.0f, which adds nothing
//   CUDA graph                 one captured step, replayed with new inputs
//   router on rank 2           DS41_TP3_ROUTER_RANK2: two decode layers with the byte gather of the routed experts
//                              between their two AllReduces, on three streams and in one replayed graph
//   query heads of rank 2      DS41_TP3_QTAIL_HEADS: 2, 4 and 6 heads at 2 to 32 rows against one launch per rank, between
//                              the other ring ops of a layer, with a late rank, in a replayed graph, and with a dead rank 2
//   slow ranks                 a late reader and a slow link, 24 ops in flight without a sync
//   prefill reduce-scatter     20 and more ops in a row on three slots: staged chunks, W2 bands on one stream
//                              and on two, with the rows placed by the token map of the W2 kernel P24A
//   dead rank                  the wait must time out, and nothing may be written after it
//
// Every check runs on all three ranks: with the pointer order of four ranks, rank 0 alone would still pass.
// Exit code: 0 pass, 1 a difference, 2 no GPU or a CUDA error.
#include "ds41_tp4_runtime.hpp"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_cuda_primitives.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_router_guard.cuh"
#include "ds41_tp3_qtail.cuh"
#include "ds41_tp3_rank2.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_wormhole_roce.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ds41::runtime {
namespace {
#include "../src/runtime/16a_argmax_merge.cuh"
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/12_moe_router_csr.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

namespace ring3_test {
using namespace ds41::comm;
using BF = __nv_bfloat16;
using Op = GpuDirectRingOp;
using ds41::runtime::DistributedArgmaxCandidate;
using ds41::runtime::dspark_int8::DsparkStepOut;
namespace bv = ds41::bverify;
namespace pdl = ds41::pdl_epilogue;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::_Exit(2); } } while (0)
// _Exit: the proxies of a failed test may still be waiting for each other.
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::puts(""); std::fflush(stdout); \
    std::_Exit(1); } } while (0)

constexpr int W = 3;
constexpr int H = ds41::kHiddenSize;
constexpr uint32_t kFlags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
constexpr uint32_t kSpins = 40000000u;
constexpr size_t kGuard = 64; // elements behind every output, which nobody may write
constexpr size_t kMaxElems = size_t(192) * H;

// ---------------------------------------------------------------- the ring without a NIC
struct Fabric {
    std::array<GpuDirectRingControl*, W> ctrl{};
    std::array<std::atomic<uint32_t>, W> delay_us{}; // per write, by sender
    std::mutex mtx;
    std::deque<uint64_t> cq[W][W][2];

    bool write(int src, int dst, uint32_t rail, size_t loff, size_t roff, size_t n, size_t foff, uint64_t seq,
               uint64_t wr_id) {
        auto* s = reinterpret_cast<uint8_t*>(ctrl[src]);
        auto* d = reinterpret_cast<uint8_t*>(ctrl[dst]);
        if (loff + n > ctrl[src]->slab_bytes || roff + n > ctrl[dst]->slab_bytes || foff + 8 > ctrl[dst]->slab_bytes) return false;
        if (const uint32_t us = delay_us[src].load()) std::this_thread::sleep_for(std::chrono::microseconds(us));
        if (n > 0) std::memcpy(d + roff, s + loff, n);
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(reinterpret_cast<uint64_t*>(d + foff), seq);
        std::lock_guard<std::mutex> lk(mtx);
        cq[src][dst][rail].push_back(wr_id);
        return true;
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int max) {
        std::lock_guard<std::mutex> lk(mtx);
        auto& q = cq[src][dst][rail];
        int n = 0;
        for (; n < max && !q.empty(); ++n, q.pop_front()) out[n] = q.front();
        return n;
    }
};

class Link {
public:
    Link(Fabric& f, int self, int peer) : f_(f), self_(self), peer_(peer) {}
    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    size_t direct_wire_capacity_bytes() const noexcept { return 1u << 20; }
    size_t stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool post_exchange_full_duplex(size_t, uint32_t, bool = false) { return false; } // Direct-MR only
    bool wait_exchange_full_duplex() { return false; }
    bool direct_slab_ready() const noexcept { return true; }
    bool post_direct_write_with_flag(uint32_t rail, size_t loff, size_t roff, size_t n, size_t foff, uint64_t seq,
                                     uint64_t wr_id) {
        return f_.write(self_, peer_, rail, loff, roff, n, foff, seq, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* out, int max) { return f_.poll(self_, peer_, rail, out, max); }

private:
    Fabric& f_;
    int self_, peer_;
};

struct Ring3 {
    Fabric fabric;
    std::array<GpuDirectRingAllocator, W> slab;
    std::array<std::unique_ptr<Link>, W> next, prev;
    std::array<RdmaDirect4MeshT<Link>, W> mesh;
    std::array<GpuDirectRingProxy, W> proxy;
    std::array<cudaStream_t, W> s{};

    Ring3() {
        for (int r = 0; r < W; ++r) {
            GPU(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking));
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.world_size = W;
            c.slot_tx_bytes = c.slot_rx_bytes = kMaxElems * sizeof(float);
            c.slot_aux_bytes = 1u << 20;
            c.allow_posix_fallback = false;
            CHECK(slab[r].allocate_ring_slab(c), "slab of rank %d", r);
            fabric.ctrl[r] = slab[r].control_host();
        }
        for (int r = 0; r < W; ++r) {
            next[r] = std::make_unique<Link>(fabric, r, ring_peer_rank(r, 0, W));
            prev[r] = std::make_unique<Link>(fabric, r, ring_peer_rank(r, 1, W));
            CHECK(mesh[r].init(r, W, std::array<Link*, 2>{next[r].get(), prev[r].get()}.data()), "mesh of rank %d", r);
            mesh[r].set_direct_mr_enabled(true);
            GpuDirectRingProxyConfig p{};
            p.rank = r;
            p.world_size = W;
            p.enable_direct_mr = true;
            p.idle_spin_ns = kGpuDirectRingIdleSpinNs;
            CHECK(proxy[r].start(slab[r].control_host(), &mesh[r], p), "proxy of rank %d", r);
            CHECK(proxy[r].direct_mr_active(), "Direct-MR is off on rank %d", r);
        }
    }
    ~Ring3() {
        for (auto& p : proxy) p.stop();
        for (int r = 0; r < W; ++r) {
            GPU(cudaStreamDestroy(s[r]));
            slab[r].release();
        }
    }
    GpuDirectRingControl* ctrl(int r) { return slab[r].control_dev(); }
    GpuRingDevState* ds(int r) { return slab[r].dev_state(); }
    uint32_t fault(int r) { return ring_host_load_acquire_u32(&slab[r].control_host()->fault); }

    void sync(const char* what) {
        for (int r = 0; r < W; ++r) GPU(cudaStreamSynchronize(s[r]));
        for (int r = 0; r < W; ++r) CHECK(fault(r) == 0u, "%s: ring fault %u on rank %d", what, fault(r), r);
    }
};

template <class T>
struct Buf {
    T* p{};
    size_t n;
    explicit Buf(size_t count) : n(count) { GPU(cudaMalloc(&p, n * sizeof(T))); fill(0); }
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    Buf(const Buf&) = delete;
    ~Buf() { if (p) (void)cudaFree(p); }
    // cudaMemset, and cudaMemcpy to the device, may return before they are done, and the streams of the ranks do not
    // wait for stream 0.
    void fill(int byte) { GPU(cudaMemset(p, byte, n * sizeof(T))); GPU(cudaStreamSynchronize(0)); }
    void put(const std::vector<T>& v, size_t at = 0) {
        CHECK(at + v.size() <= n, "test bug: buffer too small");
        GPU(cudaMemcpy(p + at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        GPU(cudaStreamSynchronize(0));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        GPU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
template <class T> std::vector<Buf<T>> per_rank(size_t n) {
    std::vector<Buf<T>> v;
    for (int r = 0; r < W; ++r) v.emplace_back(n);
    return v;
}

// `got` holds want.size() elements and then untouched 0xA5 bytes.
template <class T, class U>
void expect_bits(const std::vector<T>& got, const std::vector<U>& want, const std::string& what) {
    static_assert(sizeof(T) == sizeof(U));
    CHECK(got.size() >= want.size(), "test bug: %s", what.c_str());
    for (size_t i = 0; i < want.size(); ++i) {
        uint64_t a = 0, b = 0;
        if (std::memcmp(&got[i], &want[i], sizeof(T)) == 0) continue;
        std::memcpy(&a, &got[i], std::min(sizeof(T), sizeof(a)));
        std::memcpy(&b, &want[i], std::min(sizeof(T), sizeof(b)));
        CHECK(false, "%s: element %zu is %llx, expected %llx", what.c_str(), i, (unsigned long long)a, (unsigned long long)b);
    }
    const auto* tail = reinterpret_cast<const uint8_t*>(got.data() + want.size());
    for (size_t i = 0; i < (got.size() - want.size()) * sizeof(T); ++i)
        CHECK(tail[i] == 0xA5, "%s: byte %zu behind the output was written", what.c_str(), i);
}
std::string label(const char* what, int rank, size_t n, int path = 0) {
    char b[128];
    std::snprintf(b, sizeof(b), "%s rank %d n %zu path %d", what, rank, n, path);
    return b;
}

// ---------------------------------------------------------------- inputs and references
uint64_t mix(uint64_t seed, int rank, size_t i) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t(rank) + 1) * 0xBF58476D1CE4E5B9ull ^ (uint64_t(i) + 1) * 0x94D049BB133111EBull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t to_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Exponents far apart, so another order of the sum changes many results. Also both zeros (three times
// -0.0f must stay -0.0f), subnormals, sums that cancel, and exact halves between two BF16 values.
float value(uint64_t seed, int rank, size_t i) {
    const uint64_t x = mix(seed, rank, i);
    const uint32_t sign = uint32_t(x >> 63) << 31;
    switch (i % 23) {
        case 0: return (i / 23) % 2 ? from_bits(sign) : -0.0f;
        case 1: return from_bits(sign | (uint32_t(x) & 0x7FFFFFu));
        case 2: return rank == 0 ? 1.5f : rank == 1 ? -1.5f : from_bits(sign | 0x3F800000u);
        case 3: return rank == 0 ? from_bits(sign | 0x3F808000u | (uint32_t(x) & 0x7F0000u)) : -0.0f;
        default: return from_bits(sign | (uint32_t(115 + (x >> 48) % 25) << 23) | (uint32_t(x) & 0x7FFFFFu));
    }
}
uint16_t to_bf16(float f) { // nearest, ties to even
    const uint32_t u = to_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t b) { return from_bits(uint32_t(b) << 16); }
float sum3(uint64_t seed, size_t i) { const float a = value(seed, 0, i) + value(seed, 1, i); return a + value(seed, 2, i); }

std::vector<float> f32_input(uint64_t seed, int rank, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = value(seed, rank, i);
    return v;
}
std::vector<uint16_t> bf16_input(uint64_t seed, int rank, size_t n) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = to_bf16(value(seed, rank, i));
    return v;
}
std::vector<float> f32_sum(uint64_t seed, size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = sum3(seed, i);
    return v;
}
std::vector<uint16_t> bf16_of(const std::vector<float>& f) {
    std::vector<uint16_t> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = to_bf16(f[i]);
    return v;
}
std::vector<float> f32_of(const std::vector<uint16_t>& b) {
    std::vector<float> v(b.size());
    for (size_t i = 0; i < b.size(); ++i) v[i] = from_bf16(b[i]);
    return v;
}
const BF* bf(const uint16_t* p) { return reinterpret_cast<const BF*>(p); }
BF* bf(uint16_t* p) { return reinterpret_cast<BF*>(p); }

// ---------------------------------------------------------------- launch chains of the engine
// The engine uses up to 48 CTAs. Here three ranks share the 48 SMs of one GPU, and in the fused consumers
// every CTA spins on its NIC flags. With 48 per rank they starved the producers of the ranks they were
// waiting for (seen at n = 983040, path 2), so each rank gets 12.
constexpr unsigned kRankCtas = 12;
unsigned blocks(size_t work) { return unsigned(std::min<size_t>(kRankCtas, std::max<size_t>(1, (work + 255) / 256))); }

void submit_f32(Ring3& g, int r, const float* src, Op op, size_t n) {
    if (n <= 15360) {
        ds41_ring_stage_and_signal_f32_kernel<<<1, n > 10240 ? 1024 : 512, 0, g.s[r]>>>(g.ctrl(r), src, op, n, kFlags, g.ds(r));
    } else {
        ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, g.s[r]>>>(g.ctrl(r), g.ds(r));
        ds41_ring_stage_tx_f32_kernel<<<kRankCtas, 256, 0, g.s[r]>>>(g.ctrl(r), src, n, g.ds(r));
        ds41_ring_signal_ready_kernel<<<1, 1, 0, g.s[r]>>>(g.ctrl(r), op, n, 4u, kFlags, g.ds(r));
    }
    GPU(cudaGetLastError());
}
void submit_bf16(Ring3& g, int r, const uint16_t* src, Op op, size_t n) {
    if (n <= 20480) {
        ds41_ring_stage_and_signal_bf16_kernel<<<1, 512, 0, g.s[r]>>>(g.ctrl(r), bf(src), op, n, kFlags, g.ds(r));
    } else {
        ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, g.s[r]>>>(g.ctrl(r), g.ds(r));
        ds41_ring_stage_tx_bf16_kernel<<<kRankCtas, 256, 0, g.s[r]>>>(g.ctrl(r), bf(src), n, g.ds(r));
        ds41_ring_signal_ready_kernel<<<1, 1, 0, g.s[r]>>>(g.ctrl(r), op, n, 2u, kFlags, g.ds(r));
    }
    GPU(cudaGetLastError());
}
void submit_bytes(Ring3& g, int r, const uint8_t* src, size_t n) {
    ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, g.s[r]>>>(g.ctrl(r), g.ds(r));
    ds41_ring_stage_tx_bytes_kernel<<<blocks(n % 16 ? n : n / 16), 256, 0, g.s[r]>>>(g.ctrl(r), src, n, g.ds(r));
    ds41_ring_signal_ready_kernel<<<1, 1, 0, g.s[r]>>>(g.ctrl(r), Op::ALLGATHER_BYTES_1HOP, n, 1u, kFlags, g.ds(r));
    GPU(cudaGetLastError());
}
void wait_flags(Ring3& g, int r, size_t bytes, uint64_t lag = 0, uint32_t spins = kSpins) {
    ds41_ring_wait_peer_flags_1thread_kernel<W><<<1, 32, 0, g.s[r]>>>(g.ctrl(r), bytes, spins, lag, g.ds(r));
}
void wait_rsag(Ring3& g, int r, size_t n) {
    ds41_ring_wait_bf16ag_1thread_kernel<W><<<1, 32, 0, g.s[r]>>>(g.ctrl(r), n, kSpins, 0ull, g.ds(r));
}
// The same with seven warps that prefetch three spans, from the start or after the first round.
void wait_rsag_l2pf(Ring3& g, int r, size_t n, const void* data, size_t bytes, bool after_r1, uint32_t spins = kSpins) {
    const uint8_t* const p = static_cast<const uint8_t*>(data);
    const size_t third = bytes / 3;
    ds41::early_work::PfSpan last;
    last.ptr = p + 2 * third;
    last.rows = 1;
    last.stride = last.head = uint32_t(third);
    if (after_r1) ds41_ring_wait_bf16ag_1thread_kernel<W, true><<<1, 256, 0, g.s[r]>>>(g.ctrl(r), n, spins, 0ull, g.ds(r), p, third, p + third, third, last);
    else ds41_ring_wait_bf16ag_1thread_kernel<W><<<1, 256, 0, g.s[r]>>>(g.ctrl(r), n, spins, 0ull, g.ds(r), p, third, p + third, third, last);
    GPU(cudaGetLastError());
}

// Consumers of one FP32 AllReduce. false: this path does not take `n`.
bool consume_f32(Ring3& g, int r, int path, float* out, size_t n) {
    if (path == 0) {
        if (n > 10240) return false;
        ds41_ring_wait_and_reduce4_f32_1cta_kernel<W><<<1, 512, 0, g.s[r]>>>(g.ctrl(r), out, nullptr, n, kSpins, 0ull, g.ds(r));
    } else if (path == 1) {
        wait_flags(g, r, n * 4);
        ds41_ring_reduce4_f32_vec_kernel<W><<<blocks(n / 4), 256, 0, g.s[r]>>>(g.ctrl(r), out, nullptr, n, 0ull, g.ds(r));
    } else {
        ds41_ring_wait_and_reduce4_f32_kernel<W><<<blocks(n / 4), 256, 0, g.s[r]>>>(g.ctrl(r), out, nullptr, n);
    }
    GPU(cudaGetLastError());
    return true;
}
// Paths: 0 plain wait, 1 wait and unpack in one kernel, 2 wait with L2 prefetch, 3 the prefetch only after round 1.
void consume_rsag(Ring3& g, int r, int path, float* out, uint16_t* out16, size_t n) {
    if (path != 1) {
        if (path == 0) wait_rsag(g, r, n);
        else wait_rsag_l2pf(g, r, n, out, n * sizeof(float), path == 3);
        ds41_ring_unpack_bf16ag_vec_kernel<W><<<blocks(n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), out, bf(out16), n, 0ull, g.ds(r));
    } else {
        ds41_ring_wait_and_unpack_bf16ag_kernel<W><<<blocks(n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), out, bf(out16), n);
    }
    GPU(cudaGetLastError());
}
void consume_ag_1cta(Ring3& g, int r, uint8_t* out, size_t n) {
    ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel<W><<<1, ring_1cta_bytes_threads(n), 0, g.s[r]>>>(
        g.ctrl(r), out, n, n, 0ull, 0u, kSpins, 0ull, g.ds(r));
    GPU(cudaGetLastError());
}
// The byte all-gather that the merges of the runtime use (allgather_decode_bytes).
void allgather(Ring3& g, const std::function<const void*(int)>& tx, const std::function<void*(int)>& rx, size_t n) {
    CHECK(ring_use_1cta_bytes_fastpath(n), "test bug: %zu bytes", n);
    for (int r = 0; r < W; ++r) {
        ds41_ring_stage_and_signal_bytes_1cta_kernel<<<1, ring_1cta_bytes_threads(n), 0, g.s[r]>>>(
            g.ctrl(r), static_cast<const uint8_t*>(tx(r)), n, kFlags, g.ds(r));
        GPU(cudaGetLastError());
    }
    for (int r = 0; r < W; ++r) consume_ag_1cta(g, r, static_cast<uint8_t*>(rx(r)), n);
}

const size_t kSizes[] = {1, 3, 64, 191, 192, 193, 5000, 1 * H, 2 * H, 3 * H, 4 * H, 5 * H, 6 * H, 7 * H, 8 * H,
                         16 * H, 16 * H + 3, 17 * H, 32 * H, 64 * H, 192 * H};

// ---------------------------------------------------------------- tests
void test_allreduce_f32(Ring3& g) {
    auto in = per_rank<float>(kMaxElems);
    uint64_t seed = 100;
    for (size_t n : kSizes) {
        for (int path = 0; path < 3; ++path) {
            if (path == 0 && n > 10240) continue;
            ++seed;
            auto out = per_rank<float>(n + kGuard);
            for (int r = 0; r < W; ++r) { in[r].put(f32_input(seed, r, n)); out[r].fill(0xA5); }
            for (int r = 0; r < W; ++r) submit_f32(g, r, in[r].p, Op::ALLREDUCE_F32_1HOP, n);
            for (int r = 0; r < W; ++r) consume_f32(g, r, path, out[r].p, n);
            g.sync("FP32 AllReduce");
            const auto want = f32_sum(seed, n);
            for (int r = 0; r < W; ++r) expect_bits(out[r].get(), want, label("FP32 AR", r, n, path));
        }
    }
    // The inputs have to tell the orders apart, or the test proves nothing.
    size_t other = 0;
    for (size_t i = 0; i < 5120; ++i)
        other += to_bits(value(7, 0, i) + (value(7, 1, i) + value(7, 2, i))) != to_bits(sum3(7, i));
    CHECK(other > 500, "only %zu of 5120 sums depend on the order", other);
    std::puts("[PASS] FP32 AllReduce");
}

void test_allreduce_bf16(Ring3& g) {
    uint64_t seed = 200;
    for (size_t n : kSizes) {
        ++seed;
        auto in = per_rank<uint16_t>(n);
        auto out = per_rank<uint16_t>(n + kGuard);
        for (int r = 0; r < W; ++r) { in[r].put(bf16_input(seed, r, n)); out[r].fill(0xA5); }
        for (int r = 0; r < W; ++r) submit_bf16(g, r, in[r].p, Op::ALLREDUCE_BF16_1HOP, n);
        for (int r = 0; r < W; ++r) {
            ds41_ring_wait_and_reduce4_bf16_kernel<W><<<blocks(n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), bf(out[r].p), nullptr, n);
            GPU(cudaGetLastError());
        }
        g.sync("BF16 AllReduce");
        std::vector<uint16_t> want(n);
        const auto a = bf16_input(seed, 0, n), b = bf16_input(seed, 1, n), c = bf16_input(seed, 2, n);
        for (size_t i = 0; i < n; ++i) {
            const float ab = from_bf16(a[i]) + from_bf16(b[i]);
            want[i] = to_bf16(ab + from_bf16(c[i]));
        }
        for (int r = 0; r < W; ++r) expect_bits(out[r].get(), want, label("BF16 AR", r, n));
    }
    std::puts("[PASS] BF16 AllReduce");
}

void test_rsag(Ring3& g) {
    uint64_t seed = 300;
    for (size_t n : kSizes) {
        if (n < ring_rsag_floor(W)) continue; // the engine takes one hop there
        const RingThirdPartition part = ring_make_third_partition(n);
        CHECK(part.off[1] % 64 == 0 && part.off[2] % 64 == 0 && part.off[2] + part.len[2] == n, "thirds of %zu", n);
        for (int path = 0; path < 4; ++path) {
            ++seed;
            auto in = per_rank<float>(n);
            auto out = per_rank<float>(n + kGuard);
            auto out16 = per_rank<uint16_t>(n + kGuard);
            for (int r = 0; r < W; ++r) { in[r].put(f32_input(seed, r, n)); out[r].fill(0xA5); out16[r].fill(0xA5); }
            for (int r = 0; r < W; ++r) submit_f32(g, r, in[r].p, Op::RS_F32_AG_BF16_2ROUND, n);
            for (int r = 0; r < W; ++r) consume_rsag(g, r, path, out[r].p, out16[r].p, n);
            g.sync("RSAG");
            const auto want16 = bf16_of(f32_sum(seed, n));
            const auto want = f32_of(want16);
            for (int r = 0; r < W; ++r) {
                expect_bits(out[r].get(), want, label("RSAG", r, n, path));
                expect_bits(out16[r].get(), want16, label("RSAG BF16", r, n, path));
            }
        }
    }
    std::puts("[PASS] RSAG in thirds");
}

// The one-wave Direct-MR sink of wo_b: every CTA writes its partial sums into the send slot and the last one signals.
// The ranks have different numbers of columns. The same kernel without the sink gives the operands.
void test_direct_wo_b(Ring3& g) {
    constexpr int kRows = ds41::tp::wo_b_direct_mr_max_rows(W);
    constexpr size_t kCols = 3072;
    const auto cols = [](int r) { return ds41::tp::attn_shard(r, W).o_mid; };
    CHECK(cols(0) == int(kCols) && cols(1) == int(kCols) && cols(2) == 2048, "test bug: shards");
    auto sync = per_rank<ds41::wormhole::WormholeSharedWaveSync>(1);
    auto a = per_rank<uint8_t>(kRows * kCols), sa = per_rank<uint8_t>(kRows * kCols / 32);
    auto w = per_rank<uint8_t>(H * kCols), sw = per_rank<uint8_t>(H * kCols / 32);
    for (int r = 0; r < W; ++r) {
        const auto fp8 = [&](uint64_t seed, size_t n) { // no NaN codes
            std::vector<uint8_t> v(n);
            for (size_t i = 0; i < n; ++i) { v[i] = uint8_t(mix(seed, r, i)); if ((v[i] & 0x7F) == 0x7F) v[i] ^= 1; }
            return v;
        };
        const auto scale = [&](uint64_t seed, size_t n) {
            std::vector<uint8_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = uint8_t(119 + mix(seed, r, i) % 9);
            return v;
        };
        a[r].put(fp8(701, a[r].n)); sa[r].put(scale(702, sa[r].n));
        w[r].put(fp8(703, w[r].n)); sw[r].put(scale(704, sw[r].n));
    }
    const auto launch = [&](int r, float* out, int m, ds41::wormhole::WormholeEpilogueSink sink) {
        GPU(ds41::decode_fused::launch_wo_b_p12(a[r].p, sa[r].p, w[r].p, sw[r].p, out, m, H, cols(r), 0, cols(r), g.s[r], -1, sink));
    };
    size_t other = 0;
    for (int m : {1, 8, 9, 16, 25, 26, 32, 33, 48, 64}) { // 33..64 rows: one tile of 64 rows, four warps per CTA
        const size_t n = size_t(m) * H;
        std::array<std::vector<float>, W> part;
        {
            auto ref = per_rank<float>(n);
            for (int r = 0; r < W; ++r) launch(r, ref[r].p, m, {});
            g.sync("wo_b operands");
            for (int r = 0; r < W; ++r) part[r] = ref[r].get();
        }
        std::vector<float> want(n);
        for (size_t i = 0; i < n; ++i) {
            const float ab = part[0][i] + part[1][i], bc = part[1][i] + part[2][i];
            want[i] = ab + part[2][i];
            other += to_bits(part[0][i] + bc) != to_bits(want[i]);
        }
        for (bool rsag : {false, true}) {
            auto out = per_rank<float>(n + kGuard);
            auto out16 = per_rank<uint16_t>(n + kGuard);
            for (int r = 0; r < W; ++r) { out[r].fill(0xA5); out16[r].fill(0xA5); }
            for (int r = 0; r < W; ++r) {
                ds41::wormhole::WormholeEpilogueSink sink{};
                sink.ring_ctrl       = g.ctrl(r);
                sink.ring_ds         = g.ds(r);
                sink.wave_sync       = sync[r].p;
                sink.direct_mr_op    = rsag ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP;
                sink.direct_mr_flags = kFlags;
                sink.direct_mr_1wave = true;
                launch(r, out[r].p, m, sink);
            }
            for (int r = 0; r < W; ++r) {
                if (rsag) consume_rsag(g, r, 0, out[r].p, out16[r].p, n);
                else consume_f32(g, r, n > 10240 ? 1 : 0, out[r].p, n);
            }
            g.sync("wo_b into the send slot");
            const auto want16 = bf16_of(want);
            for (int r = 0; r < W; ++r) {
                expect_bits(out[r].get(), rsag ? f32_of(want16) : want, label("wo_b", r, n, rsag));
                if (rsag) expect_bits(out16[r].get(), want16, label("wo_b BF16", r, n));
            }
        }
    }
    CHECK(other > 1000, "only %zu sums depend on the order", other);
    std::puts("[PASS] wo_b into the send slot");
}

// The rounds of DS41_TP3_AG_CHUNK_KB with the launches of ring_allgather_bytes: in place, the next round staged before
// the last one is read, one peer at a time (path 1) or both together (path 0). A tenth of the MoE gather of the
// second half of 16,384 rows, with a tenth of the round size: three full rounds and a slightly shorter one.
void test_ag_rounds(Ring3& g, uint64_t seed) {
    constexpr size_t part = 239 * 5376;
    const size_t piece = ring_ag_round_bytes(part, size_t(12) << 20, size_t(400) << 10);
    const size_t rounds = (part + piece - 1) / piece;
    CHECK(rounds == 4 && part % 16 == 0 && piece % 16 == 0 && part - 3 * piece > piece / 2, "test bug: %zu rounds of %zu bytes", rounds, piece);
    std::vector<uint16_t> want;
    for (int r = 0; r < W; ++r) {
        const auto v = bf16_input(seed, r, part / 2);
        want.insert(want.end(), v.begin(), v.end());
    }
    for (int path = 0; path < 2; ++path) {
        auto all = per_rank<uint16_t>(W * part / 2 + kGuard);
        for (int r = 0; r < W; ++r) {
            all[r].fill(0xA5);
            const auto v = bf16_input(seed, r, part / 2);
            GPU(cudaMemcpy(all[r].p + size_t(r) * part / 2, v.data(), part, cudaMemcpyHostToDevice));
        }
        for (size_t c = 0; c <= rounds; ++c) {
            for (int r = 0; r < W; ++r) {
                auto* const o = reinterpret_cast<uint8_t*>(all[r].p);
                if (c < rounds) {
                    const size_t off = c * piece, n = std::min(piece, part - off);
                    ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, g.s[r]>>>(g.ctrl(r), g.ds(r));
                    ds41_ring_stage_tx_bytes_wide_kernel<<<blocks(n / 16), 256, 0, g.s[r]>>>(o + size_t(r) * part + off, n, g.ds(r));
                    ds41_ring_signal_ready_kernel<<<1, 1, 0, g.s[r]>>>(g.ctrl(r), Op::ALLGATHER_BYTES_1HOP, n, 1u, kFlags, g.ds(r));
                }
                if (c > 0) {
                    const size_t off = (c - 1) * piece, n = std::min(piece, part - off);
                    const uint64_t lag = c < rounds ? 1 : 0;
                    if (path == 0) wait_flags(g, r, n, lag);
                    for (int k = 0; k < W - 1; ++k) {
                        if (path == 1) ds41_ring_wait_one_peer_kernel<W><<<1, 32, 0, g.s[r]>>>(g.ctrl(r), n, k, kSpins, lag, g.ds(r));
                        ds41_ring_unpack_allgather_bytes_wide_kernel<W><<<blocks(n / 16), 256, 0, g.s[r]>>>(o, n, part, off, lag, k, k + 1, g.ds(r));
                    }
                }
                GPU(cudaGetLastError());
            }
        }
        g.sync("all-gather in equal rounds");
        for (int r = 0; r < W; ++r) expect_bits(all[r].get(), want, label("AG rounds", r, part, path));
    }
}

void test_allgathers(Ring3& g) {
    const auto gathered = [](uint64_t seed, size_t n) {
        std::vector<uint16_t> want;
        for (int r = 0; r < W; ++r) {
            const auto v = bf16_input(seed, r, n);
            want.insert(want.end(), v.begin(), v.end());
        }
        return want;
    };
    uint64_t seed = 400;
    for (size_t n : {size_t(1), size_t(9), size_t(448), size_t(3136), size_t(20480), size_t(20481), size_t(100000)}) {
        for (int path = 0; path < 3; ++path) {
            if (path == 0 && n > 20480) continue;
            ++seed;
            auto in = per_rank<uint16_t>(n);
            auto out = per_rank<uint16_t>(W * n + kGuard);
            for (int r = 0; r < W; ++r) { in[r].put(bf16_input(seed, r, n)); out[r].fill(0xA5); }
            for (int r = 0; r < W; ++r) submit_bf16(g, r, in[r].p, Op::ALLGATHER_BF16_1HOP, n);
            for (int r = 0; r < W; ++r) {
                BF* const o = bf(out[r].p);
                if (path == 0) {
                    ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<W><<<1, 512, 0, g.s[r]>>>(g.ctrl(r), o, n, n, 1ull, 0ull, kSpins, 0ull, g.ds(r));
                } else if (path == 1) {
                    wait_flags(g, r, n * 2);
                    ds41_ring_unpack_allgather_bf16_vec_kernel<W><<<blocks(W * n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), o, n, n, 1ull, 0ull, 0ull, g.ds(r));
                } else {
                    ds41_ring_wait_and_unpack_allgather_bf16_kernel<W><<<blocks(W * n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), o, n, n);
                }
                GPU(cudaGetLastError());
            }
            g.sync("BF16 all-gather");
            for (int r = 0; r < W; ++r) expect_bits(out[r].get(), gathered(seed, n), label("BF16 AG", r, n, path));
        }
    }
    // Bytes. Path 0: one CTA. 1: narrow copies. 2: wide copies. 3: wide copies, one peer after the other.
    for (size_t half : {size_t(1), size_t(7), size_t(8), size_t(48), size_t(3072), size_t(12296), size_t(50000), size_t(1) << 19}) {
        const size_t n = 2 * half;
        for (int path = 0; path < 4; ++path) {
            if ((path == 0 && !ring_use_1cta_bytes_fastpath(n)) || (path >= 2 && n % 16)) continue;
            ++seed;
            auto in = per_rank<uint16_t>(half);
            auto out = per_rank<uint16_t>(W * half + kGuard);
            for (int r = 0; r < W; ++r) { in[r].put(bf16_input(seed, r, half)); out[r].fill(0xA5); }
            for (int r = 0; r < W; ++r) submit_bytes(g, r, reinterpret_cast<const uint8_t*>(in[r].p), n);
            for (int r = 0; r < W; ++r) {
                auto* const o = reinterpret_cast<uint8_t*>(out[r].p);
                const unsigned b = blocks(W * n / 16);
                if (path == 0) {
                    consume_ag_1cta(g, r, o, n);
                } else if (path == 1) {
                    wait_flags(g, r, n);
                    ds41_ring_unpack_allgather_bytes_kernel<W><<<blocks(n % 16 ? W * n : W * n / 16), 256, 0, g.s[r]>>>(g.ctrl(r), o, n, n, 0ull, 0ull, 0u, g.ds(r));
                } else if (path == 2) {
                    wait_flags(g, r, n);
                    ds41_ring_unpack_allgather_bytes_wide_kernel<W><<<b, 256, 0, g.s[r]>>>(o, n, n, 0ull, 0ull, 0, W, g.ds(r));
                } else {
                    for (int k = 0; k < W - 1; ++k) {
                        ds41_ring_wait_one_peer_kernel<W><<<1, 32, 0, g.s[r]>>>(g.ctrl(r), n, k, kSpins, 0ull, g.ds(r));
                        ds41_ring_unpack_allgather_bytes_wide_kernel<W><<<b, 256, 0, g.s[r]>>>(o, n, n, 0ull, 0ull, k, k + 1, g.ds(r));
                    }
                    ds41_ring_unpack_allgather_bytes_wide_kernel<W><<<b, 256, 0, g.s[r]>>>(o, n, n, 0ull, 0ull, W - 1, W, g.ds(r));
                }
                GPU(cudaGetLastError());
            }
            g.sync("byte all-gather");
            for (int r = 0; r < W; ++r) expect_bits(out[r].get(), gathered(seed, half), label("byte AG", r, n, path));
        }
    }
    // Seven chunks, the next one always submitted before the previous one is read.
    const size_t half = 7 * 4096, chunk = 8192;
    ++seed;
    auto in = per_rank<uint16_t>(half);
    auto out = per_rank<uint16_t>(W * half + kGuard);
    for (int r = 0; r < W; ++r) { in[r].put(bf16_input(seed, r, half)); out[r].fill(0xA5); }
    for (int c = 0; c <= 7; ++c) {
        for (int r = 0; r < W; ++r) {
            const auto* src = reinterpret_cast<const uint8_t*>(in[r].p);
            if (c < 7) submit_bytes(g, r, src + size_t(c) * chunk, chunk);
            if (c == 0) continue;
            const uint64_t lag = c < 7 ? 1 : 0;
            wait_flags(g, r, chunk, lag);
            ds41_ring_unpack_allgather_bytes_kernel<W><<<blocks(W * chunk / 16), 256, 0, g.s[r]>>>(
                g.ctrl(r), reinterpret_cast<uint8_t*>(out[r].p), chunk, half * 2, size_t(c - 1) * chunk, lag, 0u, g.ds(r));
            GPU(cudaGetLastError());
        }
    }
    g.sync("chunked all-gather");
    for (int r = 0; r < W; ++r) expect_bits(out[r].get(), gathered(seed, half), label("chunked AG", r, half * 2));
    test_ag_rounds(g, ++seed);
    std::puts("[PASS] BF16 and byte all-gathers");
}

void test_argmax(Ring3& g) {
    constexpr int M = 40;
    // Row 3 is never sent. Zeros are what the runtime has there; the second kind would win any comparison.
    for (int poison = 0; poison < 2; ++poison) {
        std::array<std::vector<DistributedArgmaxCandidate>, W> head;
        std::array<std::vector<DsparkStepOut>, W> draft;
        for (int r = 0; r < W; ++r) {
            for (int m = 0; m < M; ++m) {
                const uint64_t x = mix(500, r, m);
                double score = -1.0 - double(x % 1000) / 8.0;                    // negative logits only
                if (m % 5 == 0) score = -2.5;                                    // tie: the lower token wins
                if (m % 7 == 0) score = r == m % 3 ? -0.25 : -4.0;               // each rank wins some rows
                if (m == 39) score = -1e300;
                const auto tok = int32_t(43008 * ((r + m) % 3) + int(x >> 40) % 43008); // owner order varies
                head[r].push_back({score, tok, 0});
                draft[r].push_back({score, tok, 0.25f * float(r + 1)});
            }
        }
        const auto best = [&](int m) {
            int b = 0;
            for (int r = 1; r < W; ++r) {
                const auto &c = head[r][m], &o = head[b][m];
                if (c.score > o.score || (c.score == o.score && c.token_id < o.token_id)) b = r;
            }
            return head[b][m];
        };
        const std::vector<DistributedArgmaxCandidate> bad_h(M, {poison ? 1e300 : 0.0, poison ? -7 : 0, 0});
        const std::vector<DsparkStepOut> bad_d(M, {poison ? 1e300 : 0.0, poison ? -7 : 0, 9.0f});
        auto hin = per_rank<DistributedArgmaxCandidate>(M), hall = per_rank<DistributedArgmaxCandidate>(4 * M),
             hout = per_rank<DistributedArgmaxCandidate>(M);
        auto din = per_rank<DsparkStepOut>(M), dall = per_rank<DsparkStepOut>(4 * M), dout = per_rank<DsparkStepOut>(M);
        auto prev = per_rank<int32_t>(M);
        Buf<DistributedArgmaxCandidate> four(M);
        for (int r = 0; r < W; ++r) {
            hin[r].put(head[r]);
            din[r].put(draft[r]);
            hall[r].put(bad_h, 3 * M);
            dall[r].put(bad_d, 3 * M);
        }
        allgather(g, [&](int r) { return hin[r].p; }, [&](int r) { return hall[r].p; }, M * sizeof(DistributedArgmaxCandidate));
        allgather(g, [&](int r) { return din[r].p; }, [&](int r) { return dall[r].p; }, M * sizeof(DsparkStepOut));
        for (int r = 0; r < W; ++r) {
            ds41::runtime::rt_lm_head_reduce4_argmax_kernel<W><<<(M + 31) / 32, 32, 0, g.s[r]>>>(hall[r].p, hout[r].p, M);
            ds41::runtime::dspark_int8::dspark_reduce4_argmax_pack_kernel<W><<<M, 1, 0, g.s[r]>>>(dall[r].p, dout[r].p, prev[r].p, M, r, 0);
            GPU(cudaGetLastError());
        }
        ds41::runtime::rt_lm_head_reduce4_argmax_kernel<4><<<(M + 31) / 32, 32, 0, g.s[0]>>>(hall[0].p, four.p, M);
        g.sync("argmax");
        CHECK(four.get()[0].token_id == bad_h[0].token_id, "the fourth row would not have been noticed");
        for (int r = 0; r < W; ++r) {
            const auto h = hout[r].get();
            const auto d = dout[r].get();
            const auto p = prev[r].get();
            for (int m = 0; m < M; ++m) {
                const auto want = best(m);
                CHECK(h[m].token_id == want.token_id && h[m].score == want.score, "LM head row %d rank %d: token %d, expected %d", m, r, h[m].token_id, want.token_id);
                CHECK(d[m].token_id == want.token_id && d[m].score == want.score && p[m] == want.token_id, "draft row %d rank %d: token %d, expected %d", m, r, d[m].token_id, want.token_id);
                CHECK(d[m].conf == draft[r][m].conf, "draft confidence of rank %d", r);
            }
        }
    }
    std::puts("[PASS] argmax merges, negative scores and an unwritten fourth row");
}

void test_verify(Ring3& g) {
    constexpr int K = 5, V_local = 1088, V = W * V_local, N = K + 1;
    std::array<int, K + 1> depth{};
    for (uint64_t trial = 0; trial < 24; ++trial) {
        // Every target row favours one token by 4, 7 or 10. The draft is the target plus noise and
        // proposes its best token. The target rejects the one at depth trial % 6 (5 = none), which is
        // usually where the block ends. All logits are negative.
        const float noise = trial % 4 == 0 ? 0.05f : trial % 4 == 1 ? 0.2f : 0.5f;
        const double tp = 0.6 + 0.1 * double(trial % 3), tq = 0.7;
        const uint64_t seed = 9000 + trial, base_pos = 77 * trial;
        std::vector<float> p(size_t(N) * V), q(size_t(K) * V);
        for (size_t i = 0; i < p.size(); ++i) p[i] = float(mix(trial, 0, i) % 20001) / 1000.0f - 32.0f;
        for (int j = 0; j < N; ++j) p[size_t(j) * V + mix(trial, 2, j) % V] = -12.0f + 4.0f + 3.0f * float(trial / 6 % 3);
        for (size_t i = 0; i < q.size(); ++i) q[i] = p[i] + noise * (float(mix(trial, 1, i) % 2001) / 1000.0f - 1.0f);
        std::vector<int32_t> tok(K);
        for (int j = 0; j < K; ++j) {
            const auto row = q.begin() + size_t(j) * V;
            tok[j] = int32_t(std::max_element(row, row + V) - row);
            if (j == int(trial % (K + 1))) p[size_t(j) * V + tok[j]] -= 15.0f;
        }
        const auto want = bv::verify_block_distributed_cpu(bv::SpecVerifyMode::Block, p.data(), q.data(), tok.data(), K, V, W, tp, tq, seed, base_pos);

        const auto shard = [&](const std::vector<float>& full, int rows, int r) {
            std::vector<float> v;
            for (int j = 0; j < rows; ++j) v.insert(v.end(), full.begin() + size_t(j) * V + r * V_local, full.begin() + size_t(j) * V + (r + 1) * V_local);
            return v;
        };
        std::vector<int32_t> trow(N), drow(N);
        std::vector<uint64_t> pos(N);
        for (int j = 0; j < N; ++j) { trow[j] = j; drow[j] = j < K ? j : -1; pos[j] = base_pos + j; }
        Buf<int32_t> d_trow(N), d_drow(N), d_tok(K);
        Buf<double> itp(N), itq(N);
        Buf<uint64_t> seeds(N), d_pos(N), slot_seed(1), slot_pos(1);
        d_trow.put(trow); d_drow.put(drow); d_tok.put(tok); d_pos.put(pos);
        itp.put(std::vector<double>(N, 1.0 / tp)); itq.put(std::vector<double>(N, 1.0 / tq));
        seeds.put(std::vector<uint64_t>(N, seed)); slot_seed.put({seed}); slot_pos.put({base_pos});

        auto dp = per_rank<float>(size_t(N) * V_local), dq = per_rank<float>(size_t(K) * V_local);
        auto lse_part = per_rank<bv::ShardLogSumExpTok>(2 * K * bv::kBvSplitParts), lse = per_rank<bv::ShardLogSumExpTok>(2 * K),
             lse_all = per_rank<bv::ShardLogSumExpTok>(4 * 2 * K);
        auto res_part = per_rank<bv::ShardResidualCand>(N * bv::kBvSplitParts), res = per_rank<bv::ShardResidualCand>(N),
             res_all = per_rank<bv::ShardResidualCand>(4 * N);
        auto r1 = per_rank<bv::DeviceBlockVerifyR1Slot>(1);
        auto out = per_rank<bv::DeviceBlockVerifyResult>(1);
        auto lw = per_rank<double>(N), lzp = per_rank<double>(N), lzq = per_rank<double>(N);
        for (int r = 0; r < W; ++r) {
            dp[r].put(shard(p, N, r));
            dq[r].put(shard(q, K, r));
            // A fourth shard that owns every token and has the largest mass and score.
            lse_all[r].put(std::vector<bv::ShardLogSumExpTok>(2 * K, {50.0, 5.0, 50.0, 1, 0}), 3 * 2 * K);
            res_all[r].put(std::vector<bv::ShardResidualCand>(N, {1.0, 1e10, V + 5, 0}), 3 * N);
            bv::launch_sharded_logsumexp_pair(dp[r].p, dq[r].p, d_trow.p, d_drow.p, d_tok.p, itp.p, itq.p, lse_part[r].p, lse[r].p, K, V_local, r * V_local, g.s[r]);
        }
        allgather(g, [&](int r) { return lse[r].p; }, [&](int r) { return lse_all[r].p; }, 2 * K * sizeof(bv::ShardLogSumExpTok));
        for (int r = 0; r < W; ++r) {
            bv::launch_bv_merge4_lse_compute_w(lse_all[r].p, itp.p, itq.p, slot_seed.p, slot_pos.p, nullptr, nullptr, nullptr, r1[r].p,
                                               lw[r].p, lzp[r].p, lzq[r].p, 1, K, K, W, g.s[r]);
            bv::launch_sharded_residual_gumbel_argmax(dp[r].p, dq[r].p, d_trow.p, d_drow.p, itp.p, itq.p, lw[r].p, lzp[r].p, lzq[r].p, seeds.p, d_pos.p,
                                                      res_part[r].p, res[r].p, N, V_local, r * V_local, g.s[r]);
        }
        allgather(g, [&](int r) { return res[r].p; }, [&](int r) { return res_all[r].p; }, N * sizeof(bv::ShardResidualCand));
        for (int r = 0; r < W; ++r)
            bv::launch_bv_merge4_choose_depth_and_token(r1[r].p, res_all[r].p, nullptr, out[r].p, 1, K, N, W, g.s[r]);
        GPU(cudaGetLastError());
        g.sync("block verify");
        const auto first = out[0].get();
        for (int r = 0; r < W; ++r) {
            const auto got = out[r].get();
            CHECK(std::memcmp(got.data(), first.data(), sizeof(got[0])) == 0, "verify trial %d: rank %d differs from rank 0", int(trial), r);
            CHECK(got[0].proposed_count == K && got[0].needs_fallback == 0, "verify trial %d rank %d", int(trial), r);
            CHECK(got[0].accepted_count == want.accepted_drafts && got[0].correction_or_bonus_tok == want.final_token,
                  "verify trial %d rank %d: %d accepted, token %d; the CPU says %d and %d", int(trial), r, got[0].accepted_count,
                  got[0].correction_or_bonus_tok, want.accepted_drafts, want.final_token);
            for (int j = 0; j <= K; ++j) CHECK(std::fabs(got[0].w[j] - want.w[j]) <= 1e-13, "verify trial %d: w[%d]", int(trial), j);
            for (int j = 0; j < K; ++j) CHECK(std::fabs(got[0].residual_mass[j] - want.S[j]) <= 1e-13, "verify trial %d: S[%d]", int(trial), j);
        }
        ++depth[first[0].accepted_count];
    }
    CHECK(std::count(depth.begin(), depth.end(), 0) == 0, "some accept depths never occur");
    std::puts("[PASS] block verify at every accept depth");
}

// Inputs and outputs of one mHC epilogue. `which` 0: decode layers. 1..4: DSpark (fp8, dedup, x_pre, plain).
struct Mhc {
    int M, which;
    Buf<BF> h4, norm, h4_out, x, x_pre;
    Buf<float> post, comb, mix_in, rsqrt;
    Buf<uint8_t> fp8, sc;
    Buf<pdl::PdlEpilogueScratch> scratch;

    Mhc(int m, int w) : M(m), which(w), h4(size_t(m) * 4 * H), norm(H), h4_out(size_t(m) * 4 * H), x(size_t(m) * H), x_pre(size_t(m) * H),
                        post(m * 4), comb(m * 16), mix_in(m * 4), rsqrt(m), fp8(size_t(m) * H), sc(size_t(m) * H / 32), scratch(1) {
        const auto smooth = [](int salt, size_t n) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = float(int(mix(600, salt, i) % 4001) - 2000) / 1500.0f;
            return v;
        };
        const auto as_bf = [](const std::vector<float>& f) {
            std::vector<BF> v(f.size());
            const auto b = bf16_of(f);
            std::memcpy(v.data(), b.data(), b.size() * 2);
            return v;
        };
        h4.put(as_bf(smooth(0, h4.n)));
        norm.put(as_bf(smooth(1, H)));
        post.put(smooth(2, post.n));
        comb.put(smooth(3, comb.n));
        mix_in.put(smooth(4, mix_in.n));
    }
    // The kernels of `world` ranks on the op that `ds` describes last.
    void launch(bool rsag, GpuDirectRingControl* ctrl, GpuRingDevState* ds, cudaStream_t s, int world) {
        if (which == 0) {
            const bool allow = pdl::pdl_enabled_for_m(M);
            if (rsag) {
                GPU(pdl::launch_ring_unpack_bf16ag_fused_mhc_epilogue(allow, ctrl, ds, 0ull, h4.p, post.p, comb.p, mix_in.p, norm.p, h4_out.p, rsqrt.p, x.p,
                                                                      fp8.p, sc.p, scratch.p, M, H, 1e-6f, s, false, false, false, world));
            } else {
                GPU(pdl::launch_ring_reduce4_f32_fused_mhc_epilogue(allow, ctrl, ds, 0ull, nullptr, h4.p, post.p, comb.p, mix_in.p, norm.p, h4_out.p, rsqrt.p, x.p,
                                                                    fp8.p, sc.p, scratch.p, M, H, 1e-6f, s, false, world));
            }
        } else {
            GPU(ds41::dspark_p17f::launch_dspark_ring_fused_mhc_epilogue(rsag, ctrl, ds, 0ull, nullptr, h4.p, post.p, comb.p, mix_in.p, norm.p, ds41::pack::DTYPE_BF16,
                                                                         h4_out.p, rsqrt.p, x.p, fp8.p, sc.p, x_pre.p, M, M / 5, 5, H, 1e-6f,
                                                                         which == 2, which == 1, which == 3, s, world));
        }
        GPU(cudaGetLastError());
    }
    std::vector<uint8_t> result() const {
        std::vector<uint8_t> all;
        const auto add = [&](const auto& b) {
            const auto v = b.get();
            const auto* p = reinterpret_cast<const uint8_t*>(v.data());
            all.insert(all.end(), p, p + v.size() * sizeof(v[0]));
        };
        add(h4_out); add(rsqrt); add(x); add(fp8); add(sc); add(x_pre);
        return all;
    }
};

void test_epilogues(Ring3& g) {
    uint64_t seed = 700;
    for (int which = 0; which <= 4; ++which) {
        for (int M : {1, 2, 5, 10, 12, 15, 16, 20, 30, 40, 65}) {
            if (which > 0 && M % 5) continue;
            for (int rsag = 0; rsag < 2; ++rsag) {
                const size_t n = size_t(M) * H;
                ++seed;
                auto in = per_rank<float>(n);
                for (int r = 0; r < W; ++r) in[r].put(f32_input(seed, r, n));

                // Reference: a slot filled by hand for rank 0 of four. x + -0.0f is x, also for x = -0.0f.
                Mhc ref(M, which);
                Buf<float> none(n);
                Buf<uint16_t> reduced(n);
                none.put(std::vector<float>(n, -0.0f));
                reduced.put(bf16_of(f32_sum(seed, n)));
                GpuRingDevState st{};
                st.gpu_seq_counter = 1;
                st.direct_mr_enabled = 1;
                const uint32_t slot = ring_slot_index(1);
                const RingQuarterPartition quarter = ring_make_quarter_partition(n);
                st.tx_buf[slot] = reinterpret_cast<uint8_t*>(in[0].p);
                st.aux_buf[slot] = reinterpret_cast<uint8_t*>(reduced.p);
                for (int k = 0; k < 3; ++k) {
                    st.rx_buf[slot][k] = rsag ? reinterpret_cast<uint8_t*>(reduced.p + quarter.q_off[k + 1])
                                              : reinterpret_cast<uint8_t*>(k == 2 ? none.p : in[k + 1].p);
                }
                st.slot_op[slot] = uint32_t(rsag ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP);
                Buf<GpuRingDevState> d_st(1);
                Buf<GpuDirectRingControl> d_ctrl(1);
                d_st.put({st});
                ref.launch(rsag != 0, d_ctrl.p, d_st.p, g.s[0], 4);
                g.sync("epilogue reference");
                const auto want = ref.result();

                std::vector<std::unique_ptr<Mhc>> run;
                for (int r = 0; r < W; ++r) run.push_back(std::make_unique<Mhc>(M, which));
                for (int r = 0; r < W; ++r) submit_f32(g, r, in[r].p, rsag ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP, n);
                for (int r = 0; r < W; ++r) {
                    Mhc& m = *run[r];
                    if (which == 0 && M == 1 && !rsag) { // one row: the wait is inside the epilogue
                        GPU(pdl::launch_pdl_kernel<true>(dim3(1u), dim3(256u), 0u, g.s[r], pdl::ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, false, W>,
                                                         g.ctrl(r), g.ds(r), 0ull, static_cast<const float*>(nullptr), m.h4.p, m.post.p, m.comb.p, m.mix_in.p, m.norm.p,
                                                         m.h4_out.p, m.rsqrt.p, m.x.p, m.fp8.p, m.sc.p, H, 1e-6f, kSpins,
                                                         static_cast<const int32_t*>(nullptr), static_cast<BF*>(nullptr), static_cast<BF*>(nullptr),
                                                         0, 0, 0));
                        continue;
                    }
                    if (rsag) wait_rsag(g, r, n);
                    else wait_flags(g, r, n * 4);
                    m.launch(rsag != 0, g.ctrl(r), g.ds(r), g.s[r], W);
                }
                g.sync("epilogue");
                for (int r = 0; r < W; ++r) {
                    const auto got = run[r]->result();
                    const auto at = std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin();
                    CHECK(got == want, "epilogue %d, M %d, %s, rank %d: byte %ld of %zu differs", which, M, rsag ? "RSAG" : "FP32", r, long(at), got.size());
                }
            }
        }
    }
    std::puts("[PASS] fused mHC epilogues of decode and DSpark");
}

// One stream, so that a replay does not depend on how the GPU schedules three spinning graphs. Four ops
// on three slots: every replay uses other slots than the one before.
void test_graph(Ring3& g) {
    constexpr size_t n1 = H, n2 = 16 * H, nq = 448;
    constexpr int M = 8;
    auto a = per_rank<float>(n1), b = per_rank<float>(n2), oa = per_rank<float>(n1), ob = per_rank<float>(n2);
    auto c = per_rank<uint16_t>(nq), oc = per_rank<uint16_t>(W * nq);
    auto cand = per_rank<DistributedArgmaxCandidate>(M), all = per_rank<DistributedArgmaxCandidate>(4 * M), win = per_rank<DistributedArgmaxCandidate>(M);
    const auto streams = g.s;
    g.s = {streams[0], streams[0], streams[0]};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    GPU(cudaStreamBeginCapture(g.s[0], cudaStreamCaptureModeRelaxed));
    for (int r = 0; r < W; ++r) submit_f32(g, r, a[r].p, Op::ALLREDUCE_F32_1HOP, n1);
    for (int r = 0; r < W; ++r) consume_f32(g, r, 0, oa[r].p, n1);
    for (int r = 0; r < W; ++r) submit_f32(g, r, b[r].p, Op::RS_F32_AG_BF16_2ROUND, n2);
    for (int r = 0; r < W; ++r) consume_rsag(g, r, 0, ob[r].p, nullptr, n2);
    for (int r = 0; r < W; ++r) submit_bf16(g, r, c[r].p, Op::ALLGATHER_BF16_1HOP, nq);
    for (int r = 0; r < W; ++r)
        ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<W><<<1, 512, 0, g.s[r]>>>(g.ctrl(r), bf(oc[r].p), nq, nq, 1ull, 0ull, kSpins, 0ull, g.ds(r));
    allgather(g, [&](int r) { return cand[r].p; }, [&](int r) { return all[r].p; }, M * sizeof(DistributedArgmaxCandidate));
    for (int r = 0; r < W; ++r) ds41::runtime::rt_lm_head_reduce4_argmax_kernel<W><<<1, 32, 0, g.s[r]>>>(all[r].p, win[r].p, M);
    GPU(cudaGetLastError());
    GPU(cudaStreamEndCapture(g.s[0], &graph));
    GPU(cudaGraphInstantiate(&exec, graph, 0));
    for (uint64_t i = 0; i < 100; ++i) {
        for (int r = 0; r < W; ++r) {
            a[r].put(f32_input(10000 + i, r, n1));
            b[r].put(f32_input(20000 + i, r, n2));
            c[r].put(bf16_input(30000 + i, r, nq));
            std::vector<DistributedArgmaxCandidate> v;
            for (int m = 0; m < M; ++m) v.push_back({r == int((i + m) % 3) ? -1.0 : -2.0, int32_t(1000 * i + 10 * r + m), 0});
            cand[r].put(v);
        }
        GPU(cudaGraphLaunch(exec, g.s[0]));
        g.sync("graph replay");
        std::vector<uint16_t> gathered;
        for (int r = 0; r < W; ++r) {
            const auto v = bf16_input(30000 + i, r, nq);
            gathered.insert(gathered.end(), v.begin(), v.end());
        }
        const auto wa = f32_sum(10000 + i, n1);
        const auto wb = f32_of(bf16_of(f32_sum(20000 + i, n2)));
        for (int r = 0; r < W; ++r) {
            expect_bits(oa[r].get(), wa, label("graph FP32", r, i));
            expect_bits(ob[r].get(), wb, label("graph RSAG", r, i));
            expect_bits(oc[r].get(), gathered, label("graph AG", r, i));
            const auto w = win[r].get();
            for (int m = 0; m < M; ++m)
                CHECK(w[m].token_id == int32_t(1000 * i + 10 * ((i + m) % 3) + m), "graph argmax replay %d rank %d row %d", int(i), r, m);
        }
    }
    GPU(cudaGraphExecDestroy(exec));
    GPU(cudaGraphDestroy(graph));
    g.s = streams;
    std::puts("[PASS] 100 replays of a captured step");
}

// Positive scores, like those of the router, from the sum of the attention AllReduce.
__global__ void scores_kernel(const float* sum, float* raw) {
    raw[size_t(blockIdx.x) * ds41::kNumRoutedExperts + threadIdx.x] = fabsf(sum[size_t(blockIdx.x) * H + threadIdx.x]) + 1e-3f;
}
// The operand of the MoE AllReduce: every element takes one weight through this rank's CSR.
__global__ void weigh_kernel(const float* in, const float* pair_rw, const int32_t* tok_to_pairs, int M, float* out) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(M) * H) return;
    const int d = tok_to_pairs[(i / H) * ds41::kTopK + (i % H) % ds41::kTopK];
    out[i] = d >= 0 && d < M * ds41::kTopK ? in[i] * pair_rw[d] : NAN;
}

struct RouterCsr {
    Buf<int32_t> active{ds41::kNumRoutedExperts}, offs{ds41::kNumRoutedExperts + 1}, rows, pairs, count{1};
    Buf<float> rw;
    Buf<uint8_t> slot;
    Buf<uint32_t> ctr{2};
    explicit RouterCsr(int M) : rows(size_t(M) * ds41::kTopK), pairs(rows.n), rw(rows.n), slot(rows.n) {}
    void poison() {
        for (auto* b : {&active, &offs, &rows, &pairs, &count}) b->fill(0xCC);
        rw.fill(0xCC); slot.fill(0xCC); ctr.fill(0xCC);
    }
    std::vector<uint8_t> bytes() const {
        std::vector<uint8_t> all;
        const auto add = [&](const auto& b) {
            const auto v = b.get();
            const auto* q = reinterpret_cast<const uint8_t*>(v.data());
            all.insert(all.end(), q, q + v.size() * sizeof(v[0]));
        };
        add(active); add(offs); add(rows); add(pairs); add(count); add(rw); add(slot); add(ctr);
        return all;
    }
};

// DS41_TP3_ROUTER_RANK2, the launch chain of src/runtime/26_moe.cuh. A layer has four ring ops on three slots: the
// QKV all-gather, the attention AllReduce, the gather of the routed experts and the MoE AllReduce. Rank 2 routes on
// the sum of the first AllReduce, and what every rank sends in the second one depends on the CSR it built. Two layers
// share their buffers, so a gather that is early, late or takes another slot changes the last sum. The reference is
// the router that every rank would run for itself.
void test_router_rank2(Ring3& g) {
    namespace rr = ds41::tp3_rank2;
    constexpr int kLayers = 2, kReplays = 6;
    constexpr size_t nq = 448;
    const auto streams = g.s;
    Buf<float> bias(ds41::kNumRoutedExperts);
    {
        std::vector<float> b(bias.n);
        for (size_t e = 0; e < b.size(); ++e) b[e] = float(int(mix(50000, 0, e) % 2001) - 1000) * 1e-3f;
        bias.put(b);
    }
    for (const int M : {1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 20, 24, 25, 32}) for (const bool rsag : {false, true}) { // the engine picks either by size
        const size_t n = size_t(M) * H, packet = rr::router_packet_bytes(M);
        const Op op = rsag ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP;
        const auto finish = [&](int r, float* out) {
            if (rsag) consume_rsag(g, r, 0, out, nullptr, n);
            else CHECK(consume_f32(g, r, n <= 10240 ? 0 : 1, out, n), "test bug: %zu elements", n);
        };
        const auto ids_at = [](uint8_t* p) { return reinterpret_cast<int32_t*>(p); };
        const auto weights_at = [&](uint8_t* p) { return reinterpret_cast<float*>(p + rr::router_weights_off(M)); };
        const auto route = [&](const float* sum, float* raw, uint8_t* to, RouterCsr& c, cudaStream_t s) {
            scores_kernel<<<M, ds41::kNumRoutedExperts, 0, s>>>(sum, raw);
            GPU(ds41::decode_fused::launch_router_topk6_csr_p15i(raw, bias.p, ds41::pack::DTYPE_F32, ids_at(to), weights_at(to), c.active.p, c.offs.p,
                                                                 c.rows.p, c.rw.p, c.pairs.p, c.slot.p, c.count.p, c.ctr.p, M, s));
        };
        std::vector<std::vector<Buf<float>>> a, b;
        std::vector<std::vector<Buf<uint16_t>>> q;
        for (int l = 0; l < kLayers; ++l) { a.push_back(per_rank<float>(n)); b.push_back(per_rank<float>(n)); q.push_back(per_rank<uint16_t>(nq)); }
        auto qkv = per_rank<uint16_t>(W * nq);
        auto sum = per_rank<float>(n), mine = per_rank<float>(n), out = per_rank<float>(n);
        auto tx = per_rank<uint8_t>(rr::router_tx_bytes(rr::kRouterMaxRows)), rx = per_rank<uint8_t>(rr::router_rx_bytes(rr::kRouterMaxRows));
        Buf<float> raw(size_t(M) * ds41::kNumRoutedExperts), ref_sum(n);
        Buf<uint8_t> ref_packet(packet);
        std::vector<RouterCsr> csr;
        for (int r = 0; r < W; ++r) csr.emplace_back(M);
        RouterCsr ref(M);

        const auto step = [&] {
            for (int l = 0; l < kLayers; ++l) {
                for (int r = 0; r < W; ++r) submit_bf16(g, r, q[l][r].p, Op::ALLGATHER_BF16_1HOP, nq);
                for (int r = 0; r < W; ++r)
                    ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<W><<<1, 512, 0, g.s[r]>>>(g.ctrl(r), bf(qkv[r].p), nq, nq, 1ull, 0ull, kSpins, 0ull, g.ds(r));
                for (int r = 0; r < W; ++r) submit_f32(g, r, a[l][r].p, op, n);
                for (int r = 0; r < W; ++r) finish(r, sum[r].p);
                route(sum[rr::kRouterRank].p, raw.p, tx[rr::kRouterRank].p, csr[rr::kRouterRank], g.s[rr::kRouterRank]);
                allgather(g, [&](int r) { return tx[r].p; }, [&](int r) { return rx[r].p; }, packet);
                for (int r = 0; r < W; ++r) {
                    uint8_t* const got = rx[r].p + rr::router_gathered_off(M);
                    if (r != rr::kRouterRank)
                        ds41::runtime::rt_moe_pack_csr_kernel<<<1, ds41::kNumRoutedExperts, 0, g.s[r]>>>(
                            ids_at(got), weights_at(got), M, csr[r].active.p, csr[r].offs.p, csr[r].rows.p, csr[r].rw.p, csr[r].pairs.p, csr[r].slot.p,
                            csr[r].count.p, 0, nullptr, nullptr, nullptr, csr[r].ctr.p);
                    weigh_kernel<<<unsigned((n + 255) / 256), 256, 0, g.s[r]>>>(b[l][r].p, csr[r].rw.p, csr[r].pairs.p, M, mine[r].p);
                }
                for (int r = 0; r < W; ++r) submit_f32(g, r, mine[r].p, op, n);
                for (int r = 0; r < W; ++r) finish(r, out[r].p);
                GPU(cudaGetLastError());
            }
        };

        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        g.s = {streams[0], streams[0], streams[0]}; // one stream, like test_graph
        GPU(cudaStreamBeginCapture(g.s[0], cudaStreamCaptureModeRelaxed));
        step();
        GPU(cudaStreamEndCapture(g.s[0], &graph));
        GPU(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i <= kReplays; ++i) {
            const uint64_t seed = 51000 + 100 * uint64_t(M) + 4 * uint64_t(i);
            for (int l = 0; l < kLayers; ++l)
                for (int r = 0; r < W; ++r) {
                    a[l][r].put(f32_input(seed + l, r, n));
                    b[l][r].put(f32_input(seed + 2 + l, r, n));
                    q[l][r].put(bf16_input(seed + l, r, nq));
                }
            for (int r = 0; r < W; ++r) {
                tx[r].fill(0x11 * (r + 1));
                rx[r].fill(0xEE);
                csr[r].poison();
            }
            if (i == 0) { // three streams, no graph
                g.s = streams;
                step();
                g.sync("router on rank 2");
                g.s = {streams[0], streams[0], streams[0]};
            } else {
                GPU(cudaGraphLaunch(exec, g.s[0]));
                g.sync("router on rank 2, replay");
            }

            auto want_sum = f32_sum(seed + kLayers - 1, n);
            if (rsag) want_sum = f32_of(bf16_of(want_sum));
            ref_sum.put(want_sum);
            ref.poison();
            route(ref_sum.p, raw.p, ref_packet.p, ref, g.s[0]);
            g.sync("router reference");
            const auto want_packet = ref_packet.get();
            const auto want_csr = ref.bytes();
            const auto rw = ref.rw.get();
            const auto at = ref.pairs.get();
            // The products get a loop of their own: in one expression the host compiler may fuse them with the additions.
            std::array<std::vector<float>, W> part;
            for (int r = 0; r < W; ++r) {
                part[r] = f32_input(seed + 1 + kLayers, r, n);
                for (size_t k = 0; k < n; ++k) part[r][k] *= rw.at(size_t(at.at((k / H) * ds41::kTopK + (k % H) % ds41::kTopK)));
            }
            std::vector<float> want(n);
            for (size_t k = 0; k < n; ++k) want[k] = (part[0][k] + part[1][k]) + part[2][k];
            if (rsag) want = f32_of(bf16_of(want));
            for (int r = 0; r < W; ++r) {
                expect_bits(sum[r].get(), want_sum, label("router: attention AR", r, n, i));
                const auto got = rx[r].get();
                CHECK(std::memcmp(got.data() + rr::router_gathered_off(M), want_packet.data(), packet) == 0, "router: packet, M %d, rank %d, pass %d", M, r, i);
                for (size_t k = 3 * packet; k < got.size(); ++k) CHECK(got[k] == 0xEE, "router: byte %zu behind the packets was written", k);
                CHECK(csr[r].bytes() == want_csr, "router: CSR, M %d, rank %d, pass %d", M, r, i);
                expect_bits(out[r].get(), want, label("router: MoE AR", r, n, i));
            }
        }
        GPU(cudaGraphExecDestroy(exec));
        GPU(cudaGraphDestroy(graph));
        g.s = streams;
    }
    std::puts("[PASS] router on rank 2: gather between the AllReduces, 1 to 32 rows, also replayed");
}

// DS41_TP3_QTAIL_HEADS. Every rank holds the whole `wq_b` and the same quantised input, as in the engine.
struct QtailRig {
    static constexpr int kD = ds41::kHeadDim, kK = ds41::kQLoraRank, kRowsAll = ds41::kNumHeads * kD;
    static constexpr int kMaxM = ds41::tp3_rank2::kQtailMaxM;
    Buf<uint8_t> a{size_t(kMaxM) * kK}, sa{size_t(kMaxM) * kK / 32}, w{size_t(kRowsAll) * kK}, sw{size_t(kRowsAll) * kK / 1024};
    Buf<int32_t> pos{kMaxM};
    Buf<float> freq{32};
    Buf<BF> stage{ds41::tp3_rank2::kQtailStageElems};

    static int cols(int r) { return ds41::tp::attn_shard(r, W).q_rows; }
    QtailRig() {
        w.put(fp8(801, w.n));
        sw.put(scale(802, sw.n));
        std::vector<float> f(32);
        for (int j = 0; j < 32; ++j) f[size_t(j)] = std::pow(10000.0f, -2.0f * float(j) / 64.0f);
        freq.put(f);
        input(0);
    }
    static std::vector<uint8_t> fp8(uint64_t seed, size_t n) { // no NaN codes
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) { v[i] = uint8_t(mix(seed, 0, i)); if ((v[i] & 0x7F) == 0x7F) v[i] ^= 1; }
        return v;
    }
    static std::vector<uint8_t> scale(uint64_t seed, size_t n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = uint8_t(119 + mix(seed, 0, i) % 9);
        return v;
    }
    void input(uint64_t step) {
        a.put(fp8(810 + 2 * step, a.n));
        sa.put(scale(811 + 2 * step, sa.n));
        std::vector<int32_t> p(kMaxM);
        for (int m = 0; m < kMaxM; ++m) p[size_t(m)] = int32_t(1000 * step) + 17 * m;
        pos.put(p);
    }
    // One launch for all heads of the rank: what runs with the switch off.
    std::vector<uint16_t> reference(Ring3& g, int r, int m) {
        Buf<uint16_t> q(size_t(m) * cols(r));
        GPU(ds41::decode_fused::launch_wq_b_rope_p12(a.p, sa.p, w.p, sw.p, bf(q.p), m, cols(r), kK,
                                                     ds41::tp::attn_shard(r, W).q_first, pos.p, freq.p, g.s[r]));
        GPU(cudaStreamSynchronize(g.s[r]));
        return q.get();
    }
    void launch(Ring3& g, int r, int heads, int m, uint16_t* q, uint32_t spins = kSpins) {
        GPU(ds41::tp3_qtail::launch_wq_b_rope(r, heads, g.ctrl(r), g.ds(r), kFlags, a.p, sa.p, w.p, sw.p, bf(q), stage.p, m,
                                              pos.p, freq.p, g.s[r], spins));
    }
};

void late_qtail(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }

// A layer has four ring ops on three slots. The two all-reduces behind the query heads fail if a slot was not
// released, or if a rank counts another number of ops.
void test_qtail(Ring3& g) {
    QtailRig q;
    constexpr size_t nq = 640, nar = H;
    size_t two_rails = 0, runs = 0, moved = 0;
    for (int heads : {2, 4, 6}) {
        for (int m : {2, 3, 5, 6, 8, 9, 12, 13, 16, 17, 25, 32}) {
            q.input(uint64_t(100 * heads + m));
            std::array<std::vector<uint16_t>, W> want;
            for (int r = 0; r < W; ++r) want[r] = q.reference(g, r, m);
            const size_t tail = size_t(heads) * QtailRig::kD;
            two_rails += size_t(m) * tail * 2 >= kGpuDirectRingRsbalMinBytes;
            // The heads of ranks 0 and 1 differ, so a swapped part shows.
            for (size_t i = 0; i < tail; ++i) moved += want[0][size_t(q.cols(0)) - tail + i] != want[1][size_t(q.cols(1)) - tail + i];
            auto kv = per_rank<uint16_t>(nq * m), all = per_rank<uint16_t>(W * nq * m);
            auto x = per_rank<float>(nar), y1 = per_rank<float>(nar), y2 = per_rank<float>(nar);
            std::vector<uint16_t> gathered;
            const uint64_t seed = 90000 + 100 * uint64_t(heads) + uint64_t(m);
            for (int r = 0; r < W; ++r) {
                const auto v = bf16_input(seed, r, nq * m);
                kv[r].put(v);
                gathered.insert(gathered.end(), v.begin(), v.end());
                x[r].put(f32_input(seed + 1, r, nar));
            }
            for (int layer = 0; layer < 2; ++layer) {
                std::vector<Buf<uint16_t>> out;
                for (int r = 0; r < W; ++r) { out.emplace_back(size_t(m) * q.cols(r) + kGuard); out[r].fill(0xA5); }
                for (int r = 0; r < W; ++r) submit_bf16(g, r, kv[r].p, Op::ALLGATHER_BF16_1HOP, nq * m);
                for (int r = 0; r < W; ++r)
                    ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<W><<<1, 512, 0, g.s[r]>>>(g.ctrl(r), bf(all[r].p), nq * m, nq * m,
                                                                                                1ull, 0ull, kSpins, 0ull, g.ds(r));
                // A late rank 0 holds back the receive slot. A late rank 2 finds the others waiting for its heads.
                GPU(cudaLaunchHostFunc(g.s[layer == 0 ? 0 : 2], late_qtail, nullptr));
                for (int r : {layer, 2, 1 - layer}) q.launch(g, r, heads, m, out[r].p);
                for (auto* y : {&y1, &y2}) {
                    for (int r = 0; r < W; ++r) submit_f32(g, r, x[r].p, Op::ALLREDUCE_F32_1HOP, nar);
                    for (int r = 0; r < W; ++r) consume_f32(g, r, 0, (*y)[r].p, nar);
                }
                g.sync("query heads");
                const auto sum = f32_sum(seed + 1, nar);
                for (int r = 0; r < W; ++r) {
                    expect_bits(out[r].get(), want[r], label("query heads", r, size_t(m), heads));
                    expect_bits(all[r].get(), gathered, label("QKV before the query heads", r, size_t(m)));
                    expect_bits(y1[r].get(), sum, label("attention after the query heads", r, size_t(m)));
                    expect_bits(y2[r].get(), sum, label("MoE after the query heads", r, size_t(m)));
                }
                ++runs;
            }
        }
    }
    CHECK(two_rails > 0 && two_rails < 36 && moved > 1000, "test bug: %zu cases on two rails, %zu values", two_rails, moved);

    // Captured once, replayed with new inputs. Five ops on three slots: every replay uses other slots. All ranks
    // share one stream here, so rank 2 comes first: it never waits for the others on the GPU.
    const auto streams = g.s;
    g.s = {streams[0], streams[0], streams[0]};
    for (const auto& [m, heads] : {std::pair<int, int>{6, 6}, std::pair<int, int>{16, 4}}) {
        std::vector<Buf<uint16_t>> out;
        for (int r = 0; r < W; ++r) out.emplace_back(size_t(m) * q.cols(r) + kGuard);
        auto x = per_rank<float>(nar), y = per_rank<float>(nar);
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        GPU(cudaStreamBeginCapture(g.s[0], cudaStreamCaptureModeRelaxed));
        for (int part = 0; part < 2; ++part) {
            for (int r : {2, part, 1 - part}) q.launch(g, r, heads, m, out[r].p);
            for (int r = 0; r < W; ++r) submit_f32(g, r, x[r].p, Op::ALLREDUCE_F32_1HOP, nar);
            for (int r = 0; r < W; ++r) consume_f32(g, r, 0, y[r].p, nar);
        }
        for (int r : {2, 1, 0}) q.launch(g, r, heads, m, out[r].p);
        GPU(cudaStreamEndCapture(g.s[0], &graph));
        GPU(cudaGraphInstantiate(&exec, graph, 0));
        for (uint64_t i = 0; i < 12; ++i) {
            q.input(5000 + i);
            for (int r = 0; r < W; ++r) { x[r].put(f32_input(95000 + i, r, nar)); out[r].fill(0xA5); }
            std::array<std::vector<uint16_t>, W> want;
            for (int r = 0; r < W; ++r) want[r] = q.reference(g, r, m);
            GPU(cudaGraphLaunch(exec, g.s[0]));
            g.sync("replay of the query heads");
            for (int r = 0; r < W; ++r) {
                expect_bits(out[r].get(), want[r], label("replayed query heads", r, size_t(m), int(i)));
                expect_bits(y[r].get(), f32_sum(95000 + i, nar), label("all-reduce in the replay", r, size_t(m), int(i)));
            }
        }
        GPU(cudaGraphExecDestroy(exec));
        GPU(cudaGraphDestroy(graph));
    }
    g.s = streams;
    std::printf("[PASS] query heads of rank 2: %zu layers, and 12 replays of two graphs\n", runs);
}

// One submitting thread per rank, like on three nodes. A launch blocks when the queue of its stream is full, and the
// queued waits of a rank finish only after the other ranks have launched the same op. So one thread may not queue
// all ops of a rank before the next rank starts. step() also stops a rank that is more than kLead ops ahead, in case
// a blocked launch keeps the driver lock that the other threads need.
class Submitters {
public:
    template <class F> void run(F&& submit_rank) {
        for (auto& d : done_) d.store(0);
        std::array<std::thread, W> t;
        for (int r = 0; r < W; ++r)
            t[r] = std::thread([&, r] {
                submit_rank(r);
                done_[r].store(std::numeric_limits<int>::max());
            });
        for (auto& x : t) x.join();
    }
    void step(int r) {
        const int mine = ++done_[r];
        for (const auto& d : done_)
            while (d.load() < mine - kLead) std::this_thread::yield();
    }

private:
    static constexpr int kLead = 0;
    std::array<std::atomic<int>, W> done_{};
};

void sleep_20ms(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }

// Everything is queued before anything is read back. A payload that lands before the slot has been read
// changes an earlier result.
void test_slow_ranks(Ring3& g) {
    constexpr int kOps = 24;
    constexpr size_t n = 9 * H;
    for (int slow = 0; slow < W; ++slow) {
        std::vector<std::vector<Buf<float>>> in, out;
        for (int i = 0; i < kOps; ++i) {
            in.push_back(per_rank<float>(n));
            out.push_back(per_rank<float>(n));
            for (int r = 0; r < W; ++r) in[i][r].put(f32_input(40000 + 100 * slow + i, r, n));
        }
        g.fabric.delay_us[(slow + 1) % W] = 300;
        for (int i = 0; i < kOps; ++i) {
            const Op op = i % 2 ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP;
            for (int r = 0; r < W; ++r) {
                if (r == slow && i % 6 == 0) GPU(cudaLaunchHostFunc(g.s[r], sleep_20ms, nullptr));
                submit_f32(g, r, in[i][r].p, op, n);
                if (r == slow && i % 6 == 3) GPU(cudaLaunchHostFunc(g.s[r], sleep_20ms, nullptr)); // sent, not yet read
                if (i % 2) consume_rsag(g, r, i % 4 == 1 ? 0 : 3, out[i][r].p, nullptr, n);
                else consume_f32(g, r, 1, out[i][r].p, n);
            }
        }
        g.sync("slow ranks");
        g.fabric.delay_us[(slow + 1) % W] = 0;
        for (int i = 0; i < kOps; ++i) {
            auto want = f32_sum(40000 + 100 * slow + i, n);
            if (i % 2) want = f32_of(bf16_of(want));
            for (int r = 0; r < W; ++r) expect_bits(out[i][r].get(), want, label("slow ranks", r, i, slow));
        }
    }
    std::puts("[PASS] late readers and a slow link");
}

// The W2 producer in small: each row goes where P24A writes it, to the own part or to the TX part of its owner.
__global__ void rows_to_owners_kernel(const float* in, int rows, int q_rows, int cols, int col0, const GpuRingDevState* ds,
                                      uint32_t desc, float* own, int split_a, int a_sp, int b_sp) {
    const GpuRingDirectTxSlot& tx = ds->direct_tx_slot[desc % kGpuDirectRingSlots];
    if (!tx.ok) return;
    const size_t part = size_t(q_rows) * cols, n = size_t(rows) * cols;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const int row = int(i / cols), c = int(i % cols);
        const auto d = ds41::prefill_p16b::w2_direct_mr_map_token_for<W>(row, int(tx.self_rank), q_rows, cols, c, split_a, a_sp, b_sp, -1);
        (d.peer_k < 0 ? own : tx.tx_base + size_t(d.peer_k) * part)[d.elem_off] = in[size_t(row) * H + col0 + c];
    }
}

// The launch chains of ring_reducescatter_f32_to_bf16 and of the W2 band loops of split prefill. All ops of a
// path are queued before the first sync, by one thread per rank. Every wait has to release the slot of the op
// before: without that the proxies stop at the 4th op and the waits time out.
// BandsSplit is BandsLag1 for the A | B rows of Mode 1, with one output buffer per half.
enum class RsPath { Staged, Bands, BandsLag1, BandsSplit, TwoStreams, TwoStreamsLateRx };

void test_prefill_rs(Ring3& g) {
    namespace p16b = ds41::prefill_p16b;
    constexpr int kRows = 379, kRounds = 2; // 379 = 128 + 128 + 123: the last rank has 5 rows of padding
    const auto plan = p16b::plan_w2_direct_mr_bands(kRows, H, kMaxElems * sizeof(float) / 2, 0, 0, 20, -1, W);
    CHECK(plan.valid && plan.num_bands == 20 && plan.pad_zero_rows > 0, "test bug: no plan");
    constexpr int kRowsA = 198; // a multiple of 6. B has 181 rows, its last rank has 5 rows of padding
    const auto split = p16b::plan_w2_direct_mr_bands(kRows, H, kMaxElems * sizeof(float) / 2, kRowsA, kRows - kRowsA, 20, -1, W);
    CHECK(split.valid && split.num_bands == 20 && split.q_elems == plan.q_elems && split.pad_zero_rows == plan.pad_zero_rows &&
          split.pad_zero_start_elem == plan.pad_zero_start_elem && split.pad_rank_mask == plan.pad_rank_mask, "test bug: no split plan");
    const size_t part = size_t(plan.q_rows) * H, q = plan.q_elems, chunk = 28672;
    const size_t chunks = (part + chunk - 1) / chunk;
    static_assert(kRounds * 20 >= 16);
    CHECK(chunks >= 16, "test bug: %zu chunks", chunks);
    const uint32_t flags = kFlags | kRingFlagOutputBf16;
    Submitters sub;
    std::array<cudaStream_t, W> comm{};
    std::array<std::array<cudaEvent_t, kGpuDirectRingSlots>, W> w2{}, rx{};
    for (int r = 0; r < W; ++r) {
        GPU(cudaStreamCreateWithFlags(&comm[r], cudaStreamNonBlocking));
        for (auto& e : w2[r]) GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (auto& e : rx[r]) GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    const auto reserve = [&](int r, cudaStream_t s, uint32_t desc, float* own, uint64_t ahead = 1) {
        ds41_ring_reserve_tx_slot_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r), desc, q, plan.pad_zero_start_elem,
                                                            plan.pad_zero_count, own, 20000000u, plan.pad_rank_mask, ahead);
    };
    const auto produce = [&](int r, const float* in, int b, uint32_t desc, float* own, const p16b::W2DirectMrBandPlan& p) {
        rows_to_owners_kernel<<<kRankCtas, 256, 0, g.s[r]>>>(in, kRows, plan.q_rows, plan.band_cols, b * plan.band_cols, g.ds(r), desc, own,
                                                            p.split_m_a, p.split_ma_sp, p.split_mb_sp);
    };
    // Half B gets its own buffer, here the rows behind half A.
    const auto wait_reduce = [&](int r, const float* own, uint16_t* out, int b, uint64_t lag, int a_sp = 0) {
        ds41_ring_wait_ready_1thread_kernel<W><<<1, 32, 0, g.s[r]>>>(g.ctrl(r), q, kSpins, lag, g.ds(r));
        ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<W><<<kRankCtas, 256, 0, g.s[r]>>>(
            g.ctrl(r), own, bf(out), a_sp ? bf(out + size_t(a_sp) * H) : nullptr, q, H, plan.band_cols, b * plan.band_cols, a_sp, lag, g.ds(r));
    };

    for (const RsPath path : {RsPath::Staged, RsPath::Bands, RsPath::BandsLag1, RsPath::BandsSplit, RsPath::TwoStreams, RsPath::TwoStreamsLateRx}) {
        for (int slow = -1; slow < W; ++slow) {
            const uint64_t seed = 60000 + 100 * uint64_t(path) + uint64_t(slow + 1) * 10;
            std::vector<std::vector<Buf<float>>> in, own;
            std::vector<std::vector<Buf<uint16_t>>> out;
            for (int i = 0; i < kRounds; ++i) {
                in.push_back(per_rank<float>(W * part));
                own.push_back(per_rank<float>(part));
                out.push_back(per_rank<uint16_t>(part + kGuard));
                for (int r = 0; r < W; ++r) {
                    in[i][r].put(f32_input(seed + i, r, size_t(kRows) * H));
                    own[i][r].fill(0x7F); // a row that nobody zeroes or writes spoils the sum
                    out[i][r].fill(0xA5);
                }
            }
            if (slow >= 0) g.fabric.delay_us[(slow + 1) % W] = 200;
            sub.run([&](int r) {
                const cudaStream_t s = g.s[r];
                int band = 0; // of all rounds
                for (int i = 0; i < kRounds; ++i) {
                    if (r == slow) GPU(cudaLaunchHostFunc(s, sleep_20ms, nullptr));
                    const float* x = in[i][r].p;
                    uint16_t* y = out[i][r].p;
                    if (path == RsPath::Staged) {
                        const auto send = [&](size_t c) {
                            const size_t off = c * chunk, n = std::min(chunk, part - off);
                            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r));
                            ds41_ring_stage_prefill_rs_f32_kernel<W><<<kRankCtas, 256, 0, s>>>(g.ctrl(r), x, part, off, n, g.ds(r));
                            ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, n, 4u, flags, g.ds(r));
                        };
                        const auto read = [&](size_t c, uint64_t lag) {
                            const size_t off = c * chunk, n = std::min(chunk, part - off);
                            ds41_ring_wait_ready_1thread_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), n, kSpins, lag, g.ds(r));
                            ds41_ring_reduce_rs_f32_to_bf16_kernel<W><<<kRankCtas, 256, 0, s>>>(g.ctrl(r), x, bf(y), part, off, n, lag, g.ds(r));
                        };
                        send(0);
                        sub.step(r);
                        for (size_t c = 0; c + 1 < chunks; ++c) { send(c + 1); sub.step(r); read(c, 1); sub.step(r); }
                        read(chunks - 1, 0);
                    } else if (path == RsPath::Bands || path == RsPath::BandsLag1 || path == RsPath::BandsSplit) {
                        const bool lag1 = path != RsPath::Bands;
                        const auto& p = path == RsPath::BandsSplit ? split : plan;
                        const int B = plan.num_bands;
                        const auto part_of = [&](int b) { return own[i][r].p + size_t(b) * q; };
                        reserve(r, s, 0, part_of(0));
                        if (lag1) reserve(r, s, 1, part_of(1), 2);
                        for (int b = 0; b < B; ++b) {
                            produce(r, x, b, uint32_t(b), part_of(b), p);
                            ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, flags, g.ds(r), b);
                            sub.step(r);
                            if (lag1 && b + 2 < B) reserve(r, s, uint32_t(b + 2), part_of(b + 2), 2);
                            if (!lag1 && b + 1 < B) reserve(r, s, uint32_t(b + 1), part_of(b + 1));
                            if (!lag1) wait_reduce(r, part_of(b), y, b, 0);
                            else if (b > 0) wait_reduce(r, part_of(b - 1), y, b - 1, 1, p.split_ma_sp);
                            sub.step(r);
                        }
                        if (lag1) wait_reduce(r, part_of(B - 1), y, B - 1, 0, p.split_ma_sp);
                    } else {
                        const bool late = path == RsPath::TwoStreamsLateRx;
                        for (int b = 0; b < plan.num_bands; ++b, ++band) {
                            const uint32_t slot = uint32_t(band) % kGpuDirectRingSlots;
                            float* const o = own[i][r].p + size_t(b) * q;
                            const bool reuse = band >= int(kGpuDirectRingSlots);
                            if (reuse && !late) GPU(cudaStreamWaitEvent(s, rx[r][slot], 0));
                            reserve(r, s, 0, o);
                            produce(r, x, b, 0, o, plan);
                            if (reuse && late) GPU(cudaStreamWaitEvent(s, rx[r][slot], 0));
                            ds41_ring_signal_ready_decoupled_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, flags, g.ds(r), 0, slot);
                            sub.step(r);
                            GPU(cudaEventRecord(w2[r][slot], s));
                            GPU(cudaStreamWaitEvent(comm[r], w2[r][slot], 0));
                            if (r == slow && band % 8 == 5) GPU(cudaLaunchHostFunc(comm[r], sleep_20ms, nullptr));
                            ds41_ring_wait_ready_band_kernel<W><<<1, 32, 0, comm[r]>>>(g.ctrl(r), q, slot, kSpins, g.ds(r));
                            ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<W><<<kRankCtas, 256, 0, comm[r]>>>(
                                o, bf(y), nullptr, q, H, plan.band_cols, b * plan.band_cols, 0, g.ds(r), slot);
                            GPU(cudaEventRecord(rx[r][slot], comm[r]));
                            sub.step(r);
                        }
                    }
                    GPU(cudaGetLastError());
                }
            });
            for (int r = 0; r < W; ++r) GPU(cudaStreamSynchronize(comm[r]));
            g.sync("prefill reduce-scatter");
            for (int r = 0; r < W; ++r) g.fabric.delay_us[r] = 0;
            for (int i = 0; i < kRounds; ++i) {
                auto sum = f32_sum(seed + i, size_t(kRows) * H);
                sum.resize(W * part, 0.0f);
                auto want = bf16_of(sum);
                if (path == RsPath::BandsSplit) { // rank r holds its rows of A, then its rows of B
                    const auto rows = want;
                    for (int r = 0; r < W; ++r) for (int l = 0; l < split.q_rows; ++l) {
                        const int a = split.split_ma_sp, from = l < a ? r * a + l : kRowsA + r * split.split_mb_sp + l - a;
                        std::copy_n(rows.begin() + long(from) * H, H, want.begin() + (long(r) * split.q_rows + l) * H);
                    }
                }
                for (int r = 0; r < W; ++r)
                    expect_bits(out[i][r].get(), std::vector<uint16_t>(want.begin() + long(r * part), want.begin() + long((r + 1) * part)),
                                label("prefill RS", r, size_t(i), int(path)));
            }
        }
    }
    for (int r = 0; r < W; ++r) {
        GPU(cudaStreamDestroy(comm[r]));
        for (auto e : w2[r]) GPU(cudaEventDestroy(e));
        for (auto e : rx[r]) GPU(cudaEventDestroy(e));
    }
    std::printf("[PASS] prefill reduce-scatter: %zu and %d ops in a row, no timeout\n", kRounds * chunks, kRounds * plan.num_bands);
}

void test_dead_rank(bool rsag) {
    Ring3 g;
    constexpr size_t n = 2 * H;
    const Op op = rsag ? Op::RS_F32_AG_BF16_2ROUND : Op::ALLREDUCE_F32_1HOP;
    auto in = per_rank<float>(n), out = per_rank<float>(n);
    for (int r = 0; r < W; ++r) { in[r].put(f32_input(1, r, n)); out[r].fill(0xA5); }
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 2; ++r) { // rank 2 never takes part
        submit_f32(g, r, in[r].p, op, n);
        if (rsag) { // the prefetch warps wait for a first round that never ends
            wait_rsag_l2pf(g, r, n, in[r].p, n * sizeof(float), true, 200000u);
            ds41_ring_unpack_bf16ag_vec_kernel<W><<<blocks(n / 8), 256, 0, g.s[r]>>>(g.ctrl(r), out[r].p, nullptr, n, 0ull, g.ds(r));
        } else {
            wait_flags(g, r, n * 4, 0, 200000u);
            ds41_ring_reduce4_f32_vec_kernel<W><<<blocks(n / 4), 256, 0, g.s[r]>>>(g.ctrl(r), out[r].p, nullptr, n, 0ull, g.ds(r));
        }
        submit_f32(g, r, in[r].p, Op::ALLREDUCE_F32_1HOP, n); // must not hang either
        consume_f32(g, r, 1, out[r].p, n);
    }
    for (int r = 0; r < W; ++r) GPU(cudaStreamSynchronize(g.s[r]));
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (int r = 0; r < 2; ++r) {
        CHECK((g.fault(r) & kRingStatusTimeout) != 0u, "rank %d has fault %u instead of a timeout", r, g.fault(r));
        expect_bits(out[r].get(), std::vector<float>{}, label("dead rank", r, n));
    }
    CHECK(s < 10.0, "the timeout took %.1f s", s);
    std::printf("[PASS] dead rank, %s: timeout after %.2f s, no output\n", rsag ? "RSAG" : "FP32", s);
}

// Rank 2 never sends the query heads: ranks 0 and 1 time out, keep their own heads, and write no tail.
void test_dead_qtail() {
    Ring3 g;
    QtailRig q;
    constexpr int m = 6, heads = 6;
    std::vector<std::vector<uint16_t>> want;
    std::vector<Buf<uint16_t>> out;
    for (int r = 0; r < 2; ++r) {
        want.push_back(q.reference(g, r, m));
        out.emplace_back(size_t(m) * q.cols(r) + kGuard);
        out[r].fill(0xA5);
    }
    for (int r = 0; r < 2; ++r) q.launch(g, r, heads, m, out[r].p, 200000u);
    for (int r = 0; r < W; ++r) GPU(cudaStreamSynchronize(g.s[r]));
    for (int r = 0; r < 2; ++r) {
        CHECK((g.fault(r) & kRingStatusTimeout) != 0u, "rank %d has fault %u instead of a timeout", r, g.fault(r));
        const int cols = q.cols(r), own = cols - heads * QtailRig::kD;
        for (size_t i = 0; i < want[r].size(); ++i)
            if (int(i % size_t(cols)) >= own) want[r][i] = 0xA5A5;
        expect_bits(out[r].get(), want[r], label("query heads without rank 2", r, size_t(m)));
    }
    std::puts("[PASS] dead rank, query heads: timeout, no tail written");
}

int run() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }
    std::printf("three ranks on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    {
        Ring3 g;
        test_allreduce_f32(g);
        test_allreduce_bf16(g);
        test_rsag(g);
        test_direct_wo_b(g);
        test_allgathers(g);
        test_argmax(g);
        test_verify(g);
        test_epilogues(g);
        test_graph(g);
        test_router_rank2(g);
        test_qtail(g);
        test_slow_ranks(g);
        test_prefill_rs(g);
    }
    for (bool rsag : {false, true}) test_dead_rank(rsag);
    test_dead_qtail();
    std::puts("[ALL PASS] test_ring3_gpu");
    return 0;
}

} // namespace ring3_test

int main() { return ring3_test::run(); }
