// tests/test_ring4_paired_rs_gpu.cu: DS41_RING4_PAIRED_RS with the four ranks of a switchless ring on one GB10
//
//   make test-ring4-paired-rs-gpu
//
// Every rank has its own slab, proxy thread and CUDA streams. Only the NIC is replaced: an RDMA write is a
// memcpy into the slab of the other rank, followed by its flag. The launch chains are those of
// ring_reducescatter_f32_to_bf16 and of the Direct-MR W2 hooks in src/engine/06_cluster_mesh.cuh:
//
//   staged      chunks of a contiguous buffer, two in flight; the last chunk is too small and stays unpaired
//   one stream  W2 bands with padding rows, two in flight, pair sums right after the signal
//   split       the same with the rows of two microbatches and two output buffers
//   two streams W2 bands with DS41_W2_DECOUPLED_TX=2, pair sums first on the reduce stream
//   pair sums   one op at a time: the FP32 sums between the two stages, coupled and decoupled
//   fault       a rank is missing and the ring faults: the streams drain and nothing is written
//
// Operands are cancelling pairs, signed zeros, subnormals, infinities, wide exponents, and quiet and signalling
// NaNs of both signs with several payloads. Three checks, the first two on raw bits:
//   1. The paired path writes every byte that the unpaired one writes in the same chain from the same operands.
//   2. The pair sums, where they are made and where they arrive, are those of __fadd_rn(lower rank, higher rank).
//   3. Both paths match RN(RN(r0 + r1) + RN(r2 + r3)) -> BF16 computed on the host. Here any two NaNs count as
//      equal, because their sign and payload differ between a CPU and the GPU.
// The test counts what a rank sends to rank ^ 2. No network, no pack, about 200 MB.
// Exit code: 0 pass, 1 a difference, 2 no GPU or a CUDA error.
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_ring4_paired_rs.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ring4_test {
using namespace ds41::comm;
using BF = __nv_bfloat16;
using Op = GpuDirectRingOp;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::_Exit(2); } } while (0)
// _Exit: the proxies of a failed test may still be waiting for each other.
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("FAIL line %d: ", __LINE__); std::printf(__VA_ARGS__); std::puts(""); std::fflush(stdout); \
    std::_Exit(1); } } while (0)

constexpr int W = 4;
constexpr int H = ds41::kHiddenSize;
constexpr uint32_t kSpins = 40000000u;
constexpr size_t kGuard = 64;             // elements behind every output, which nobody may write
constexpr size_t kGate = 32768;           // pairwise_min_bytes
constexpr size_t kMaxQ = 65536;           // elements per rank and op
constexpr unsigned kCtas = 12;

struct Fabric {
    std::array<GpuDirectRingControl*, W> ctrl{};
    std::array<std::atomic<uint32_t>, W> delay_us{}; // per write, by sender
    std::array<std::atomic<uint64_t>, W> opposite{}; // posts to rank ^ 2
    std::mutex mtx;
    std::deque<uint64_t> cq[W][W][2];
};

class Link final : public IRingTransport {
public:
    Link(Fabric& f, int rank) : f_(f), rank_(rank) {}
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return W; }
    size_t max_msg_bytes() const noexcept override { return size_t(1) << 30; }
    bool supports_direct_mr() const noexcept override { return true; }
    bool is_ring4() const noexcept override { return true; }
    bool exchange_round(const RingPeerTransfer*, size_t) override { return false; }
    bool post_direct_write_with_flag(int peer, uint32_t rail, size_t lo, size_t ro, size_t n, size_t fo, uint64_t v,
                                     uint64_t id) override {
        auto* s = reinterpret_cast<uint8_t*>(f_.ctrl[rank_]);
        auto* d = reinterpret_cast<uint8_t*>(f_.ctrl[peer]);
        if (lo + n > f_.ctrl[rank_]->slab_bytes || ro + n > f_.ctrl[peer]->slab_bytes || fo + 8 > f_.ctrl[peer]->slab_bytes) return false;
        if (peer == (rank_ ^ 2)) f_.opposite[rank_].fetch_add(1);
        if (const uint32_t us = f_.delay_us[rank_].load()) std::this_thread::sleep_for(std::chrono::microseconds(us));
        if (n > 0) std::memcpy(d + ro, s + lo, n);
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(reinterpret_cast<uint64_t*>(d + fo), v);
        std::lock_guard<std::mutex> lk(f_.mtx);
        f_.cq[rank_][peer][rail].push_back(id);
        return true;
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int max) override {
        std::lock_guard<std::mutex> lk(f_.mtx);
        auto& q = f_.cq[rank_][peer][rail];
        int n = 0;
        for (; n < max && !q.empty(); ++n, q.pop_front()) out[n] = q.front();
        return n;
    }

private:
    Fabric& f_;
    int rank_;
};

struct Ring4 {
    Fabric fabric;
    std::array<GpuDirectRingAllocator, W> slab;
    std::array<std::unique_ptr<Link>, W> link;
    std::array<GpuDirectRingProxy, W> proxy;
    std::array<cudaStream_t, W> s{}, comm{};
    std::array<std::array<cudaEvent_t, kGpuDirectRingSlots>, W> w2{}, rx{};

    Ring4() {
        for (int r = 0; r < W; ++r) {
            GPU(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking));
            GPU(cudaStreamCreateWithFlags(&comm[r], cudaStreamNonBlocking));
            for (auto& e : w2[r]) GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            for (auto& e : rx[r]) GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.world_size = W;
            c.slot_tx_bytes = 3 * kMaxQ * sizeof(float);
            c.slot_rx_bytes = kMaxQ * sizeof(float);
            c.slot_aux_bytes = 1u << 16;
            c.allow_posix_fallback = false;
            CHECK(slab[r].allocate_ring_slab(c), "slab of rank %d", r);
            fabric.ctrl[r] = slab[r].control_host();
        }
        for (int r = 0; r < W; ++r) {
            link[r] = std::make_unique<Link>(fabric, r);
            GpuDirectRingProxyConfig p{};
            p.rank = r;
            p.world_size = W;
            p.enable_direct_mr = true;
            p.pairwise_min_bytes = kGate;
            p.idle_spin_ns = kGpuDirectRingIdleSpinNs;
            CHECK(proxy[r].start(slab[r].control_host(), link[r].get(), p), "proxy of rank %d", r);
            CHECK(proxy[r].direct_mr_active(), "Direct-MR is off on rank %d", r);
        }
    }
    ~Ring4() {
        for (auto& p : proxy) p.stop();
        for (int r = 0; r < W; ++r) {
            GPU(cudaStreamDestroy(s[r]));
            GPU(cudaStreamDestroy(comm[r]));
            for (auto e : w2[r]) GPU(cudaEventDestroy(e));
            for (auto e : rx[r]) GPU(cudaEventDestroy(e));
            slab[r].release();
        }
    }
    GpuDirectRingControl* ctrl(int r) { return slab[r].control_dev(); }
    GpuRingDevState* ds(int r) { return slab[r].dev_state(); }
    void drain() {
        for (int r = 0; r < W; ++r) {
            GPU(cudaStreamSynchronize(s[r]));
            GPU(cudaStreamSynchronize(comm[r]));
        }
    }
};

template <class T>
struct Buf {
    T* p{};
    size_t n;
    explicit Buf(size_t count, int byte = 0) : n(count) {
        GPU(cudaMalloc(&p, n * sizeof(T)));
        GPU(cudaMemset(p, byte, n * sizeof(T)));
        GPU(cudaStreamSynchronize(0));
    }
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    Buf(const Buf&) = delete;
    ~Buf() { if (p) (void)cudaFree(p); }
    void put(const std::vector<T>& v) {
        CHECK(v.size() <= n, "test bug: buffer too small");
        GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        GPU(cudaStreamSynchronize(0));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        GPU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// One submitting thread per rank, in step: a launch blocks when the queue of its stream is full, and the queued
// waits of a rank finish only after the other ranks have launched the same op.
class Submitters {
public:
    template <class F> void run(F&& submit_rank) {
        for (auto& d : done_) d.store(0);
        std::array<std::thread, W> t;
        for (int r = 0; r < W; ++r)
            t[r] = std::thread([&, r] {
                submit_rank(r);
                GPU(cudaGetLastError());
                done_[r].store(std::numeric_limits<int>::max());
            });
        for (auto& x : t) x.join();
    }
    void step(int r) {
        const int mine = ++done_[r];
        for (const auto& d : done_)
            while (d.load() < mine) std::this_thread::yield();
    }

private:
    std::array<std::atomic<int>, W> done_{};
};

void sleep_5ms(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
BF* bf(uint16_t* p) { return reinterpret_cast<BF*>(p); }

uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Operand of rank r for element i of the whole matrix. As bits, so that a signalling NaN stays one.
uint32_t operand(uint64_t seed, int r, size_t i) {
    static const uint32_t nans[10] = {0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffd5aaaau, 0x7fffffffu, 0xffffffffu,  // quiet
                                      0x7f800001u, 0xff812345u, 0x7fbfffffu, 0xffa00000u};                             // signalling
    static const float special[24] = {
        0.0f, -0.0f, 0x1p-149f, -0x1p-149f, 0x1.fffffcp-127f, -FLT_MIN, 1.0f, -1.0f, 0x1.000002p0f, -0x1.fffffep-1f,
        0x1p-8f, 0x1.000002p-8f, -0x1p-24f, 0x1p-25f, 0x1p24f, -0x1p24f, 1e30f, -1e30f, 3.0f, FLT_MAX, -FLT_MAX,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    const uint64_t h = mix(seed * 0x9e3779b97f4a7c15ull + i), own = mix(h + uint64_t(r) * 0x94d049bbull + 1);
    const auto value = [](uint64_t v, int lo, int span) {
        const float m = 1.0f + float(v & 0x7fffff) * 0x1p-23f;
        return std::ldexp((v >> 23) & 1 ? -m : m, lo + int((v >> 24) % uint64_t(span)));
    };
    switch (h % 5) {
        case 0: return bits(special[own % 24]);
        case 1: return bits(value(own, -149, 277));
        case 2: { // r1 ~ -r0 and r3 ~ -r2, a few units in the last place away
            const float a = value(mix(h + 7 + uint64_t(r / 2)), -20, 40);
            return bits(r % 2 ? -a * (1.0f + float(int(own % 9) - 4) * 0x1p-23f) : a);
        }
        case 3: return (own >> 8) % 2 ? nans[own % 10] : bits(special[own % 24]); // NaN with NaN, number or infinity
        default: return bits(value(own, -8, 16));
    }
}

// For the host's result only.
bool same_or_nan(uint16_t a, uint16_t b) {
    const auto nan = [](uint16_t v) { return (v & 0x7f80u) == 0x7f80u && (v & 0x7fu) != 0u; };
    return a == b || (nan(a) && nan(b));
}

// The W2 producer in small: each row goes to the own part or to the TX part of its owner.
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

enum Path { kStaged, kOneStream, kSplit, kTwoStreams };
constexpr const char* kPathName[] = {"staged", "one stream", "split", "two streams"};

struct Chains {
    Ring4& g;
    bool on; // DS41_RING4_PAIRED_RS

    bool paired(size_t q) const { return on && ring4_paired_rs_eligible(q, kGate); }
    uint32_t flags(size_t q) const { return kRingFlagDefault | kRingFlagOutputBf16 | (paired(q) ? kRingFlagRing4Paired : 0u); }
    // ClusterMesh::launch_ring4_paired_forward
    void forward(int r, size_t q, int band_slot, cudaStream_t s) const {
        if (!paired(q)) return;
        for (uint32_t step = 0; step <= kRing4PairedSegments; ++step) {
            ds41_ring4_paired_step_kernel<<<1, 32, 0, s>>>(g.ctrl(r), q, step, band_slot, kSpins, g.ds(r));
            if (step == kRing4PairedSegments) break;
            ds41_ring4_paired_partial_kernel<<<kCtas, 256, 0, s>>>(q, step, band_slot, g.ds(r));
        }
    }
    void reduce(int r, size_t q, const float* own, BF* out, BF* out_b, int row_stride, int cols, int col0, int a_sp, uint64_t lag,
                int band_slot, cudaStream_t s) const {
        if (band_slot >= 0) ds41_ring_wait_ready_band_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), q, uint32_t(band_slot), kSpins, g.ds(r));
        else ds41_ring_wait_ready_1thread_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), q, kSpins, lag, g.ds(r));
        if (paired(q)) {
            ds41_ring4_paired_reduce_kernel<<<kCtas, 256, 0, s>>>(own, out, out_b, q, row_stride, cols, col0, a_sp, lag, band_slot, g.ds(r));
        } else if (band_slot >= 0) {
            ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<W><<<kCtas, 256, 0, s>>>(
                own, out, out_b, q, row_stride, cols, col0, a_sp, g.ds(r), uint32_t(band_slot));
        } else {
            ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<W><<<kCtas, 256, 0, s>>>(
                g.ctrl(r), own, out, out_b, q, row_stride, cols, col0, a_sp, lag, g.ds(r));
        }
    }
};

// Every output in the order of the runs, with the guard behind it.
using Outputs = std::vector<std::vector<uint16_t>>;

// `unpaired` is filled by the run without the option and read by the one with it.
void test_reduce_scatter(Ring4& g, bool on, Outputs& unpaired) {
    namespace p16b = ds41::prefill_p16b;
    constexpr int kRows = 253, kRowsA = 128; // 64 rows per rank, the last one has 3 rows of padding
    const auto plan  = p16b::plan_w2_direct_mr_bands(kRows, H, kMaxQ * sizeof(float), 0, 0, 20, -1, W);
    const auto split = p16b::plan_w2_direct_mr_bands(kRows, H, kMaxQ * sizeof(float), kRowsA, kRows - kRowsA, 20, -1, W);
    CHECK(plan.valid && plan.num_bands == 20 && plan.pad_zero_rows == 3 && plan.q_elems == 16384, "test bug: no plan");
    CHECK(split.valid && split.num_bands == 20 && split.q_elems == plan.q_elems && split.split_ma_sp == kRowsA / W &&
          split.pad_zero_start_elem == plan.pad_zero_start_elem && split.pad_rank_mask == plan.pad_rank_mask, "test bug: no split plan");
    const size_t part = size_t(plan.q_rows) * H, q = plan.q_elems, chunk = 28672;
    const size_t chunks = (part + chunk - 1) / chunk;
    const Chains c{g, on};
    CHECK(!on || (c.paired(q) && c.paired(chunk) && !c.paired(part - (chunks - 1) * chunk)), "test bug: sizes");
    Submitters sub;
    size_t run = 0;

    for (const Path path : {kStaged, kOneStream, kSplit, kTwoStreams}) {
        for (int slow : {-1, 0, 3}) {
            const uint64_t seed = 100 * uint64_t(path) + uint64_t(slow + 1);
            std::vector<Buf<float>> in, own;
            std::vector<Buf<uint16_t>> out;
            std::vector<std::vector<float>> x(W);
            for (int r = 0; r < W; ++r) {
                x[r].resize(W * part, 0.0f);
                for (size_t i = 0; i < size_t(kRows) * H; ++i) {
                    const uint32_t u = operand(seed, r, i);
                    std::memcpy(&x[r][i], &u, 4);
                }
                in.emplace_back(W * part);
                in[r].put(x[r]);
                own.emplace_back(part, 0x7F); // a row that nobody zeroes or writes spoils the sum
                out.emplace_back(part + kGuard, 0xA5);
                g.fabric.opposite[r].store(0);
            }
            if (slow >= 0) g.fabric.delay_us[(slow + 1) % W] = 200;
            sub.run([&](int r) {
                const cudaStream_t s = g.s[r];
                if (r == slow) GPU(cudaLaunchHostFunc(s, sleep_5ms, nullptr));
                const auto& p = path == kSplit ? split : plan;
                BF* const y = bf(out[r].p);
                const auto part_of = [&](int b) { return own[r].p + size_t(b) * q; };
                const auto reserve = [&](uint32_t desc, float* o, uint64_t ahead) {
                    ds41_ring_reserve_tx_slot_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r), desc, q, p.pad_zero_start_elem, p.pad_zero_count,
                                                                        o, 20000000u, p.pad_rank_mask, ahead);
                };
                const auto produce = [&](int b, uint32_t desc) {
                    rows_to_owners_kernel<<<kCtas, 256, 0, s>>>(in[r].p, kRows, p.q_rows, p.band_cols, b * p.band_cols, g.ds(r), desc,
                                                                part_of(b), p.split_m_a, p.split_ma_sp, p.split_mb_sp);
                };
                if (path == kStaged) {
                    const auto count = [&](size_t i) { return std::min(chunk, part - i * chunk); };
                    const auto send = [&](size_t i) {
                        const size_t n = count(i);
                        ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r));
                        ds41_ring_stage_prefill_rs_f32_kernel<W><<<kCtas, 256, 0, s>>>(g.ctrl(r), in[r].p, part, i * chunk, n, g.ds(r));
                        ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, n, 4u, c.flags(n), g.ds(r));
                        c.forward(r, n, -1, s);
                        sub.step(r);
                    };
                    const auto read = [&](size_t i, uint64_t lag) {
                        c.reduce(r, count(i), in[r].p + size_t(r) * part + i * chunk, y + i * chunk, nullptr, 0, 0, 0, 0, lag, -1, s);
                        sub.step(r);
                    };
                    send(0);
                    for (size_t i = 0; i + 1 < chunks; ++i) { send(i + 1); read(i, 1); }
                    read(chunks - 1, 0);
                } else if (path == kOneStream || path == kSplit) {
                    const int B = p.num_bands, a_sp = p.split_ma_sp;
                    BF* const y_b = a_sp ? y + size_t(a_sp) * H : nullptr; // the rows behind half A
                    reserve(0, part_of(0), 1);
                    reserve(1, part_of(1), 2);
                    for (int b = 0; b < B; ++b) {
                        produce(b, uint32_t(b));
                        ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, c.flags(q), g.ds(r), b);
                        c.forward(r, q, -1, s);
                        sub.step(r);
                        if (b + 2 < B) reserve(uint32_t(b + 2), part_of(b + 2), 2);
                        if (b > 0) c.reduce(r, q, part_of(b - 1), y, y_b, H, p.band_cols, (b - 1) * p.band_cols, a_sp, 1, -1, s);
                        sub.step(r);
                    }
                    c.reduce(r, q, part_of(B - 1), y, y_b, H, p.band_cols, (B - 1) * p.band_cols, a_sp, 0, -1, s);
                } else {
                    for (int b = 0; b < p.num_bands; ++b) {
                        const uint32_t slot = uint32_t(b) % kGpuDirectRingSlots;
                        reserve(0, part_of(b), 1);
                        produce(b, 0);
                        if (b >= int(kGpuDirectRingSlots)) GPU(cudaStreamWaitEvent(s, g.rx[r][slot], 0)); // the late fence
                        ds41_ring_signal_ready_decoupled_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, c.flags(q),
                                                                                g.ds(r), 0, slot);
                        sub.step(r);
                        GPU(cudaEventRecord(g.w2[r][slot], s));
                        GPU(cudaStreamWaitEvent(g.comm[r], g.w2[r][slot], 0));
                        if (r == slow && b % 8 == 5) GPU(cudaLaunchHostFunc(g.comm[r], sleep_5ms, nullptr));
                        c.forward(r, q, int(slot), g.comm[r]);
                        c.reduce(r, q, part_of(b), y, nullptr, H, p.band_cols, b * p.band_cols, 0, 0, int(slot), g.comm[r]);
                        GPU(cudaEventRecord(g.rx[r][slot], g.comm[r]));
                        sub.step(r);
                    }
                }
            });
            g.drain();
            for (int r = 0; r < W; ++r) g.fabric.delay_us[r] = 0;
            for (int r = 0; r < W; ++r) {
                const uint32_t f = ring_host_load_acquire_u32(&g.fabric.ctrl[r]->fault);
                CHECK(f == 0u, "%s, slow %d: ring fault %u on rank %d", kPathName[path], slow, f, r);
                const auto got = out[r].get();
                if (!on) {
                    unpaired.push_back(got);
                } else {
                    const auto& ref = unpaired.at(run++);
                    for (size_t i = 0; i < got.size(); ++i)
                        CHECK(got[i] == ref[i], "%s, slow %d: rank %d element %zu: paired %04x, unpaired %04x", kPathName[path], slow, r, i,
                              got[i], ref[i]);
                }
                for (int l = 0; l < plan.q_rows; ++l) {
                    int row = r * plan.q_rows + l;
                    if (path == kSplit) row = l < split.split_ma_sp ? r * split.split_ma_sp + l
                                                                    : kRowsA + r * split.split_mb_sp + l - split.split_ma_sp;
                    for (int h = 0; h < H; ++h) {
                        const size_t i = size_t(row) * H + h;
                        const float p01 = x[0][i] + x[1][i], p23 = x[2][i] + x[3][i];
                        const uint16_t want = float_to_bf16_rn(p01 + p23), have = got[size_t(l) * H + h];
                        CHECK(same_or_nan(have, want), "%s, slow %d, paired %d: rank %d row %d col %d: %04x, want %04x", kPathName[path],
                              slow, on, r, row, h, have, want);
                    }
                }
                for (size_t i = part; i < got.size(); ++i) CHECK(got[i] == 0xA5A5, "%s: rank %d wrote behind its output", kPathName[path], r);
                // On two rails: one small chunk per staged call, nothing for the bands.
                const uint64_t opp = g.fabric.opposite[r].load();
                if (on) CHECK(opp <= (path == kStaged ? 2u : 0u), "%s: rank %d sent %llu times to rank %d", kPathName[path], r,
                              (unsigned long long)opp, r ^ 2);
                else CHECK(opp > 0u, "test bug: the unpaired path never used the opposite rank");
            }
        }
        std::printf("[PASS] %s, %s\n", kPathName[path], on ? "paired, every byte as unpaired" : "unpaired");
        std::fflush(stdout);
    }
    CHECK(!on || run == unpaired.size(), "test bug: %zu of %zu outputs compared", run, unpaired.size());
}

// What the pair sums must be, on the same GPU: the lower rank is the left operand.
__global__ void pair_sum_oracle_kernel(const float* lower, const float* higher, size_t n, uint32_t* out) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __float_as_uint(__fadd_rn(lower[i], higher[i]));
}

// Rank r adds the operands of its pair for the quarter of its cross neighbour r ^ 3, in place in TX part 2, and
// that rank gets them in rx_buf[2]. A slot keeps both until its next turn. The odd size takes the scalar loops.
void test_pair_sums() {
    Ring4 g;
    const Chains c{g, true};
    Submitters sub;
    uint64_t seq = 0;
    for (bool two_streams : {false, true}) {
        for (size_t q : {size_t(16384), size_t(28672), size_t(40001)}) {
            CHECK(c.paired(q), "test bug: size");
            ++seq;
            std::vector<Buf<float>> in;
            std::vector<Buf<uint32_t>> want;
            std::vector<Buf<uint16_t>> out;
            for (int r = 0; r < W; ++r) {
                std::vector<float> x(W * q);
                for (size_t i = 0; i < x.size(); ++i) {
                    const uint32_t u = operand(1000 + seq, r, i);
                    std::memcpy(&x[i], &u, 4);
                }
                in.emplace_back(x.size());
                in[r].put(x);
                want.emplace_back(q);
                out.emplace_back(q);
            }
            sub.run([&](int r) {
                const cudaStream_t s = g.s[r];
                const int slot = two_streams ? int(seq % kGpuDirectRingSlots) : -1;
                if (two_streams) ds41_ring_reserve_tx_slot_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r), 0u);
                else ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r));
                ds41_ring_stage_prefill_rs_f32_kernel<W><<<kCtas, 256, 0, s>>>(g.ctrl(r), in[r].p, q, 0, q, g.ds(r));
                if (two_streams) ds41_ring_signal_ready_decoupled_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u,
                                                                                         c.flags(q), g.ds(r), 0, uint32_t(slot));
                else ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, c.flags(q), g.ds(r));
                c.forward(r, q, slot, s);
                c.reduce(r, q, in[r].p + size_t(r) * q, bf(out[r].p), nullptr, 0, 0, 0, 0, 0, slot, s);
                const size_t theirs = size_t(r ^ 3) * q;
                pair_sum_oracle_kernel<<<kCtas, 256, 0, s>>>(in[r & ~1].p + theirs, in[r | 1].p + theirs, q, want[r].p);
            });
            g.drain();
            for (int r = 0; r < W; ++r) {
                const uint32_t f = ring_host_load_acquire_u32(&g.fabric.ctrl[r]->fault);
                CHECK(f == 0u, "pair sums: ring fault %u on rank %d", f, r);
                const auto slot_of = [&](int rank) -> const GpuDirectRingSlot& {
                    return g.fabric.ctrl[rank]->slots[ring_slot_index(seq, g.fabric.ctrl[rank]->initial_seq)];
                };
                const auto ref = want[r].get();
                std::vector<uint32_t> made(q), arrived(q);
                std::memcpy(made.data(), reinterpret_cast<const float*>(slot_of(r).tx_buf) + 2 * q, q * 4);
                std::memcpy(arrived.data(), slot_of(r ^ 3).rx_buf[2], q * 4);
                size_t nans = 0;
                for (size_t i = 0; i < q; ++i) {
                    nans += (ref[i] & 0x7fffffffu) > 0x7f800000u;
                    CHECK(made[i] == ref[i], "pair sum of rank %d, q %zu, element %zu: %08x, want %08x", r, q, i, made[i], ref[i]);
                    CHECK(arrived[i] == ref[i], "pair sum from rank %d at rank %d, q %zu, element %zu: %08x, want %08x", r, r ^ 3, q, i,
                          arrived[i], ref[i]);
                }
                CHECK(nans > q / 16 && nans < q / 2, "test bug: %zu NaNs in %zu sums", nans, q);
            }
        }
        std::printf("[PASS] pair sums, %s: raw FP32 bits of __fadd_rn\n", two_streams ? "decoupled" : "coupled");
        std::fflush(stdout);
    }
}

// Rank 3 never arrives. Its partner waits for operands, the others for tokens or pair sums.
void test_fault(bool two_streams) {
    Ring4 g;
    const Chains c{g, true};
    constexpr size_t q = 16384;
    std::vector<Buf<float>> own;
    std::vector<Buf<uint16_t>> out;
    for (int r = 0; r < W; ++r) { own.emplace_back(q); out.emplace_back(q, 0xA5); }
    for (int r = 0; r < 3; ++r) {
        const cudaStream_t s = g.s[r];
        const int slot = two_streams ? 0 : -1;
        if (two_streams) {
            ds41_ring_reserve_tx_slot_kernel<W><<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r), 0u);
            ds41_ring_signal_ready_decoupled_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, c.flags(q), g.ds(r), 0, 0u);
        } else {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, s>>>(g.ctrl(r), g.ds(r));
            ds41_ring_signal_ready_kernel<<<1, 1, 0, s>>>(g.ctrl(r), Op::PREFILL_RS_F32_TO_BF16, q, 4u, c.flags(q), g.ds(r));
        }
        c.forward(r, q, slot, s);
        c.reduce(r, q, own[r].p, bf(out[r].p), nullptr, 0, 0, 0, 0, 0, slot, s);
        GPU(cudaGetLastError());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    for (int r = 0; r < W; ++r) CHECK(g.proxy[r].stats().last_completed_seq == 0u, "rank %d finished without rank 3", r);
    for (int r = 0; r < W; ++r) ring_host_or_release_u32(&g.fabric.ctrl[r]->fault, kRingStatusTransportFailed);
    g.drain();
    for (int r = 0; r < W; ++r) {
        for (uint16_t v : out[r].get()) CHECK(v == 0xA5A5, "rank %d wrote an output after a fault", r);
        CHECK(g.fabric.opposite[r].load() == 0u, "rank %d sent something to rank %d", r, r ^ 2);
    }
    std::printf("[PASS] fault, %s\n", two_streams ? "two streams" : "one stream");
}

int run() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { std::puts("no CUDA device"); return 2; }
    // Eagerly load the paired kernels before the 4-rank-on-1-GPU test launches a spinning wait
    // alongside lazy module loading under CUDA_MODULE_LOADING=LAZY.
    cudaFuncAttributes attr{};
    GPU(cudaFuncGetAttributes(&attr, ds41_ring4_paired_step_kernel));
    GPU(cudaFuncGetAttributes(&attr, ds41_ring4_paired_partial_kernel));
    GPU(cudaFuncGetAttributes(&attr, ds41_ring4_paired_reduce_kernel));
    GPU(cudaFuncGetAttributes(&attr, pair_sum_oracle_kernel));
    {
        Ring4 g;
        Outputs unpaired;
        for (bool on : {false, true}) test_reduce_scatter(g, on, unpaired);
    }
    test_pair_sums();
    for (bool two_streams : {false, true}) test_fault(two_streams);
    std::puts("[ALL PASS] test_ring4_paired_rs_gpu");
    return 0;
}

} // namespace ring4_test

int main() { return ring4_test::run(); }
