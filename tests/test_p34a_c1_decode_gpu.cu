// nvcc -O3 -std=c++17 -arch=sm_121a -Iinclude tests/test_p34a_c1_decode_gpu.cu -o build/p34a
// Standalone, no model or NIC. Only the producer side of Direct-MR is timed.
// -DDS41_TEST_INTER=768: the same at the expert width of three ranks (make test-tp3-width-gpu).
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_moe_tetris.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef DS41_TEST_INTER
#define DS41_TEST_INTER 576
#endif

namespace {
using namespace ds41;
using namespace ds41::decode_moe_lpt;
// The expert width per rank: 576 on four ranks, 768 on three. Width 768 has no fused kernel.
constexpr int H = kHiddenSize, I = DS41_TEST_INTER, L = kNumLayers;
constexpr bool kFused = I != moe_w2::kTp3InterPerRank;
constexpr int E = 8 * kTopK, SM = 48;
constexpr int experts = L * E;
static_assert(H == 5120 && (I == 576 || I == 768) && L == 40);

#define CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "line %d %s %s\n", __LINE__, #call, cudaGetErrorString(rc)); \
    std::exit(1); } } while (0)

void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "%s\n", message); std::exit(1); }
}

struct Arena {
    std::vector<void*> allocations;
    template<class T> T* alloc(size_t n) {
        void* p;
        CUDA(cudaMalloc(&p, n * sizeof(T)));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& values) {
        T* p = alloc<T>(values.size());
        CUDA(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto p : allocations) CUDA(cudaFree(p)); }
};

__device__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}

__global__ void init_weights(uint32_t* w, int n, uint32_t seed) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        w[i] = mix(i + seed);
}

// Per 16 rows pack 12 one-bit, 3 two-bit and 1 literal scale row.
// Each expert owns its own weights, scales and row offsets.
template<int N, int K>
__global__ void init_scales(uint8_t* blob, uint32_t* offsets, uint32_t seed) {
    constexpr int blocks = K / 32;
    constexpr int one = 2 + (blocks + 7) / 8, two = 2 + (blocks + 3) / 4;
    constexpr int group = 12 * one + 3 * two + 1 + blocks;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= experts * N) return;
    const int j = row % 16;
    const int pos = j < 12 ? j * one : 12 * one + (j - 12) * two;
    offsets[row] = (row % N / 16) * group + pos;
    uint8_t* p = blob + (row / 16) * group + pos;
    const int mode = j < 12 ? 1 : (j < 15 ? 2 : 0);
    p[0] = mode;
    if (mode) p[1] = 120 + (mix(row + seed) & 3);
    const int size = mode == 1 ? one : (mode == 2 ? two : blocks + 1);
    for (int i = mode ? 2 : 1; i < size; ++i) {
        const uint32_t bits = mix(seed + row * 173u + i);
        p[i] = mode ? bits >> 24 : 121 + (bits & 3);
    }
}

struct Matrix {
    const uint8_t** weights;
    const uint8_t** scales;
    const uint32_t** offsets;
    Matrix slice(int layer) const {
        return {weights + layer * E, scales + layer * E, offsets ? offsets + layer * E : nullptr};
    }
};

template<int N, int K>
Matrix make_matrix(Arena& arena, uint32_t seed) {
    constexpr int blocks = K / 32;
    constexpr int group = 12 * (2 + (blocks + 7) / 8) + 3 * (2 + (blocks + 3) / 4) + 1 + blocks;
    constexpr size_t bytes = size_t(N) * K / 2;
    auto* w = arena.alloc<uint8_t>(experts * bytes);
    auto* sc = arena.alloc<uint8_t>(experts * (N / 16) * group);
    auto* off = arena.alloc<uint32_t>(experts * N);
    init_weights<<<1024, 256>>>(reinterpret_cast<uint32_t*>(w), experts * bytes / 4, seed);
    init_scales<N, K><<<(experts * N + 127) / 128, 128>>>(sc, off, seed);
    CUDA(cudaGetLastError());
    std::vector<const uint8_t*> weights, scales;
    std::vector<const uint32_t*> offsets;
    for (int i = 0; i < experts; ++i) {
        weights.push_back(w + i * bytes);
        scales.push_back(sc + i * (N / 16) * group);
        offsets.push_back(off + i * N);
    }
    return {arena.upload(weights), arena.upload(scales), arena.upload(offsets)};
}

struct Route {
    int active, ids[E], offsets[E + 1], rows[E];
    float rw[E];
    uint8_t slots[E];
};

// Keep token zero invariant. Vary overlap and exercise both singletons
// and experts that contain all eight rows. Slots follow ascending IDs.
Route routing(int m, int active) {
    Route r{};
    r.active = active;
    const int hot = m > 1 ? std::min(kTopK - 1, (m * kTopK - active) / (m - 1)) : 0;
    std::array<int, kTopK> ids[8];
    for (int row = 0; row < m; ++row) {
        for (int slot = 0; slot < kTopK; ++slot) {
            ids[row][slot] = slot < hot ? slot :
                hot + (row * (kTopK - hot) + slot - hot) % (active - hot);
        }
        std::sort(ids[row].begin(), ids[row].end());
    }
    int pairs = 0;
    for (int e = 0; e < active; ++e) {
        r.ids[e] = e;
        r.offsets[e] = pairs;
        for (int row = 0; row < m; ++row) {
            for (int slot = 0; slot < kTopK; ++slot) {
                if (e != ids[row][slot]) continue;
                r.rows[pairs] = row;
                r.slots[pairs] = slot;
                r.rw[pairs++] = (slot + 1) / 14.0f;
            }
        }
    }
    r.offsets[active] = pairs;
    require(pairs == m * kTopK, "CSR size");
    return r;
}

// Output parity alone cannot detect an unstable permutation, because the
// final reduction always follows slot order. Check the actual warp scatter.
__global__ void read_warp_order(const Route* routes, uint16_t* out) {
    __shared__ uint16_t order[E];
    const auto& r = routes[blockIdx.x];
    decode_moe_lpt::detail::build_tile_lpt_order<true>(r.offsets, r.active, nullptr, order);
    if (threadIdx.x < static_cast<unsigned>(r.active))
        out[blockIdx.x * E + threadIdx.x] = order[threadIdx.x];
}

void check_warp_order() {
    std::vector<Route> cases;
    for (int m = 1; m <= 8; ++m) for (int n = kTopK; n <= m * kTopK; ++n) {
        auto r = routing(m, n);
        // Reverse the counts to place hot experts in the second ballot.
        const auto original = r;
        for (int i = 0; i <= n; ++i) r.offsets[i] = m * kTopK - original.offsets[n - i];
        cases.push_back(r);
    }
    Arena arena;
    auto* routes = arena.upload(cases);
    std::vector<uint16_t> result(cases.size() * E);
    auto* out = arena.alloc<uint16_t>(result.size());
    read_warp_order<<<static_cast<unsigned>(cases.size()), 128>>>(routes, out);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(result.data(), out, result.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<int32_t> expected;
        int buckets[kLptNumBuckets + 1];
        build_lpt_order_host(cases[i].offsets, cases[i].active, expected, buckets);
        require(std::equal(expected.begin(), expected.end(), result.begin() + i * E), "C1 warp order");
    }
}

struct Fixture {
    Arena arena;
    Matrix w1 = make_matrix<I,H>(arena, 77);
    Matrix w3 = make_matrix<I,H>(arena, 9876543);
    Matrix w2 = make_matrix<H,I>(arena, 31337137);
    uint8_t* x = arena.alloc<uint8_t>(8 * H);
    uint8_t* xs = arena.alloc<uint8_t>(8 * H / 32);
    float* shared = arena.alloc<float>(8 * H);
    uint8_t* act = arena.alloc<uint8_t>(L * E * I);
    uint8_t* sc = arena.alloc<uint8_t>(L * E * I / 32);
    float* out = arena.alloc<float>(L * 8 * H);
    float* pairs = arena.alloc<float>(E * H);
    uint32_t* tickets = arena.alloc<uint32_t>(8 * H / 64);
    uint32_t* state = arena.alloc<uint32_t>(kLptStateU32Count);
    Route* routes = arena.alloc<Route>(L);
    comm::GpuDirectRingControl* ctrl = arena.alloc<comm::GpuDirectRingControl>(L);
    comm::GpuRingDevState* ds = arena.alloc<comm::GpuRingDevState>(L);
    cudaStream_t stream{};
    cudaStream_t s_aux{};
    cudaStream_t s_w2{};
    cudaEvent_t ev_aux_in{};
    std::array<cudaEvent_t, L> ev_csr_ready{};
    std::array<cudaEvent_t, L> ev_sh_done{};
    std::array<cudaEvent_t, L> ev_w1w3_pdl{};
    std::array<cudaEvent_t, L> ev_w2_done{};
    Fixture() {
        std::vector<uint8_t> v(8 * H);
        std::vector<float> f(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = ((i * 73 + i / 7) % 64) | (((i * 23 + i / 11) & 1) << 7);
            f[i] = (int(i % 73) - 36) * 0.0007f;
        }
        CUDA(cudaMemcpy(x, v.data(), v.size(), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(shared, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < v.size() / 32; ++i) v[i] = 123 + i % 5;
        CUDA(cudaMemcpy(xs, v.data(), v.size() / 32, cudaMemcpyHostToDevice));
        CUDA(cudaMemset(tickets, 0, 8 * H / 64 * sizeof(uint32_t)));
        CUDA(cudaMemset(state, 0, kLptStateU32Count * sizeof(uint32_t)));
        CUDA(cudaDeviceSynchronize());
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&s_aux, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&s_w2, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ev_aux_in, cudaEventDisableTiming));
        for (int l = 0; l < L; ++l) {
            CUDA(cudaEventCreateWithFlags(&ev_csr_ready[l], cudaEventDisableTiming));
            CUDA(cudaEventCreateWithFlags(&ev_sh_done[l], cudaEventDisableTiming));
            CUDA(cudaEventCreateWithFlags(&ev_w1w3_pdl[l], cudaEventDisableTiming));
            CUDA(cudaEventCreateWithFlags(&ev_w2_done[l], cudaEventDisableTiming));
        }
    }
    ~Fixture() {
        for (int l = 0; l < L; ++l) {
            cudaEventDestroy(ev_csr_ready[l]);
            cudaEventDestroy(ev_sh_done[l]);
            cudaEventDestroy(ev_w1w3_pdl[l]);
            cudaEventDestroy(ev_w2_done[l]);
        }
        cudaEventDestroy(ev_aux_in);
        CUDA(cudaStreamDestroy(s_w2));
        CUDA(cudaStreamDestroy(s_aux));
        CUDA(cudaStreamDestroy(stream));
    }

    void setup(int m, int layers, int expected) {
        std::vector<Route> rs(layers);
        std::vector<comm::GpuDirectRingControl> controls(layers);
        std::vector<comm::GpuRingDevState> states(layers);
        int sum = 0;
        for (int l = 0; l < layers; ++l) {
            const int active = expected ? expected :
                std::clamp(6 + 4 * (m - 1) + (l % 5 - 2), 6, 6 * m);
            rs[l] = routing(m, active);
            sum += active;
            // Each layer has an independent producer. Simulate completed sends
            // and alias its three TX slots to that layer's output for inspection.
            controls[l].direct_mr_enabled = states[l].direct_mr_enabled = 1;
            for (unsigned j = 0; j < comm::kGpuDirectRingSlots; ++j) {
                controls[l].slots[j].send_done_seq = 100000;
                states[l].tx_buf[j] = reinterpret_cast<uint8_t*>(out + l * m * H);
            }
        }
        CUDA(cudaMemcpy(routes, rs.data(), layers * sizeof(Route), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(ctrl, controls.data(), layers * sizeof(controls[0]), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(ds, states.data(), layers * sizeof(states[0]), cudaMemcpyHostToDevice));
        CUDA(cudaStreamSynchronize(nullptr)); // uploads precede nonblocking stream replay
        if (layers == L) std::printf("M=%d mean_active=%.2f payload_ms_245=%.3f\n",
            m, double(sum) / L, sum * double(c1::kExpertWeightBytes) * I / kMoeInterPerRank / 245e6);
    }

    template<int DMR, bool W13, bool W2, bool Fused = false, bool PDL = false>
    void launch(int m, int layers, bool p13 = false) {
        const int grid = lpt_fused_grid(m, H, SM, 0);
        for (int l = 0; l < layers; ++l) {
            auto* r = routes + l;
            auto a = w1.slice(l), b = w3.slice(l), c = w2.slice(l);
            auto* y = act + l * m * kTopK * I;
            auto* sy = sc + l * m * kTopK * (I / 32);
            auto* dst = out + l * m * H;
            if (p13) {
                decode_moe_opt::launch_decode_w1w3_p13c(x, xs, r->rows, r->rw, r->offsets, r->ids,
                    a.weights, a.scales, a.offsets, b.weights, b.scales, b.offsets,
                    y, sy, m, H, I, SM, &r->active, state, stream, 0);
                decode_moe_opt::launch_decode_w2_fused_combine_p13c(y, sy, r->offsets, r->ids,
                    &r->active, c.weights, c.scales, c.offsets, r->rows, r->slots,
                    shared, dst, tickets, state + 1, m, I, H, SM, stream, 0);
                CUDA(cudaMemsetAsync(state, 0, 2 * sizeof(uint32_t), stream));
                continue;
            }
            LptDirectMrSink sink{};
            if constexpr (DMR) {
                sink.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
                sink.M = m;
                sink.op = comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                sink.ring_ds = ds + l;
                sink.ring_ctrl = ctrl + l;
            }
            if constexpr (Fused) {
                // Force distinct kernel specializations even if the environment
                // disables C1. Exercise the production early-W2 admission policy.
                const auto early = compute_lpt_early_w2_policy(m, grid, 1);
                decode_moe_opt::detail::launch_pdl_kernel<PDL>(
                    dim3(grid), dim3(128), 0, stream,
                    rt_moe_decode_lpt_fused_kernel<I, false, false, PDL, false, DMR, W13, W2>,
                    x, xs, r->rows, r->rw, r->slots, r->offsets, r->ids, &r->active,
                    a.weights, a.scales, a.offsets, b.weights, b.scales, b.offsets,
                    c.weights, c.scales, c.offsets, y, sy, shared, pairs, DMR ? nullptr : dst,
                    tickets, state, H, I, kLptSharedDoneFlag, early.k_ready, early.steal_ctas, sink);
                continue;
            }
            rt_moe_decode_w1w3_lpt_kernel<false, false, DMR, W13><<<grid,128,0,stream>>>(
                x, xs, r->rows, r->rw, r->offsets, r->ids,
                a.weights, a.scales, a.offsets, b.weights, b.scales, b.offsets,
                y, sy, H, I, &r->active, state, sink);
            rt_moe_decode_w2_lpt_kernel<I, false, false, false, DMR, W2><<<grid,128,0,stream>>>(
                y, sy, r->offsets, r->ids, &r->active, c.weights, c.scales, c.offsets,
                r->rows, r->slots, shared, pairs, DMR ? nullptr : dst, tickets, state, H, sink);
        }
    }
};

struct Result {
    std::vector<uint8_t> act, scales;
    std::vector<float> out;
    Result(Fixture& f, int m, int layers)
        : act(layers * m * kTopK * I), scales(act.size() / 32), out(layers * m * H) {
        CUDA(cudaStreamSynchronize(f.stream));
        CUDA(cudaMemcpy(act.data(), f.act, act.size(), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(scales.data(), f.sc, scales.size(), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(out.data(), f.out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (auto v : out) require(std::isfinite(v), "nonfinite or missing output");
        require(std::any_of(act.begin(), act.end(), [](auto v) { return v & 127; }), "empty activation");
        std::array<uint32_t, kLptStateU32Count> state{};
        std::array<uint32_t, 8 * H / 64> tickets{};
        CUDA(cudaMemcpy(state.data(), f.state, sizeof(state), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(tickets.data(), f.tickets, sizeof(tickets), cudaMemcpyDeviceToHost));
        for (auto v : state) require(!v, "LPT state did not reset");
        for (auto v : tickets) require(!v, "tile arrivals did not reset");
    }
    void check(const Result& ref) const {
        require(act == ref.act, "FP8 activation mismatch");
        require(scales == ref.scales, "UE8M0 scale mismatch");
        require(out.size() == ref.out.size(), "wrong output size");
        if (std::memcmp(out.data(), ref.out.data(), out.size() * sizeof(float))) {
            for (size_t i = 0; i < out.size(); ++i) {
                if (std::memcmp(&out[i], &ref.out[i], sizeof(float))) {
                    std::fprintf(stderr, "FP32 mismatch at %zu baseline=%a candidate=%a\n", i, ref.out[i], out[i]);
                    std::exit(1);
                }
            }
        }
    }
};

void poison(Fixture& f, int m, int layers, int byte) {
    CUDA(cudaMemsetAsync(f.act, byte, layers * m * kTopK * I, f.stream));
    CUDA(cudaMemsetAsync(f.sc, byte, layers * m * kTopK * I / 32, f.stream));
    CUDA(cudaMemsetAsync(f.out, 0xff, layers * m * H * sizeof(float), f.stream));
    CUDA(cudaMemsetAsync(f.pairs, 0xff, m * kTopK * H * sizeof(float), f.stream));
}

void check_short(Fixture& f) {
    std::vector<float> token;
    for (int m = 1; m <= 8; ++m) {
        for (int active : {6, 6 * m}) {
            f.setup(m, 1, active);
            poison(f, m, 1, 0x55);
            f.launch<0,false,false>(m, 1, m < 4);
            Result ref(f, m, 1);
            if (m < 4) {
                poison(f, m, 1, 0x33);
                f.launch<0,true,false>(m, 1);
                Result(f, m, 1).check(ref);
                poison(f, m, 1, 0xcc);
                f.launch<0,false,true>(m, 1);
                Result(f, m, 1).check(ref);
            }
            poison(f, m, 1, 0xaa);
            f.launch<0,true,true>(m, 1);
            Result got(f, m, 1);
            got.check(ref);
            if constexpr (kFused) {
                poison(f, m, 1, 0x33);
                f.launch<0,false,false,true>(m, 1);
                Result fused_ref(f, m, 1);
                fused_ref.check(ref);
                poison(f, m, 1, 0xcc);
                f.launch<0,true,true,true>(m, 1);
                Result(f, m, 1).check(fused_ref);
            }
            if (token.empty()) token.assign(got.out.begin(), got.out.begin() + H);
            require(!std::memcmp(token.data(), got.out.data(), H * sizeof(float)), "BINV token 0");
        }
    }
}

template<class Kernel>
void configure(Kernel kernel, const char* name, int sink, bool candidate) {
    CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                              cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes attr{};
    int ctas = 0;
    CUDA(cudaFuncGetAttributes(&attr, kernel));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, 128, 0));
    std::printf("%s tx=%d candidate=%d registers=%d smem=%zu local=%zu CTAs/SM=%d\n",
                name, sink, int(candidate), attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, ctas);
}

template<int DMR, bool Candidate>
void configure_pair() {
    configure(rt_moe_decode_w1w3_lpt_kernel<false,false,DMR,Candidate>, "W1W3", DMR, Candidate);
    configure(rt_moe_decode_w2_lpt_kernel<I,false,false,false,DMR,Candidate>, "W2", DMR, Candidate);
    if constexpr (kFused)
        configure(rt_moe_decode_lpt_fused_kernel<I,false,false,true,false,DMR,Candidate,Candidate>,
                  "Fused", DMR, Candidate);
}

struct Graph {
    cudaGraphExec_t exec{};
    std::array<double,5> samples{};
    ~Graph() { if (exec) CUDA(cudaGraphExecDestroy(exec)); }
    template<int DMR, bool W13, bool W2, bool Fused>
    void capture(Fixture& f, int m) {
        cudaGraph_t graph{};
        CUDA(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
        f.launch<DMR,W13,W2,Fused,/*PDL=*/Fused>(m, L);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamEndCapture(f.stream, &graph));
        CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA(cudaGraphDestroy(graph));
    }
    double replay(cudaStream_t stream) {
        const auto start = std::chrono::steady_clock::now();
        CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaStreamSynchronize(stream));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    double median() {
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }
};

// Replay the production CSR writer against changing scores, reusing
// scratch for all layers as in forward_tokens. The 40 destinations persist.
void check_counts(Fixture& f, int m) {
    constexpr int n = kNumRoutedExperts;
    constexpr size_t taps = moe_tetris::kTetrisBufBytes;
    Arena arena;
    auto* scores = arena.alloc<float>(L * m * n);
    auto* bias = arena.upload(std::vector<float>(n, 0.0f));
    auto* ids = arena.alloc<int>(E);
    auto* weights = arena.alloc<float>(E);
    auto* active = arena.alloc<int>(n);
    auto* offsets = arena.alloc<int>(n + 1);
    auto* rows = arena.alloc<int>(E);
    auto* rw = arena.alloc<float>(E);
    auto* pairs = arena.alloc<int>(E);
    auto* slots = arena.alloc<uint8_t>(E);
    auto* slab = arena.alloc<uint8_t>(taps + c1::kCountBytes);
    auto* counters = reinterpret_cast<int32_t*>(slab + taps);
    CUDA(cudaMemsetAsync(slab, 0x55, taps + c1::kCountBytes, f.stream));
    CUDA(cudaStreamSynchronize(f.stream));
    Graph g;
    cudaGraph_t graph{};
    CUDA(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < L; ++l) {
        decode_fused::launch_router_topk6_csr_p15i(scores + l * m * n, bias, pack::DTYPE_F32,
            ids, weights, active, offsets, rows, rw, pairs, slots, counters + l, f.state, m, f.stream, 0);
    }
    CUDA(cudaStreamEndCapture(f.stream, &graph));
    CUDA(cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0));
    CUDA(cudaGraphDestroy(graph));
    for (int step = 0; step < 3; ++step) {
        std::vector<float> input(L * m * n);
        std::array<int32_t,L> expected{}, got{};
        for (int l = 0; l < L; ++l) {
            expected[l] = kTopK + (step * 7 + l) % ((m - 1) * kTopK + 1);
            for (int i = 0; i < m * kTopK; ++i)
                input[(l * m + i / kTopK) * n + i % expected[l]] = 1.0f;
        }
        CUDA(cudaMemcpy(scores, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA(cudaStreamSynchronize(nullptr));
        g.replay(f.stream);
        const auto dma = c1::transfer(taps, step != 1, true);
        std::array<uint8_t,taps + c1::kCountBytes> buffer{};
        CUDA(cudaMemcpy(buffer.data() + dma.offset, slab + dma.offset, dma.bytes, cudaMemcpyDeviceToHost));
        std::memcpy(got.data(), buffer.data() + taps, sizeof(got));
        require(got == expected, "stale or incorrect graph-resident expert counts");
        if (step != 1) for (size_t i = 0; i < taps; ++i) require(buffer[i] == 0x55, "tap corruption");
    }
    std::printf("PASS 40 CSR counts M=%d on three changing graph replays\n", m);
}

template<int DMR, bool Fused = false>
void bench(Fixture& f, int m, int active) {
    f.setup(m, L, active);
    Graph graphs[4];
    graphs[0].capture<DMR,false,false,Fused>(f, m);
    graphs[1].capture<DMR,true,false,Fused>(f, m);
    graphs[2].capture<DMR,false,true,Fused>(f, m);
    graphs[3].capture<DMR,true,true,Fused>(f, m);
    poison(f, m, L, 0x55);
    graphs[0].replay(f.stream);
    const Result reference(f, m, L);
    for (int i = 1; i < 4; ++i) {
        poison(f, m, L, 0xaa);
        graphs[i].replay(f.stream);
        Result(f, m, L).check(reference);
    }
    for (int sample = 0; sample < 5; ++sample) {
        for (int i = 0; i < 4; ++i) {
            Graph& g = graphs[(sample + i) % 4];
            g.samples[sample] = g.replay(f.stream);
            Result(f, m, L).check(reference);
        }
    }
    // Poison again after repeated graph reuse to detect missing stores.
    for (auto& g : graphs) {
        poison(f, m, L, 0xbb);
        g.replay(f.stream);
        Result(f, m, L).check(reference);
    }
    if constexpr (DMR) {
        std::vector<comm::GpuDirectRingControl> ctrl(L);
        CUDA(cudaMemcpy(ctrl.data(), f.ctrl, L * sizeof(ctrl[0]), cudaMemcpyDeviceToHost));
        for (const auto& c : ctrl) {
            constexpr uint64_t seq = 4 * (1 + 5 + 1);
            const auto& slot = c.slots[comm::ring_slot_index(seq, 0)];
            require(!c.fault && c.gpu_seq_counter == seq && slot.gpu_ready_seq == seq &&
                    slot.elem_count == uint64_t(m * H), "Direct-MR doorbell mismatch");
        }
    }
    const double base = graphs[0].median(), both = graphs[3].median();
    std::printf("PASS 0-ULP M=%d tx=%d fused=%d 40L median_ms base=%.3f W1W3_only=%.3f W2_only=%.3f "
                "both=%.3f saved_ms=%+.3f\n", m, DMR, int(Fused), base, graphs[1].median(), graphs[2].median(),
                both, base - both);
}
template<int DMR>
void launch_pdl_redasync_layers(Fixture& f, int m, int layers) {
    const c1::Options c1_both{true, true};
    for (int l = 0; l < layers; ++l) {
        auto* r = f.routes + l;
        auto a = f.w1.slice(l), b = f.w3.slice(l), c = f.w2.slice(l);
        auto* y = f.act + l * m * kTopK * I;
        auto* sy = f.sc + l * m * kTopK * (I / 32);
        auto* dst = f.out + l * m * H;
        LptDirectMrSink sink{};
        if constexpr (DMR) {
            sink.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
            sink.M = m;
            sink.op = comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
            sink.ring_ds = f.ds + l;
            sink.ring_ctrl = f.ctrl + l;
        }
        CUDA(cudaEventRecord(f.ev_aux_in, f.stream));
        CUDA(cudaStreamWaitEvent(f.s_aux, f.ev_aux_in, 0));
        CUDA(cudaEventRecord(f.ev_sh_done[l], f.s_aux));
        bool fatal = false;
        LptPdlRedAsyncCtx ctx{f.s_w2, f.ev_csr_ready[l], f.ev_sh_done[l],
                              f.ev_w1w3_pdl[l], f.ev_w2_done[l], &fatal};
        // Reject silent fallback to ordinary split by failing the join callback.
        const bool ok = launch_decode_moe_lpt_ordered(
            true, [] { return false; },
            f.x, f.xs, r->rows, r->rw, r->slots, r->offsets, r->ids, &r->active,
            a.weights, a.scales, a.offsets, b.weights, b.scales, b.offsets,
            c.weights, c.scales, c.offsets, y, sy, f.shared, f.pairs, DMR ? nullptr : dst,
            f.tickets, f.state, m, H, I, SM, f.stream, /*pdl_override=*/1,
            kLptSharedDoneFlag, /*mode_override=*/0, sink, -1, -1, -1, c1_both, ctx);
        require(ok && !fatal, "launch_decode_moe_lpt_ordered(pdl_ra) failed");
    }
}

void check_pdl_redasync(Fixture& f) {
    CUDA(prepare_c1_pdl_redasync_kernels(wormhole::c1_rdma_stripe_env(), I));
    auto assert_res = [](auto kernel, const char* name, int sink) {
        cudaFuncAttributes attr{};
        int ctas = 0;
        CUDA(cudaFuncGetAttributes(&attr, kernel));
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kernel, 128, 0));
        std::printf("PDL_RedAsync %s tx=%d registers=%d smem=%zu local=%zu CTAs/SM=%d\n",
                    name, sink, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, ctas);
        require(attr.localSizeBytes == 0, "PDL_RedAsync kernel spilled local/stack memory");
        require(ctas >= 3, "PDL_RedAsync kernel dropped below 3 CTAs/SM");
    };
    assert_res(rt_moe_decode_w1w3_lpt_redasync_kernel<0>, "W1W3", 0);
    assert_res(rt_moe_decode_w1w3_lpt_redasync_kernel<1>, "W1W3", 1);
    assert_res(rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, I>, "W2", 0);
    assert_res(rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I>, "W2", 1);

    std::vector<float> binv_tok0;
    for (int m = 1; m <= 8; ++m) {
        f.setup(m, L, 0);
        // Stock reference (DMR=0)
        poison(f, m, L, 0x55);
        f.launch<0, true, true, false>(m, L);
        const Result ref0(f, m, L);
        if (m == 1) binv_tok0 = ref0.out;

        // Eager + Graph replay for DMR=0 and DMR=1
        for (int dmr = 0; dmr <= 1; ++dmr) {
            if (dmr == 1) f.setup(m, L, 0);
            poison(f, m, L, 0xaa);
            if (dmr == 0) launch_pdl_redasync_layers<0>(f, m, L);
            else          launch_pdl_redasync_layers<1>(f, m, L);
            const Result eager_res(f, m, L);
            eager_res.check(ref0);

            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CUDA(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
            if (dmr == 0) launch_pdl_redasync_layers<0>(f, m, L);
            else          launch_pdl_redasync_layers<1>(f, m, L);
            CUDA(cudaGetLastError());
            CUDA(cudaStreamEndCapture(f.stream, &graph));
            CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA(cudaGraphDestroy(graph));

            for (int rep = 0; rep < 3; ++rep) {
                poison(f, m, L, static_cast<uint8_t>(0xbb + rep));
                CUDA(cudaGraphLaunch(exec, f.stream));
                const Result g_res(f, m, L);
                g_res.check(ref0);
                for (int l = 0; l < L; ++l) {
                    require(std::memcmp(g_res.out.data() + l * m * H,
                                        binv_tok0.data() + l * H, H * sizeof(float)) == 0,
                            "PDL_RedAsync BINV=1 token 0 mismatch");
                }
            }
            CUDA(cudaGraphExecDestroy(exec));

            if (dmr == 1) {
                std::vector<comm::GpuDirectRingControl> ctrl(L);
                CUDA(cudaMemcpy(ctrl.data(), f.ctrl, L * sizeof(ctrl[0]), cudaMemcpyDeviceToHost));
                for (const auto& c : ctrl) {
                    constexpr uint64_t seq = 1 + 3; // 1 eager + 3 graph replays
                    const auto& slot = c.slots[comm::ring_slot_index(seq, 0)];
                    require(!c.fault && c.gpu_seq_counter == seq && slot.gpu_ready_seq == seq &&
                            slot.elem_count == uint64_t(m * H),
                            "PDL_RedAsync Direct-MR doorbell mismatch");
                }
            }
        }
    }
    std::puts("PASS PDL_RedAsync 0-ULP + BINV=1 + Graph replay + DMR=0/1 M=1..8 (40L)");

    // Fault injection: verify bounded waits, sticky grid-wide fault propagation,
    // and doorbell suppression when (a) lpt_state[5] is withheld, (b) ring_ctrl->fault
    // is pre-set racing with lpt_state[5]=1, or (c) one per-expert ready_cnt is withheld.
    {
        const int m = 4;
        f.setup(m, 1, 0);
        auto* r = f.routes;
        auto c = f.w2.slice(0);
        LptDirectMrSink sink{};
        sink.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
        sink.M = m;
        sink.op = comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
        sink.ring_ds = f.ds;
        sink.ring_ctrl = f.ctrl;
        constexpr uint32_t kShortSpin = 2048u;
        constexpr int grid = SM * 3;
        auto reset_ring = [&](uint32_t init_fault) {
            comm::GpuDirectRingControl h_ctrl{};
            h_ctrl.direct_mr_enabled = 1u;
            h_ctrl.fault = init_fault;
            CUDA(cudaMemcpy(f.ctrl, &h_ctrl, sizeof(h_ctrl), cudaMemcpyHostToDevice));
            comm::GpuRingDevState h_ds{};
            CUDA(cudaMemcpy(&h_ds, f.ds, sizeof(h_ds), cudaMemcpyDeviceToHost));
            h_ds.fault_cached = 0u;
            h_ds.gpu_seq_counter = 0ull;
            h_ds.initial_seq = 0ull;
            CUDA(cudaMemcpy(f.ds, &h_ds, sizeof(h_ds), cudaMemcpyHostToDevice));
            CUDA(cudaMemset(f.state, 0, kLptStateU32Count * sizeof(uint32_t)));
            CUDA(cudaMemset(f.tickets, 0, 8 * (H / 64) * sizeof(uint32_t)));
            // Synchronize default-stream uploads/memsets before launching on non-blocking s_w2.
            CUDA(cudaDeviceSynchronize());
        };
        auto check_faulted = [&](uint32_t expect_fault_code, const char* label) {
            CUDA(cudaStreamSynchronize(f.s_w2));
            comm::GpuDirectRingControl h_ctrl{};
            comm::GpuRingDevState h_ds{};
            std::array<uint32_t, kLptStateU32Count> h_st{};
            CUDA(cudaMemcpy(&h_ctrl, f.ctrl, sizeof(h_ctrl), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(&h_ds, f.ds, sizeof(h_ds), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(h_st.data(), f.state, sizeof(h_st), cudaMemcpyDeviceToHost));
            require(h_ctrl.fault == expect_fault_code, label);
            require(h_ds.fault_cached == 1u, "fault_cached not set");
            require(h_ctrl.gpu_seq_counter == 0ull, "doorbell seq advanced on fault");
            require(h_ctrl.slots[comm::ring_slot_index(1ull, 0ull)].gpu_ready_seq == 0ull,
                    "slot gpu_ready_seq published on fault");
            require(h_st[1] == 0u && h_st[3] == 0u && h_st[5] == 0u && h_st[7] == 1u,
                    "W2 lpt_state control/sticky-fault slots unexpected after fault");
        };

        // Case (a): withheld lpt_state[5]
        reset_ring(0u);
        rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I><<<grid, 128, 0, f.s_w2>>>(
            f.act, f.sc, r->offsets, r->ids, &r->active,
            c.weights, c.scales, c.offsets, r->rows, r->slots,
            f.shared, f.pairs, nullptr, f.tickets, f.state, H, sink, kShortSpin);
        check_faulted(comm::kRingStatusTimeout, "withheld lpt_state[5] timeout fault");

        // Case (b): pre-faulted ring_ctrl racing with lpt_state[5] == 1
        reset_ring(comm::kRingStatusTransportFailed);
        std::array<uint32_t, kLptStateU32Count> st_init{};
        st_init[5] = 1u;
        for (int ei = 0; ei < 8 * kTopK; ++ei) st_init[kLptStateOffDone + ei] = I / 32;
        CUDA(cudaMemcpy(f.state, st_init.data(), sizeof(st_init), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I><<<grid, 128, 0, f.s_w2>>>(
            f.act, f.sc, r->offsets, r->ids, &r->active,
            c.weights, c.scales, c.offsets, r->rows, r->slots,
            f.shared, f.pairs, nullptr, f.tickets, f.state, H, sink, kShortSpin);
        check_faulted(comm::kRingStatusTransportFailed, "pre-faulted ring suppression");

        // Case (c): ready_cnt[0] one short of the I / 32 tiles of an expert, with lpt_state[5] == 1
        reset_ring(0u);
        st_init[5] = 1u;
        for (int ei = 0; ei < 8 * kTopK; ++ei) st_init[kLptStateOffDone + ei] = I / 32;
        st_init[kLptStateOffDone + 0] = (I / 32) - 1u;
        CUDA(cudaMemcpy(f.state, st_init.data(), sizeof(st_init), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I><<<grid, 128, 0, f.s_w2>>>(
            f.act, f.sc, r->offsets, r->ids, &r->active,
            c.weights, c.scales, c.offsets, r->rows, r->slots,
            f.shared, f.pairs, nullptr, f.tickets, f.state, H, sink, kShortSpin);
        check_faulted(comm::kRingStatusTimeout, "withheld ready_cnt timeout fault");

        // Case (d): non-Direct-MR (DMR_MODE == 0) withheld ready_cnt -> sticky fault + NaN moe_out + replay abort
        reset_ring(0u);
        CUDA(cudaMemset(f.out, 0, size_t(m) * H * sizeof(float)));
        st_init.fill(0u);
        for (int ei = 0; ei < 8 * kTopK; ++ei) st_init[kLptStateOffDone + ei] = I / 32;
        st_init[kLptStateOffDone + 0] = (I / 32) - 1u;
        CUDA(cudaMemcpy(f.state, st_init.data(), sizeof(st_init), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        LptDirectMrSink sink0{};
        sink0.M = m;
        rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, I><<<grid, 128, 0, f.s_w2>>>(
            f.act, f.sc, r->offsets, r->ids, &r->active,
            c.weights, c.scales, c.offsets, r->rows, r->slots,
            f.shared, f.pairs, f.out, f.tickets, f.state, H, sink0, kShortSpin);
        CUDA(cudaStreamSynchronize(f.s_w2));
        {
            std::array<uint32_t, kLptStateU32Count> h_st{};
            std::vector<float> h_out(size_t(m) * H, 0.0f);
            CUDA(cudaMemcpy(h_st.data(), f.state, sizeof(h_st), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(h_out.data(), f.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            require(h_st[7] == 1u, "DMR=0 withheld ready_cnt must keep sticky lpt_state[7]=1");
            for (float v : h_out) require(std::isnan(v), "DMR=0 faulted moe_out must be NaN");

            // Replay through a captured CUDA graph while sticky fault is active AND all
            // per-expert ready_cnt entries are restored to healthy (I / 32): kernel must
            // abort immediately via sticky lpt_state[7] and re-poison moe_out with NaN.
            std::array<uint32_t, kLptStateU32Count> st_healthy_sticky{};
            st_healthy_sticky[7] = 1u;
            for (int ei = 0; ei < 8 * kTopK; ++ei) st_healthy_sticky[kLptStateOffDone + ei] = I / 32;
            CUDA(cudaMemcpy(f.state, st_healthy_sticky.data(), sizeof(st_healthy_sticky), cudaMemcpyHostToDevice));
            CUDA(cudaMemset(f.out, 0, h_out.size() * sizeof(float)));
            CUDA(cudaDeviceSynchronize());
            cudaGraph_t fault_graph{};
            cudaGraphExec_t fault_exec{};
            CUDA(cudaStreamBeginCapture(f.s_w2, cudaStreamCaptureModeThreadLocal));
            rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, I><<<grid, 128, 0, f.s_w2>>>(
                f.act, f.sc, r->offsets, r->ids, &r->active,
                c.weights, c.scales, c.offsets, r->rows, r->slots,
                f.shared, f.pairs, f.out, f.tickets, f.state, H, sink0, kShortSpin);
            CUDA(cudaGetLastError());
            CUDA(cudaStreamEndCapture(f.s_w2, &fault_graph));
            CUDA(cudaGraphInstantiate(&fault_exec, fault_graph, nullptr, nullptr, 0));
            CUDA(cudaGraphDestroy(fault_graph));
            CUDA(cudaGraphLaunch(fault_exec, f.s_w2));
            CUDA(cudaStreamSynchronize(f.s_w2));
            CUDA(cudaGraphExecDestroy(fault_exec));
            CUDA(cudaMemcpy(h_st.data(), f.state, sizeof(h_st), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(h_out.data(), f.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            require(h_st[7] == 1u, "DMR=0 sticky fault must persist across CUDA graph replay");
            for (float v : h_out) require(std::isnan(v), "DMR=0 sticky CUDA graph replay must re-poison moe_out with NaN");
        }

        // Case (e): late-expert fault leaves partial tile_arrive tickets during execution;
        // verify serialized cleanup zeroes all tickets in both DMR=0 and DMR=1 so a
        // subsequent non-PDL W2 launch reusing f.tickets without reset stays 0-ULP exact.
        {
            const int m8 = 8;
            f.setup(m8, 1, 0);
            reset_ring(0u);
            auto* r8 = f.routes;
            auto c8 = f.w2.slice(0);
            poison(f, m8, 1, 0x55);
            f.launch<0, true, true, false>(m8, 1);
            const Result ref8(f, m8, 1);
            const int ntiles = (H + 63) / 64;
            const size_t n_tix = size_t(m8) * size_t(ntiles);
            std::vector<uint32_t> h_tix(n_tix, 0u);
            int h_active = 0;
            CUDA(cudaMemcpy(&h_active, &r8->active, sizeof(int), cudaMemcpyDeviceToHost));
            require(h_active >= 2, "expected >= 2 active experts for late-expert fault test");

            for (int dmr = 0; dmr <= 1; ++dmr) {
                reset_ring(0u);
                st_init.fill(0u);
                if (dmr == 1) st_init[5] = 1u;
                for (int ei = 0; ei < 8 * kTopK; ++ei) st_init[kLptStateOffDone + ei] = I / 32;
                // Withhold only the final expert so earlier experts complete W2 tiles and
                // accumulate partial tile_arrive counts (1..5) before timeout.
                st_init[kLptStateOffDone + (h_active - 1)] = (I / 32) - 1u;
                CUDA(cudaMemcpy(f.state, st_init.data(), sizeof(st_init), cudaMemcpyHostToDevice));
                CUDA(cudaMemset(f.out, 0, size_t(m8) * H * sizeof(float)));
                CUDA(cudaDeviceSynchronize());

                LptDirectMrSink sk{};
                sk.M = m8;
                if (dmr == 1) {
                    sk.mode = LptDirectMrMode::DIRECT_MR_1WAVE;
                    sk.op = comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                    sk.ring_ds = f.ds;
                    sk.ring_ctrl = f.ctrl;
                    rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I><<<grid, 128, 0, f.s_w2>>>(
                        f.act, f.sc, r8->offsets, r8->ids, &r8->active,
                        c8.weights, c8.scales, c8.offsets, r8->rows, r8->slots,
                        f.shared, f.pairs, nullptr, f.tickets, f.state, H, sk, kShortSpin);
                    check_faulted(comm::kRingStatusTimeout, "late-expert DMR=1 fault");
                } else {
                    rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, I><<<grid, 128, 0, f.s_w2>>>(
                        f.act, f.sc, r8->offsets, r8->ids, &r8->active,
                        c8.weights, c8.scales, c8.offsets, r8->rows, r8->slots,
                        f.shared, f.pairs, f.out, f.tickets, f.state, H, sk, kShortSpin);
                    CUDA(cudaStreamSynchronize(f.s_w2));
                    std::array<uint32_t, kLptStateU32Count> h_st{};
                    CUDA(cudaMemcpy(h_st.data(), f.state, sizeof(h_st), cudaMemcpyDeviceToHost));
                    require(h_st[7] == 1u, "late-expert DMR=0 must set sticky lpt_state[7]=1");
                }

                CUDA(cudaMemcpy(h_tix.data(), f.tickets, n_tix * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (uint32_t t : h_tix) {
                    require(t == 0u, "stale tile_arrive ticket survived PDL fault cleanup");
                }
                // Immediately run non-PDL W2 path WITHOUT resetting f.tickets!
                // Clear only sticky lpt_state[7] (non-PDL finish_lpt_grid resets [0..5] only,
                // while Result checks all lpt_state words are zero).
                CUDA(cudaMemset(f.state, 0, kLptStateU32Count * sizeof(uint32_t)));
                CUDA(cudaDeviceSynchronize());
                poison(f, m8, 1, 0x33);
                f.launch<0, true, true, false>(m8, 1);
                const Result post_nonpdl(f, m8, 1);
                post_nonpdl.check(ref8);
            }
        }

        // Case (f): empty active expert count (n_active == 0) must fault both DMR=0 and DMR=1.
        {
            int* d_zero_act = nullptr;
            CUDA(cudaMalloc(&d_zero_act, sizeof(int)));
            CUDA(cudaMemset(d_zero_act, 0, sizeof(int)));

            // DMR=0: non-zero finite sentinel in f.out must be overwritten with NaN and sticky [7]=1.
            reset_ring(0u);
            std::vector<float> h_out(size_t(m) * H, 1.25f);
            CUDA(cudaMemcpy(f.out, h_out.data(), h_out.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA(cudaDeviceSynchronize());
            rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, I><<<grid, 128, 0, f.s_w2>>>(
                f.act, f.sc, r->offsets, r->ids, d_zero_act,
                c.weights, c.scales, c.offsets, r->rows, r->slots,
                f.shared, f.pairs, f.out, f.tickets, f.state, H, sink0, kShortSpin);
            CUDA(cudaStreamSynchronize(f.s_w2));
            std::array<uint32_t, kLptStateU32Count> h_st{};
            CUDA(cudaMemcpy(h_st.data(), f.state, sizeof(h_st), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(h_out.data(), f.out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            require(h_st[7] == 1u, "DMR=0 n_active==0 must set sticky lpt_state[7]=1");
            for (float v : h_out) require(std::isnan(v), "DMR=0 n_active==0 must poison moe_out with NaN");

            // DMR=1: must report kRingStatusInvalidBounds, suppress doorbell, and keep sticky [7]=1.
            reset_ring(0u);
            st_init.fill(0u);
            st_init[5] = 1u;
            CUDA(cudaMemcpy(f.state, st_init.data(), sizeof(st_init), cudaMemcpyHostToDevice));
            CUDA(cudaDeviceSynchronize());
            rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, I><<<grid, 128, 0, f.s_w2>>>(
                f.act, f.sc, r->offsets, r->ids, d_zero_act,
                c.weights, c.scales, c.offsets, r->rows, r->slots,
                f.shared, f.pairs, nullptr, f.tickets, f.state, H, sink, kShortSpin);
            check_faulted(comm::kRingStatusInvalidBounds, "DMR=1 n_active==0 invalid bounds fault");

            CUDA(cudaFree(d_zero_act));
        }

        // Clean up tickets and ring state for subsequent benchmarks.
        reset_ring(0u);
        std::puts("PASS PDL_RedAsync fault injection (DMR=1/0 ready_cnt, sticky graph replay, partial-ticket cleanup + non-PDL reuse, n_active=0)");
    }
}

} // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 1 && prop.multiProcessorCount == SM, "GB10 sm_121a required");
    require(argc == 1 || argc == 3, "usage: p34a [active_M6 active_M8]");
    check_warp_order();
    configure_pair<0,false>(); configure_pair<0,true>();
    configure_pair<1,false>(); configure_pair<1,true>();
    Fixture f;
    check_short(f);
    std::puts("PASS mixed hybrid scales M=1..8, BINV token 0");
    check_pdl_redasync(f);
    for (int m : {6,8}) {
        const int n = argc == 3 ? std::atoi(argv[m == 6 ? 1 : 2]) : 0;
        require(argc == 1 || (n >= 6 && n <= 6 * m), "invalid expert count");
        check_counts(f, m);
        bench<0>(f, m, n);
        bench<1>(f, m, n);
        if constexpr (kFused) {
            bench<0,true>(f, m, n);
            bench<1,true>(f, m, n);
        }
    }
    // Raw E8M0 fallback, independent of hybrid offsets.
    auto* raw = f.arena.alloc<uint8_t>(E * I * H / 32);
    CUDA(cudaMemset(raw, 122, E * I * H / 32));
    std::vector<const uint8_t*> ptrs;
    for (int i = 0; i < E; ++i) ptrs.push_back(raw + i * (I * H / 32));
    const auto table = f.arena.upload(ptrs);
    for (auto* matrix : {&f.w1, &f.w3, &f.w2}) {
        matrix->scales = table;
        matrix->offsets = nullptr;
    }
    CUDA(cudaDeviceSynchronize());
    check_short(f);
    std::puts("PASS raw E8M0 M=1..8, BINV token 0");
}
