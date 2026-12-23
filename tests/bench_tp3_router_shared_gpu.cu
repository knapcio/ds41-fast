// tests/bench_tp3_router_shared_gpu.cu: the router + shared-expert grid of three ranks in one wave.
//
// One launch computes the router scores and W1/W3 of the shared expert. At expert width 768 its grid has 240
// CTAs, and four per SM hold 192 of them on the 48 SMs of a GB10. DS41_TP3_ROUTER_ONE_WAVE picks grids that
// fit at once: `five` (five CTAs per SM, up to 16 rows) and `wide` (16-column shared tiles, 144 CTAs, 17..32
// rows). This bench also times `wide` for up to 16 rows, which the engine cannot select.
//
//   bits  every arm against the old grid: router scores, W1/W3 sums, FP8 output and scales, top-6 and CSR.
//         First as single launches with and without PDL, then the last layer of the timed graphs.
//   time  a CUDA graph of 40 layers, each the grid and the top-6/CSR launch behind it, as in a decode step.
//         The layers rotate through eight sets of weights (94 MB), so each one misses L2. The arms alternate
//         in every repetition. `noise` is the old grid against itself.
//
//   rank 2  DS41_TP3_ROUTER_RANK2 at width 768: `1` is up to 16 rows, `2` up to 32. Rank 2 launches only the 48 router CTAs of that grid and
//         sends the routed experts; ranks 0 and 1 build the CSR from them and never read the gate. On all ranks the
//         shared expert runs alone on a second stream. Bits: scores, W1/W3 and CSR of both roles against the old
//         grid. Time: what ranks 0 and 1 save per layer with a gather of --gather-us (default 8), and how long rank 2
//         needs until its packet is ready, with the gate already in L2 as after the attention wait.
//
// Width 576 (four ranks) is the control: there the switch must do nothing. `TP4` is the kernel that four ranks
// really run up to 8 rows (LDG256); it exists only at 576.
//
//   early   DS41_ROUTER_SHARED_M32_PDL at 17..32 rows and both widths: the grid and the top-6/CSR kernel are dependent
//         launches (bits 1 and 2), against the same grid without them. `PDL 1` of the bits part is that form above 16
//         rows. In the timed graph the grid overlaps the top-6 kernel of the layer before. In a decode step it can
//         overlap the epilogue of the attention AllReduce, and only with bit 4, so there the gain may be smaller.
//
// Exit 0: bits equal. Exit 1: bits differ. Exit 2: no GPU or bad arguments.
// Usage: make bench-tp3-router-shared-gpu ROUTER_SHARED_ARGS="--reps 60 --rows 1,4,6,8 [--gather-us 8] [--check]"
#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_cuda_primitives.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_moe_tetris.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_router_guard.cuh"
#include "ds41_tp3_rank2.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/12_moe_router_csr.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

#define CHECK_CUDA(e)                                                                                  \
    do {                                                                                               \
        const cudaError_t err_ = (e);                                                                  \
        if (err_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(err_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

namespace {

using namespace ds41;
namespace df = ds41::decode_fused;

constexpr int kH = kHiddenSize, kE = kNumRoutedExperts;
constexpr int kTp3 = moe_w2::kTp3InterPerRank, kTp4 = kMoeInterPerRank; // 768, 576
constexpr int kMaxM = 32, kLayers = 40, kCopies = 8, kWarmup = 5;
constexpr double kGateUs = 5.0; // per layer, for a grid to be worth its default
constexpr double kRank2GateUs = 10.0; // per layer on ranks 0 and 1, for DS41_TP3_ROUTER_RANK2 to be worth a three-node run
static_assert(kMaxM == ds41::tp3_rank2::kRouterMaxRows);
static_assert(kLayers % kCopies == 0, "the last layer must read the last copy");

// The third arm is only for this bench at up to 16 rows.
template <int MS, int KS, int ST, bool PDL>
constexpr auto kWide = df::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, PDL, false, 3, 16>;

__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, int scale_base) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        // Scales 2^(base - 127) and up, or finite E4M3 values with exponents 4..7.
        p[i] = scale_base ? static_cast<uint8_t>(scale_base + (x & 3u))
                          : static_cast<uint8_t>((x & 0x80u) | ((4u + ((x >> 8) & 3u)) << 3) | (x & 7u));
    }
}

// BF16 values with random sign and mantissa and exponents 2^(exp - 127) .. 2^(exp - 124).
__global__ void fill_bf16_kernel(uint16_t* p, size_t n, uint32_t seed, uint32_t exp) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = static_cast<uint16_t>((x & 0x8000u) | ((exp + ((x >> 8) & 3u)) << 7) | (x & 0x7fu));
    }
}

// Holds the stream while the host queues the next pass.
__global__ void wait_kernel(unsigned long long ns) {
    unsigned long long t0 = 0ull, now = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < t0 + ns);
}

template <class T> struct Buf {
    T* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) { CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { (void)cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

struct Weights {
    Buf<uint8_t> w1, s1, w3, s3;
    Buf<uint16_t> gate;
    explicit Weights(int width)
        : w1(static_cast<size_t>(width) * kH), s1(static_cast<size_t>(width) / 32 * (kH / 32)), w3(w1.n), s3(s1.n),
          gate(static_cast<size_t>(kE) * kH) {}
};

enum Arm { kBase, kSwitch, kWideArm, kBaseAgain, kTp4Live, kEarly, kArms };

// An explicit PDL 1 includes 17..32 rows, as bits 1 and 2 of DS41_ROUTER_SHARED_M32_PDL do. Everything else is
// without them, whatever the environment says.
constexpr unsigned early_mask(int pdl) { return pdl == 1 ? m32_fast::kRouterGridPdl | m32_fast::kRouterCsrPdl : 0u; }

// The parts of DS41_TP3_ROUTER_RANK2. Packet: rank 2 up to its packet, without the shared expert beside it.
enum class Role { Others, Rank2, Packet };
namespace rr = ds41::tp3_rank2;

using Bytes = std::vector<uint8_t>;

struct Bench {
    const int width;
    cudaStream_t s{}, side{};
    cudaEvent_t t0{}, t1{}, fork{}, join{};
    std::vector<Weights*> weights;
    Buf<uint16_t> x{static_cast<size_t>(kMaxM) * kH};
    Buf<uint8_t> a{static_cast<size_t>(kMaxM) * kH}, sa{static_cast<size_t>(kMaxM) * (kH / 32)};
    Buf<float> bias{kE};
    // Outputs. Everything that is compared is poisoned before a launch.
    Buf<float> raw{static_cast<size_t>(kMaxM) * kE}, gu, route_w{kMaxM * kTopK}, pair_w{kMaxM * kTopK};
    Buf<uint8_t> out, sc, slot{kMaxM * kTopK};
    Buf<int32_t> ids{kMaxM * kTopK}, active{kE}, offs{kE + 1}, rows{kMaxM * kTopK}, pairs{kMaxM * kTopK}, count{1};
    Buf<uint32_t> arrive, ctr{64}; // the kernels reset these themselves
    Buf<uint8_t> tx{rr::router_tx_bytes(kMaxM)}, rx{rr::router_rx_bytes(kMaxM)}; // rank 2's packet, and the three gathered ones

    explicit Bench(int w)
        : width(w), gu(static_cast<size_t>(2 * kMaxM) * w), out(static_cast<size_t>(kMaxM) * w),
          sc(static_cast<size_t>(kMaxM) * w / 32), arrive(w / 32) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&t0, &t1, &fork, &join}) CHECK_CUDA(cudaEventCreate(e));
        uint32_t seed = 0x51ed270bu * static_cast<uint32_t>(w);
        const auto fill = [&](Buf<uint8_t>& b, int scale_base) {
            fill_kernel<<<256, 256, 0, s>>>(b.p, b.n, seed += 0x6a09e667u, scale_base);
            CHECK_CUDA(cudaGetLastError());
        };
        const auto fill_bf16 = [&](Buf<uint16_t>& b, uint32_t exp) {
            fill_bf16_kernel<<<256, 256, 0, s>>>(b.p, b.n, seed += 0x6a09e667u, exp);
            CHECK_CUDA(cudaGetLastError());
        };
        for (int c = 0; c < kCopies; ++c) {
            weights.push_back(new Weights(w));
            Weights& l = *weights.back();
            fill(l.w1, 0); fill(l.s1, 122); fill(l.w3, 0); fill(l.s3, 122);
            fill_bf16(l.gate, 120);
        }
        fill(a, 0); fill(sa, 124); fill_bf16(x, 124);
        std::vector<float> b(kE);
        for (int e = 0; e < kE; ++e) b[e] = static_cast<float>((e * 37) % 101 - 50) * 1e-3f;
        CHECK_CUDA(cudaMemcpy(bias.p, b.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(arrive.p, 0, arrive.n * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(ctr.p, 0, ctr.n * sizeof(uint32_t)));
        CHECK_CUDA(cudaStreamSynchronize(s));
    }
    ~Bench() {
        for (auto* w : weights) delete w;
        for (cudaEvent_t e : {t0, t1, fork, join}) (void)cudaEventDestroy(e);
        (void)cudaStreamDestroy(side);
        (void)cudaStreamDestroy(s);
    }

    bool has(Arm arm, int m) const {
        if (arm == kTp4Live) return width == kTp4 && m <= 8;
        if (arm == kEarly) return m >= m32_fast::kPdlMinM; // up to 16 rows PDL is the default
        return arm != kWideArm || (width == kTp3 && m <= 16); // above 16 rows the switch selects it
    }

    template <int MS, int KS, int ST> cudaError_t launch_wide(const Weights& w, int m, bool pdl) {
        const auto go = [&](auto flag) {
            constexpr bool PDL = decltype(flag)::value;
            return df::detail::launch_pdl_kernel<PDL>(
                dim3(48 + width / 8), dim3(128), 0, s, kWide<MS, KS, ST, PDL>, a.p, sa.p, w.w1.p, w.s1.p, w.w3.p, w.s3.p,
                gu.p, arrive.p, out.p, sc.p, width, reinterpret_cast<const __nv_bfloat16*>(x.p),
                reinterpret_cast<const __nv_bfloat16*>(w.gate.p), static_cast<const void*>(nullptr), 0u, raw.p,
                static_cast<int32_t*>(nullptr), static_cast<float*>(nullptr), static_cast<int32_t*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), static_cast<float*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<uint8_t*>(nullptr), static_cast<int32_t*>(nullptr),
                static_cast<uint32_t*>(nullptr), m, kH);
        };
        return pdl ? go(std::true_type{}) : go(std::false_type{});
    }

    // One layer: the grid, then top-6 and CSR. `pdl`: -1 is the engine's choice.
    void layer(Arm arm, int copy, int m, int pdl) {
        if (arm == kEarly) return layer(kSwitch, copy, m, 1);
        const Weights& w = *weights[copy];
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x.p);
        const auto* gate = reinterpret_cast<const __nv_bfloat16*>(w.gate.p);
        if (arm == kTp4Live) { // the overload for writable activations, as the engine calls it
            CHECK_CUDA(df::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
                a.p, sa.p, w.w1.p, w.s1.p, w.w3.p, w.s3.p, gu.p, arrive.p, out.p, sc.p, width, xb, gate, raw.p, m, kH, s, pdl));
        } else if (arm == kWideArm) {
            const bool on = df::decode_pdl_enabled(m, pdl);
            CHECK_CUDA(m <= 8 ? (launch_wide<8, 16, 2>(w, m, on)) : (launch_wide<16, 8, 3>(w, m, on)));
        } else {
            CHECK_CUDA(df::launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
                static_cast<const uint8_t*>(a.p), static_cast<const uint8_t*>(sa.p), w.w1.p, w.s1.p, w.w3.p, w.s3.p, gu.p,
                arrive.p, out.p, sc.p, width, xb, gate, raw.p, m, kH, s, pdl, arm == kSwitch ? 3 : 0, false, early_mask(pdl)));
        }
        CHECK_CUDA(df::launch_router_topk6_csr_p15i(raw.p, bias.p, pack::DTYPE_F32, ids.p, route_w.p, active.p, offs.p,
                                                    rows.p, pair_w.p, pairs.p, slot.p, count.p, ctr.p, m, s, pdl, nullptr, early_mask(pdl)));
    }

    // One layer of DS41_TP3_ROUTER_RANK2 on one rank, in the launch order of src/runtime/26_moe.cuh. `gate_copy`: whose
    // gate rank 2 reads. `gather_ns`: how long the exchange takes; below zero nothing stands in for it.
    void rank2_layer(Role role, int copy, int gate_copy, int m, int pdl, long long gather_ns) {
        const Weights& w = *weights[copy];
        const auto ids_at = [](uint8_t* p) { return reinterpret_cast<int32_t*>(p); };
        const auto weights_at = [&](uint8_t* p) { return reinterpret_cast<float*>(p + rr::router_weights_off(m)); };
        if (role != Role::Packet) {
            CHECK_CUDA(cudaEventRecord(fork, s));
            CHECK_CUDA(cudaStreamWaitEvent(side, fork, 0));
            // P12 at every row count, as the engine does on these passes (otherwise only up to 24 rows).
            CHECK_CUDA(df::launch_shared_w1w3_swiglu_quant_p12(a.p, sa.p, w.w1.p, w.s1.p, w.w3.p, w.s3.p, gu.p, arrive.p, out.p, sc.p,
                                                               m, width, kH, side, pdl));
            CHECK_CUDA(cudaEventRecord(join, side));
        }
        if (role != Role::Others) {
            CHECK_CUDA(df::launch_binv_router_only_gemv_p17e(reinterpret_cast<const __nv_bfloat16*>(x.p),
                                                             reinterpret_cast<const __nv_bfloat16*>(weights[gate_copy]->gate.p), raw.p, m, width, kH, s, pdl, -1,
                                                             early_mask(pdl)));
            CHECK_CUDA(df::launch_router_topk6_csr_p15i(raw.p, bias.p, pack::DTYPE_F32, ids_at(tx.p), weights_at(tx.p), active.p, offs.p,
                                                        rows.p, pair_w.p, pairs.p, slot.p, count.p, ctr.p, m, s, pdl, nullptr, early_mask(pdl)));
        } else {
            if (gather_ns >= 0) wait_kernel<<<1, 1, 0, s>>>(static_cast<unsigned long long>(gather_ns));
            uint8_t* const got = rx.p + rr::router_gathered_off(m);
            runtime::rt_moe_pack_csr_kernel<<<1, kE, 0, s>>>(ids_at(got), weights_at(got), m, active.p, offs.p, rows.p, pair_w.p, pairs.p, slot.p,
                                                            count.p, 0, nullptr, nullptr, nullptr, ctr.p);
            CHECK_CUDA(cudaGetLastError());
        }
        if (role != Role::Packet) CHECK_CUDA(cudaStreamWaitEvent(s, join, 0));
    }
    // The packet as the gather would leave it. The packets of ranks 0 and 1 are junk that nobody may use.
    void gather(int m) {
        const size_t n = rr::router_packet_bytes(m);
        CHECK_CUDA(cudaMemsetAsync(rx.p, 0x11, n, s));
        CHECK_CUDA(cudaMemsetAsync(rx.p + n, 0x22, n, s));
        CHECK_CUDA(cudaMemcpyAsync(rx.p + 2 * n, tx.p, n, cudaMemcpyDeviceToDevice, s)); // rank order, as the ring unpacks
    }
    // The ids and weights of a packet go where the other arms write theirs, for the comparison.
    Bytes read_packet(const uint8_t* packet, int m) {
        CHECK_CUDA(cudaMemcpyAsync(ids.p, packet, rr::router_weights_off(m), cudaMemcpyDeviceToDevice, s));
        CHECK_CUDA(cudaMemcpyAsync(route_w.p, packet + rr::router_weights_off(m), rr::router_weights_off(m), cudaMemcpyDeviceToDevice, s));
        return read(m);
    }

    template <class F> void each_output(int m, F&& f) {
        const size_t rows_m = static_cast<size_t>(m);
        f(raw.p, rows_m * kE * 4); f(gu.p, rows_m * 2 * width * 4); f(out.p, rows_m * width); f(sc.p, rows_m * width / 32);
        f(ids.p, rows_m * kTopK * 4); f(route_w.p, rows_m * kTopK * 4); f(rows.p, rows_m * kTopK * 4);
        f(pair_w.p, rows_m * kTopK * 4); f(pairs.p, rows_m * kTopK * 4); f(slot.p, rows_m * kTopK);
        f(active.p, kE * 4); f(offs.p, (kE + 1) * 4); f(count.p, 4);
    }
    void poison(int m) {
        each_output(m, [&](void* p, size_t n) { CHECK_CUDA(cudaMemsetAsync(p, 0xCC, n, s)); });
    }
    Bytes read(int m) {
        CHECK_CUDA(cudaStreamSynchronize(s));
        Bytes all;
        each_output(m, [&](const void* p, size_t n) {
            const size_t at = all.size();
            all.resize(at + n);
            CHECK_CUDA(cudaMemcpy(all.data() + at, p, n, cudaMemcpyDeviceToHost));
        });
        std::vector<uint32_t> left(arrive.n);
        CHECK_CUDA(cudaMemcpy(left.data(), arrive.p, left.size() * 4, cudaMemcpyDeviceToHost));
        if (std::any_of(left.begin(), left.end(), [](uint32_t v) { return v != 0u; })) {
            std::printf("[FAIL] width %d, %d rows: an arrival counter was not reset\n", width, m);
            std::exit(1);
        }
        return all;
    }
    Bytes run(Arm arm, int copy, int m, int pdl) {
        poison(m);
        layer(arm, copy, m, pdl);
        return read(m);
    }

    cudaGraphExec_t capture(Arm arm, int m) {
        return capture([&](int copy) { layer(arm, copy, m, -1); });
    }
    template <class F> cudaGraphExec_t capture(F&& one_layer) {
        cudaGraph_t g{};
        cudaGraphExec_t exec{};
        CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kLayers; ++l) one_layer(l % kCopies);
        CHECK_CUDA(cudaStreamEndCapture(s, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
        return exec;
    }
    double time_us(cudaGraphExec_t exec) {
        wait_kernel<<<1, 1, 0, s>>>(150000ull);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(t0, s));
        CHECK_CUDA(cudaGraphLaunch(exec, s));
        CHECK_CUDA(cudaEventRecord(t1, s));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        return static_cast<double>(ms) * 1000.0;
    }
};

size_t bit_diffs(const Bytes& a, const Bytes& b) {
    if (a.size() != b.size()) return ~size_t{0};
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(a[i] ^ b[i])));
    return n;
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

const char* arm_name(Arm arm, int m) {
    switch (arm) {
        case kBase: case kBaseAgain: return "old grid";
        case kSwitch: return m <= 16 ? "five" : "wide";
        case kWideArm: return "wide";
        case kEarly: return "early";
        default: return "TP4";
    }
}

// Single launches of every arm against the old grid without PDL. Returns the number of different bits.
size_t check_bits(Bench& b, int m) {
    size_t total = 0;
    for (int copy : {0, kCopies - 1}) {
        const Bytes ref = b.run(kBase, copy, m, 0);
        for (int arm = kBase; arm < kArms; ++arm) {
            if (arm == kBaseAgain || arm == kEarly || !b.has(static_cast<Arm>(arm), m)) continue; // kEarly is kSwitch with PDL 1
            for (int pdl = 0; pdl <= 1; ++pdl) {
                const size_t d = bit_diffs(ref, b.run(static_cast<Arm>(arm), copy, m, pdl));
                if (d) std::printf("[FAIL] width %d, %d rows, %s, PDL %d: %zu bits differ\n", b.width, m, arm_name(static_cast<Arm>(arm), m), pdl, d);
                total += d;
            }
        }
    }
    return total;
}

// Both roles of DS41_TP3_ROUTER_RANK2 against the old grid. Returns the number of different bits.
size_t check_rank2(Bench& b, int m) {
    size_t total = 0;
    for (int copy : {0, kCopies - 1}) {
        const Bytes ref = b.run(kBase, copy, m, 0);
        const size_t scores = static_cast<size_t>(m) * kE * 4; // the first output
        for (int pdl = 0; pdl <= 1; ++pdl) {
            b.poison(m);
            CHECK_CUDA(cudaMemsetAsync(b.tx.p, 0xCC, b.tx.n, b.s));
            b.rank2_layer(Role::Rank2, copy, copy, m, pdl, -1);
            b.gather(m);
            const size_t d2 = bit_diffs(ref, b.read_packet(b.tx.p, m));
            // Ranks 0 and 1 have no scores. They must not need them, so they stay poisoned and are not compared.
            b.poison(m);
            b.rank2_layer(Role::Others, copy, copy, m, pdl, -1);
            const Bytes got = b.read_packet(b.rx.p + rr::router_gathered_off(m), m);
            const size_t d0 = bit_diffs(Bytes(ref.begin() + static_cast<std::ptrdiff_t>(scores), ref.end()),
                                        Bytes(got.begin() + static_cast<std::ptrdiff_t>(scores), got.end()));
            const bool untouched = std::all_of(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(scores), [](uint8_t v) { return v == 0xCC; });
            if (d2) std::printf("[FAIL] rank 2 routes, %d rows, PDL %d: %zu bits differ on rank 2\n", m, pdl, d2);
            if (d0 || !untouched) std::printf("[FAIL] rank 2 routes, %d rows, PDL %d: %zu bits differ on ranks 0 and 1%s\n", m, pdl, d0, untouched ? "" : ", and they wrote scores");
            total += d2 + d0 + (untouched ? 0 : 1);
        }
    }
    return total;
}

// The comparison must see other weights, and the data must reach the FP8 output.
bool check_is_sharp(Bench& b) {
    constexpr int m = 8;
    const Bytes r0 = b.run(kBase, 0, m, 0), r1 = b.run(kBase, 1, m, 0);
    const size_t out_at = static_cast<size_t>(m) * (kE * 4 + 2 * b.width * 4), out_n = static_cast<size_t>(m) * b.width;
    size_t zero = 0, same_out = 0;
    for (size_t i = out_at; i < out_at + out_n; ++i) { zero += (r0[i] & 0x7fu) == 0u; same_out += r0[i] == r1[i]; }
    return bit_diffs(r0, r1) > 0 && zero < out_n / 4 && same_out < out_n / 2;
}

template <class F> void show_kernel(const char* rows, const char* name, F fn, int ctas, int sms) {
    cudaFuncAttributes attr{};
    int per_sm = 0;
    CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, 128, 0));
    std::printf("  %-6s %-9s %5d %10d %8zu %8d %7.2f\n", rows, name, ctas, attr.numRegs, attr.sharedSizeBytes, per_sm,
                static_cast<double>(ctas) / std::max(1, per_sm * sms));
}

template <int MS, int KS, int ST, bool PDL, int SM, int CO>
constexpr auto kGrid = df::rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<MS, KS, ST, PDL, false, SM, CO>;

void show_kernels(int sms) {
    std::printf("kernels at width 768. `waves` above 1: the CTAs do not fit at once. With CUDA 13.0 the old 16-row and 32-row\n"
                "kernels need only 96 registers, so there the first of them fits already\n");
    std::printf("  %-6s %-9s %5s %10s %8s %8s %7s\n", "rows", "grid", "CTAs", "registers", "smem B", "CTAs/SM", "waves");
    show_kernel("1-8", "old grid", kGrid<8, 16, 2, true, 4, 8>, 240, sms);
    show_kernel("1-8", "five", kGrid<8, 16, 2, true, 5, 8>, 240, sms);
    show_kernel("1-8", "wide", kGrid<8, 16, 2, true, 3, 16>, 144, sms);
    show_kernel("9-16", "old grid", kGrid<16, 8, 3, true, 4, 8>, 240, sms);
    show_kernel("9-16", "five", kGrid<16, 8, 3, true, 5, 8>, 240, sms);
    show_kernel("9-16", "wide", kGrid<16, 8, 3, true, 3, 16>, 144, sms);
    show_kernel("17-32", "old grid", kGrid<32, 8, 2, false, 4, 8>, 240, sms);
    show_kernel("17-32", "wide", kGrid<32, 8, 2, false, 3, 16>, 144, sms);
    show_kernel("17-32", "early", kGrid<32, 8, 2, true, 3, 16>, 144, sms);
    std::printf("at width 576\n");
    show_kernel("17-32", "old grid", kGrid<32, 8, 2, false, 4, 8>, 192, sms);
    show_kernel("17-32", "early", kGrid<32, 8, 2, true, 4, 8>, 192, sms);
}

struct Row { int m; double saved, noise; };

// Times all arms of one width. `out` gets what the switch saves at each row count, per layer, and `early` what the
// dependent launches save on top of it.
size_t time_width(Bench& b, const std::vector<int>& rows, int reps, std::vector<Row>& out, std::vector<Row>& early) {
    const double bytes = static_cast<double>(2 * b.width) * kH + static_cast<double>(kE) * kH * 2;
    std::printf("\nwidth %d: %.1f MB of weights per layer, %d repetitions, medians. us per layer, `40 layers` in ms\n", b.width, bytes / 1e6, reps);
    const char* extra = b.width == kTp3 ? "wide" : "TP4";
    std::printf("  %4s %9s %9s %9s | %9s %9s %7s | %10s %9s | %6s\n", "rows", "old grid", "switch", extra, "saved by", "saved by", "", "40 layers", "saved by", "old");
    std::printf("  %4s %9s %9s %9s | %9s %9s %7s | %10s %9s | %6s\n", "", "", "", "", "switch", extra, "noise", "old grid", "switch", "GB/s");
    size_t bad = 0;
    for (const int m : rows) {
        std::vector<Arm> arms;
        std::vector<cudaGraphExec_t> execs;
        for (int i = 0; i < kArms; ++i) {
            if (!b.has(static_cast<Arm>(i), m)) continue;
            arms.push_back(static_cast<Arm>(i));
            execs.push_back(b.capture(arms.back(), m));
        }
        const int n = static_cast<int>(arms.size());
        std::vector<double> t[kArms], saved[kArms], early_saved;
        for (int r = -kWarmup; r < reps; ++r) {
            double us[kArms] = {};
            for (int k = 0; k < n; ++k) {
                const int i = (k + r + kWarmup) % n;
                us[arms[i]] = b.time_us(execs[i]) / kLayers;
            }
            if (r < 0) continue;
            for (const Arm arm : arms) { t[arm].push_back(us[arm]); saved[arm].push_back(us[kBase] - us[arm]); }
            if (b.has(kEarly, m)) early_saved.push_back(us[kSwitch] - us[kEarly]);
        }
        // The same graphs once more: the last layer must still have the bits of the old grid.
        const Bytes ref = b.run(kBase, kCopies - 1, m, 0);
        for (int i = 0; i < n; ++i) {
            b.poison(m);
            CHECK_CUDA(cudaGraphLaunch(execs[i], b.s));
            const size_t d = bit_diffs(ref, b.read(m));
            if (d) std::printf("[FAIL] width %d, %d rows, %s, graph replay: %zu bits differ\n", b.width, m, arm_name(arms[i], m), d);
            bad += d;
            CHECK_CUDA(cudaGraphExecDestroy(execs[i]));
        }
        const Arm third = b.width == kTp3 ? kWideArm : kTp4Live;
        const double base = median(t[kBase]), gain = median(saved[kSwitch]), noise = median(saved[kBaseAgain]);
        char third_us[16] = "-", third_saved[16] = "-";
        if (b.has(third, m)) {
            std::snprintf(third_us, sizeof third_us, "%.2f", median(t[third]));
            std::snprintf(third_saved, sizeof third_saved, "%+.2f", median(saved[third]));
        }
        std::printf("  %4d %9.2f %9.2f %9s | %+9.2f %9s %+7.2f | %10.3f %+9.3f | %6.0f\n", m, base, median(t[kSwitch]), third_us, gain, third_saved,
                    noise, base * kLayers / 1000.0, gain * kLayers / 1000.0, bytes / base / 1000.0);
        out.push_back({m, gain, noise});
        if (!early_saved.empty()) early.push_back({m, median(early_saved), noise});
    }
    for (const Row& r : early) std::printf("  %4d rows, early: %+.2f us per layer against the same grid without it (noise %+.2f)\n", r.m, r.saved, r.noise);
    return bad;
}

// DS41_TP3_ROUTER_RANK2 at width 768. The other ranks: from the end of the attention AllReduce until both the CSR and the
// W1/W3 of the shared expert are there, against the grid that the engine launches today. Returns the number of different bits.
size_t time_rank2(Bench& b, const std::vector<int>& rows, int reps, double gather_us, std::vector<Row>& out) {
    std::printf("\nrank 2 routes for all (DS41_TP3_ROUTER_RANK2), a gather takes %.1f us, %d repetitions, medians, us per layer\n", gather_us, reps);
    std::printf("  %4s | %8s %9s %9s %7s | %9s %8s\n", "", "today", "ranks 0,1", "saved on", "", "rank 2", "rank 2");
    std::printf("  %4s | %8s %9s %9s %7s | %9s %8s\n", "rows", "", "", "ranks 0,1", "noise", "all", "packet");
    enum { kToday, kOthers, kTodayAgain, kRank2, kPacket, kN };
    const long long gather_ns = std::llround(gather_us * 1000.0);
    size_t bad = 0;
    for (const int m : rows) {
        // What ranks 0 and 1 read as rank 2's packet: the routing of the last layer, checked against the old grid below.
        const Bytes ref = b.run(kBase, kCopies - 1, m, 0);
        b.rank2_layer(Role::Packet, kCopies - 1, kCopies - 1, m, 0, -1);
        b.gather(m);
        // One gate for all layers of rank 2, so it stays in L2 while W1 and W3 still miss.
        const cudaGraphExec_t execs[kN] = {
            b.capture(kSwitch, m), b.capture([&](int c) { b.rank2_layer(Role::Others, c, c, m, -1, gather_ns); }), b.capture(kSwitch, m),
            b.capture([&](int c) { b.rank2_layer(Role::Rank2, c, kCopies - 1, m, -1, -1); }),
            b.capture([&](int c) { b.rank2_layer(Role::Packet, c, kCopies - 1, m, -1, -1); })};
        std::vector<double> t[kN], saved, noise;
        for (int r = -kWarmup; r < reps; ++r) {
            double us[kN] = {};
            for (int k = 0; k < kN; ++k) {
                const int i = (k + r + kWarmup) % kN;
                us[i] = b.time_us(execs[i]) / kLayers;
            }
            if (r < 0) continue;
            for (int i = 0; i < kN; ++i) t[i].push_back(us[i]);
            saved.push_back(us[kToday] - us[kOthers]);
            noise.push_back(us[kToday] - us[kTodayAgain]);
        }
        const size_t scores = static_cast<size_t>(m) * kE * 4;
        for (const int i : {static_cast<int>(kRank2), static_cast<int>(kOthers)}) { // the same graphs once more, for the bits
            b.poison(m);
            CHECK_CUDA(cudaGraphLaunch(execs[i], b.s));
            const Bytes got = b.read_packet(i == kRank2 ? b.tx.p : b.rx.p + rr::router_gathered_off(m), m);
            const auto from = static_cast<std::ptrdiff_t>(i == kRank2 ? 0 : scores);
            const size_t d = bit_diffs(Bytes(ref.begin() + from, ref.end()), Bytes(got.begin() + from, got.end()));
            if (d) std::printf("[FAIL] rank 2 routes, %d rows, %s, graph replay: %zu bits differ\n", m, i == kRank2 ? "rank 2" : "ranks 0 and 1", d);
            bad += d;
        }
        for (cudaGraphExec_t e : execs) CHECK_CUDA(cudaGraphExecDestroy(e));
        std::printf("  %4d | %8.2f %9.2f %+9.2f %+7.2f | %9.2f %8.2f\n", m, median(t[kToday]), median(t[kOthers]), median(saved), median(noise),
                    median(t[kRank2]), median(t[kPacket]));
        out.push_back({m, median(saved), median(noise)});
    }
    std::printf("`packet` is the lead rank 2 needs: it must leave the attention AllReduce at least that long before ranks 0 and 1\n"
                "need the packet, or they wait for it. The gather time is an assumption, a ring of three nodes has to confirm it.\n");
    return bad;
}

// What the measurement says about one bit of the switch.
bool verdict(const std::vector<Row>& r, int lo, int hi, const char* what) {
    std::string wins, losses;
    for (const Row& x : r) {
        if (x.m < lo || x.m > hi) continue;
        if (x.saved >= kGateUs) wins += (wins.empty() ? "" : ",") + std::to_string(x.m);
        if (x.saved < -std::max(0.5, std::fabs(x.noise))) losses += (losses.empty() ? "" : ",") + std::to_string(x.m);
    }
    const bool on = !wins.empty() && losses.empty();
    std::printf("%s: recommended %s. At least %.0f us per layer saved at rows %s, slower at rows %s\n", what, on ? "ON" : "OFF", kGateUs,
                wins.empty() ? "none" : wins.c_str(), losses.empty() ? "none" : losses.c_str());
    return on;
}

std::vector<int> parse_rows(const char* s) {
    std::vector<int> out;
    for (const char* p = s; *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p || v < 1 || v > kMaxM || (*end != ',' && *end != '\0')) return {};
        out.push_back(static_cast<int>(v));
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    int reps = 60;
    double gather_us = 8.0;
    bool check_only = false;
    std::vector<int> rows = {1, 4, 6, 8, 16, 17, 20, 24, 32};
    for (int i = 1; i < argc; ++i) {
        if (i + 1 < argc && std::strcmp(argv[i], "--reps") == 0) reps = std::atoi(argv[++i]);
        else if (i + 1 < argc && std::strcmp(argv[i], "--rows") == 0) rows = parse_rows(argv[++i]);
        else if (i + 1 < argc && std::strcmp(argv[i], "--gather-us") == 0) gather_us = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--check") == 0) check_only = true;
        else { std::fprintf(stderr, "usage: %s [--reps N] [--rows 1,8,32] [--gather-us 8] [--check]\n", argv[0]); return 2; }
    }
    if (reps < 5 || rows.empty() || !(gather_us >= 0.0 && gather_us <= 1000.0)) {
        std::fprintf(stderr, "bad arguments: --reps at least 5, --rows between 1 and %d, --gather-us 0 to 1000\n", kMaxM);
        return 2;
    }
    int devices = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::fprintf(stderr, "no CUDA device\n"); return 2; }
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, %d SMs, %.0f MiB L2, %zu KiB of shared memory per SM\n", prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / 1048576.0, prop.sharedMemPerMultiprocessor / 1024);
    show_kernels(prop.multiProcessorCount);

    size_t bad = 0;
    std::vector<Row> tp3, tp4, rank2, early3, early4;
    for (const int width : {kTp3, kTp4}) {
        Bench b(width);
        if (!check_is_sharp(b)) { std::printf("[FAIL] width %d: the comparison does not see other weights\n", width); return 1; }
        size_t diffs = 0;
        for (const int m : rows) diffs += check_bits(b, m);
        if (diffs == 0) std::printf("%s[PASS] width %d: 0 bits differ from the old grid at all row counts, with and without PDL\n", width == kTp3 ? "\n" : "", width);
        size_t rank2_diffs = 0;
        if (width == kTp3) {
            for (const int m : rows) rank2_diffs += check_rank2(b, m);
            if (rank2_diffs == 0) std::printf("[PASS] rank 2 routes: router alone, shared expert alone and the CSR from the packet have 0 bits of difference\n");
        }
        bad += diffs + rank2_diffs;
        if (!check_only && diffs == 0) bad += time_width(b, rows, reps, width == kTp3 ? tp3 : tp4, width == kTp3 ? early3 : early4);
        if (!check_only && width == kTp3 && rank2_diffs == 0) bad += time_rank2(b, rows, reps, gather_us, rank2);
    }
    if (bad != 0) { std::printf("[FAIL] %zu bits differ\n", bad); return 1; }
    if (check_only) return 0;

    std::printf("\n[PASS] 0 bits differ, also after the graph replays. At width 576 the switch must show only noise.\n");
    const auto has_rows = [&](int lo, int hi) { return std::any_of(rows.begin(), rows.end(), [&](int m) { return m >= lo && m <= hi; }); };
    if (has_rows(1, 16)) verdict(tp3, 1, 16, "DS41_TP3_ROUTER_ONE_WAVE bit 1 (five per SM, 1-16 rows, default on)");
    if (has_rows(17, 32)) verdict(tp3, 17, 32, "DS41_TP3_ROUTER_ONE_WAVE bit 2 (16-column tiles, 17-32 rows, default on)");
    if (has_rows(17, 32)) {
        verdict(early4, 17, 32, "DS41_ROUTER_SHARED_M32_PDL at width 576 (four ranks, 17-32 rows, default off)");
        verdict(early3, 17, 32, "DS41_ROUTER_SHARED_M32_PDL at width 768 (three ranks, 17-32 rows, default off)");
    }
    for (const auto& [value, lo, hi] : {std::array<int, 3>{1, 1, rr::kRouterRows}, {2, rr::kRouterRows + 1, rr::kRouterMaxRows}}) {
        if (!has_rows(lo, hi)) continue;
        std::string stop;
        for (const Row& r : rank2) if (r.m >= lo && r.m <= hi && r.saved < kRank2GateUs) stop += (stop.empty() ? "" : ",") + std::to_string(r.m);
        std::printf("DS41_TP3_ROUTER_RANK2=%d, rows %d-%d: %s. The gate is %.0f us per layer saved on ranks 0 and 1; rows below it: %s\n", value, lo, hi,
                    stop.empty() ? "GO, try it on three nodes" : "STOP at some rows", kRank2GateUs, stop.empty() ? "none" : stop.c_str());
    }
    return 0;
}
