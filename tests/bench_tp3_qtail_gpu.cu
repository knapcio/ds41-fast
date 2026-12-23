// tests/bench_tp3_qtail_gpu.cu: what does DS41_TP3_QTAIL_HEADS save per layer?
//
// Ranks 0 and 1 of three compute 24 query heads, rank 2 computes 16. With x heads moved, ranks 0 and 1
// compute 24 - x and rank 2 first computes x for each of them. Per row count this prints, as medians in us:
//
//   24, 22, 20, 18   `wq_b` + RoPE of rank 0 with that many heads, written into rows of 12288 values
//   saved            24 heads minus 24 - x
//   tails            the two foreign slices of rank 2, for the x that `auto` takes
//   lead             the 24 - x heads minus `tails`: what is left for the copy to the send slot and the wire.
//                    If it is negative, ranks 0 and 1 wait for rank 2 that much longer
//   rank 2           both slices and its own 16 heads
//
// Two states of the L2: `cold`, and `prefetched`, where the bytes that the two wait windows of the engine ask
// for at 4 to 8 rows (8 MiB at the head of the reads, 6 MiB at the tail) have been read ahead in full. A real
// step is between the two. The ring op itself needs three nodes and is not in here.
//
// First it checks the bits: the pieces must add up to the output of one launch. Exit 0: bits equal, and the last
// line says whether 6 rows save the 8 us per layer that the switch is worth (PASS or STOP), in both states.
// Exit 1: bits differ. Exit 2: no GPU or bad arguments.
//
// Usage: make bench-tp3-qtail-gpu QTAIL_ARGS="--reps 200 --rows 2,6,12,16,32 [--check]"
#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_l2pf_windows.hpp"
#include "ds41_tp3_rank2.hpp"
#include "ds41_tp_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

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
namespace r2 = ds41::tp3_rank2;
using BF = __nv_bfloat16;

constexpr int kK      = kQLoraRank;
constexpr int kRows   = kNumHeads * kHeadDim; // the whole matrix, 42 MB
constexpr int kMaxM   = r2::kQtailMaxM;
constexpr int kCopies = 6; // weights to rotate through, so that every pass misses L2
constexpr int kCols0  = tp::attn_shard(0, 3).q_rows;
constexpr double kGateUs = 8.0; // per layer at 6 rows

uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

// Finite E4M3 values with exponents 4..7 and UE8M0 scales 2^-7..2^-4.
__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, bool scales) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) * 0x9e3779b9u + seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        p[i] = scales ? static_cast<uint8_t>(120u + (x & 3u))
                      : static_cast<uint8_t>((x & 0x80u) | ((4u + ((x >> 8) & 3u)) << 3) | (x & 7u));
    }
}

__global__ void hold_kernel(unsigned long long ns) {
    unsigned long long t0 = 0ull, now = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < t0 + ns);
}

// Loads, not hints: a hint may be dropped.
__global__ void read_kernel(const uint4* p, size_t n, uint32_t* sink) {
    uint32_t x = 0u;
    for (size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x); i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) x ^= __ldcg(p + i).x;
    if (x == 0x12345678u) *sink = x;
}

template <class T> struct Buf {
    T* p = nullptr;
    explicit Buf(size_t n) { CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { (void)cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

struct Bench {
    std::vector<std::unique_ptr<Buf<uint8_t>>> w, ws;
    Buf<uint8_t> a{static_cast<size_t>(kMaxM) * kK}, sa{static_cast<size_t>(kMaxM) * kK / 32};
    Buf<int32_t> pos{kMaxM};
    Buf<float> freq{32};
    Buf<BF> q{static_cast<size_t>(kMaxM) * kCols0}, stage{r2::kQtailStageElems};
    Buf<uint32_t> sink{1};
    cudaStream_t s{};
    cudaEvent_t t0{}, t1{};
    int next_copy = 0;

    Bench() {
        CHECK_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&t0, &t1}) CHECK_CUDA(cudaEventCreate(e));
        const size_t n = static_cast<size_t>(kRows) * kK;
        for (int c = 0; c < kCopies; ++c) {
            w.push_back(std::make_unique<Buf<uint8_t>>(n));
            ws.push_back(std::make_unique<Buf<uint8_t>>(n / 1024));
            fill(w.back()->p, n, 100u + static_cast<uint32_t>(c), false);
            fill(ws.back()->p, n / 1024, 200u + static_cast<uint32_t>(c), true);
        }
        fill(a.p, static_cast<size_t>(kMaxM) * kK, 300u, false);
        fill(sa.p, static_cast<size_t>(kMaxM) * kK / 32, 400u, true);
        std::vector<int32_t> p(kMaxM);
        std::vector<float> f(32);
        for (int m = 0; m < kMaxM; ++m) p[static_cast<size_t>(m)] = 4096 + m;
        for (int j = 0; j < 32; ++j) f[static_cast<size_t>(j)] = std::pow(10000.0f, -2.0f * static_cast<float>(j) / 64.0f);
        CHECK_CUDA(cudaMemcpy(pos.p, p.data(), p.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(freq.p, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaStreamSynchronize(s));
    }
    ~Bench() {
        for (cudaEvent_t e : {t0, t1}) (void)cudaEventDestroy(e);
        (void)cudaStreamDestroy(s);
    }

    void fill(uint8_t* p, size_t n, uint32_t seed, bool scales) {
        fill_kernel<<<256, 256, 0, s>>>(p, n, mix(seed), scales);
        CHECK_CUDA(cudaGetLastError());
    }
    void heads(int c, const tp::Range& rows, int M, BF* out, int stride) {
        CHECK_CUDA(decode_fused::launch_wq_b_rope_p12(a.p, sa.p, w[c]->p, ws[c]->p, out, M, static_cast<int>(rows.size()), kK,
                                                      static_cast<int>(rows.begin()), pos.p, freq.p, s, -1,
                                                      decode_fused::dense_load_mode(), m32_fast::mask(), stride));
    }
    void tails(int c, int x, int M) {
        for (int o = 0; o < 2; ++o) heads(c, r2::qtail_foreign_rows(o, x), M, stage.p + static_cast<size_t>(o) * M * x * kHeadDim, 0);
    }
    void read_ahead(int c, const tp::Range& rows, size_t cap, bool tail) {
        const size_t all = static_cast<size_t>(rows.size()) * kK, n = std::min(all, cap / kK * kK);
        if (n == 0u) return;
        const uint8_t* p = w[c]->p + static_cast<size_t>(rows.begin()) * kK + (tail ? all - n : 0u);
        read_kernel<<<96, 256, 0, s>>>(reinterpret_cast<const uint4*>(p), n / 16, sink.p);
        CHECK_CUDA(cudaGetLastError());
    }
    // What the engine asks for in the MoE wait of the layer before and in the QKV wait (25_attention.cuh, 26_moe.cuh).
    void read_ahead_like_engine(int c, int rank, int x) {
        const auto reads = r2::qtail_reads(rank, x);
        if (rank == 2 && x > 0) read_ahead(c, reads.rest, l2pf_windows::kW1TailBytes, false);
        else read_ahead(c, r2::qtail_own_rows(rank, x), l2pf_windows::kW1TailBytes, true);
        read_ahead(c, x > 0 ? reads.first : r2::qtail_own_rows(rank, 0), l2pf_windows::kSpanCapBytes, false);
    }

    // Time of what `body` queues behind `prepare`. The stream is held until all of it is queued.
    template <class P, class F> double time_us(P&& prepare, F&& body) {
        hold_kernel<<<1, 1, 0, s>>>(120000ull);
        CHECK_CUDA(cudaGetLastError());
        prepare();
        CHECK_CUDA(cudaEventRecord(t0, s));
        body();
        CHECK_CUDA(cudaEventRecord(t1, s));
        CHECK_CUDA(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
        return static_cast<double>(ms) * 1000.0;
    }
    int copy() { return next_copy = (next_copy + 1) % kCopies; }
};

template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Values that differ between one launch per rank and the pieces: 24 - x heads in place, x heads of rank 2.
size_t count_bit_diffs(Bench& b, int M, int x, int wrong_rows = 0) {
    size_t bad = 0;
    for (int o = 0; o < 2; ++o) {
        const size_t n = static_cast<size_t>(M) * kCols0, tail = static_cast<size_t>(x) * kHeadDim;
        b.heads(0, tp::wq_b_rows(o, 3), M, b.q.p, 0);
        CHECK_CUDA(cudaStreamSynchronize(b.s));
        const auto want = host(b.q.p, n);
        CHECK_CUDA(cudaMemsetAsync(b.q.p, 0x7F, n * sizeof(BF), b.s));
        b.heads(0, r2::qtail_own_rows(o, x), M, b.q.p, kCols0);
        auto rows = r2::qtail_foreign_rows(o, x);
        rows.first -= wrong_rows;
        rows.last -= wrong_rows;
        b.heads(0, rows, M, b.stage.p, 0);
        CHECK_CUDA(cudaStreamSynchronize(b.s));
        auto got = host(b.q.p, n);
        const auto part = host(b.stage.p, static_cast<size_t>(M) * tail);
        for (int m = 0; m < M; ++m) {
            for (size_t i = 0; i < tail; ++i) {
                uint16_t u;
                BF& slot = got[static_cast<size_t>(m) * kCols0 + kCols0 - tail + i];
                std::memcpy(&u, &slot, 2);
                bad += u != 0x7F7Fu; // the own heads must not reach into the tail
                slot = part[static_cast<size_t>(m) * tail + i];
            }
        }
        for (size_t i = 0; i < n; ++i) bad += std::memcmp(&got[i], &want[i], sizeof(BF)) != 0;
    }
    return bad;
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
    return v[v.size() / 2];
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
    int reps = 200;
    bool check_only = false;
    std::vector<int> rows = {2, 4, 6, 8, 12, 16, 32};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) check_only = true;
        else if (i + 1 < argc && std::strcmp(argv[i], "--reps") == 0) reps = std::atoi(argv[++i]);
        else if (i + 1 < argc && std::strcmp(argv[i], "--rows") == 0) rows = parse_rows(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--reps N] [--rows 2,6,16] [--check]\n", argv[0]); return 2; }
    }
    if (reps < 5 || rows.empty()) {
        std::fprintf(stderr, "bad arguments: --reps at least 5, --rows between 1 and %d\n", kMaxM);
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }

    Bench b;
    for (const int M : {1, 2, 5, 6, 8, 9, 12, 13, 16, 17, 32}) {
        for (const int x : {2, 4, 6}) {
            const size_t bad = count_bit_diffs(b, M, x);
            if (bad != 0u) { std::printf("[FAIL] %d rows, %d heads moved: %zu values differ\n", M, x, bad); return 1; }
        }
    }
    if (count_bit_diffs(b, 6, 6, 32) == 0u) { std::printf("[FAIL] a slice shifted by 32 rows was not noticed\n"); return 1; }
    std::printf("[PASS] 22 + 2, 20 + 4 and 18 + 6 heads equal one launch of 24, bit for bit\n");
    if (check_only) return 0;

    const auto policy = r2::parse_qtail("auto");
    double gate[2] = {-1.0, -1.0};
    for (const bool prefetched : {false, true}) {
        std::printf("\n%s, %d repetitions, medians in us\n", prefetched ? "prefetched" : "cold L2", reps);
        std::printf("%4s %7s %7s %7s %7s | %3s %7s %7s %7s | %7s %7s\n", "rows", "24", "22", "20", "18", "x", "saved", "tails", "lead",
                    "rank 2", "16 only");
        for (const int M : rows) {
            const int x = policy.heads(M) > 0 ? policy.heads(M) : 6;
            constexpr int kArms = 7; // 0..3: 24, 22, 20, 18 heads. 4: tails. 5: tails and 16 heads. 6: 16 heads
            std::vector<double> t[kArms];
            for (int i = -5; i < reps; ++i) { // the first five are warm-up
                for (int k = 0; k < kArms; ++k) {
                    const int arm = (k + i + 5) % kArms, c = b.copy(), moved = arm < 4 ? 2 * arm : (arm == 6 ? 0 : x);
                    const double us = b.time_us(
                        [&] { if (prefetched) b.read_ahead_like_engine(c, arm < 4 ? 0 : 2, moved); },
                        [&] {
                            if (arm < 4) { b.heads(c, r2::qtail_own_rows(0, moved), M, b.q.p, kCols0); return; }
                            if (arm != 6) b.tails(c, x, M);
                            if (arm != 4) b.heads(c, r2::qtail_own_rows(2, x), M, b.q.p, 0);
                        });
                    if (i >= 0) t[arm].push_back(us);
                }
            }
            double v[kArms];
            for (int k = 0; k < kArms; ++k) v[k] = median(t[k]);
            const double less = v[x / 2], saved = v[0] - less;
            std::printf("%4d %7.1f %7.1f %7.1f %7.1f | %3d %7.1f %7.1f %7.1f | %7.1f %7.1f\n", M, v[0], v[1], v[2], v[3], x, saved, v[4],
                        less - v[4], v[5], v[6]);
            if (M == 6) gate[prefetched ? 1 : 0] = saved;
        }
    }
    if (gate[0] < 0.0 && gate[1] < 0.0 && std::find(rows.begin(), rows.end(), 6) == rows.end()) {
        std::printf("\nno verdict: --rows has no 6\n");
        return 0;
    }
    for (int k = 0; k < 2; ++k) {
        std::printf("%s%s: 6 rows save %.1f us per layer %s, the gate is %.0f\n", k == 0 ? "\n" : "", gate[k] >= kGateUs ? "PASS" : "STOP",
                    gate[k], k == 0 ? "with a cold L2" : "prefetched", kGateUs);
    }
    return 0;
}
