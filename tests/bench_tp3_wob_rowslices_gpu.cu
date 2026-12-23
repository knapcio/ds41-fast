// tests/bench_tp3_wob_rowslices_gpu.cu: is it faster to cut `wo_b` by rows on three ranks?
//
// Today ranks 0 and 1 multiply their 3,072 columns of `wo_b` for all 5,120 output rows, and the three
// partial results are summed over the network. The idea under test: the ranks exchange the quantised
// `wo_a` outputs first, then every rank computes only its third of the rows, for the columns of ranks 0
// and 1 (rank 2 sends its partial, which it has early). That reads a third less, but adds one network wait.
//
//   today     p0 for 5120 rows
//   serial    wait, p0 and p1 for 1728 rows, (p0 + p1) + p2 to BF16
//   overlap   the same, but the own slice p0 runs during the wait
//
// The network wait is a spinning kernel (--wait-us, default 7). The final sum counts against the new
// arms and has no counterpart in `today`. All arms use the production launcher, fresh weights (cold L2)
// and alternate within every repetition.
//
// First it checks the bits: the row slices must equal the rows of the full partials, and the BF16 sums
// must be the same. Exit 0: bits equal, and the last line says which row counts reach the gate of 10 us per
// layer (PASS: all, STOP: none). Exit 1: bits differ. Exit 2: no GPU or bad arguments.
//
// Usage: make bench-tp3-wob-rowslices-gpu WOB_ROWS_ARGS="--wait-us 7 --reps 200 --rows 1,5,8"
#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_tp_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

constexpr int kH      = kHiddenSize;            // 5120 output rows
constexpr int kStride = kOGroups * kOLoraRank;  // 8192 columns: every rank holds the whole matrix
constexpr int kMaxM   = 16;
constexpr int kCopies = 6;         // weights to rotate through, 42 MB each, so that every pass misses L2
constexpr double kGateUs   = 10.0; // per layer, for the idea to be worth a three-node build
constexpr double kZ2bBytes = 0.89; // the compressed production `wo_b` reads about this share of the bytes

constexpr tp::AttnShard kRank[3] = {tp::attn_shard(0, 3), tp::attn_shard(1, 3), tp::attn_shard(2, 3)};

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

// Stands in for a network round: one thread waits, the rest of the GPU is free.
__global__ void wait_kernel(unsigned long long ns) {
    unsigned long long t0 = 0ull, now = 0ull;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < t0 + ns);
}

// out = BF16((p0 + p1) + p2), one rounding, as the BF16 all-gather of the all-reduce does.
__global__ void sum_kernel(const float* __restrict__ p0, const float* __restrict__ p1, const float* __restrict__ p2,
                           __nv_bfloat16* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = __float2bfloat16(__fadd_rn(__fadd_rn(p0[i], p1[i]), p2[i]));
}

template <class T> struct Buf {
    T* p = nullptr;
    explicit Buf(size_t n) { CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { (void)cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

struct Bench {
    std::vector<Buf<uint8_t>*> w, ws;        // [kH, kStride] and scales
    Buf<uint8_t> mid[3], mid_sc[3];          // quantised `wo_a` output of each rank, [M, o_mid]
    Buf<float> part[3];                      // full partials, [M, kH]
    Buf<float> slice[3];                     // row slices, [M, third]
    Buf<__nv_bfloat16> out;
    cudaStream_t s0{}, s1{};
    cudaEvent_t t0{}, t1{}, waited{};
    int next_copy = 0;

    Bench()
        : mid{Buf<uint8_t>(kMaxM * kRank[0].o_mid), Buf<uint8_t>(kMaxM * kRank[1].o_mid), Buf<uint8_t>(kMaxM * kRank[2].o_mid)},
          mid_sc{Buf<uint8_t>(kMaxM * kRank[0].o_mid / 32), Buf<uint8_t>(kMaxM * kRank[1].o_mid / 32), Buf<uint8_t>(kMaxM * kRank[2].o_mid / 32)},
          part{Buf<float>(kMaxM * kH), Buf<float>(kMaxM * kH), Buf<float>(kMaxM * kH)},
          slice{Buf<float>(kMaxM * kH), Buf<float>(kMaxM * kH), Buf<float>(kMaxM * kH)}, out(kMaxM * kH) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&t0, &t1}) CHECK_CUDA(cudaEventCreate(e));
        CHECK_CUDA(cudaEventCreateWithFlags(&waited, cudaEventDisableTiming));
        const size_t n = static_cast<size_t>(kH) * kStride;
        for (int c = 0; c < kCopies; ++c) {
            w.push_back(new Buf<uint8_t>(n));
            ws.push_back(new Buf<uint8_t>(n / 32));
            fill(w[c]->p, n, 100u + c, false);
            fill(ws[c]->p, n / 32, 200u + c, true);
        }
        for (int r = 0; r < 3; ++r) {
            fill(mid[r].p, kMaxM * kRank[r].o_mid, 300u + r, false);
            fill(mid_sc[r].p, kMaxM * kRank[r].o_mid / 32, 400u + r, true);
            CHECK_CUDA(cudaMemset(part[r].p, 0, kMaxM * kH * sizeof(float)));
        }
        CHECK_CUDA(cudaStreamSynchronize(s0));
    }
    ~Bench() {
        for (auto* b : w) delete b;
        for (auto* b : ws) delete b;
        for (cudaEvent_t e : {t0, t1, waited}) (void)cudaEventDestroy(e);
        (void)cudaStreamDestroy(s0);
        (void)cudaStreamDestroy(s1);
    }

    void fill(uint8_t* p, size_t n, uint32_t seed, bool scales) {
        fill_kernel<<<256, 256, 0, s0>>>(p, n, mix(seed), scales);
        CHECK_CUDA(cudaGetLastError());
    }

    // `wo_b` columns of rank `r` for the output rows `rows`, with the production launcher. The weights are
    // stored in 32-row tiles of scales, so a slice that starts on a multiple of 32 is only another pointer.
    void partial(int copy, int r, tp::Range rows, int M, float* dst) {
        const size_t first = static_cast<size_t>(rows.begin());
        CHECK_CUDA(decode_fused::launch_wo_b_p12(
            mid[r].p, mid_sc[r].p, w[copy]->p + first * kStride, ws[copy]->p + first / 32 * (kStride / 32), dst,
            M, static_cast<int>(rows.size()), kRank[r].o_mid, kRank[r].o_mid_first, kStride, s0));
    }
    void sum(int M, int rows, const float* p2) {
        const int n = M * rows;
        sum_kernel<<<(n + 255) / 256, 256, 0, s0>>>(slice[0].p, slice[1].p, p2, out.p, n);
        CHECK_CUDA(cudaGetLastError());
    }
    void wait(cudaStream_t s, double us) {
        wait_kernel<<<1, 1, 0, s>>>(static_cast<unsigned long long>(us * 1000.0));
        CHECK_CUDA(cudaGetLastError());
    }

    // Time of what `body` queues. The stream is held until all of it is queued.
    template <class F> double time_us(F&& body) {
        wait(s0, 120.0);
        CHECK_CUDA(cudaEventRecord(t0, s0));
        body();
        CHECK_CUDA(cudaEventRecord(t1, s0));
        CHECK_CUDA(cudaEventSynchronize(t1));
        CHECK_CUDA(cudaStreamSynchronize(s1));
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
template <class T> bool same(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

// Number of values whose bits differ between the row slices and the full partials, all three thirds.
size_t count_bit_diffs(Bench& b, int M) {
    const tp::Range all{0, kH};
    for (int r = 0; r < 3; ++r) b.partial(0, r, all, M, b.part[r].p);
    CHECK_CUDA(cudaStreamSynchronize(b.s0));
    std::vector<float> full[3];
    for (int r = 0; r < 3; ++r) full[r] = host(b.part[r].p, static_cast<size_t>(M) * kH);

    size_t bad = 0;
    for (int owner = 0; owner < 3; ++owner) {
        const tp::Range t = tp::hidden_range(owner, 3);
        const int rows = static_cast<int>(t.size()), at = static_cast<int>(t.begin());
        for (int r = 0; r < 3; ++r) b.partial(0, r, t, M, b.slice[r].p);
        b.sum(M, rows, b.slice[2].p);
        CHECK_CUDA(cudaStreamSynchronize(b.s0));
        const auto got = host(b.out.p, static_cast<size_t>(M) * rows);
        for (int r = 0; r < 3; ++r) {
            const auto part = host(b.slice[r].p, static_cast<size_t>(M) * rows);
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < rows; ++i) bad += !same(part[m * rows + i], full[r][m * kH + at + i]);
        }
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < rows; ++i) {
                const size_t j = static_cast<size_t>(m) * kH + at + i;
                const float s = (full[0][j] + full[1][j]) + full[2][j];
                bad += !same(got[m * rows + i], __float2bfloat16(s));
            }
        }
    }
    return bad;
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

std::vector<int> parse_rows(const char* s) {
    std::vector<int> out;
    for (const char* p = s; *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p || v < 1 || v > kMaxM) return {};
        out.push_back(static_cast<int>(v));
        p = (*end == ',') ? end + 1 : end;
        if (*end != ',' && *end != '\0') return {};
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    double wait_us = 7.0;
    int reps = 200;
    std::vector<int> rows = {1, 2, 4, 5, 6, 8, 12, 16};
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (more && std::strcmp(argv[i], "--wait-us") == 0) wait_us = std::atof(argv[++i]);
        else if (more && std::strcmp(argv[i], "--reps") == 0) reps = std::atoi(argv[++i]);
        else if (more && std::strcmp(argv[i], "--rows") == 0) rows = parse_rows(argv[++i]);
        else { std::fprintf(stderr, "usage: %s [--wait-us US] [--reps N] [--rows 1,5,8]\n", argv[0]); return 2; }
    }
    if (!(wait_us >= 0.0 && wait_us <= 1000.0) || reps < 5 || rows.empty()) {
        std::fprintf(stderr, "bad arguments: --wait-us 0..1000, --reps at least 5, --rows between 1 and %d\n", kMaxM);
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "no CUDA device\n");
        return 2;
    }

    Bench b;
    for (const int M : {1, 5, 8, 16}) {
        const size_t bad = count_bit_diffs(b, M);
        if (bad != 0u) { std::printf("[FAIL] M=%d: %zu values differ\n", M, bad); return 1; }
    }
    // The comparison must see rows that are off by one tile.
    {
        const tp::Range t = tp::hidden_range(1, 3);
        b.partial(0, 0, {0, kH}, 1, b.part[0].p);
        b.partial(0, 0, {t.begin() - 32, t.end() - 32}, 1, b.slice[0].p);
        CHECK_CUDA(cudaStreamSynchronize(b.s0));
        const auto full = host(b.part[0].p, kH), off = host(b.slice[0].p, static_cast<size_t>(t.size()));
        size_t diff = 0;
        for (size_t i = 0; i < off.size(); ++i) diff += !same(off[i], full[static_cast<size_t>(t.begin()) + i]);
        if (diff == 0u) { std::printf("[FAIL] a slice shifted by 32 rows was not noticed\n"); return 1; }
    }
    std::printf("[PASS] row slices 1728/1696/1696 equal the full partials and their BF16 sums, M = 1, 5, 8, 16\n");

    const tp::Range all{0, kH}, own = tp::hidden_range(0, 3), third2 = tp::hidden_range(2, 3);
    const int own_rows = static_cast<int>(own.size());
    std::printf("weights read by rank 0: today %.1f MB, row slices %.1f MB. Simulated wait %.1f us, %d repetitions, medians in us\n",
                kH * static_cast<double>(kRank[0].o_mid) / 1e6, own_rows * static_cast<double>(kRank[0].o_mid + kRank[1].o_mid) / 1e6,
                wait_us, reps);
    std::printf("%4s %9s %9s %9s | %9s %9s %12s | %11s\n", "rows", "today", "serial", "overlap", "saved", "saved", "saved if", "rank 2");
    std::printf("%4s %9s %9s %9s | %9s %9s %12s | %11s\n", "", "", "", "", "serial", "overlap", "compressed", "p2, slices");

    std::string reached;
    size_t num_reached = 0;
    for (const int M : rows) {
        std::vector<double> today, serial, overlap, r2_own, r2_rest;
        for (int i = -5; i < reps; ++i) { // the first five are warm-up
            double t[5];
            for (int k = 0; k < 5; ++k) {
                const int arm = (k + i + 5) % 5, c = b.copy();
                t[arm] = b.time_us([&] {
                    if (arm == 0) { b.partial(c, 0, all, M, b.part[0].p); return; }
                    if (arm == 3) { b.partial(c, 2, all, M, b.part[2].p); return; }
                    if (arm == 1) b.wait(b.s0, wait_us);
                    if (arm == 2) {
                        CHECK_CUDA(cudaStreamWaitEvent(b.s1, b.t0, 0));
                        b.wait(b.s1, wait_us);
                        CHECK_CUDA(cudaEventRecord(b.waited, b.s1));
                    }
                    const tp::Range mine = arm == 4 ? third2 : own;
                    b.partial(c, 0, mine, M, b.slice[0].p);
                    if (arm == 2) CHECK_CUDA(cudaStreamWaitEvent(b.s0, b.waited, 0));
                    b.partial(c, 1, mine, M, b.slice[1].p);
                    b.sum(M, static_cast<int>(mine.size()), b.part[2].p);
                });
            }
            if (i < 0) continue;
            today.push_back(t[0]); serial.push_back(t[1]); overlap.push_back(t[2]); r2_own.push_back(t[3]); r2_rest.push_back(t[4]);
        }
        const double a = median(today), s = median(serial), o = median(overlap), best = std::min(s, o);
        std::printf("%4d %9.1f %9.1f %9.1f | %9.1f %9.1f %12.1f | %5.1f %5.1f\n", M, a, s, o, a - s, a - o, a * kZ2bBytes - best,
                    median(r2_own), median(r2_rest));
        if (a - best >= kGateUs) {
            reached += (num_reached++ ? "," : "") + std::to_string(M);
        }
    }
    std::printf("Saved if compressed: the better new arm, uncompressed, against %.2f of `today`. Rank 2 computes p2 while the\n"
                "others still run `wo_a`, only its slices are on the critical path.\n", kZ2bBytes);
    std::printf("%s: at least %.0f us per layer saved at rows %s\n",
                num_reached == rows.size() ? "PASS" : (num_reached ? "PARTLY" : "STOP"), kGateUs, num_reached ? reached.c_str() : "none");
    return 0;
}
