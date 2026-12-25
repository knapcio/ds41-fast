// make test-dspark-mk-l2-gpu on one GB10. The Markov rollout of the draft tokens over the vocabulary of one node reads
// a table of 33 MB once per token. DS41_DSPARK_MK_L2_KEEP_MIB keeps a part of it in L2 from one token to the next.
//
// Must hold (exit 1): every partial and packed result has the same bytes for any size kept, with one and two histories,
// at three temperatures. Then the time of 1 to 5 tokens for a few sizes, starting with a cold L2.
// Synthetic weights, no model pack.
#include "ds41_dspark_fast_body.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace ds41;

#define CUDA(...) do { const cudaError_t ec = (__VA_ARGS__); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #__VA_ARGS__, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int kFlushU4 = 4 << 20; // 64 MiB

__global__ void flush_l2_kernel(uint4* buf) { // the L2 then holds clean lines of something else
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) {
        const uint4 v = buf[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0x12345678u && acc.y == 0x9ABCDEF0u) buf[0] = acc; // never
}

template <class T> T* dev(size_t n) { T* p = nullptr; CUDA(cudaMalloc(&p, n * sizeof(T))); CUDA(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* put(const std::vector<T>& v) { T* p = dev<T>(v.size()); CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

std::mt19937_64 g_rng(20261225);
std::vector<uint8_t> bytes(size_t n, uint8_t mask) {
    std::vector<uint8_t> v((n + 7) & ~size_t(7));
    uint64_t m = 0; std::memset(&m, mask, 8);
    for (size_t i = 0; i < v.size(); i += 8) { const uint64_t r = g_rng() & m; std::memcpy(v.data() + i, &r, 8); }
    v.resize(n);
    return v;
}
struct Fixture {
    cudaStream_t s = nullptr; cudaEvent_t t0 = nullptr, t1 = nullptr; int sms = 48;
    uint4* flush = dev<uint4>(kFlushU4);
    Fixture() {
        CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&t0, &t1}) CUDA(cudaEventCreate(e));
        cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p, 0)); sms = p.multiProcessorCount;
    }
    template <class Fn> double us(Fn&& fn, int reps) { // median, cold L2
        std::vector<double> v;
        for (int r = 0; r < reps; ++r) {
            flush_l2_kernel<<<sms * 4, 256, 0, s>>>(flush);
            CUDA(cudaEventRecord(t0, s)); fn(); CUDA(cudaEventRecord(t1, s)); CUDA(cudaStreamSynchronize(s));
            float ms = 0; CUDA(cudaEventElapsedTime(&ms, t0, t1)); v.push_back(ms * 1e3);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};

constexpr int V = 129280, D = 256, EmbRows = 4096, MaxK = 5, CTAS = 64;
using Cand = gumbel_top8::RankTop12LseCand;
__global__ void next_token_kernel(const Cand* top, int32_t* prev, int n) { // stands in for the sampling kernel
    const int b = threadIdx.x;
    if (b < 2) prev[b] = top[b < n ? b : 0].id[b < n ? 0 : 1] % EmbRows;
}

struct Rollout {
    float *base, *scale, *temps = dev<float>(2); __nv_bfloat16 *embed, *head = dev<__nv_bfloat16>(D);
    int8_t* table; int32_t* prev = dev<int32_t>(2);
    Cand *part = dev<Cand>(MaxK * 2 * CTAS), *top = dev<Cand>(MaxK * 2);
    Rollout() {
        std::normal_distribution<float> nd;
        std::vector<float> b(size_t(MaxK) * V), sc(V);
        for (auto& v : b) v = 2.5f * nd(g_rng);
        for (auto& v : sc) v = 0.002f * (1.0f + 0.2f * nd(g_rng));
        std::vector<__nv_bfloat16> e(size_t(EmbRows) * D); for (auto& v : e) v = __float2bfloat16(nd(g_rng));
        base = put(b); scale = put(sc); embed = put(e);
        table = reinterpret_cast<int8_t*>(put(bytes(size_t(V) * D, 0xFFu)));
    }
    void run(int K, bool paired, int keep_mib, int ctas, cudaStream_t s) {
        const int keep = dspark_p17f::mk_keep_rows(V, D, ctas, keep_mib);
        const int k_local = gumbel_top8::asym_rank_k_local(0, 1);
        for (int j = 0; j < K; ++j) {
            const int n = paired && j > 0 ? 2 : 1;
            dspark_p17f::launch_dspark_markov_asym_p17f_part(
                base, prev, embed, EmbRows, head, 1, temps, part + j * 2 * CTAS, n, K, j, V, 0, D, ctas, k_local, s,
                nullptr, 1.0f, 1.0f, n == 2 ? 0 : -1, -1, nullptr, nullptr, nullptr, nullptr, table, scale, nullptr,
                nullptr, nullptr, 0, keep);
            dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(part + j * 2 * CTAS, top + j * 2, n, ctas, 0, k_local, s);
            next_token_kernel<<<1, 32, 0, s>>>(top + j * 2, prev, n);
        }
        CUDA(cudaGetLastError());
    }
    void start(float temp, int token) {
        const float t[2] = {temp, temp}; const int32_t p[2] = {token, token};
        CUDA(cudaMemcpy(temps, t, 8, cudaMemcpyHostToDevice)); CUDA(cudaMemcpy(prev, p, 8, cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize()); // the rollout runs on a stream that does not wait for the default one
    }
};

int rollout(Fixture& f, int reps) {
    Rollout r; const int ctas = std::min(64, f.sms);
    const size_t n_part = MaxK * 2 * CTAS * sizeof(Cand), n_top = MaxK * 2 * sizeof(Cand);
    int bad = 0, n = 0;
    std::vector<uint8_t> p0(n_part), p1(n_part), t0(n_top), t1(n_top);
    const auto go = [&](bool paired, float temp, int tok, int keep, std::vector<uint8_t>& p, std::vector<uint8_t>& t) {
        CUDA(cudaMemset(r.part, 0x5A, n_part)); CUDA(cudaMemset(r.top, 0x5A, n_top));
        r.start(temp, tok); r.run(MaxK, paired, keep, ctas, f.s); CUDA(cudaStreamSynchronize(f.s));
        CUDA(cudaMemcpy(p.data(), r.part, n_part, cudaMemcpyDeviceToHost)); CUDA(cudaMemcpy(t.data(), r.top, n_top, cudaMemcpyDeviceToHost));
    };
    // 0 against 0 comes first: a difference there is not the switch but a race.
    for (int round = 0; round < 40; ++round)
        for (bool paired : {false, true}) for (float temp : {0.0f, 0.6f, 1.0f}) for (int tok : {1, 777, 4000}) {
            go(paired, temp, tok + round, 0, p0, t0);
            for (int keep : {0, 1, 12, 20, 40}) {
                go(paired, temp, tok + round, keep, p1, t1); ++n;
                if (p0 == p1 && t0 == t1) continue;
                size_t k = 0; while (k < n_part && p0[k] == p1[k]) ++k;
                std::printf("FAIL rollout keep %d MiB paired %d temp %.1f token %d, first partial result %zu\n", keep, paired, temp, tok + round, k / sizeof(Cand));
                ++bad;
            }
        }
    std::printf("%s rollout, %d comparisons\n", bad ? "FAIL" : "PASS", n);
    std::printf("rollout, us, cold L2, median of %d\n K paired  keep: all", reps);
    const int sizes[] = {0, 8, 12, 14, 16, 18, 20, 22, 0};
    for (int k : sizes) if (k) std::printf(" %7d", k);
    std::printf(" all again\n");
    for (int K = 1; K <= MaxK; ++K) for (bool paired : {false, true}) {
        std::printf("%2d %6d       ", K, paired);
        for (int keep : sizes) {
            r.start(0.6f, 777);
            std::printf(" %7.1f", f.us([&] { r.run(K, paired, keep, ctas, f.s); }, reps));
        }
        std::printf("\n");
    }
    return bad;
}
} // namespace

int main(int argc, char** argv) {
    Fixture f;
    return rollout(f, argc > 1 ? std::atoi(argv[1]) : 31) ? 1 : 0;
}
