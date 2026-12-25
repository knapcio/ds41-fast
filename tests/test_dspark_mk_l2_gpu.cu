// make test-dspark-mk-l2-gpu on one GB10. The Markov rollout of the draft tokens over the vocabulary of one node reads
// a table of 33 MB once per token. DS41_DSPARK_MK_L2_KEEP_MIB keeps a part of it in L2 from one token to the next.
//
// Must hold (exit 1): with any size kept, all results of a rollout have the same bytes as with 0: the partial result of
// every CTA, the packed candidates and the drafted tokens with their confidences. The rollout is the chain of the
// engine: the same kernels in the same order, each token drafted from the one before. One chat, one chat with one to four
// paired rows, 2 to 20 chats; a seed, position, temperature, top_p and first token per chat; with and without
// DS41_HYBRID_TOPRACE. Some rounds also compare every score of the vocabulary. The inputs go up on the stream of the
// kernels, as in the engine, so nothing else orders them.
// Then the time of 1 to 5 tokens for a few sizes, starting with a cold L2. Synthetic weights, no model pack.
#include "ds41_dspark_fast_body.cuh"
#include "ds41_hybrid_toprace.hpp"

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

cudaStream_t g_s = nullptr; // everything runs on this stream, uploads too
template <class T> T* dev(size_t n) { T* p = nullptr; CUDA(cudaMalloc(&p, n * sizeof(T))); CUDA(cudaMemsetAsync(p, 0, n * sizeof(T), g_s)); return p; }
template <class T> T* put(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    CUDA(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, g_s));
    CUDA(cudaStreamSynchronize(g_s)); // v is about to go
    return p;
}

std::mt19937_64 g_rng(20261225);
std::vector<uint8_t> bytes(size_t n, uint8_t mask) {
    std::vector<uint8_t> v((n + 7) & ~size_t(7));
    uint64_t m = 0; std::memset(&m, mask, 8);
    for (size_t i = 0; i < v.size(); i += 8) { const uint64_t r = g_rng() & m; std::memcpy(v.data() + i, &r, 8); }
    v.resize(n);
    return v;
}
struct Fixture {
    cudaEvent_t t0 = nullptr, t1 = nullptr; int sms = 48;
    uint4* flush = nullptr;
    Fixture() {
        CUDA(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
        flush = dev<uint4>(kFlushU4);
        for (cudaEvent_t* e : {&t0, &t1}) CUDA(cudaEventCreate(e));
        cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p, 0)); sms = p.multiProcessorCount;
    }
    template <class Fn> double us(Fn&& fn, int reps) { // median, cold L2
        std::vector<double> v;
        for (int r = 0; r < reps; ++r) {
            flush_l2_kernel<<<sms * 4, 256, 0, g_s>>>(flush);
            CUDA(cudaEventRecord(t0, g_s)); fn(); CUDA(cudaEventRecord(t1, g_s)); CUDA(cudaStreamSynchronize(g_s));
            float ms = 0; CUDA(cudaEventElapsedTime(&ms, t0, t1)); v.push_back(ms * 1e3);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};

constexpr int V = 129280, D = 256, MaxK = 5, CTAS = 64, MaxB = 20, MaxRows = MaxB * MaxK;
using Cand = gumbel_top8::RankTop12LseCand;
using Out = gumbel_top8::DsparkTop8Out;

struct Inputs { // one entry per chat
    int32_t prev[MaxB]; float temp[MaxB], top_p[MaxB], conf[MaxB]; uint64_t seed[MaxB], pos[MaxB];
};
// rt_dspark_seed_y_kernel of the engine: the second history starts with the runner-up of the first token.
__global__ void seed_y_kernel(const Out* root, Inputs* in) {
    in->prev[1] = root->fork_alt_id >= 0 ? root->fork_alt_id : root->primary_id;
    in->seed[1] = in->seed[0]; in->pos[1] = in->pos[0]; in->temp[1] = in->temp[0]; in->top_p[1] = in->top_p[0];
}

struct Shape { int chats, paired; }; // paired: how many tokens after the first also continue its runner-up
struct Result {
    std::vector<uint8_t> part, top, out, scores;
    bool operator==(const Result& r) const { return part == r.part && top == r.top && out == r.out && scores == r.scores; }
};

struct Rollout {
    static constexpr size_t kPart = size_t(MaxRows) * CTAS * sizeof(Cand), kTop = MaxRows * sizeof(Cand);
    static constexpr size_t kOut = (MaxRows + MaxK) * sizeof(Out), kScores = size_t(MaxRows) * V * sizeof(float);
    float *base, *scale, *scores = dev<float>(kScores / sizeof(float)); __nv_bfloat16 *embed, *head = dev<__nv_bfloat16>(D);
    int8_t* table; Inputs *in = dev<Inputs>(1), *h_in = nullptr;
    Cand *part = dev<Cand>(kPart / sizeof(Cand)), *top = dev<Cand>(MaxRows);
    Out* out = dev<Out>(MaxRows + MaxK);
    int ctas;
    explicit Rollout(int sms) : ctas(std::min(CTAS, sms)) {
        std::normal_distribution<float> nd;
        std::vector<float> b(size_t(MaxRows) * V), sc(V);
        for (auto& v : b) v = 2.5f * nd(g_rng);
        for (auto& v : sc) v = 0.002f * (1.0f + 0.2f * nd(g_rng));
        std::vector<__nv_bfloat16> e(size_t(V) * D); for (auto& v : e) v = __float2bfloat16(nd(g_rng));
        base = put(b); scale = put(sc); embed = put(e);
        table = reinterpret_cast<int8_t*>(put(bytes(size_t(V) * D, 0xFFu)));
        CUDA(cudaMallocHost(&h_in, sizeof(Inputs)));
        std::memset(h_in, 0, sizeof(Inputs));
    }
    void draw() { // the stream is idle here, as before the engine rewrites its host copy
        const float temps[] = {0.0f, 0.3f, 0.6f, 1.0f, 1.0f, 1.3f}, top_ps[] = {1.0f, 0.95f, 0.8f};
        for (int b = 0; b < MaxB; ++b) {
            h_in->prev[b] = int32_t(g_rng() % V); h_in->temp[b] = temps[g_rng() % 6]; h_in->top_p[b] = top_ps[g_rng() % 3];
            h_in->conf[b] = float(g_rng() % 1000) * 1e-3f; h_in->seed[b] = g_rng(); h_in->pos[b] = g_rng() % 320000;
        }
    }
    void upload() { CUDA(cudaMemcpyAsync(in, h_in, sizeof(Inputs), cudaMemcpyHostToDevice, g_s)); }
    void run(int K, Shape sh, bool hybrid, int keep_mib, bool all_scores) {
        const int keep = dspark_p17f::mk_keep_rows(V, D, ctas, keep_mib);
        const int k_local = gumbel_top8::asym_rank_k_local(0, 1), k_race = hybrid ? p23b::hybrid_rank_k_race(0, 1) : 0;
        gumbel_top8::Top8SwitchConfig cfg; cfg.hybrid_toprace = hybrid;
        for (int j = 0; j < K; ++j) {
            const bool two = j > 0 && j <= sh.paired;
            const int n = two ? 2 : sh.chats;
            Cand *pj = part + size_t(j) * MaxB * CTAS, *tj = top + j * MaxB;
            if (j == 1 && two) seed_y_kernel<<<1, 1, 0, g_s>>>(out, in);
            dspark_p17f::launch_dspark_markov_asym_p17f_part(
                base, in->prev, embed, V, head, 1, in->temp, pj, n, K, j, V, 0, D, ctas, k_local, g_s,
                all_scores ? scores : nullptr, 1.0f, 1.0f, two ? 0 : -1, -1, nullptr, nullptr, nullptr, nullptr, table, scale,
                nullptr, in->seed, in->pos, k_race, keep);
            dspark_p17f::launch_dspark_asym_lse_final_pack_p17f(pj, tj, n, ctas, 0, k_local, g_s, in->seed, in->pos, in->temp, j, k_race);
            dspark_p17f::dspark_reduce_asym_top16_lse_pack_p17f_kernel<><<<n, 32, 0, g_s>>>(
                tj, 1, in->seed, in->pos, in->temp, in->top_p, in->conf, cfg, j, out, j + 1 < K ? in->prev : nullptr, n,
                j * sh.chats, nullptr, nullptr, nullptr, 0, nullptr, two ? K + j - 1 : -1);
        }
        CUDA(cudaGetLastError());
    }
    void go(Shape sh, bool hybrid, int keep_mib, bool all_scores, Result& r) {
        CUDA(cudaMemsetAsync(part, 0x5A, kPart, g_s)); CUDA(cudaMemsetAsync(top, 0x5A, kTop, g_s)); CUDA(cudaMemsetAsync(out, 0x5A, kOut, g_s));
        if (all_scores) CUDA(cudaMemsetAsync(scores, 0x5A, kScores, g_s));
        upload();
        run(MaxK, sh, hybrid, keep_mib, all_scores);
        r.part.resize(kPart); r.top.resize(kTop); r.out.resize(kOut); r.scores.resize(all_scores ? kScores : 0);
        CUDA(cudaMemcpyAsync(r.part.data(), part, kPart, cudaMemcpyDeviceToHost, g_s));
        CUDA(cudaMemcpyAsync(r.top.data(), top, kTop, cudaMemcpyDeviceToHost, g_s));
        CUDA(cudaMemcpyAsync(r.out.data(), out, kOut, cudaMemcpyDeviceToHost, g_s));
        if (all_scores) CUDA(cudaMemcpyAsync(r.scores.data(), scores, kScores, cudaMemcpyDeviceToHost, g_s));
        CUDA(cudaStreamSynchronize(g_s));
    }
};

size_t first_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) { size_t i = 0; while (i < a.size() && a[i] == b[i]) ++i; return i; }

int compare(Rollout& r, int rounds) {
    int bad = 0, n = 0;
    const auto need = [&](bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++bad; } };
    need(dspark_p17f::mk_keep_rows(V, D, r.ctas, 20) != dspark_p17f::kMkKeepAll, "20 MiB does not reach the kernel with the split");
    need(dspark_p17f::mk_keep_rows(V, D, r.ctas, 0) == dspark_p17f::kMkKeepAll, "0 does not reach the kernel without the split");
    Result ref, got, clean;
    std::printf("chats paired hybrid: comparisons, drafts that the noise moved away from the best token, rounds in which hybrid changed the candidates\n");
    for (const Shape sh : {Shape{1, 0}, {1, 1}, {1, 2}, {1, 4}, {2, 0}, {3, 0}, {4, 0}, {6, 0}, {8, 0}, {12, 0}, {16, 0}, {20, 0}})
        for (const bool hybrid : {false, true}) {
            int cmp = 0, moved = 0, raced = 0;
            for (int round = 0; round < rounds; ++round) {
                const bool all = round < 2; // every score of the vocabulary as well
                r.draw();
                if (round < 2) for (auto& t : r.h_in->temp) t = 1.0f;
                r.go(sh, hybrid, 0, all, ref);
                const auto* o = reinterpret_cast<const Out*>(ref.out.data());
                for (int i = 0; i < MaxK * sh.chats; ++i) {
                    if (o[i].primary_id < 0 || o[i].primary_id >= V) { std::printf("FAIL chats %d paired %d hybrid %d: no token in row %d\n", sh.chats, sh.paired, hybrid, i); ++bad; }
                    moved += o[i].switched != 0;
                }
                // 0 against 0 comes first: a difference there is not the switch but a race.
                for (const int keep : {0, 20, 12}) {
                    r.go(sh, hybrid, keep, all, got); ++cmp;
                    if (got == ref) continue;
                    std::printf("FAIL chats %d paired %d hybrid %d round %d keep %d MiB: first different partial %zu of %zu, packed %zu of %zu, draft %zu of %zu, score %zu of %zu\n",
                        sh.chats, sh.paired, hybrid, round, keep, first_diff(ref.part, got.part) / sizeof(Cand), ref.part.size() / sizeof(Cand),
                        first_diff(ref.top, got.top) / sizeof(Cand), ref.top.size() / sizeof(Cand), first_diff(ref.out, got.out) / sizeof(Out), ref.out.size() / sizeof(Out),
                        first_diff(ref.scores, got.scores) / 4, ref.scores.size() / 4);
                    ++bad;
                }
                if (hybrid) { r.go(sh, false, 0, false, clean); raced += clean.top != ref.top; }
            }
            std::printf("%5d %6d %6d: %4d %5d %4d\n", sh.chats, sh.paired, hybrid, cmp, moved, raced);
            need(moved > 0, "no draft depends on the seed"); need(!hybrid || raced > 0, "hybrid sampling changes nothing");
            n += cmp;
        }
    std::printf("%s rollout, %d comparisons\n", bad ? "FAIL" : "PASS", n);
    return bad;
}

void times(Fixture& f, Rollout& r, int reps) {
    std::printf("rollout, us, cold L2, median of %d\n K paired  keep: all", reps);
    const int sizes[] = {0, 8, 12, 14, 16, 18, 20, 22, 0};
    for (int k : sizes) if (k) std::printf(" %7d", k);
    std::printf(" all again\n");
    for (auto& t : r.h_in->temp) t = 0.6f;
    for (int K = 1; K <= MaxK; ++K) for (int paired : {0, 2}) {
        std::printf("%2d %6d       ", K, std::min(paired, K - 1));
        for (int keep : sizes) {
            r.upload();
            std::printf(" %7.1f", f.us([&] { r.run(K, {1, paired}, false, keep, false); }, reps));
        }
        std::printf("\n");
    }
}
} // namespace

int main(int argc, char** argv) { // [repetitions of a time] [rounds of comparisons]
    Fixture f; Rollout r(f.sms);
    const int bad = compare(r, argc > 2 ? std::atoi(argv[2]) : 30);
    times(f, r, argc > 1 ? std::atoi(argv[1]) : 31);
    return bad ? 1 : 0;
}
