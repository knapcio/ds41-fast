// make bench-lmhead-g16-gpu on one GB10. Falsifier and benchmark of the two-stage 4-bit group-16
// certified LM head (include/ds41_lmhead_g16.hpp) against the production INT8 certified head.
//
//   bench_lmhead_g16_2stage_gpu --head model-000NN.safetensors --hidden hidden.bf16
//     --head    safetensors file with "head.weight", BF16 [129280, 5120]
//     --hidden  raw little-endian BF16 [N, 5120]: hidden states after the final norm. Each block
//               of 16 rows holds consecutive tokens. The first 1,024 rows are used.
//   Without arguments: synthetic weights. Exactness only, because survivor counts and hence times
//   depend on the real weights and hidden states.
//     --ranks 3 the shards of three ranks (43,104, 43,104 and 43,072 tokens) instead of four times 32,320
//     --wide    M = 17, 24, 32, 36, 40, 48, 56, 64 (DS41_LMHEAD_G16_MAX_M=64) instead of M = 1..16. Here
//               synthetic runs are timed too, for the scan, which reads all planes whatever the data.
//
// Kernels, launch order and threshold merge are the shipped ones: src/runtime/16b_lm_head_g16.cuh.
//
// Gates. Exactness: score bits and ids equal the dense BF16 head for M = 1..16, top-1 and top-8,
// T = 0, T = 1 and mixed temperatures, thresholds of one rank and of the cluster. Speed: below
// 0.70 ms at M = 4, worst of four ranks; the limit grows with the largest shard, so 0.93 ms with three.
// The shards run one after another on this GPU. A small kernel fills in what the ring would gather, so the
// NETWORK part of the threshold exchange is NOT in the time: the report prints what is left for it. With three
// ranks it also writes a huge threshold where a fourth rank would be: a merge that reads it loses every row.
// With --wide the g16 head must beat the INT8 head at every M.
// Exit code: 0 pass, 1 inexact or error, 3 exact but too slow.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_conc_unify.hpp"
#include "ds41_lmhead_g16.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_pdl_fused_epilogue.cuh"

#include <cuda_fp4.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
namespace cert = ds41::cert_p17c;

// What the production head takes from runtime fragments 02 and 04. Those pull in all of prefill
// (ten minutes of compilation), hence the shipped flag defaults and the short definitions here.
inline bool env_cert_p17c_enabled() { return true; }
inline bool env_cert_hi4_low_m() { return false; }
inline int env_cert_hi4_low_m_max_m() { return 12; }
inline bool env_cert_hi4_low_m_i8_refine() { return false; }
__device__ __forceinline__ int dev_float_to_ordered_int(float f) {
    const int i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7FFFFFFF);
}
__device__ __forceinline__ double dev_philox_gumbel_f64(uint64_t seed, uint64_t pos, uint32_t token_id) {
    const double u = (static_cast<double>(cert::philox_bits52(seed, pos, token_id)) + 0.5) * (1.0 / 4503599627370496.0);
    return -log(-log(u));
}
// Named by the dense argmax template, which is not instantiated here. Without the pruning.
[[maybe_unused]] __device__ __forceinline__ void dev_philox_gumbel_f64_update_warp_pruned(
    bool active, uint64_t seed, uint64_t pos, uint32_t token_id, float logit, double inv_t, float, double, float, int*,
    double& best_s, int32_t& best_id
) {
    if (!active || !isfinite(logit)) return;
    const double s = fma(static_cast<double>(logit), inv_t, dev_philox_gumbel_f64(seed, pos, token_id));
    if (s > best_s || (s == best_s && static_cast<int32_t>(token_id) < best_id)) { best_s = s; best_id = static_cast<int32_t>(token_id); }
}
#include "../src/runtime/16_lm_head.cuh"
#include "../src/runtime/16b_lm_head_g16.cuh"

namespace g16 = ds41::lmhead_g16;
using g16::kSeeds;
using g16rt::better;
using g16rt::Cand;
using g16rt::Row;
using g16rt::Rows;
using g16rt::Upto;

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int K = g16rt::K, kVocab = kVocabSize, kMaxRanks = g16::kRanks;
constexpr int kMaxV = g16::vocab_rows3(0); // tokens of the largest shard
constexpr int kXRow = g16rt::kXRow;       // uint4 per BF16 row
constexpr double kNone = g16rt::kNone;
constexpr float kGateMs = 0.70f;
constexpr int kCap = g16::kMaxWideRows;   // rows of every buffer
constexpr int kWideM[] = {17, 24, 32, 36, 40, 48, 56, 64};

// ================================================================================ test kernels
// Reference: the dense BF16 head. One accumulator per logit, k16 steps in ascending order from zero,
// as in rt_linear_bf16_tc_decode_kernel; no staging, no code shared with the screen.
__global__ void dense_kernel(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ head, float* __restrict__ logits, int V) {
    const int tid = threadIdx.x, g = (tid & 31) >> 2, t = tid & 3, tile = blockIdx.x * (blockDim.x / 32) + (tid >> 5);
    if (tile >= V / 8) return;
    const __nv_bfloat16 *x0 = X + g * K + 2 * t, *x1 = x0 + 8 * K, *w = head + static_cast<size_t>(tile * 8 + g) * K + 2 * t;
    const auto pair = [](const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); };
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < K; k += 16) {
        dspark_int8::mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], pair(x0 + k), pair(x1 + k), pair(x0 + k + 8), pair(x1 + k + 8),
                                       pair(w + k), pair(w + k + 8));
    }
    for (int i = 0; i < 4; ++i) logits[static_cast<size_t>(g + 8 * (i >> 1)) * V + tile * 8 + 2 * t + (i & 1)] = d[i];
}
__global__ void dense_topk_kernel(const float* __restrict__ logits, Rows rows, double* __restrict__ out_s, int32_t* __restrict__ out_id, int V) {
    __shared__ Cand sm[8];
    const int m = blockIdx.x;
    const Row row(rows, m);
    Cand last{CUDART_INF, -1};
    for (int i = 0; i < kSeeds; ++i) {
        last = g16rt::next_best([&](int v) { return Cand{row.score(logits[static_cast<size_t>(m) * V + v], rows.vocab_off + v), rows.vocab_off + v}; },
                                V, last, sm);
        if (threadIdx.x == 0) { out_s[m * kSeeds + i] = last.s; out_id[m * kSeeds + i] = last.id; }
    }
}
// Stands in for the ring all-gather: the own thresholds in the slot of this rank, the best threshold of
// the cluster (or nothing) in the slot of another one. Slots of ranks that do not exist get a poison value.
__global__ void fake_gather_kernel(const float* own, const double* remote, float* gathered, int rank, int ranks, int M) {
    const int m = threadIdx.x; // kCap threads
    if (m >= M) return;
    for (int r = 0; r < kMaxRanks; ++r) gathered[r * M + m] = r < ranks ? -CUDART_INF_F : 1e38f;
    gathered[rank * M + m] = own[m];
    gathered[((rank + 1) % ranks) * M + m] = g16::wire_threshold(remote[m]);
}

// -------------------------------------------------------------------- synthetic data and harness
__device__ float noise(uint64_t stream, uint64_t a, uint32_t b) { // unit variance, sum of four uniforms
    const uint64_t u = cert::philox_bits52(stream, a, b);
    const int sum = static_cast<int>(u & 8191u) + static_cast<int>((u >> 13) & 8191u) +
                    static_cast<int>((u >> 26) & 8191u) + static_cast<int>((u >> 39) & 8191u);
    return (static_cast<float>(sum) / 8192.0f - 2.0f) * 1.7320508f;
}
__device__ float synth_weight(int gid, int k) { // rows 40000 and 90000 (rank 2) repeat row 7 (rank 0): exact ties
    return __bfloat162float(__float2bfloat16_rn(0.01f * noise(1u, gid == 40000 || gid == 90000 ? 7u : static_cast<uint64_t>(gid), k)));
}
__global__ void synth_head_kernel(__nv_bfloat16* head, int vocab_off) {
    const int v = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) head[static_cast<size_t>(v) * K + k] = __float2bfloat16_rn(synth_weight(vocab_off + v, k));
}
__global__ void synth_hidden_kernel(__nv_bfloat16* x) {
    const int n = blockIdx.x;
    const int a = n % 16 == 0 ? 7 : static_cast<int>(cert::philox_bits52(2u, n, 0u) % kVocab);
    const int b = static_cast<int>(cert::philox_bits52(2u, n, 1u) % kVocab);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        x[static_cast<size_t>(n) * K + k] = __float2bfloat16_rn(20.0f * synth_weight(a, k) + 18.0f * synth_weight(b, k) + noise(3u, n, k));
    }
}

struct Batch { // fixed addresses, because the CUDA graphs are captured once
    __nv_bfloat16* x;
    uint64_t *seeds, *pos;
    float* temps;
    double* remote;
};
__global__ void load_batch_kernel(const uint4* x, const uint64_t* seeds, const uint64_t* pos, const float* temps, const double* remote, Batch b) {
    const int m = blockIdx.x, i = threadIdx.x; // 640 threads
    reinterpret_cast<uint4*>(b.x)[m * kXRow + i] = x[m * kXRow + i];
    if (i == 0) {
        b.seeds[m] = seeds[m];
        b.pos[m] = pos[m];
        b.temps[m] = temps[m];
        b.remote[m] = remote ? remote[m] : kNone;
    }
}
// Reads 64 MiB: the L2 then holds clean lines of something else, as after the decoder layers.
constexpr int kFlushU4 = 4 << 20;
__global__ void flush_l2_kernel(uint4* buf) {
    uint32_t sum = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) sum += buf[i].x;
    if (sum == 0xFFFFFFFFu) buf[0].x = sum;
}

// ======================================================================================== host
cudaStream_t S;
int g_sms = 48, g_ranks = kMaxRanks; // --ranks

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CUDA(cudaMalloc(&p, n * sizeof(T)));
    CUDA(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> T* upload(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
void sync() { CUDA(cudaStreamSynchronize(S)); }
void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    std::exit(1);
}
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
double quantile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)];
}

struct Shard {
    __nv_bfloat16* head;
    uint8_t *coarse, *residual;
    float *bound1, *bound2;
    int8_t* w8;
    float *scale8, *wnorm8, *bound8;
    int rank, off, V; // V tokens from off on

    void build() const {
        g16rt::g16_build_kernel<<<V, g16::kBlocks, 0, S>>>(head, coarse, residual, bound1, bound2);
        rt_cert_int8_build_kernel<<<V, 256, 0, S>>>(head, w8, scale8, wnorm8, bound8, V, K);
        CUDA(cudaPeekAtLastError());
        sync();
    }
    LmHeadG16View g16_view() const {
        LmHeadG16View h;
        h.coarse = coarse; h.residual = residual; h.bound1 = bound1; h.bound2 = bound2;
        h.vocab_local = V; h.vocab_offset = off;
        return h;
    }
    CertInt8HeadView int8_view() const {
        CertInt8HeadView h;
        h.w_int8 = w8; h.row_scale = scale8; h.row_wnorm = wnorm8; h.row_bound = bound8;
        h.vocab_local = V; h.vocab_offset = off; h.hidden_size = K;
        return h;
    }
};
Shard make_shard(int rank) {
    const auto range = tp::vocab_range(rank, g_ranks);
    const int V = static_cast<int>(range.size());
    const size_t n = static_cast<size_t>(V);
    return {dev<__nv_bfloat16>(n * K), dev<uint8_t>(n * g16::kRowBytes), dev<uint8_t>(n * g16::kRowBytes), dev<float>(n), dev<float>(n),
            dev<int8_t>(n * K), dev<float>(n), dev<float>(n), dev<float>(n), rank, static_cast<int>(range.first), V};
}

struct Work {
    Batch in{dev<__nv_bfloat16>(kCap * K), dev<uint64_t>(kCap), dev<uint64_t>(kCap), dev<float>(kCap), dev<double>(kCap)};
    float* x_norms = dev<float>(kCap);
    unsigned long long *best_lb = dev<unsigned long long>(kCap), *seed_v = dev<unsigned long long>(kCap);
    int32_t* n_surv = dev<int32_t>(kCap);
    double* scratch = dev<double>(64 * static_cast<size_t>(kMaxV)); // sizes of the runtime: shared by both heads
    int32_t* survivors = dev<int32_t>(16 * kMaxV);
    float *wire = dev<float>(kCap), *gathered = dev<float>(kMaxRanks * kCap);
    double* seed_scores = dev<double>(kCap * kSeeds);
    double* out_s = dev<double>(kCap * kSeeds);
    int32_t* out_id = dev<int32_t>(kCap * kSeeds);
    double* arg_s = dev<double>(kCap);
    int32_t* arg_id = dev<int32_t>(kCap);
    float* logits = dev<float>(kCap * static_cast<size_t>(kMaxV));
    uint4* flush = dev<uint4>(kFlushU4);

    Rows rows(const Shard& s) const { return {x_norms, in.seeds, in.pos, in.temps, s.off}; }
    g16rt::Pass pass(const Shard& s, int M) const;
};

constexpr int kVariants[] = {16, 24, 8}; // DS41_LMHEAD_G16_WARPS
int g_warps8 = 16, g_warps16 = 16;       // for M <= 8 and above

g16rt::Pass Work::pass(const Shard& s, int M) const {
    g16rt::Pass p;
    p.x = in.x; p.seeds = in.seeds; p.pos = in.pos; p.temps = in.temps;
    p.head = s.head; p.planes = s.g16_view(); p.ranks = g_ranks;
    p.x_norms = x_norms; p.best_lb = best_lb; p.seed_v = seed_v; p.n_surv = n_surv;
    p.sms = g_sms;
    p.bind_scratch(scratch, survivors, M);
    p.wire = wire; p.gathered = gathered; p.seed_scores = seed_scores;
    p.out_s = out_s; p.out_id = out_id; p.out_stride = kSeeds;
    p.stream = S;
    return p;
}
void launch_g16(const Work& w, const Shard& s, int M, int topk, Upto upto = Upto::kAll, float* y2 = nullptr) {
    g16rt::Pass p = w.pass(s, M);
    p.scan_warps = M <= 8 ? g_warps8 : g_warps16;
    p.y2 = y2;
    CUDA(g16rt::launch(p, M, topk, [&](const float* own, float* gathered, size_t bytes) {
        if (bytes != static_cast<size_t>(M) * sizeof(float)) return false;
        fake_gather_kernel<<<1, kCap, 0, S>>>(own, w.in.remote, gathered, s.rank, g_ranks, M);
        return cudaPeekAtLastError() == cudaSuccess;
    }, upto));
}
// Production with DS41_CONC_UNIFY=1: above 32 rows stage 1 is the single-read fused kernel.
void launch_int8(const Work& w, const Shard& s, int M) {
    CUDA(launch_rt_cert_int8_lmhead_pass1(w.in.x, s.int8_view(), w.x_norms, w.in.seeds, w.in.pos, w.in.temps, w.scratch, w.best_lb,
                                          w.seed_v, w.n_surv, M, s.V, K, s.off, S, false, true, /*use_wide_fused=*/true));
    CUDA(launch_rt_cert_int8_lmhead_rescore(w.in.x, s.head, s.int8_view(), w.x_norms, w.seed_v, w.in.seeds, w.in.pos, w.in.temps, w.scratch,
                                            w.best_lb, w.survivors, w.n_surv, w.arg_s, w.arg_id, M, s.V, K, s.off, S, false, true, 0,
                                            /*use_wide_fused=*/true));
}

struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    explicit Graph(const std::function<void()>& launch) {
        CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
        launch();
        CUDA(cudaStreamEndCapture(S, &g));
        CUDA(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() { CUDA(cudaGraphExecDestroy(exec)); CUDA(cudaGraphDestroy(g)); }
};

struct TopK { std::array<Cand, kSeeds> c; };
bool same(const TopK& a, const TopK& b, int k) {
    for (int i = 0; i < k; ++i) if (!same_bits(a.c[i].s, b.c[i].s) || a.c[i].id != b.c[i].id) return false;
    return true;
}
TopK merge(const TopK* t) { // over the ranks
    std::vector<Cand> all;
    for (int r = 0; r < g_ranks; ++r) all.insert(all.end(), t[r].c.begin(), t[r].c.end());
    std::sort(all.begin(), all.end(), better);
    TopK out;
    std::copy_n(all.begin(), kSeeds, out.c.begin());
    return out;
}

constexpr const char* kTempNames[3] = {"T=0", "T=1", "mixed T"};

struct Bench {
    std::vector<Shard> shards;
    int n_rows = 0;
    bool real = false;
    const uint4* hidden = nullptr;
    const uint64_t *seeds = nullptr, *pos = nullptr;
    std::array<const float*, 3> temps{};
    std::array<std::array<const double*, 2>, 3> remote{};  // [temperature][k = 1, 8]
    std::array<std::vector<std::array<TopK, kMaxRanks>>, 3> ref; // [temperature][row][rank]
    Work w;
    cudaEvent_t ev[2];

    void load_batch(int first, int M, int cfg, const double* thresholds) const {
        load_batch_kernel<<<M, kXRow, 0, S>>>(hidden + static_cast<size_t>(first) * kXRow, seeds + first, pos + first, temps[cfg] + first,
                                              thresholds ? thresholds + first : nullptr, w.in);
    }
    std::vector<TopK> results(int M, int topk) const {
        const auto s = download(w.out_s, kCap * kSeeds);
        const auto id = download(w.out_id, kCap * kSeeds);
        std::vector<TopK> out(M);
        for (int m = 0; m < M; ++m) for (int i = 0; i < kSeeds; ++i) out[m].c[i] = i < topk ? Cand{s[m * kSeeds + i], id[m * kSeeds + i]} : Cand{kNone, INT_MAX};
        return out;
    }
    double timed(const Graph& g, int first, int M, int cfg) const { // milliseconds
        flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(w.flush);
        load_batch(first, M, cfg, remote[cfg][0]);
        CUDA(cudaEventRecord(ev[0], S));
        CUDA(cudaGraphLaunch(g.exec, S));
        CUDA(cudaEventRecord(ev[1], S));
        sync();
        float ms = 0.0f;
        CUDA(cudaEventElapsedTime(&ms, ev[0], ev[1]));
        return ms;
    }

    void check_int8(int first, int M, int cfg, int r) const {
        const auto s = download(w.arg_s, kCap);
        const auto id = download(w.arg_id, kCap);
        for (int m = 0; m < M; ++m) {
            const Cand& want = ref[cfg][first + m][r].c[0];
            if (!same_bits(s[m], want.s) || id[m] != want.id) fail("the production INT8 head differs from the dense reference, row " + std::to_string(first + m));
        }
    }

    void reference();
    void thresholds();
    void screen_exactness(const std::vector<int>& Ms);
    void audit(int M);
    void poison(int M);
    void pick_variant();
    bool timing();
    bool timing_wide();
};

void dense_logits(const Work& w, const Shard& s) {
    dense_kernel<<<(s.V / 8 + 7) / 8, 256, 0, S>>>(w.in.x, s.head, w.logits, s.V);
    CUDA(cudaPeekAtLastError());
}

void Bench::reference() {
    long rows = 0;
    for (auto& r : ref) r.resize(n_rows);
    for (int r = 0; r < g_ranks; ++r) for (int first = 0; first < n_rows; first += 16) for (int cfg = 0; cfg < 3; ++cfg) {
        load_batch(first, 16, cfg, nullptr);
        if (cfg == 0) dense_logits(w, shards[r]);
        dense_topk_kernel<<<16, 256, 0, S>>>(w.logits, w.rows(shards[r]), w.out_s, w.out_id, shards[r].V);
        launch_int8(w, shards[r], 16);
        sync();
        const auto top = results(16, kSeeds);
        for (int m = 0; m < 16; ++m, ++rows) ref[cfg][first + m][r] = top[m];
        check_int8(first, 16, cfg, r);
    }
    std::printf("reference: top-8 of the dense BF16 head, %d rows x %d ranks x 3 temperature sets; the production INT8 head agrees on all %ld\n",
                n_rows, g_ranks, rows);
}

// Every rank runs up to its exact seeds, the best k of all of them give the common threshold.
void Bench::thresholds() {
    for (int cfg = 0; cfg < 3; ++cfg) {
        std::vector<std::vector<double>> seen(n_rows);
        for (const Shard& s : shards) for (int first = 0; first < n_rows; first += 16) {
            load_batch(first, 16, cfg, nullptr);
            launch_g16(w, s, 16, 1, Upto::kSeeds);
            sync();
            const auto v = download(w.seed_scores, 16 * kSeeds);
            for (int m = 0; m < 16; ++m) seen[first + m].insert(seen[first + m].end(), v.begin() + m * kSeeds, v.begin() + (m + 1) * kSeeds);
        }
        std::vector<double> t1, t8;
        int exact = 0;
        for (int n = 0; n < n_rows; ++n) {
            std::sort(seen[n].rbegin(), seen[n].rend());
            t1.push_back(seen[n][0]);
            t8.push_back(seen[n][kSeeds - 1]);
            exact += same_bits(seen[n][0], merge(ref[cfg][n].data()).c[0].s);
        }
        remote[cfg] = {upload(t1), upload(t8)};
        std::printf("seeds: %-7s the best exact seed is already the winner in %d of %d rows\n", kTempNames[cfg], exact, n_rows);
    }
}

void Bench::screen_exactness(const std::vector<int>& Ms) {
    long checked = 0;
    std::printf("exactness: mean survivors per rank, T=1, stage 1 -> stage 2 (of %d)\n    M  own threshold, top-1   all ranks, top-1        all ranks, top-8\n", shards[0].V);
    for (const int M : Ms) {
        const bool main_m = M > 16 || (M & (M - 1)) == 0;
        const int step = main_m && M <= 16 ? 16 : 64;
        double n1[3] = {}, n2[3] = {};
        for (int cfg = 0; cfg < 3; ++cfg) for (int topk : {1, kSeeds}) for (int common = 0; common < 2; ++common) {
            long runs = 0;
            double s1 = 0.0, s2 = 0.0;
            for (int first = 0; first < n_rows; first += step) {
                std::vector<std::array<TopK, kMaxRanks>> got(M);
                for (int r = 0; r < g_ranks; ++r, ++runs) {
                    load_batch(first, M, cfg, common ? remote[cfg][topk > 1] : nullptr);
                    launch_g16(w, shards[r], M, topk);
                    sync();
                    const auto top = results(M, topk);
                    const auto n = download(w.n_surv, 2);
                    s1 += n[0];
                    s2 += n[1];
                    for (int m = 0; m < M; ++m) {
                        got[m][r] = top[m];
                        if (!common && !same(top[m], ref[cfg][first + m][r], topk)) {
                            fail("own threshold: M=" + std::to_string(M) + " " + kTempNames[cfg] + " top-" + std::to_string(topk) +
                                 " row " + std::to_string(first + m) + " rank " + std::to_string(r));
                        }
                    }
                }
                for (int m = 0; m < M; ++m, ++checked) {
                    if (!same(merge(got[m].data()), merge(ref[cfg][first + m].data()), topk)) {
                        fail("all ranks: M=" + std::to_string(M) + " " + kTempNames[cfg] + " top-" + std::to_string(topk) + " row " + std::to_string(first + m));
                    }
                }
            }
            const int column = common ? (topk > 1 ? 2 : 1) : (topk > 1 ? -1 : 0);
            if (cfg == 1 && column >= 0) { n1[column] = s1 / runs; n2[column] = s2 / runs; }
        }
        if (main_m) std::printf("   %2d  %8.0f -> %6.1f   %8.0f -> %6.1f   %8.0f -> %6.1f\n", M, n1[0], n2[0], n1[1], n2[1], n1[2], n2[2]);
    }
    std::printf("exactness: PASS, %ld row results bit-identical to the dense BF16 head (scores and ids), M = %d..%d\n", checked, Ms.front(), Ms.back());
}

// Open threshold: every row passes both stages. Checks both bounds and all exact products.
void Bench::audit(int M) {
    const int score_row = M <= 16 ? 16 : 64;
    float* y2 = dev<float>(static_cast<size_t>(M) * kMaxV);
    double use1 = 0.0, use2 = 0.0;
    long n = 0;
    for (const Shard& s : shards) {
        const int V = s.V;
        const size_t cells = static_cast<size_t>(M) * V;
        std::vector<float> y(cells);
        const auto b1 = download(s.bound1, V), b2 = download(s.bound2, V);
        const g16rt::Pass p = w.pass(s, M);
        for (int first = 0; first < n_rows; first += std::max(kCap, n_rows / 4)) {
            for (int tile = 0; tile < M; tile += 16) { // the reference knows 16 rows
                load_batch(first + tile, 16, 0, nullptr);
                dense_logits(w, s);
                sync();
                const auto part = download(w.logits, 16 * V);
                std::copy_n(part.begin(), static_cast<size_t>(std::min(16, M - tile)) * V, y.begin() + static_cast<ptrdiff_t>(tile) * V);
            }
            load_batch(first, M, 0, nullptr);
            launch_g16(w, s, M, 0, Upto::kStage2, y2);
            sync();
            const auto a = download(p.y1, cells), b = download(y2, cells); // above 16 rows the exact scores overwrite y1
            launch_g16(w, s, M, 0);
            sync();
            const auto xn = download(w.x_norms, M);
            const auto ids = download(p.ids2, V);
            const auto exact = download(p.scores, score_row * static_cast<size_t>(V));
            if (download(w.n_surv, 2)[1] != V) fail("audit: an open threshold must keep every row");
            for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v, ++n) {
                const size_t i = static_cast<size_t>(m) * V + v;
                use1 = std::max(use1, std::fabs(static_cast<double>(y[i]) - a[i]) / (static_cast<double>(b1[v]) * xn[m]));
                use2 = std::max(use2, std::fabs(static_cast<double>(y[i]) - b[i]) / (static_cast<double>(b2[v]) * xn[m]));
                if (!same_bits(exact[static_cast<size_t>(v) * score_row + m], y[static_cast<size_t>(m) * V + ids[v]])) fail("audit: exact product differs from the dense head");
            }
        }
    }
    CUDA(cudaFree(y2));
    if (!(use1 <= 1.0 && use2 <= 1.0)) fail("audit: an error exceeds its certified bound");
    std::printf("audit: M=%d, %ld products; largest error / certified bound: stage 1 %.3f, stage 2 %.3f; exact stage bit-identical on all\n", M, n, use1, use2);
}

// A NaN in X must fault its own row only, a NaN in the head every row. A rank whose rows all lose
// against the threshold of another rank reports "no score", not a fault.
void Bench::poison(int M) {
    const auto faulted = [](const TopK& t) { return ds41::numeric_guard::score_faulted(t.c[0].s); };
    const __nv_bfloat16 nan = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
    load_batch(0, M, 1, nullptr);
    const int bad = M - 11, few = M <= 16 ? 4 : M;
    CUDA(cudaMemcpyAsync(w.in.x + bad * K + 77, &nan, sizeof(nan), cudaMemcpyHostToDevice, S));
    launch_g16(w, shards[0], M, 1);
    sync();
    auto top = results(M, 1);
    for (int m = 0; m < M; ++m) if (m == bad ? !faulted(top[m]) : !same(top[m], ref[1][m][0], 1)) fail("NaN in one row of X");
    double* unbeatable = upload(std::vector<double>(M, 1e30));
    load_batch(0, M, 1, unbeatable);
    launch_g16(w, shards[0], M, 1);
    sync();
    for (const TopK& t : results(M, 1)) if (!same_bits(t.c[0].s, kNone) || t.c[0].id != shards[0].off) fail("rank without survivors");
    CUDA(cudaFree(unbeatable));
    __nv_bfloat16* cell = shards[0].head + static_cast<size_t>(1234) * K + 77;
    const auto saved = download(cell, 1);
    CUDA(cudaMemcpy(cell, &nan, sizeof(nan), cudaMemcpyHostToDevice));
    shards[0].build();
    load_batch(0, few, 1, remote[1][0]);
    launch_g16(w, shards[0], few, 1);
    sync();
    top = results(few, 1);
    for (const TopK& t : top) if (!faulted(t)) fail("NaN in the head");
    CUDA(cudaMemcpy(cell, saved.data(), sizeof(nan), cudaMemcpyHostToDevice));
    shards[0].build();
    std::puts("faults: NaN in X flags its own row, NaN in the head flags every row, no survivors is not a fault");
}

void Bench::pick_variant() {
    for (int M : {4, 16}) {
        int& chosen = M <= 8 ? g_warps8 : g_warps16;
        double best = 1e9;
        int winner = 0;
        for (int warps : kVariants) {
            chosen = warps;
            const Graph g([&] { launch_g16(w, shards[0], M, 1, Upto::kScan); });
            std::vector<double> t;
            for (int rep = 0; rep < 24; ++rep) t.push_back(timed(g, (rep * 16) % n_rows, M, 1));
            const double ms = quantile(t, 0.5);
            std::printf("stage 1, M=%-2d DS41_LMHEAD_G16_WARPS=%-2d: %.4f ms = %.0f GB/s\n", M, warps, ms, static_cast<double>(shards[0].V) * g16::kRowBytes / ms * 1e-6);
            if (ms < best) { best = ms; winner = warps; }
        }
        chosen = winner;
    }
}

bool Bench::timing() {
    pick_variant();
    const char* names[2] = {"INT8 production", "g16 two-stage"};
    double gate_g16 = 0.0;
    std::printf("\nlatency of the slowest of %d ranks, ms: median (p95) of %d batches\n   M       %-20s%-20s\n", g_ranks, n_rows / 16, names[0], names[1]);
    for (int M : {1, 2, 4, 8, 16}) {
        std::vector<std::unique_ptr<Graph>> graphs; // [rank * 2 + arm]
        for (const Shard& s : shards) {
            graphs.push_back(std::make_unique<Graph>([&] { launch_int8(w, s, M); }));
            graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, M, 1); }));
        }
        for (int cfg = 0; cfg < 2; ++cfg) {
            std::vector<double> t[2];
            for (int first = -32; first < n_rows; first += 16) { // two warm-up batches
                const int row = std::max(first, 0);
                double worst[2] = {};
                std::vector<std::array<TopK, kMaxRanks>> got(M);
                for (int r = 0; r < g_ranks; ++r) {
                    double ms[2] = {};
                    for (int arm : {0, 1, 1, 0}) {
                        ms[arm] += 0.5 * timed(*graphs[r * 2 + arm], row, M, cfg);
                        if (arm == 0) { check_int8(row, M, cfg, r); continue; }
                        const auto top = results(M, 1);
                        for (int m = 0; m < M; ++m) got[m][r] = top[m];
                    }
                    for (int arm = 0; arm < 2; ++arm) worst[arm] = std::max(worst[arm], ms[arm]);
                }
                for (int m = 0; m < M; ++m) if (!same(merge(got[m].data()), merge(ref[cfg][row + m].data()), 1)) fail("timed g16 result");
                if (first >= 0) for (int arm = 0; arm < 2; ++arm) t[arm].push_back(worst[arm]);
            }
            std::printf("  %2d %s", M, kTempNames[cfg]);
            for (const auto& v : t) std::printf("   %.4f (%.4f)  ", quantile(v, 0.5), quantile(v, 0.95));
            std::puts("");
            if (M == 4) gate_g16 = std::max(gate_g16, quantile(t[1], 0.5));
        }
    }

    std::printf("\ng16 stages, M=4, T=1, cumulative median, slowest rank:");
    const char* stage_names[] = {"norm + stage 1", "+ seeds", "+ merge + filter + stage 2", "+ exact + final"};
    for (int upto = 0; upto < 4; ++upto) {
        std::vector<std::unique_ptr<Graph>> graphs;
        for (const Shard& s : shards) graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, 4, 1, static_cast<Upto>(upto)); }));
        std::vector<double> t;
        for (int first = 0; first < n_rows; first += 16) {
            double worst = 0.0;
            for (const auto& g : graphs) worst = std::max(worst, timed(*g, first, 4, 1));
            t.push_back(worst);
        }
        std::printf("%s %s %.4f", upto ? "," : "", stage_names[upto], quantile(t, 0.5));
    }
    const double limit = kGateMs * static_cast<double>(shards[0].V) / g16::kVocabLocal;
    const bool ok = gate_g16 < limit;
    std::printf("\n\nSPEED %s: g16 M=4 %.4f ms (worse of T=0 and T=1), limit %.2f ms.\n", ok ? "PASS" : "KILL", gate_g16, limit);
    std::printf("The network part of the threshold exchange is not included: %.4f ms remain for it.\n", std::max(0.0, limit - gate_g16));
    return ok;
}

// Both heads at 17 to 64 rows. The survivors of synthetic data are not those of the model, but stage 1,
// most of the time, reads the same bytes for any data.
bool Bench::timing_wide() {
    constexpr int kBatches = 16;
    bool ok = true;
    std::printf("\nlatency of the slowest of %d ranks, %s data, ms: median (p95) of %d batches\n   M          INT8 production     g16 stage 1 only    g16 two-stage       g16 - INT8\n",
                g_ranks, real ? "real" : "SYNTHETIC", kBatches);
    for (const int M : kWideM) {
        std::vector<std::unique_ptr<Graph>> graphs; // [rank * 3 + arm]
        for (const Shard& s : shards) {
            graphs.push_back(std::make_unique<Graph>([&] { launch_int8(w, s, M); }));
            graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, M, 1, Upto::kScan); }));
            graphs.push_back(std::make_unique<Graph>([&] { launch_g16(w, s, M, 1); }));
        }
        for (int cfg = 0; cfg < 2; ++cfg) {
            std::vector<double> t[3], delta;
            for (int batch = -1; batch < kBatches; ++batch) { // one warm-up batch
                const int row = (std::max(batch, 0) * kCap) % n_rows;
                double worst[3] = {};
                std::vector<std::array<TopK, kMaxRanks>> got(M);
                for (int r = 0; r < g_ranks; ++r) {
                    double ms[3] = {};
                    for (int arm : {0, 1, 2, 2, 1, 0}) {
                        ms[arm] += 0.5 * timed(*graphs[r * 3 + arm], row, M, cfg);
                        if (arm == 0) check_int8(row, M, cfg, r);
                        if (arm != 2) continue;
                        const auto top = results(M, 1);
                        for (int m = 0; m < M; ++m) got[m][r] = top[m];
                    }
                    for (int arm = 0; arm < 3; ++arm) worst[arm] = std::max(worst[arm], ms[arm]);
                }
                for (int m = 0; m < M; ++m) if (!same(merge(got[m].data()), merge(ref[cfg][row + m].data()), 1)) fail("timed g16 result");
                if (batch < 0) continue;
                for (int arm = 0; arm < 3; ++arm) t[arm].push_back(worst[arm]);
                delta.push_back(worst[2] - worst[0]);
            }
            std::printf("  %2d %s", M, kTempNames[cfg]);
            for (const auto& v : t) std::printf("   %.4f (%.4f)  ", quantile(v, 0.5), quantile(v, 0.95));
            const double d = quantile(delta, 0.5);
            std::printf("   %+.4f\n", d);
            ok = ok && d < 0.0;
        }
    }
    std::printf("\nSPEED %s: g16 %s the INT8 head at every M. The network part of the threshold exchange is not included.\n",
                ok ? "PASS" : "KILL", ok ? "beats" : "does not beat");
    return ok;
}

// ---------------------------------------------------------------------------------------- input
struct File {
    const uint8_t* data = nullptr;
    size_t size = 0;
    explicit File(const char* path) {
        const int fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) fail(std::string("cannot open ") + path);
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) fail(std::string("cannot map ") + path);
        close(fd);
        data = static_cast<const uint8_t*>(p);
    }
};
const uint8_t* find_head(const File& f) {
    uint64_t n = 0;
    if (f.size > 8) std::memcpy(&n, f.data, 8);
    if (n == 0 || n > f.size - 8) fail("--head is not a safetensors file");
    const std::string header(reinterpret_cast<const char*>(f.data) + 8, n);
    const size_t at = header.find("\"head.weight\"");
    if (at == std::string::npos) fail("--head has no tensor head.weight");
    std::string entry = header.substr(at, header.find('}', at) - at);
    entry.erase(std::remove(entry.begin(), entry.end(), ' '), entry.end());
    const size_t off = entry.find("\"data_offsets\":[");
    if (off == std::string::npos || entry.find("\"BF16\"") == std::string::npos || entry.find("[129280,5120]") == std::string::npos) {
        fail("head.weight must be BF16 [129280, 5120]");
    }
    const uint64_t begin = std::strtoull(entry.c_str() + off + 16, nullptr, 10);
    const uint64_t bytes = static_cast<uint64_t>(kVocab) * K * 2;
    if (begin > f.size || 8 + n + begin + bytes > f.size) fail("--head is truncated");
    return f.data + 8 + n + begin;
}

int bench_main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress is visible in a log file
    const char *head_path = nullptr, *hidden_path = nullptr;
    bool wide = false;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--wide") { wide = true; --i; continue; }
        if (i + 1 < argc && a == "--head") head_path = argv[i + 1];
        else if (i + 1 < argc && a == "--hidden") hidden_path = argv[i + 1];
        else if (i + 1 < argc && a == "--ranks" && (!std::strcmp(argv[i + 1], "3") || !std::strcmp(argv[i + 1], "4"))) g_ranks = argv[i + 1][0] - '0';
        else fail("usage: bench_lmhead_g16_2stage_gpu [--ranks 3|4] [--wide] [--head FILE --hidden FILE]");
    }
    if (!head_path != !hidden_path) fail("--head and --hidden go together");

    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    CUDA(cudaStreamCreate(&S));

    Bench b;
    b.real = head_path != nullptr;
    CUDA(cudaEventCreate(&b.ev[0]));
    CUDA(cudaEventCreate(&b.ev[1]));
    for (int r = 0; r < g_ranks; ++r) {
        b.shards.push_back(make_shard(r));
        const int V = b.shards[r].V; // as the runtime of this rank: its own row count, buffers of the same size
        CUDA(g16rt::configure(kCap, V));
        if (!g16::shard_fits(r, g_ranks, V) || !b.shards[r].g16_view().valid()) fail("no kernels for this shard");
        if (!g16::buffers_fit(V, g_sms, kCap, 64 * static_cast<size_t>(V) * sizeof(double), 16 * static_cast<size_t>(V) * sizeof(int32_t))) fail("scratch too small for this GPU");
    }
    if (b.real) {
        const File head(head_path), hidden(hidden_path);
        const uint8_t* src = find_head(head);
        constexpr size_t row = static_cast<size_t>(K) * 2;
        for (const Shard& s : b.shards) CUDA(cudaMemcpy(s.head, src + s.off * row, s.V * row, cudaMemcpyHostToDevice));
        if (hidden.size % (K * 2) != 0 || hidden.size < static_cast<size_t>(kCap) * K * 2) fail("--hidden must be raw BF16 [N, 5120], N >= 64");
        b.n_rows = static_cast<int>(std::min<size_t>(hidden.size / (K * 2), 1024)) & ~(kCap - 1);
        auto* x = dev<__nv_bfloat16>(static_cast<size_t>(b.n_rows) * K);
        CUDA(cudaMemcpy(x, hidden.data, static_cast<size_t>(b.n_rows) * K * 2, cudaMemcpyHostToDevice));
        b.hidden = reinterpret_cast<const uint4*>(x);
    } else {
        b.n_rows = 256;
        auto* x = dev<__nv_bfloat16>(static_cast<size_t>(b.n_rows) * K);
        for (const Shard& s : b.shards) synth_head_kernel<<<s.V, 256, 0, S>>>(s.head, s.off);
        synth_hidden_kernel<<<b.n_rows, 256, 0, S>>>(x);
        b.hidden = reinterpret_cast<const uint4*>(x);
    }
    for (const Shard& s : b.shards) s.build();

    std::vector<uint64_t> seeds, pos;
    std::vector<float> temps[3];
    const float mixed[] = {0.0f, 0.3f, 0.7f, 1.0f, 1.5f, 2.0f};
    for (int n = 0; n < b.n_rows; ++n) {
        seeds.push_back(0x9E3779B97F4A7C15ull * static_cast<uint64_t>(n / 16 + 1));
        pos.push_back(1000u + static_cast<uint64_t>(n));
        temps[0].push_back(0.0f);
        temps[1].push_back(1.0f);
        temps[2].push_back(mixed[n % 6]);
    }
    b.seeds = upload(seeds);
    b.pos = upload(pos);
    for (int cfg = 0; cfg < 3; ++cfg) b.temps[cfg] = upload(temps[cfg]);

    std::printf("%s, %d SMs, %s data, %d rows of X, %d ranks, planes 2 x %.1f MB on rank 0\n", prop.name, g_sms, b.real ? "real" : "SYNTHETIC",
                b.n_rows, g_ranks, static_cast<double>(b.shards[0].V) * g16::kRowBytes * 1e-6);
    b.reference();
    b.thresholds();
    std::vector<int> Ms(kWideM, kWideM + sizeof(kWideM) / sizeof(kWideM[0]));
    if (!wide) { Ms.resize(16); for (int i = 0; i < 16; ++i) Ms[i] = i + 1; }
    b.screen_exactness(Ms);
    for (int M : wide ? std::vector<int>{17, 32, 48, 64} : std::vector<int>{16}) b.audit(M); // every tile count
    b.poison(Ms.back());
    if (wide) {
        const bool fast = b.timing_wide();
        std::printf("EXACTNESS PASS, SPEED %s (%s data, M = 17..64)\n", fast ? "PASS" : "KILL", b.real ? "real" : "synthetic");
        return fast ? 0 : 3;
    }
    if (!b.real) {
        std::puts("EXACTNESS PASS (synthetic). No speed verdict: it needs --head and --hidden.");
        return 0;
    }
    const bool fast = b.timing();
    std::printf("EXACTNESS PASS, SPEED %s\n", fast ? "PASS" : "KILL");
    return fast ? 0 : 3;
}

} // namespace
int bench_lmhead_g16_main(int argc, char** argv) { return bench_main(argc, argv); }
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::bench_lmhead_g16_main(argc, argv); }
