// make test-dspark-prep-g16-gpu on one GB10. Checks and times the two draft-path options
//
//   DS41_DSPARK_PREP_FAST     DSpark window seed staged behind verify passes of 17..64 rows
//   DS41_DSPARK_HEAD_G16      draft head on the 4-bit plane of the target head + exact refinement, up to 56 rows
//
//   test_dspark_prep_g16_gpu [--head model-000NN.safetensors --hidden hidden.bf16] [--rank R]
//     --head    safetensors file with "head.weight", BF16 [129280, 5120]
//     --hidden  raw little-endian BF16 [N, 5120], hidden states after the final norm
//   Without them the weights are synthetic: exactness only. Real weights add quality and speed.
//
// The kernels are the shipped ones (src/runtime/16c_dspark_head_g16.cuh and the FP8 / window kernels).
// The order of the seed launches repeats run_seed_stage_body() and seed_dspark_window_prologue_graphed().
// The network is not here: the four shards of main_proj run one after another on this GPU. The commit
// copy and the graphs of the real engine are covered by make test-early-work-gpu.
//
// Must hold (exit 1): the staged window entry of a row equals the prologue's, for every batch size;
// scan logits do not depend on the batch size and stay within the certified bound of the plane; the
// refined set is the one the policy header defines; refined logits have the bits of the stock INT8
// arithmetic; nothing else changes; a second run gives the same bytes.
// Measured on real weights: agreement with the exact INT8 head, for the stock head and for this one
// (exit 4 if worse than the limits below), and time with a cold L2 (exit 3 if it does not pay).
// The fragments below expect the headers of src/ds41_tp4_runtime.cu.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <random>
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
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/04_prefill_wire_philox.cuh"
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/16_lm_head.cuh"
#include "../src/runtime/16b_lm_head_g16.cuh"
#include "../src/runtime/16c_dspark_head_g16.cuh"
#include "../src/runtime/18_dspark_kernels.cuh"

namespace ew = ds41::early_work;
namespace g16 = ds41::lmhead_g16;

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int K = g16d::K, V = g16d::V, H = kHiddenSize, kTapDim = 3 * H, kShard = H / 4;
constexpr int kFlushU4 = 4 << 20; // 64 MiB

// Limits for real weights.
constexpr double kMinTop1Loss = 0.005;  // top-1 agreement may be this much below the stock head
constexpr double kMinTop12    = 0.99;   // share of the exact top 12 with the exact logit bits
constexpr double kMinSaved    = 0.040;  // ms, at every timed row count from 5 to dg::kMaxRows

// ================================================================================ test kernels
__device__ float noise(uint64_t stream, uint64_t a, uint32_t b) { // unit variance, sum of four uniforms
    const uint64_t u = ds41::cert_p17c::philox_bits52(stream, a, b);
    const int sum = static_cast<int>(u & 8191u) + static_cast<int>((u >> 13) & 8191u) +
                    static_cast<int>((u >> 26) & 8191u) + static_cast<int>((u >> 39) & 8191u);
    return (static_cast<float>(sum) / 8192.0f - 2.0f) * 1.7320508f;
}
__device__ float synth_weight(int v, int k) { return __bfloat162float(__float2bfloat16_rn(0.01f * noise(1u, v, k))); }
__global__ void synth_head_kernel(__nv_bfloat16* head) {
    const int v = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) head[static_cast<size_t>(v) * K + k] = __float2bfloat16_rn(synth_weight(v, k));
}
__global__ void synth_hidden_kernel(__nv_bfloat16* x) {
    const int n = blockIdx.x;
    const int a = static_cast<int>(ds41::cert_p17c::philox_bits52(2u, n, 0u) % V), b = static_cast<int>(ds41::cert_p17c::philox_bits52(2u, n, 1u) % V);
    for (int k = threadIdx.x; k < K; k += blockDim.x)
        x[static_cast<size_t>(n) * K + k] = __float2bfloat16_rn(20.0f * synth_weight(a, k) + 18.0f * synth_weight(b, k) + noise(3u, n, k));
}
__global__ void synth_fp8_kernel(uint8_t* w, size_t n, uint64_t stream) { // finite E4M3 bytes, |value| < 16
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t u = ds41::cert_p17c::philox_bits52(stream, i, 5u);
        w[i] = static_cast<uint8_t>((u % 88u) | ((u >> 32) & 0x80u));
    }
}
__global__ void synth_taps_kernel(__nv_bfloat16* x) {
    for (int k = threadIdx.x; k < kTapDim; k += blockDim.x) x[static_cast<size_t>(blockIdx.x) * kTapDim + k] = __float2bfloat16_rn(noise(7u, blockIdx.x, k));
}
__global__ void flush_l2_kernel(uint4* buf) { // the L2 then holds clean lines of something else
    uint32_t sum = 0u;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) sum += buf[i].x;
    if (sum == 0xFFFFFFFFu) buf[0].x = sum;
}

// ======================================================================================== host
cudaStream_t S;
int g_sms = 48;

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
void sync() { CUDA(cudaPeekAtLastError()); CUDA(cudaStreamSynchronize(S)); }
[[noreturn]] void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    std::exit(1);
}
bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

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
struct Timer {
    cudaEvent_t ev[2];
    uint4* flush = dev<uint4>(kFlushU4);
    Timer() { CUDA(cudaEventCreate(&ev[0])); CUDA(cudaEventCreate(&ev[1])); }
    double once(const Graph& g) const { // ms, cold L2
        flush_l2_kernel<<<g_sms * 4, 256, 0, S>>>(flush);
        CUDA(cudaEventRecord(ev[0], S));
        CUDA(cudaGraphLaunch(g.exec, S));
        CUDA(cudaEventRecord(ev[1], S));
        sync();
        float ms = 0.0f;
        CUDA(cudaEventElapsedTime(&ms, ev[0], ev[1]));
        return ms;
    }
    // Median ms per graph, order 0..n-1, n-1..0 in every repetition.
    std::vector<double> run(const std::vector<std::unique_ptr<Graph>>& graphs, int reps) const {
        const int n = static_cast<int>(graphs.size());
        std::vector<std::vector<double>> t(n);
        for (int r = -2; r < reps; ++r) for (int j = 0; j < 2 * n; ++j) {
            const int i = j < n ? j : 2 * n - 1 - j;
            const double ms = once(*graphs[i]);
            if (r >= 0) t[i].push_back(ms);
        }
        std::vector<double> out;
        for (auto& v : t) out.push_back(median(v));
        return out;
    }
};

// ================================================================================ window seed
struct Seed {
    static constexpr int L = ds41::kDsparkLayers;
    Fp8WeightView main_proj{}, wkv[L]{};
    float *main_norm = nullptr, *kv_norm = nullptr, *freqs = nullptr;
    __nv_bfloat16 *taps, *tx, *ag, *x, *kv, *stage, *win;
    uint8_t *fp8, *sc;
    int32_t *pos, *row, *slot, *cpos;
    static constexpr int kRows = ew::kSeedMaxRows;

    static Fp8WeightView weight(int rows, int cols, uint64_t stream) {
        Fp8WeightView w;
        const size_t n = static_cast<size_t>(rows) * cols, ns = n / 1024;
        auto* b = dev<uint8_t>(n);
        synth_fp8_kernel<<<4096, 256, 0, S>>>(b, n, stream);
        std::vector<uint8_t> s(ns);
        for (size_t i = 0; i < ns; ++i) s[i] = static_cast<uint8_t>(118 + (i * 2654435761u >> 13) % 5); // UE8M0
        w.weight = b; w.scale = upload(s); w.rows = rows; w.cols = cols;
        return w;
    }
    Seed() {
        main_proj = weight(H, kTapDim, 11u);
        for (int m = 0; m < L; ++m) wkv[m] = weight(kHeadDim, H, 12u + m);
        std::vector<float> n1(H), n2(kHeadDim), f(32);
        for (int i = 0; i < H; ++i) n1[i] = 0.3f + 0.0001f * static_cast<float>(i % 97);
        for (int i = 0; i < kHeadDim; ++i) n2[i] = 0.8f + 0.001f * static_cast<float>(i % 53);
        for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
        main_norm = upload(n1); kv_norm = upload(n2); freqs = upload(f);
        taps = dev<__nv_bfloat16>(static_cast<size_t>(kRows) * kTapDim);
        synth_taps_kernel<<<kRows, 256, 0, S>>>(taps);
        tx = dev<__nv_bfloat16>(128 * kShard); ag = dev<__nv_bfloat16>(4 * 128 * kShard);
        x = dev<__nv_bfloat16>(128 * H); kv = dev<__nv_bfloat16>(128 * kHeadDim);
        stage = dev<__nv_bfloat16>(static_cast<size_t>(L) * kRows * kHeadDim);
        win = dev<__nv_bfloat16>(static_cast<size_t>(L) * 8 * kSwaWindow * kHeadDim);
        fp8 = dev<uint8_t>(128 * static_cast<size_t>(kTapDim)); sc = dev<uint8_t>(128 * static_cast<size_t>(kTapDim) / 32);
        pos = dev<int32_t>(128); row = dev<int32_t>(128); slot = dev<int32_t>(128); cpos = dev<int32_t>(128);
        sync();
    }
    __nv_bfloat16* window(int m) const { return win + static_cast<size_t>(m) * 8 * kSwaWindow * kHeadDim; }

    // The part both paths share: main_proj shards of all ranks, unpack, norm + quantise. `ranks` = 1 in
    // the timed graphs: what one Spark computes.
    void project(int n, int ranks) const {
        for (int r = 0; r < ranks; ++r)
            CUDA(launch_linear_fp8_prequant(fp8, sc, main_proj, ag + static_cast<size_t>(r) * n * kShard, true, n, kShard, kTapDim, r * kShard, 0, S));
        ds41::sharded::launch_unpack_rowshard_bf16(ag, x, n, kShard, S);
        ds41::dspark_p17f::dspark_main_norm_quant_5120_kernel<><<<n, 256, 0, S>>>(x, main_norm, ds41::pack::DTYPE_F32, fp8, sc, n, kRmsNormEps);
    }
    void staged(int M, int ranks = 4) const { // run_seed_stage_body
        launch_act_quant_mxfp8(taps, fp8, sc, M, kTapDim, S);
        project(M, ranks);
        for (int m = 0; m < L; ++m) {
            __nv_bfloat16* out = stage + static_cast<size_t>(m) * kRows * kHeadDim;
            CUDA(launch_linear_fp8_prequant(fp8, sc, wkv[m], out, true, M, kHeadDim, H, 0, 0, S));
            rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, S>>>(out, kv_norm, ds41::pack::DTYPE_F32, pos, freqs, nullptr, nullptr, M, kRmsNormEps);
        }
    }
    void prologue(int pad, int ranks = 4) const { // seed_dspark_window_prologue_graphed
        launch_gather_quant_taps(taps, row, fp8, sc, pad, kTapDim, S);
        project(pad, ranks);
        for (int m = 0; m < L; ++m) {
            CUDA(launch_linear_fp8_prequant(fp8, sc, wkv[m], kv, true, pad, kHeadDim, H, 0, 0, S));
            ds41::dspark_p17f::dspark_kv_norm_rope_qdq_scatter_pred_kernel<><<<pad, 256, 0, S>>>(
                kv, kv_norm, ds41::pack::DTYPE_F32, cpos, freqs, slot, window(m), pad, kRmsNormEps);
        }
    }

    void check() const {
        long entries = 0;
        std::vector<int32_t> p(kRows);
        for (int i = 0; i < kRows; ++i) p[i] = 900 * (i / 8) + 37 + i % 8; // eight slots, up to eight rows each
        CUDA(cudaMemcpy(pos, p.data(), kRows * 4, cudaMemcpyHostToDevice));
        for (int M : {2, 5, 8, 16, 17, 20, 24, 28, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64}) {
            CUDA(cudaMemset(stage, 0xEE, static_cast<size_t>(L) * kRows * kHeadDim * 2));
            staged(M);
            sync();
            const auto st = download(stage, static_cast<size_t>(L) * kRows * kHeadDim);
            for (int keep = 0; keep < 3; ++keep) { // one row per slot, about half, all
                std::vector<int32_t> r;
                for (int i = 0; i < M; ++i) if (keep == 2 || (keep == 1 ? i % 8 < 4 : i % 8 == 0)) r.push_back(i);
                const int n = static_cast<int>(r.size()), pad = ds41::dspark_p17f::select_commit_bucket(n);
                if (pad < n) fail("commit bucket");
                std::vector<int32_t> s(pad, -1), q(pad, 0);
                r.resize(pad, r[0]);
                for (int i = 0; i < n; ++i) { s[i] = r[i] / 8; q[i] = p[r[i]]; }
                CUDA(cudaMemcpy(row, r.data(), pad * 4, cudaMemcpyHostToDevice));
                CUDA(cudaMemcpy(slot, s.data(), pad * 4, cudaMemcpyHostToDevice));
                CUDA(cudaMemcpy(cpos, q.data(), pad * 4, cudaMemcpyHostToDevice));
                prologue(pad);
                sync();
                const auto w = download(win, static_cast<size_t>(L) * 8 * kSwaWindow * kHeadDim);
                for (int m = 0; m < L; ++m) for (int i = 0; i < n; ++i, ++entries) {
                    const auto* a = st.data() + (static_cast<size_t>(m) * kRows + r[i]) * kHeadDim;
                    const auto* b = w.data() + ((static_cast<size_t>(m) * 8 + s[i]) * kSwaWindow + q[i] % kSwaWindow) * kHeadDim;
                    if (std::memcmp(a, b, kHeadDim * 2) != 0)
                        fail("staged seed of " + std::to_string(M) + " rows differs from the prologue with bucket " + std::to_string(pad) +
                             ", row " + std::to_string(r[i]) + ", layer " + std::to_string(m));
                    bool any = false;
                    for (int k = 0; k < kHeadDim; ++k) any = any || (*reinterpret_cast<const uint16_t*>(a + k) & 0x7FFFu) != 0;
                    if (!any) fail("the synthetic seed is zero: the comparison would prove nothing");
                }
            }
        }
        std::printf("window seed: PASS, %ld entries bit-identical to the draft prologue, verify passes of 2..64 rows\n", entries);
    }
    void timing(const Timer& t) const {
        constexpr double mb = (static_cast<double>(kShard) * kTapDim + 3.0 * kHeadDim * H) * 1025.0 / 1024.0 * 1e-6;
        std::printf("\nwindow seed on one Spark without its all-gather (%.1f MB of weights), ms, cold L2\n", mb);
        std::printf("   verify rows   prologue, half accepted (today, inside dspark_prep)   staged, all rows (behind the verify pass)\n");
        for (int M : {20, 28, 40, 56, 64}) {
            const int pad = ds41::dspark_p17f::select_commit_bucket((M + 1) / 2);
            std::vector<std::unique_ptr<Graph>> g;
            g.push_back(std::make_unique<Graph>([&] { prologue(pad, 1); }));
            g.push_back(std::make_unique<Graph>([&] { staged(M, 1); }));
            const auto ms = t.run(g, 16);
            std::printf("   %6d        %.4f (bucket %2d)                                     %.4f\n", M, ms[0], pad, ms[1]);
        }
    }
};

// ================================================================================= draft head
struct Head {
    __nv_bfloat16* bf16 = dev<__nv_bfloat16>(static_cast<size_t>(V) * K);
    uint8_t *coarse = dev<uint8_t>(static_cast<size_t>(V) * g16::kRowBytes), *residual = dev<uint8_t>(static_cast<size_t>(V) * g16::kRowBytes);
    float *bound1 = dev<float>(V), *bound2 = dev<float>(V);
    int8_t* w8 = dev<int8_t>(static_cast<size_t>(V) * K);
    float *scale = dev<float>(V), *wnorm = dev<float>(V), *bound8 = dev<float>(V);
    ds41::dspark_p17f::DsparkHostState state{};
    int32_t* cand = dev<int32_t>(g16d::dg::kCandBytes / 4);
    float *y = dev<float>(static_cast<size_t>(g16d::dg::kMaxRows) * V), *y_ref = dev<float>(static_cast<size_t>(g16d::dg::kMaxRows) * V);
    std::vector<__nv_bfloat16> x_host;
    const __nv_bfloat16* x = nullptr;
    int n_rows = 0;

    void build() {
        g16rt::g16_build_kernel<<<V, g16::kBlocks, 0, S>>>(bf16, coarse, residual, bound1, bound2);
        rt_cert_int8_build_kernel<<<V, 256, 0, S>>>(bf16, w8, scale, wnorm, bound8, V, K);
        sync();
        CUDA(cudaFree(residual)); // only the coarse plane is used here
        residual = nullptr;
        CUDA(ds41::dspark_p17f::prepare_packed7(state, w8, scale, V, K, true));
        if (state.packed7.tiles == nullptr || state.packed7.draft5 == nullptr) fail("Packed7 / Packed5 were not built");
        if (!g16h().valid()) fail("head view");
    }
    g16d::Head g16h() const {
        g16d::Head h;
        h.coarse = coarse; h.packed = state.packed7; h.row_scale = scale; h.cand = cand; h.sms = g_sms;
        return h;
    }
    const __nv_bfloat16* at(int first) const { return x + static_cast<size_t>(first) * K; }

    void launch_new(int first, int M, float* out, int cap = -1) const { CUDA(g16d::launch(g16h(), at(first), out, M, S, cap)); }
    // Exact INT8 logits in the arithmetic of the stock head for M rows.
    void launch_exact(int first, int M, float* out) const {
        const bool ok = M <= 8 ? dspark_int8::launch_head_5120<7>(at(first), nullptr, scale, out, M, V, S, static_cast<ds41::p37d::HeadView>(state.packed7))
                               : dspark_int8::launch_dspark_int8_head(at(first), w8, scale, out, M, V, K, S);
        if (!ok) fail("exact INT8 launch");
    }
    // What the drafter runs today.
    void launch_stock(int first, int M, float* out) const {
        const bool ok = M <= 8 ? dspark_int8::launch_head_5120<7>(at(first), nullptr, scale, out, M, V, S, state.packed7)
                               : dspark_int8::launch_dspark_int8_head(at(first), w8, scale, out, M, V, K, S);
        if (!ok) fail("stock head launch");
    }

    void check();
    void quality(bool gate, int* rc) const;
    void timing(const Timer& t, int* rc) const;
};

std::vector<int> expected_set(const float* y, int cap) { // host copy of the selection
    namespace dg = g16d::dg;
    float hi = -std::numeric_limits<float>::infinity(), lo = std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) if (std::isfinite(y[v])) { hi = std::max(hi, y[v]); lo = std::min(lo, y[v]); }
    const float s = dg::bin_scale(hi, lo);
    std::vector<int> hist(dg::kBins), out;
    for (int v = 0; v < V; ++v) if (std::isfinite(y[v])) ++hist[dg::bin_of(y[v], hi, s)];
    const int cut = dg::leading_bins(hist.data(), cap);
    for (int v = 0; v < V; ++v) if (std::isfinite(y[v]) && dg::bin_of(y[v], hi, s) < cut) out.push_back(v);
    return out;
}

void Head::check() {
    namespace dg = g16d::dg;
    const auto b1 = download(bound1, V);
    // Scan of every row in batches of 8: the reference for all other batch sizes.
    std::vector<float> ref(static_cast<size_t>(n_rows) * V);
    double worst = 0.0;
    for (int first = 0; first < n_rows; first += 8) {
        launch_new(first, 8, y, 0);
        launch_exact(first, 8, y_ref);
        sync();
        const auto a = download(y, static_cast<size_t>(8) * V), e = download(y_ref, static_cast<size_t>(8) * V);
        std::copy(a.begin(), a.end(), ref.begin() + static_cast<size_t>(first) * V);
        const auto s = download(scale, V);
        for (int m = 0; m < 8; ++m) {
            double xn = 0.0;
            for (int k = 0; k < K; ++k) { const double f = __bfloat162float(x_host[static_cast<size_t>(first + m) * K + k]); xn += f * f; }
            xn = std::sqrt(xn);
            for (int v = 0; v < V; ++v) { // INT8 rounding adds at most half a step per weight
                const double lim = (static_cast<double>(b1[v]) + 0.5 * s[v] * std::sqrt(static_cast<double>(K)) * 1.001) * xn;
                const size_t i = static_cast<size_t>(m) * V + v;
                worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - e[i]) / lim);
            }
        }
    }
    if (!(worst <= 1.0)) fail("a scan logit is outside the bound of the plane");
    long refined = 0, checked = 0;
    size_t lo_set = SIZE_MAX;
    for (int M = 1; M <= dg::kMaxRows; ++M) {
        if (M > 20 && M != dg::kMaxRows && M % 16 > 1 && M % 8 != 4) continue; // every tile width, full and partly filled
        const int first = (M * 5) % (n_rows - M + 1);
        const int cap = dg::refine_cap(M);
        launch_new(first, M, y);
        launch_exact(first, M, y_ref);
        sync();
        const auto got = download(y, static_cast<size_t>(M) * V), want = download(y_ref, static_cast<size_t>(M) * V);
        const auto ids = download(cand, static_cast<size_t>(M) * cap);
        launch_new(first, M, y);
        sync();
        if (std::memcmp(got.data(), download(y, static_cast<size_t>(M) * V).data(), got.size() * 4) != 0) fail("a second run differs, M=" + std::to_string(M));
        for (int m = 0; m < M; ++m) {
            const std::string where = "M=" + std::to_string(M) + " row " + std::to_string(m);
            const float *g = got.data() + static_cast<size_t>(m) * V, *w = want.data() + static_cast<size_t>(m) * V,
                        *r = ref.data() + static_cast<size_t>(first + m) * V;
            std::vector<int> set(ids.begin() + static_cast<size_t>(m) * cap, ids.begin() + static_cast<size_t>(m + 1) * cap);
            const auto end = std::find(set.begin(), set.end(), -1);
            if (std::any_of(end, set.end(), [](int v) { return v != -1; })) fail("a hole in the id list, " + where);
            set.erase(end, set.end());
            std::sort(set.begin(), set.end());
            const auto expect = expected_set(r, cap);
            if (set != expect || set.empty()) fail("refined set of " + std::to_string(set.size()) + " tokens, expected " + std::to_string(expect.size()) + ", " + where);
            lo_set = std::min(lo_set, set.size());
            size_t next = 0;
            for (int v = 0; v < V; ++v, ++checked) {
                const bool in = next < set.size() && set[next] == v;
                next += in;
                refined += in;
                if (!same_bits(g[v], in ? w[v] : r[v]))
                    fail(std::string(in ? "refined logit differs from the stock INT8 arithmetic, " : "scan logit depends on the batch, ") + where + " token " + std::to_string(v));
            }
        }
    }
    std::printf("draft head: PASS, %ld logits; %ld refined ones have the bits of the stock INT8 head (at least %zu per row), M = 1..%d\n"
                "            largest scan error / certified bound: %.3f\n", checked, refined, lo_set, dg::kMaxRows, worst);

    // A NaN in one row must stay in that row.
    const __nv_bfloat16 nan = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
    for (int M : {5, 40}) {
        auto* cell = const_cast<__nv_bfloat16*>(at(3)) + 77;
        launch_new(0, M, y);
        sync();
        const auto clean = download(y, static_cast<size_t>(M) * V);
        CUDA(cudaMemcpy(cell, &nan, 2, cudaMemcpyHostToDevice));
        launch_new(0, M, y);
        sync();
        const auto got = download(y, static_cast<size_t>(M) * V);
        CUDA(cudaMemcpy(cell, &x_host[3 * static_cast<size_t>(K) + 77], 2, cudaMemcpyHostToDevice));
        for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v) {
            const size_t i = static_cast<size_t>(m) * V + v;
            if (m == 3 ? std::isfinite(got[i]) : !same_bits(got[i], clean[i])) fail("NaN in draft row 3 of " + std::to_string(M));
        }
    }
    std::puts("draft head: a NaN in one draft row stays in that row");
}

// DS41_DSPARK_HEAD_BF16_REFINE: the refinement from head.weight gives every bit of the one from Packed7. Checked for
// the shards of four, two and one rank, with a row of zeros and a row that has an infinity.
void bf16_refine(const __nv_bfloat16* x, int n_rows) {
    for (const int vocab : {V, g16::kVocabRows2, g16::kVocabRows1}) {
        const size_t n = static_cast<size_t>(vocab) * K;
        auto* head = dev<__nv_bfloat16>(n);
        auto *coarse = dev<uint8_t>(static_cast<size_t>(vocab) * g16::kRowBytes), *residual = dev<uint8_t>(static_cast<size_t>(vocab) * g16::kRowBytes);
        auto *b1 = dev<float>(vocab), *b2 = dev<float>(vocab), *scale = dev<float>(vocab), *wnorm = dev<float>(vocab), *b8 = dev<float>(vocab);
        auto* w8 = dev<int8_t>(n);
        auto* cand = dev<int32_t>(g16d::dg::kCandBytes / 4);
        const size_t most = static_cast<size_t>(g16d::dg::kMaxRows) * vocab;
        auto* y = dev<float>(most);
        synth_head_kernel<<<vocab, 256, 0, S>>>(head);
        sync();
        CUDA(cudaMemset(head + static_cast<size_t>(77) * K, 0, K * 2));
        const __nv_bfloat16 inf = __float2bfloat16_rn(std::numeric_limits<float>::infinity());
        CUDA(cudaMemcpy(head + static_cast<size_t>(vocab - 5) * K + 9, &inf, 2, cudaMemcpyHostToDevice));
        g16rt::g16_build_kernel<<<vocab, g16::kBlocks, 0, S>>>(head, coarse, residual, b1, b2);
        rt_cert_int8_build_kernel<<<vocab, 256, 0, S>>>(head, w8, scale, wnorm, b8, vocab, K);
        sync();
        ds41::dspark_p17f::DsparkHostState state{};
        CUDA(ds41::dspark_p17f::prepare_packed7(state, w8, scale, vocab, K, false));
        if (state.packed7.tiles == nullptr) fail("Packed7 was not built");
        CUDA(g16d::configure(vocab));
        g16d::Head h;
        h.coarse = coarse; h.packed = state.packed7; h.row_scale = scale; h.cand = cand; h.vocab_local = vocab; h.sms = g_sms;
        g16d::Head b = h;
        b.packed = {};
        b.bf16   = head;
        for (int M : {1, 5, 8, 9, 16, 20, 40, g16d::dg::kMaxRows}) {
            const size_t cells = static_cast<size_t>(M) * vocab;
            CUDA(g16d::launch(h, x + static_cast<size_t>(M % (n_rows - M)) * K, y, M, S));
            sync();
            const auto want = download(y, cells);
            // No cell may pass because the second launch did not write it.
            std::vector<uint32_t> poison(cells);
            std::memcpy(poison.data(), want.data(), cells * 4);
            for (auto& p : poison) p = ~p;
            CUDA(cudaMemcpy(y, poison.data(), cells * 4, cudaMemcpyHostToDevice));
            CUDA(g16d::launch(b, x + static_cast<size_t>(M % (n_rows - M)) * K, y, M, S));
            sync();
            if (std::memcmp(want.data(), download(y, cells).data(), cells * 4) != 0)
                fail("refinement from head.weight differs from Packed7, " + std::to_string(vocab) + " rows, M=" + std::to_string(M));
        }
        std::printf("draft head refined from head.weight: PASS, bits of Packed7 for %d vocabulary rows (Packed7 takes %.1f MiB)\n",
                    vocab, static_cast<double>(state.packed7_bytes) / 1048576.0);
        state.release_packed7();
        for (void* p : std::initializer_list<void*>{head, coarse, residual, b1, b2, scale, wnorm, b8, w8, cand, y}) CUDA(cudaFree(p));
    }
}

struct Quality { // against the exact INT8 logits of this rank's vocabulary shard
    double top1 = 0, top12 = 0, rest_mass = 0, tvd = 0, rms = 0, worst = 0;
    long n = 0, n_err = 0;
    void add(const float* e, const float* a) {
        std::vector<int> ie(V), ia(V);
        for (int v = 0; v < V; ++v) ie[v] = ia[v] = v;
        const auto by = [](const float* y) { return [y](int p, int q) { return y[p] > y[q] || (y[p] == y[q] && p < q); }; };
        std::partial_sort(ie.begin(), ie.begin() + 12, ie.end(), by(e));
        std::partial_sort(ia.begin(), ia.begin() + 12, ia.end(), by(a));
        top1 += ie[0] == ia[0];
        for (int i = 0; i < 12; ++i) top12 += (std::find(ia.begin(), ia.begin() + 12, ie[i]) != ia.begin() + 12 && same_bits(e[ie[i]], a[ie[i]])) / 12.0;
        double ze = 0, za = 0, re = 0, ra = 0, d = 0;
        for (int v = 0; v < V; ++v) { ze += std::exp(static_cast<double>(e[v]) - e[ie[0]]); za += std::exp(static_cast<double>(a[v]) - e[ie[0]]); }
        for (int v = 0; v < V; ++v) d += std::fabs(std::exp(static_cast<double>(e[v]) - e[ie[0]]) / ze - std::exp(static_cast<double>(a[v]) - e[ie[0]]) / za);
        for (int i = 12; i < V; ++i) { re += std::exp(static_cast<double>(e[ie[i]]) - e[ie[0]]); ra += std::exp(static_cast<double>(a[ia[i]]) - e[ie[0]]); }
        tvd += 0.5 * d;
        rest_mass += std::fabs(std::log(ra / re));
        for (int v = 0; v < V; ++v) if (e[v] > e[ie[0]] - 12.0f && !same_bits(e[v], a[v])) { // could still win after the Markov bias
            const double x = static_cast<double>(a[v]) - e[v];
            rms += x * x; worst = std::max(worst, std::fabs(x)); ++n_err;
        }
        ++n;
    }
    void print(const char* name) const {
        std::printf("  %-26s top-1 %7.3f %%   top-12 id+bits %7.3f %%   |dlog rest mass| %.5f   TVD %.5f   approximate logits within 12 of the best: rms %.3f, max %.2f\n",
                    name, 100 * top1 / n, 100 * top12 / n, rest_mass / n, tvd / n, n_err ? std::sqrt(rms / n_err) : 0.0, worst);
    }
};

void Head::quality(bool gate, int* rc) const {
    Quality stock, shipped8, sweep[5];
    const int caps[5] = {0, 32, 64, 96, 256};
    const int step = std::max(8, n_rows / 512 * 8 / 8 * 8);
    for (int first = 0; first + 8 <= n_rows; first += step) {
        launch_exact(first, 8, y_ref);
        sync();
        const auto e = download(y_ref, static_cast<size_t>(8) * V);
        const auto run = [&](const std::function<void()>& launch, Quality& q) {
            launch();
            sync();
            const auto a = download(y, static_cast<size_t>(8) * V);
            for (int m = 0; m < 8; ++m) q.add(e.data() + static_cast<size_t>(m) * V, a.data() + static_cast<size_t>(m) * V);
        };
        run([&] { launch_stock(first, 8, y); }, stock);
        run([&] { launch_new(first, 8, y); }, shipped8);
        for (int i = 0; i < 5; ++i) run([&] { launch_new(first, 8, y, caps[i]); }, sweep[i]);
    }
    std::printf("\nagreement with the exact INT8 head, %ld rows of X, vocabulary shard of one rank, T = 1\n", stock.n);
    stock.print("stock Packed5 (M <= 8)");
    shipped8.print("g16, 128 refined (M <= 8)");
    sweep[3].print("g16,  96 refined (M <= 16)");
    sweep[2].print("g16,  64 refined (above)");
    sweep[1].print("g16,  32 refined");
    sweep[4].print("g16, 256 refined");
    sweep[0].print("g16, scan only");
    std::puts("  Above 8 rows the stock head is exact. No proposal head can change what the target accepts as output.");
    if (!gate) return;
    const auto bad = [&](const Quality& q, double base) { return q.top1 / q.n < base - kMinTop1Loss || q.top12 / q.n < kMinTop12; };
    if (bad(shipped8, stock.top1 / stock.n) || bad(sweep[3], 1.0) || bad(sweep[2], 1.0)) { *rc = 4; std::puts("QUALITY: BELOW THE LIMIT"); }
    else std::puts("QUALITY: PASS");
}

void Head::timing(const Timer& t, int* rc) const {
    std::printf("\ndraft head, ms, cold L2 (plane %.2f MB: %.3f ms at 273 GB/s, %.3f ms at 250 GB/s)\n", g16d::dg::kPlaneBytes * 1e-6,
                g16d::dg::kPlaneBytes / 273e6, g16d::dg::kPlaneBytes / 250e6);
    std::printf("  rows   stock     g16 total   saved     g16 scan only\n");
    bool ok = true;
    for (int M : {1, 3, 5, 7, 8, 12, 16, 20, 28, 40, g16d::dg::kMaxRows}) {
        std::vector<std::unique_ptr<Graph>> g;
        g.push_back(std::make_unique<Graph>([&] { launch_stock(0, M, y); }));
        g.push_back(std::make_unique<Graph>([&] { launch_new(0, M, y); }));
        g.push_back(std::make_unique<Graph>([&] { launch_new(0, M, y, 0); }));
        const auto ms = t.run(g, 16);
        std::printf("  %3d    %.4f    %.4f      %+.4f   %.4f (%.0f GB/s)\n", M, ms[0], ms[1], ms[0] - ms[1], ms[2], g16d::dg::kPlaneBytes / ms[2] * 1e-6);
        if (M >= 5) ok = ok && ms[0] - ms[1] >= kMinSaved;
    }
    std::printf("SPEED: %s (limit: %.0f us saved from 5 to %d rows)\n", ok ? "PASS" : "KILL", kMinSaved * 1e3, g16d::dg::kMaxRows);
    if (!ok && *rc == 0) *rc = 3;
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
    if (off == std::string::npos || entry.find("\"BF16\"") == std::string::npos || entry.find("[129280,5120]") == std::string::npos)
        fail("head.weight must be BF16 [129280, 5120]");
    const uint64_t begin = std::strtoull(entry.c_str() + off + 16, nullptr, 10);
    if (begin > f.size || 8 + n + begin + static_cast<uint64_t>(kVocabSize) * K * 2 > f.size) fail("--head is truncated");
    return f.data + 8 + n + begin;
}

int test_main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0); // progress is visible in a log file
    const char *head_path = nullptr, *hidden_path = nullptr;
    int rank = 0;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        if (i + 1 < argc && a == "--head") head_path = argv[i + 1];
        else if (i + 1 < argc && a == "--hidden") hidden_path = argv[i + 1];
        else if (i + 1 < argc && a == "--rank") rank = std::atoi(argv[i + 1]);
        else fail("usage: test_dspark_prep_g16_gpu [--head FILE --hidden FILE] [--rank 0..3]");
    }
    if (!head_path != !hidden_path || rank < 0 || rank > 3) fail("--head and --hidden go together, --rank is 0..3");
    const bool real = head_path != nullptr;

    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    CUDA(cudaStreamCreate(&S));
    CUDA(g16d::configure());
    const Timer timer;
    std::printf("%s, %d SMs, %s head weights\n", prop.name, g_sms, real ? "real" : "SYNTHETIC");
    int rc = 0;
    {
        const ScopedLinearCfgOverride production(/*tc_gemv=*/true, /*binv=*/1, /*pf_attn=*/true);
        const Seed seed;
        seed.check();
        seed.timing(timer);
    }
    std::puts("");
    Head h;
    if (real) {
        const File head(head_path), hidden(hidden_path);
        const size_t bytes = static_cast<size_t>(V) * K * 2;
        CUDA(cudaMemcpy(h.bf16, find_head(head) + rank * bytes, bytes, cudaMemcpyHostToDevice));
        if (hidden.size % (K * 2) != 0 || hidden.size < 128u * K * 2) fail("--hidden must be raw BF16 [N, 5120], N >= 128");
        h.n_rows = static_cast<int>(std::min<size_t>(hidden.size / (K * 2), 512)) & ~7;
        h.x_host.resize(static_cast<size_t>(h.n_rows) * K);
        std::memcpy(h.x_host.data(), hidden.data, h.x_host.size() * 2);
        h.x = upload(h.x_host);
    } else {
        h.n_rows = 128;
        auto* x = dev<__nv_bfloat16>(static_cast<size_t>(h.n_rows) * K);
        synth_head_kernel<<<V, 256, 0, S>>>(h.bf16);
        synth_hidden_kernel<<<h.n_rows, 256, 0, S>>>(x);
        sync();
        h.x = x;
        h.x_host = download(x, static_cast<size_t>(h.n_rows) * K);
    }
    h.build();
    h.check();
    bf16_refine(h.x, h.n_rows);
    h.quality(real, &rc);
    h.timing(timer, real ? &rc : std::make_unique<int>(0).get());
    if (!real) std::puts("\nEXACTNESS PASS (synthetic weights: no verdict on quality or speed, they need --head and --hidden)");
    else std::printf("\nEXACTNESS PASS, exit code %d (0 pass, 3 too slow, 4 proposals too far from the exact head)\n", rc);
    return rc;
}

} // namespace
int dspark_prep_g16_main(int argc, char** argv) { return test_main(argc, argv); }
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::dspark_prep_g16_main(argc, argv); }
