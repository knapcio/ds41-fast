// tests/test_woa_dispatch_gpu.cu: wo_a at 49..64 decode rows on one GB10, the kernel that DS41_DECODE_M64_FAST
// bit 2 runs there against the one that ran before.
//
//   make test-woa-dispatch-gpu
//
// The bit always promised one wide pass over wo_a up to 64 rows, but the runtime handed the step to
// launch_linear_fp8_prequant from 49 rows on. tests/test_m32_fast_gpu.cu compares the wide kernel with the other
// forms of the same launcher, not with that one, so this test does: at every M from 49 to 64, for the head
// groups of each rank of three and four, PDL off and on, finite and arbitrary FP8 activations. Every output byte
// must match, a row must not depend on M, and nothing behind the output may change. Then 40 layers with cold
// weights are timed, both ways in turn. Weights are synthetic. Nothing here says what a step gains.
//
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
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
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

namespace df = ds41::decode_fused;

#define GPU(...) do { const cudaError_t ec = (__VA_ARGS__); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(ec)); std::exit(2); } } while (0)

constexpr int R = kOLoraRank, K = tp::kGroupInDim, Groups = kOGroups;
constexpr int Lo = 49, Hi = 64, Guard = 4096;
constexpr int MaxGroups = tp::max_attn_shard(3).groups;
constexpr size_t W = size_t(Groups) * R * K;                      // the whole wo_a of a layer
constexpr size_t Mid = size_t(Hi) * MaxGroups * R, Out = Mid + Mid / 32;

cudaStream_t S{};
uint8_t *w{}, *sw{}, *act{}, *asc{}, *out{};
int comparisons = 0;

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
// 0: any byte, with the NaNs of E4M3. 1: finite E4M3. 2: UE8M0 near one. 3: UE8M0 from 2^-40 to 2^39.
__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 0 ? uint8_t(x >> 9) : kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127))
             : kind == 2 ? uint8_t(119 + x % 9) : uint8_t(87 + x % 80);
    }
}
void fill(uint8_t* p, size_t n, uint32_t seed, int kind) {
    fill_kernel<<<2048, 256, 0, S>>>(p, n, seed, kind);
    GPU(cudaGetLastError());
}

struct Shard { int world, rank, groups, base; };
std::vector<Shard> shards() {
    std::vector<Shard> v;
    for (int world : {3, 4}) for (int rank = 0; rank < world; ++rank) {
        const auto s = tp::attn_shard(rank, world);
        v.push_back({world, rank, s.groups, s.group_first});
    }
    return v;
}

enum Path { Before, Wide, WidePdl };
void launch(Path path, const Shard& s, int m, size_t layer) {
    const uint8_t *wl = w + layer * W, *sl = sw + layer * (W / 1024);
    uint8_t* mid = out;
    uint8_t* sc = out + size_t(m) * s.groups * R; // as in run_attention_sublayer: the scales follow the rows
    if (path == Before) {
        Fp8WeightView v{};
        v.weight = wl;
        v.scale = sl;
        v.rows = Groups * R;
        v.cols = K;
        GPU(launch_linear_fp8_prequant(act, asc, v, nullptr, true, m, R, K, s.base * R, 0, S, s.groups, s.groups * K, K,
                                       s.groups * R, R, R, mid, sc));
        return;
    }
    const unsigned mask = m32_fast::join(0u, m32_fast::kDefaultMask64);
    const auto load = df::wo_a_load_for(df::DenseLoad::Wide, mask, m, R, K, s.base * R, act, asc, wl, sl);
    if (!df::wo_a_in_p12(m, false, load) || load != df::DenseLoad::Wide) {
        std::fprintf(stderr, "FAIL the wide kernel does not take M=%d\n", m);
        std::exit(1);
    }
    GPU(df::launch_wo_a_fp8_p12(act, asc, wl, sl, mid, sc, m, R, K, s.groups, s.base * R, S, path == WidePdl ? 1 : 0,
                                df::DenseLoad::Wide, mask));
}

std::vector<uint8_t> run(Path path, const Shard& s, int m) {
    GPU(cudaMemsetAsync(out, 0x35 + path, Out + Guard, S));
    launch(path, s, m, 0);
    GPU(cudaStreamSynchronize(S));
    std::vector<uint8_t> b(Out + Guard);
    GPU(cudaMemcpy(b.data(), out, b.size(), cudaMemcpyDeviceToHost));
    const size_t used = size_t(m) * s.groups * R * 33 / 32;
    for (size_t i = used; i < b.size(); ++i) if (b[i] != 0x35 + path) {
        std::fprintf(stderr, "FAIL write behind the output: world %d rank %d M=%d byte %zu\n", s.world, s.rank, m, i - used);
        std::exit(1);
    }
    b.resize(used);
    return b;
}

void parity(int act_kind, int scale_kind) {
    for (const Shard& s : shards()) {
        fill(act, size_t(Hi) * MaxGroups * K, 41u + uint32_t(s.rank), act_kind);
        fill(asc, size_t(Hi) * MaxGroups * K / 32, 53u, scale_kind);
        const size_t cols = size_t(s.groups) * R;
        std::vector<uint8_t> widest;
        for (int m = Hi; m >= Lo; --m) {
            const auto before = run(Before, s, m);
            if (m == Hi) widest = before;
            size_t live = 0;
            for (uint8_t b : before) live += (b & 127) != 0;
            bool ok = live > before.size() / 4; // not an output of zeros
            for (Path p : {Wide, WidePdl}) {
                const auto got = run(p, s, m);
                ok = ok && got == before;
                ++comparisons;
            }
            for (int r = 0; r < m; ++r) {
                ok = ok && !std::memcmp(&before[r * cols], &widest[r * cols], cols) &&
                     !std::memcmp(&before[m * cols + r * cols / 32], &widest[Hi * cols + r * cols / 32], cols / 32);
            }
            if (!ok) {
                std::fprintf(stderr, "FAIL world %d rank %d M=%d activations %d scales %d\n", s.world, s.rank, m, act_kind, scale_kind);
                std::exit(1);
            }
        }
    }
}

void bench(size_t layers) {
    std::printf("\nwo_a, %zu layers, cold weights, median ms of 31 (rank 0)\n%5s %3s %9s %9s %9s\n", layers, "world", "M", "before",
                "wide", "wide+PDL");
    for (int world : {3, 4}) for (int m : {48 + 1, 52, 56, 60, 64}) {
        const Shard s{world, 0, tp::attn_shard(0, world).groups, 0};
        std::vector<double> t[3];
        for (int i = 0; i < 33; ++i) for (int k = 0; k < 3; ++k) {
            const Path p = Path((i + k) % 3);
            GPU(cudaStreamSynchronize(S));
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t l = 0; l < layers; ++l) launch(p, s, m, l);
            GPU(cudaStreamSynchronize(S));
            if (i >= 2) t[p].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        for (auto& v : t) std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        std::printf("%5d %3d %9.3f %9.3f %9.3f\n", world, m, t[0][t[0].size() / 2], t[1][t[1].size() / 2], t[2][t[2].size() / 2]);
    }
}
} // namespace

int woa_dispatch_main(size_t layers) {
    GPU(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    const auto alloc = [](size_t n) { void* p{}; GPU(cudaMalloc(&p, n)); return static_cast<uint8_t*>(p); };
    w = alloc(layers * W);
    sw = alloc(layers * W / 1024);
    act = alloc(size_t(Hi) * MaxGroups * K);
    asc = alloc(size_t(Hi) * MaxGroups * K / 32);
    out = alloc(Out + Guard);
    fill(w, layers * W, 17u, 1);
    fill(sw, layers * W / 1024, 29u, 2);
    parity(1, 2);
    parity(1, 3);
    parity(0, 2);
    std::printf("PASS wo_a at 49..64 rows: %d comparisons, every byte as before, for each rank of three and four\n", comparisons);
    if (layers > 1) bench(layers);
    return 0;
}
} // namespace ds41::runtime

int main() { return ds41::runtime::woa_dispatch_main(ds41::kNumLayers); }
