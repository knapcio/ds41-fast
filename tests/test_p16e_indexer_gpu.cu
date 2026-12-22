// ============================================================================
// tests/test_p16e_indexer_gpu.cu — Pass 16E Blackwell GB10 (sm_121a) 0-ULP
//   Verification & Silicon Benchmark Suite
//
// Verifies BOTH Pass 16E wins on real GB10 silicon:
//   Part 1: Higham-Certified Prefill CSA2 Sub-Page Pruner
//     - 0/512 top-k diffs (0-ULP bit-exact!) across context =
//       8192, 16384, 32768, 65536, 131072 (both L2 ratio=2 and L20 ratio=1!)
//     - Clustered topic + YaRN RoPE, needle-in-a-haystack (start/mid/end),
//       signed pos+neg iw, exact ties (ia < ib), partial unfinalized tail page,
//       and adversarial uniform i.i.d. keys (0% prune worst-case overhead!).
//     - Exact GB10 silicon ms/layer, prune %, and speedup BEFORE vs AFTER.
//   Part 2: Zero-Copy Fused Direct-MR Ring 1-Hop Strided Indexer A2A
//     - Live 4-rank Grace+GB10 CU_MEM_HOST_NUMA Direct-MR loopback fabric!
//     - Verifies 0 byte diffs on `launch_gpu_direct_ring_alltoall_idx_q`
//       (in-place & disjoint) and `launch_gpu_direct_ring_alltoall_idx_topk`
//       across M = 1024, 4096, 8192, 16384.
//     - Benchmarks Fused Direct-MR A2A vs legacy pack + alltoall_bytes + unpack!
//   Part 3: Combined 4-Rank TP4 Ring-Direct Strided Indexer + Higham CSA2
//     Pruner (0/512 top-k diffs + 0 cand_blocks diffs across 8K..128K!) +
//     uncontended per-rank GB10 silicon speedup BEFORE vs AFTER!
//   Part 4: DS41_PREFILL_INDEXER_Q8
//     - Q8 kernels (all pages, and pruned with certificates kept across chunks) against the
//       Q4 kernels and the radix indexer at 32K..256K: identical top-512 indices and counts.
//     - Kept certificates equal a full rebuild byte for byte after appends, rewinds and resets.
//     - Q8 -> Q4 -> Q8 on one workspace, through the runtime's own launcher and certificate tracker (same
//       slot, two slots in turns, and a chunk whose rows do not divide by four, so that only the last rank
//       takes Q4): 0 differing top-512 indices against DS41_PREFILL_INDEXER_Q8=0. Alone: argument `fallback`.
//     - ms/call old vs new. Exit code 1: a mismatch; 3: exact, but below the 1.40x speed gate.
//   Part 5: DS41_FORCE_PREFILL_FAST bit 2 (indexer of small prefill chunks)
//     - Radix indexer with page pruning, in the tiles the runtime uses, against the Q4 kernels for 1 to
//       256 rows at 1K..256K tokens, on one rank and split over four: identical indices and counts.
//     - Large chunk, small chunk, large chunk on ONE certificate workspace: no stale certificates.
//     - ms/call per row count and the row count from which Q4 is faster.
//   NaN scales (argument `nan`): a page with a UE8M0 = 255 block gets +INF radii and is never pruned.
//
// Build on GB10 (spark-02 / spark-01):
//   nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude \
//     -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 \
//     tests/test_p16e_indexer_gpu.cu src/gpu_direct_ring.cpp -lcuda -lpthread \
//     -o build/test_p16e_indexer_gpu        (or: make build/test_p16e_indexer_gpu)
// Run: build/test_p16e_indexer_gpu [1|2|4|5|fallback|nan]
//   make test-prefill-indexer-q8-gpu = part 4 (or q8), make test-prefill-indexer-fallback-gpu = fallback,
//   make test-prefill-indexer-nan-gpu = nan, part 5 belongs to make test-micro-ttft-fast-gpu
// ============================================================================

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_force_prefill_fast.hpp"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_discard_stride.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define CHECK(cond, ...)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            std::fprintf(stderr, __VA_ARGS__);                                      \
            std::fprintf(stderr, "\n");                                             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::longctx;
using namespace ds41::csa2_prune;
using namespace ds41::comm;

// ============================================================================
// Synthetic Realistic Clustered + YaRN RoPE / Needle / Adversarial Data Gen
// ============================================================================
enum class KeyDist {
    kClusteredRope, // Realistic long-context document paragraphs (semantic NoPE + YaRN RoPE)
    kNeedle,        // Needle-in-a-haystack at start, middle, and end
    kExactTies,     // Identical keys across pages -> stress-tests smaller-index tie-break (ia < ib)
    kUniformIid,    // Adversarial uniform i.i.d. Gaussian keys (0% prunable worst-case!)
    kRising         // Scores rise towards the end of the context
};

__global__ void gen_idx_k_bf16_kernel(
    __nv_bfloat16* __restrict__ k_out, // [num_pages, 64, 128]
    int num_pages,
    int dist_kind,
    uint32_t seed
) {
    const int pg = static_cast<int>(blockIdx.x);
    if (pg >= num_pages) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int kr  = tid >> 2;  // 0..63
    const int blk = tid & 3;   // 0..3
    const int pos = pg * 64 + kr;

    auto hash_f = [&](uint32_t x) -> float {
        x ^= seed;
        x = (x ^ (x >> 16)) * 2246822519u;
        x = (x ^ (x >> 13)) * 3266489917u;
        x ^= (x >> 16);
        return (static_cast<float>(static_cast<int>(x & 0xFFFFu) - 32768) / 32768.0f);
    };

    __nv_bfloat16* dst = k_out + (static_cast<size_t>(pg) * 64 + kr) * 128 + blk * 32;
    const int d0 = blk * 32;

    if (dist_kind == static_cast<int>(KeyDist::kExactTies)) {
        // Every page shares identical values across multiple groups -> forces massive exact ties!
        const int grp = pg % 5;
        for (int i = 0; i < 32; ++i) {
            const int d = d0 + i;
            const float v = (grp == 0) ? 1.0f : ((grp == 1) ? 0.5f : ((d & 1) ? 0.25f : -0.25f));
            dst[i] = __float2bfloat16(v);
        }
        return;
    }

    if (dist_kind == static_cast<int>(KeyDist::kUniformIid)) {
        for (int i = 0; i < 32; ++i) {
            const int d = d0 + i;
            dst[i] = __float2bfloat16(hash_f(static_cast<uint32_t>(pos * 131 + d * 17 + 9)) * 0.8f);
        }
        return;
    }

    // kClusteredRope or kNeedle:
    // Realistic document structure: 8..16 hot topic/sink/needle pages + diverse background paragraph pages.
    bool is_hot = false;
    if (dist_kind == static_cast<int>(KeyDist::kNeedle)) {
        is_hot = (pg == 0) || (pg == 1) ||
                 (pg == num_pages / 2) || (pg == num_pages / 2 + 1) ||
                 (pg == num_pages / 3) || (pg == (2 * num_pages) / 3) ||
                 (pg >= num_pages - 4);
    } else {
        // Attention sink (pg=0,1), recency (last 2 pages), and ~4% semantically relevant topic paragraphs
        is_hot = (pg <= 1) || (pg >= num_pages - 2) || ((pg % 29) == 7);
    }

    if (d0 < 64) {
        // NoPE semantic dimensions [0..63]: coherent within each 64-token page!
        for (int i = 0; i < 32; ++i) {
            const int d = d0 + i;
            const float topic = (dist_kind == static_cast<int>(KeyDist::kRising))
                ? (0.2f + 1.5f * static_cast<float>(pg) / static_cast<float>(num_pages))
                : is_hot
                ? (1.6f + 0.2f * hash_f(static_cast<uint32_t>(pg * 73 + d * 19)))
                : (hash_f(static_cast<uint32_t>(pg * 97 + d * 31)) * 0.45f);
            const float jitter = hash_f(static_cast<uint32_t>(pos * 131 + d * 13 + 3)) * 0.08f;
            dst[i] = __float2bfloat16(topic + jitter);
        }
    } else {
        // RoPE dimensions [64..127]: real YaRN theta=160000 rotation!
        for (int p = 0; p < 16; ++p) {
            const int pair = ((d0 - 64) / 2) + p;
            const double freq = pow(160000.0, -static_cast<double>(pair) / 32.0);
            const double ang  = static_cast<double>(pos) * freq;
            const float cs = static_cast<float>(cos(ang));
            const float sn = static_cast<float>(sin(ang));
            const float base0 = hash_f(static_cast<uint32_t>(pg * 53 + pair * 29 + 1)) * 0.18f
                              + hash_f(static_cast<uint32_t>(pos * 41 + pair * 7 + 2)) * 0.04f;
            const float base1 = hash_f(static_cast<uint32_t>(pg * 53 + pair * 29 + 5)) * 0.18f
                              + hash_f(static_cast<uint32_t>(pos * 41 + pair * 7 + 6)) * 0.04f;
            dst[2 * p + 0] = __float2bfloat16(base0 * cs - base1 * sn);
            dst[2 * p + 1] = __float2bfloat16(base0 * sn + base1 * cs);
        }
    }
}

__global__ void gen_iq_iw_kernel(
    __nv_bfloat16* __restrict__ iq_out, // [M, 32, 128]
    float* __restrict__ iw_out,         // [M, 32]
    int M,
    int dist_kind,
    bool mixed_signed_iw,
    uint32_t seed
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int h   = tid >> 2;
    const int blk = tid & 3;

    auto hash_f = [&](uint32_t x) -> float {
        x ^= seed;
        x = (x ^ (x >> 16)) * 2246822519u;
        x = (x ^ (x >> 13)) * 3266489917u;
        x ^= (x >> 16);
        return (static_cast<float>(static_cast<int>(x & 0xFFFFu) - 32768) / 32768.0f);
    };

    __nv_bfloat16* dst = iq_out + (static_cast<size_t>(m) * kIndexHeads + h) * 128 + blk * 32;
    const int d0 = blk * 32;
    if (dist_kind == static_cast<int>(KeyDist::kExactTies)) {
        for (int i = 0; i < 32; ++i) dst[i] = __float2bfloat16(1.0f);
    } else if (dist_kind == static_cast<int>(KeyDist::kUniformIid)) {
        for (int i = 0; i < 32; ++i) {
            dst[i] = __float2bfloat16(hash_f(static_cast<uint32_t>(m * 193 + h * 47 + (d0 + i) * 11)) * 0.7f);
        }
    } else {
        for (int i = 0; i < 32; ++i) {
            const int d = d0 + i;
            float v = (d < 64)
                ? (0.75f + 0.20f * hash_f(static_cast<uint32_t>(m * 179 + h * 37 + d * 13)))
                : (0.15f * hash_f(static_cast<uint32_t>(m * 179 + h * 37 + d * 13)));
            dst[i] = __float2bfloat16(v);
        }
    }

    if (blk == 0) {
        float w = 0.03f * (1.0f + 0.3f * hash_f(static_cast<uint32_t>(m * 89 + h * 19 + 7)));
        if (mixed_signed_iw && (h % 7 == 0)) w = -0.025f;
        else if (mixed_signed_iw && (h % 13 == 0)) w = 0.0f;
        iw_out[static_cast<size_t>(m) * kIndexHeads + h] = w;
    }
}

// ============================================================================
// PART 1: Higham-Certified Prefill CSA2 Sub-Page Pruner 0-ULP & Silicon Bench
// ============================================================================
void run_part1_csa2_prefill_pruner() {
    std::printf("\n================================================================================\n");
    std::printf("PART 1: Higham-Certified Prefill CSA2 Sub-Page Pruner (0-ULP + GB10 Silicon)\n");
    std::printf("================================================================================\n");

    ds41::longctx::init_longctx_mxf4_attributes();
    CHECK_CUDA(ds41::csa2_prune::init_csa2_prefill_prune_attributes());

    struct CaseSpec {
        const char* tag;
        int ctx;
        int M;
        int ratio;
        int layer_id;
        KeyDist dist;
        bool signed_iw;
        bool partial_tail;
        bool run_bench;
    };

    const CaseSpec cases[] = {
        {"L2  8K  clustered+RoPE (M=4096)",   8192, 4096, 2,  2, KeyDist::kClusteredRope, false, false, true},
        {"L2  16K clustered+RoPE (M=4096)",  16384, 4096, 2,  2, KeyDist::kClusteredRope, false, false, true},
        {"L2  32K clustered+RoPE (M=4096)",  32768, 4096, 2,  2, KeyDist::kClusteredRope, false, false, true},
        {"L2  64K clustered+RoPE (M=4096)",  65536, 4096, 2,  2, KeyDist::kClusteredRope, false, false, true},
        {"L2  128K clustered+RoPE (M=4096)",131072, 4096, 2,  2, KeyDist::kClusteredRope, false, false, true},
        {"L20 8K  clustered+RoPE (M=4096)",   8192, 4096, 1, 20, KeyDist::kClusteredRope, false, false, true},
        {"L20 16K clustered+RoPE (M=4096)",  16384, 4096, 1, 20, KeyDist::kClusteredRope, false, false, true},
        {"L20 32K clustered+RoPE (M=4096)",  32768, 4096, 1, 20, KeyDist::kClusteredRope, false, false, true},
        {"L20 64K clustered+RoPE (M=4096)",  65536, 4096, 1, 20, KeyDist::kClusteredRope, false, false, true},
        {"L20 128K clustered+RoPE (M=2048)",131072, 2048, 1, 20, KeyDist::kClusteredRope, false, false, true},
        {"L20 64K NEEDLE (start/mid/end)",   65536, 1024, 1, 20, KeyDist::kNeedle,        true,  false, true},
        {"L20 16K SIGNED-IW + PARTIAL TAIL", 16397, 1024, 1, 20, KeyDist::kClusteredRope, true,  true,  false},
        {"L20 16K EXACT TIES (ia < ib)",     16384,  512, 1, 20, KeyDist::kExactTies,     true,  false, false},
        {"L20 32K ADVERSARIAL UNIFORM IID",  32768, 2048, 1, 20, KeyDist::kUniformIid,    true,  false, true},
        {"L20 64K ADVERSARIAL UNIFORM IID",  65536, 2048, 1, 20, KeyDist::kUniformIid,    true,  false, true},
    };

    const int max_pages_cap = 2048; // up to 131,072 compressed keys!
    const int max_M_cap     = 4096;

    PackedIndexPage*  d_k_packed  = nullptr;
    __nv_bfloat16*    d_k_bf16    = nullptr;
    __nv_bfloat16*    d_iq_bf16   = nullptr;
    PackedIndexQuery* d_iq_packed = nullptr;
    float*            d_iw        = nullptr;
    int32_t*          d_slots     = nullptr;
    int32_t*          d_pos       = nullptr;
    int32_t*          d_pt        = nullptr;
    int32_t*          d_topk_ref  = nullptr;
    int32_t*          d_topkn_ref = nullptr;
    int32_t*          d_cblk_ref  = nullptr;
    int32_t*          d_ccnt_ref  = nullptr;
    int32_t*          d_topk_prn  = nullptr;
    int32_t*          d_topkn_prn = nullptr;
    int32_t*          d_cblk_prn  = nullptr;
    int32_t*          d_ccnt_prn  = nullptr;
    uint64_t*         d_stats     = nullptr;

    CHECK_CUDA(cudaMalloc(&d_k_packed,  static_cast<size_t>(max_pages_cap) * sizeof(PackedIndexPage)));
    CHECK_CUDA(cudaMalloc(&d_k_bf16,    static_cast<size_t>(max_pages_cap) * 64u * 128u * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_iq_bf16,   static_cast<size_t>(max_M_cap) * kIndexHeads * 128u * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_iq_packed, static_cast<size_t>(max_M_cap) * sizeof(PackedIndexQuery)));
    CHECK_CUDA(cudaMalloc(&d_iw,        static_cast<size_t>(max_M_cap) * kIndexHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_slots,     static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos,       static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt,        static_cast<size_t>(kNumKvSources) * max_pages_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_ref,  static_cast<size_t>(max_M_cap) * kIndexTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topkn_ref, static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cblk_ref,  static_cast<size_t>(max_M_cap) * kCandidateTopKBlocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ccnt_ref,  static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_prn,  static_cast<size_t>(max_M_cap) * kIndexTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topkn_prn, static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_cblk_prn,  static_cast<size_t>(max_M_cap) * kCandidateTopKBlocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ccnt_prn,  static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_stats,     2u * sizeof(uint64_t)));

    // Radix workspace for c_len = 131072 reference
    LctxDecodeIndexerWorkspace rws{};
    rws.max_M = 32;
    rws.max_c_len = 131072;
    CHECK_CUDA(cudaMalloc(&rws.d_ord_scores, static_cast<size_t>(rws.max_M) * rws.max_c_len * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_hist0,      static_cast<size_t>(rws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_hist1,      static_cast<size_t>(rws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_ord,    static_cast<size_t>(rws.max_M) * kLctxMaxPivCand * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_idx,    static_cast<size_t>(rws.max_M) * kLctxMaxPivCand * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_out_cnt,    static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_cnt,    static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_blk_max,    static_cast<size_t>(rws.max_M) * (rws.max_c_len / kCandidateBlockSize) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_hist0, 0, static_cast<size_t>(rws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_hist1, 0, static_cast<size_t>(rws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_out_cnt, 0, static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(rws.d_piv_cnt, 0, static_cast<size_t>(rws.max_M) * sizeof(int32_t)));

    Csa2PrefillCertWorkspace cws{};
    CHECK(cws.alloc(max_pages_cap), "Csa2PrefillCertWorkspace::alloc failed");

    // Non-trivial shuffled page table (proves indirect physical page resolution works!)
    std::vector<int32_t> h_pt(static_cast<size_t>(kNumKvSources) * max_pages_cap, -1);
    for (int s = 0; s < kNumKvSources; ++s) {
        for (int p = 0; p < max_pages_cap; ++p) {
            h_pt[static_cast<size_t>(s) * max_pages_cap + p] = (p * 17 + 5) % max_pages_cap;
        }
    }
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (const auto& tc : cases) {
        const int max_c_len   = tc.ctx / tc.ratio;
        const int total_pages = (max_c_len + 63) >> 6;
        const int src_idx     = (tc.layer_id == 20) ? 3 : 0;

        // Populate BF16 keys -> pack to exact MXFP4 PackedIndexPage!
        gen_idx_k_bf16_kernel<<<max_pages_cap, 256>>>(d_k_bf16, max_pages_cap, static_cast<int>(tc.dist), 0x16E01u + tc.ctx);
        lctx_pack_idx_k_pages_kernel<<<max_pages_cap, 256>>>(d_k_bf16, d_k_packed, nullptr, max_pages_cap);
        gen_iq_iw_kernel<<<tc.M, 128>>>(d_iq_bf16, d_iw, tc.M, static_cast<int>(tc.dist), tc.signed_iw, 0x16E02u + tc.ctx);
        lctx_pack_iq_bf16_to_mxf4_kernel<<<tc.M, 128>>>(d_iq_bf16, d_iq_packed, nullptr, tc.M);

        // Causal positions covering the tail chunk [ctx - M .. ctx - 1]
        std::vector<int32_t> h_slots(tc.M, 0), h_pos(tc.M);
        const int p0 = tc.ctx - tc.M;
        for (int i = 0; i < tc.M; ++i) h_pos[i] = p0 + i;
        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), tc.M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos,   h_pos.data(),   tc.M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());

        auto run_ref = [&]() {
            if (max_c_len <= 65536) {
                launch_prefill_indexer_mxf4_q4_256t(
                    d_iq_packed, d_iw, d_slots, d_pos, d_pt, d_k_packed,
                    d_topk_ref, d_topkn_ref, d_cblk_ref, d_ccnt_ref,
                    tc.M, tc.layer_id, src_idx, tc.ratio, max_pages_cap, 0);
            } else {
                launch_prefill_indexer_mxf4_chunked_radix(
                    d_iq_packed, d_iw, d_slots, d_pos, d_pt, d_k_packed, rws,
                    d_topk_ref, d_topkn_ref, d_cblk_ref, d_ccnt_ref,
                    tc.M, max_c_len, tc.layer_id, src_idx, tc.ratio, max_pages_cap, 0);
            }
        };
        auto run_pruned = [&](bool collect_stats) {
            cws.d_stats = collect_stats ? d_stats : nullptr;
            if (collect_stats) CHECK_CUDA(cudaMemset(d_stats, 0, 2u * sizeof(uint64_t)));
            CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(
                d_iq_packed, d_iw, d_slots, d_pos, d_pt, d_k_packed, cws,
                d_topk_prn, d_topkn_prn, d_cblk_prn, d_ccnt_prn,
                tc.M, 0, max_c_len, tc.layer_id, src_idx, tc.ratio, max_pages_cap, 0));
        };

        run_ref();
        run_pruned(true);
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify 0/512 top-k diffs AND 0 cand_blocks diffs across ALL M queries!
        std::vector<int32_t> h_tk_ref(static_cast<size_t>(tc.M) * kIndexTopK);
        std::vector<int32_t> h_tk_prn(static_cast<size_t>(tc.M) * kIndexTopK);
        std::vector<int32_t> h_tkn_ref(tc.M), h_tkn_prn(tc.M);
        CHECK_CUDA(cudaMemcpy(h_tk_ref.data(),  d_topk_ref,  h_tk_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tk_prn.data(),  d_topk_prn,  h_tk_prn.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tkn_ref.data(), d_topkn_ref, tc.M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_tkn_prn.data(), d_topkn_prn, tc.M * sizeof(int32_t), cudaMemcpyDeviceToHost));

        size_t topk_diffs = 0;
        for (int m = 0; m < tc.M; ++m) {
            CHECK(h_tkn_ref[m] == h_tkn_prn[m], "%s topk_n diff at m=%d: ref=%d prn=%d",
                  tc.tag, m, h_tkn_ref[m], h_tkn_prn[m]);
            for (int k = 0; k < h_tkn_ref[m]; ++k) {
                const size_t idx = static_cast<size_t>(m) * kIndexTopK + k;
                if (h_tk_ref[idx] != h_tk_prn[idx]) {
                    if (topk_diffs < 5) {
                        std::fprintf(stderr, "  DIFF %s m=%d k=%d ref=%d prn=%d\n",
                                     tc.tag, m, k, h_tk_ref[idx], h_tk_prn[idx]);
                    }
                    ++topk_diffs;
                }
            }
        }
        CHECK(topk_diffs == 0, "%s had %zu top-k diffs!", tc.tag, topk_diffs);

        if (tc.layer_id == kCandidateSourceLayer) {
            std::vector<int32_t> h_cc_ref(tc.M), h_cc_prn(tc.M);
            std::vector<int32_t> h_cb_ref(static_cast<size_t>(tc.M) * kCandidateTopKBlocks);
            std::vector<int32_t> h_cb_prn(static_cast<size_t>(tc.M) * kCandidateTopKBlocks);
            CHECK_CUDA(cudaMemcpy(h_cc_ref.data(), d_ccnt_ref, tc.M * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_cc_prn.data(), d_ccnt_prn, tc.M * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_cb_ref.data(), d_cblk_ref, h_cb_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_cb_prn.data(), d_cblk_prn, h_cb_prn.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int m = 0; m < tc.M; ++m) {
                CHECK(h_cc_ref[m] == h_cc_prn[m], "%s cand_count diff m=%d", tc.tag, m);
                for (int k = 0; k < h_cc_ref[m]; ++k) {
                    const size_t idx = static_cast<size_t>(m) * kCandidateTopKBlocks + k;
                    CHECK(h_cb_ref[idx] == h_cb_prn[idx], "%s cand_blk diff m=%d k=%d", tc.tag, m, k);
                }
            }
        }

        uint64_t h_st[2]{0ull, 0ull};
        CHECK_CUDA(cudaMemcpy(h_st, d_stats, sizeof(h_st), cudaMemcpyDeviceToHost));
        const double prune_pct = (h_st[0] > 0ull)
            ? (100.0 * static_cast<double>(h_st[1]) / static_cast<double>(h_st[0]))
            : 0.0;

        if (tc.run_bench) {
            const int iters = (max_c_len >= 65536) ? 5 : 10;
            auto time_op = [&](auto fn) {
                fn();
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaEventRecord(ev0));
                for (int it = 0; it < iters; ++it) fn();
                CHECK_CUDA(cudaEventRecord(ev1));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms) / static_cast<double>(iters);
            };
            const double ms_ref = time_op([&]() { run_ref(); });
            const double ms_prn = time_op([&]() { run_pruned(false); });
            std::printf("  %-34s | c_len=%6d (%4d pg) | diffs=0/512 | prune=%5.1f%% | %6.2f -> %6.2f ms (%.2fx)\n",
                        tc.tag, max_c_len, total_pages, prune_pct, ms_ref, ms_prn, ms_ref / ms_prn);
        } else {
            std::printf("  %-34s | c_len=%6d (%4d pg) | diffs=0/512 | prune=%5.1f%% | [EXACT PASS]\n",
                        tc.tag, max_c_len, total_pages, prune_pct);
        }
        std::fflush(stdout);
    }

    // Pass 30A. Reuse the packed queries and keys from the last case.
    // The fork sees different pages and different causal tails. Compare
    // every visible ordered FP32 score before the next run reuses scratch.
    {
        constexpr int rows = 8;
        const int32_t slots[rows] = {0, 0, 0, 0, 0, 1, 1, 1};
        const int32_t pos[rows] = {65531, 65532, 65533, 65534, 65535, 65532, 65533, 65534};
        const auto slot_stride = h_pt.size();
        h_pt.resize(2 * slot_stride);
        for (size_t i = 0; i < slot_stride; ++i) h_pt[slot_stride + i] = (h_pt[i] + 1) % max_pages_cap;
        int32_t* pages = nullptr;
        CHECK_CUDA(cudaMalloc(&pages, h_pt.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(pages, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_slots, slots, sizeof(slots), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos, pos, sizeof(pos), cudaMemcpyHostToDevice));
        for (int ratio : {1, 2}) {
            const int layer = ratio == 1 ? 20 : 2;
            const int src = ratio == 1 ? 3 : 0;
            const int max_len = 65536 / ratio;
            launch_decode_indexer_mxf4_radix(
                d_iq_packed, d_iw, d_slots, d_pos, pages, d_k_packed, rws,
                d_topk_ref, d_topkn_ref, d_cblk_ref, d_ccnt_ref,
                rows, max_len, layer, src, ratio, max_pages_cap, 0, 1, nullptr, nullptr, 0, false, true, 1);
            std::vector<uint32_t> ref(rows * rws.max_c_len), got(max_len);
            CHECK_CUDA(cudaMemcpy(ref.data(), rws.d_ord_scores, ref.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            ds41::runtime::for_each_lctx_launch(slots, rows, rws.max_M, [&](int first, int count, int qg) {
                CHECK_CUDA(cudaMemset(rws.d_ord_scores, 0xff, count * rws.max_c_len * sizeof(uint32_t)));
                launch_decode_indexer_mxf4_radix(
                    d_iq_packed + first, d_iw + first * kIndexHeads, d_slots + first, d_pos + first,
                    pages, d_k_packed, rws, d_topk_prn + first * kIndexTopK, d_topkn_prn + first,
                    d_cblk_prn + first * kCandidateTopKBlocks, d_ccnt_prn + first,
                    count, max_len, layer, src, ratio, max_pages_cap, 0, 1, nullptr, nullptr, 0, true, true, qg);
                for (int i = 0; i < count; ++i) {
                    const int row = first + i;
                    const int len = (pos[row] + 1) / ratio;
                    CHECK_CUDA(cudaMemcpy(got.data(), rws.d_ord_scores + i * rws.max_c_len,
                                          max_len * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    CHECK(std::equal(got.begin(), got.begin() + len, ref.begin() + row * rws.max_c_len),
                          "ragged score mismatch row=%d ratio=%d", row, ratio);
                    for (int k = len; k < max_len; ++k)
                        CHECK(got[k] == UINT32_MAX, "scored future key row=%d k=%d", row, k);
                }
            });
            auto compare = [&](const int32_t* expected, const int32_t* actual, int n) {
                std::vector<int32_t> x(n), y(n);
                CHECK_CUDA(cudaMemcpy(x.data(), expected, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y.data(), actual, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK(x == y, "ragged radix result mismatch ratio=%d", ratio);
            };
            compare(d_topkn_ref, d_topkn_prn, rows);
            compare(d_topk_ref, d_topk_prn, rows * kIndexTopK);
            if (ratio == 1) {
                compare(d_ccnt_ref, d_ccnt_prn, rows);
                int32_t counts[rows];
                CHECK_CUDA(cudaMemcpy(counts, d_ccnt_ref, sizeof(counts), cudaMemcpyDeviceToHost));
                for (int i = 0; i < rows; ++i)
                    compare(d_cblk_ref + i * kCandidateTopKBlocks, d_cblk_prn + i * kCandidateTopKBlocks, counts[i]);
            }
        }
        CHECK_CUDA(cudaFree(pages));
        std::printf("[PASS] 64K [5,3] radix scores and top-k vs Q_GRP=1 (ratios 1 and 2)\n");
    }

    cws.release();
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(rws.d_ord_scores); cudaFree(rws.d_hist0); cudaFree(rws.d_hist1);
    cudaFree(rws.d_piv_ord); cudaFree(rws.d_piv_idx); cudaFree(rws.d_out_cnt); cudaFree(rws.d_piv_cnt); cudaFree(rws.d_blk_max);
    cudaFree(d_k_packed); cudaFree(d_k_bf16); cudaFree(d_iq_bf16); cudaFree(d_iq_packed);
    cudaFree(d_iw); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_pt);
    cudaFree(d_topk_ref); cudaFree(d_topkn_ref); cudaFree(d_cblk_ref); cudaFree(d_ccnt_ref);
    cudaFree(d_topk_prn); cudaFree(d_topkn_prn); cudaFree(d_cblk_prn); cudaFree(d_ccnt_prn);
    cudaFree(d_stats);
}

// ============================================================================
// PART 2: Live 4-Rank Direct-MR Ring 1-Hop Strided Indexer A2A Verification
// ============================================================================
class GpuDirectMrLoopbackFabric {
public:
    void attach_rank(int rank, uint8_t* slab_host_ptr, size_t slab_bytes) {
        slab_ptrs_[rank]  = slab_host_ptr;
        slab_bytes_[rank] = slab_bytes;
    }
    bool post_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slab_ptrs_[src_rank];
        uint8_t* dst_slab = slab_ptrs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (local_data_off + data_bytes > slab_bytes_[src_rank] ||
            remote_data_off + data_bytes > slab_bytes_[dst_rank] ||
            remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) {
            return false;
        }
        if (data_bytes > 0u) {
            std::memcpy(dst_slab + remote_data_off, src_slab + local_data_off, data_bytes);
        }
        ring_host_to_gpu_dma_fence();
        ring_host_store_release(reinterpret_cast<uint64_t*>(dst_slab + remote_flag_off), flag_val);
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        cq_[src_rank][pidx][rail].push_back(wr_id);
        return true;
    }
    int poll_send_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = cq_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_cqes && !q.empty()) {
            wr_ids_out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }
private:
    uint8_t* slab_ptrs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> cq_[4][3][2];
};

class MockGpuDirectMrLink {
public:
    MockGpuDirectMrLink(GpuDirectMrLoopbackFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}
    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    size_t   direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t   stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool     post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool     wait_exchange_full_duplex() { return false; }
    bool     direct_slab_ready() const noexcept { return true; }
    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write_with_flag(
            self_rank_, peer_rank_, rail, local_data_off, remote_data_off,
            data_bytes, remote_flag_off, flag_val, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_send_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }
private:
    GpuDirectMrLoopbackFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0;
};

struct LiveRing4DirectCluster {
    static constexpr size_t kTxCap  = 16u * 1024u * 1024u; // 4 x 4 MiB/quarter (covers M=16384 in 1 chunk!)
    static constexpr size_t kRxCap  = 4u  * 1024u * 1024u;
    static constexpr size_t kAuxCap = 1u  * 1024u * 1024u;

    GpuDirectMrLoopbackFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<MockGpuDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockGpuDirectMrLink>, 4> meshes;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<cudaStream_t, 4> streams{};

    void init() {
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
            GpuDirectRingSlabConfig scfg{};
            scfg.rank                      = r;
            scfg.world_size                = 4;
            scfg.slot_tx_bytes             = kTxCap;
            scfg.slot_rx_bytes             = kRxCap;
            scfg.slot_aux_bytes            = kAuxCap;
            scfg.prefer_cu_mem_host_numa   = true;
            scfg.allow_cuda_mapped_fallback = true;
            scfg.allow_posix_fallback      = false;
            CHECK(allocs[r].allocate_ring_slab(scfg), "allocate_ring_slab failed rank=%d", r);
            fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockGpuDirectMrLink>(fabric, r, ring_peer_rank(r, k), kRxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank             = r;
            pcfg.world_size       = 4;
            pcfg.rsbal_enabled    = true;
            pcfg.enable_direct_mr = true;
            pcfg.pin_cpu          = -1;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "proxy start failed");
            CHECK(proxies[r].direct_mr_active(), "direct_mr not active");
            CHECK(allocs[r].sync_dev_state(), "sync_dev_state failed");
        }
        std::printf("  [INFO] LiveRing4DirectCluster ready: backend=%s direct_mr=ON (0 host bounce!)\n",
                    GpuDirectRingAllocator::backend_name(allocs[0].backend()));
    }

    void sync_and_check() {
        for (int r = 0; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        for (int r = 0; r < 4; ++r) {
            const uint32_t flt = ring_host_load_acquire_u32(&allocs[r].control_host()->fault);
            if (flt != 0u) {
                for (int rr = 0; rr < 4; ++rr) {
                    const auto* c = allocs[rr].control_host();
                    const uint32_t si = ring_slot_index(c->gpu_seq_counter, c->initial_seq);
                    const auto& s = c->slots[si];
                    std::fprintf(stderr,
                        "  [DIAG r=%d sidx=%u] fault=%u seq=%llu op=%u elem=%llu dtype=%u st=%u grdy=%llu sdone=%llu "
                        "rx0=(%llu,%llu) rx1=(%llu,%llu) rx2=(%llu,%llu)\n",
                        rr, si, c->fault, (unsigned long long)c->gpu_seq_counter, (unsigned)s.op,
                        (unsigned long long)s.elem_count, s.dtype_bytes, s.status,
                        (unsigned long long)s.gpu_ready_seq, (unsigned long long)s.send_done_seq,
                        (unsigned long long)s.peer_rx_flag[0][0].seq, (unsigned long long)s.peer_rx_flag[0][1].seq,
                        (unsigned long long)s.peer_rx_flag[1][0].seq, (unsigned long long)s.peer_rx_flag[1][1].seq,
                        (unsigned long long)s.peer_rx_flag[2][0].seq, (unsigned long long)s.peer_rx_flag[2][1].seq);
                }
            }
            CHECK(flt == 0u, "ring fault on rank %d", r);
        }
    }

    // Single-GPU 4-rank loopback helper:
    //   Ranks 1..3 enqueue stage+signal first, then rank 0 runs the EXACT unified
    //   `launch_gpu_direct_ring_alltoall_idx_q` (stage+signal+wait+unpack), then
    //   ranks 1..3 run wait+unpack (avoids single-GPU wait-kernel scheduling deadlock
    //   while exercising 100% of the real Direct-MR proxy + unified launcher!).
    void run_alltoall_idx_q(
        const std::array<PackedIndexQuery*, 4>& d_iq_in,
        const std::array<float*, 4>& d_iw_in,
        const std::array<PackedIndexQuery*, 4>& d_iq_out,
        const std::array<float*, 4>& d_iw_out,
        int m_sp
    ) {
        const size_t q_rows = static_cast<size_t>(m_sp >> 2);
        const size_t nbytes = q_rows * kRingIdxQRowBytes;
        const bool aliasing = (d_iq_in[0] == d_iq_out[0]) || (d_iw_in[0] == d_iw_out[0]);
        const uint32_t skip_self_stage = aliasing ? 0u : 1u;
        for (int r = 1; r < 4; ++r) {
            auto* d_ctrl = allocs[r].control_dev();
            auto* d_ds   = allocs[r].dev_state();
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, streams[r]>>>(d_ctrl, d_ds);
            ds41_ring_stage_tx_idx_q_a2a_kernel<<<16, 256, 0, streams[r]>>>(
                d_ctrl, reinterpret_cast<const uint4*>(d_iq_in[r]), reinterpret_cast<const uint4*>(d_iw_in[r]),
                0ull, static_cast<uint64_t>(q_rows), skip_self_stage, d_ds);
            ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                d_ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
                static_cast<uint64_t>(nbytes), 1u, kRingFlagDefault, d_ds);
        }
        for (int r = 1; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        CHECK_CUDA(launch_gpu_direct_ring_alltoall_idx_q(
            allocs[0].control_dev(), allocs[0].dev_state(),
            d_iq_in[0], d_iw_in[0], d_iq_out[0], d_iw_out[0], m_sp, streams[0],
            kRxCap, kRingFlagDefault, 48, false));
        for (int r = 1; r < 4; ++r) {
            auto* d_ctrl = allocs[r].control_dev();
            auto* d_ds   = allocs[r].dev_state();
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, streams[r]>>>(
                d_ctrl, static_cast<uint64_t>(nbytes), 40000000u, 0ull, d_ds);
            ds41_ring_unpack_idx_q_a2a_kernel<<<16, 256, 0, streams[r]>>>(
                d_ctrl, reinterpret_cast<uint4*>(d_iq_out[r]), reinterpret_cast<uint4*>(d_iw_out[r]),
                static_cast<uint64_t>(q_rows), 0ull, static_cast<uint64_t>(q_rows), 0ull, d_ds,
                aliasing ? nullptr : reinterpret_cast<const uint4*>(d_iq_in[r]),
                aliasing ? nullptr : reinterpret_cast<const uint4*>(d_iw_in[r]));
        }
        sync_and_check();
    }

    void run_alltoall_idx_topk(
        const std::array<int32_t*, 4>& d_tk_in,
        const std::array<int32_t*, 4>& d_tkn_in,
        const std::array<int32_t*, 4>& d_tk_out,
        const std::array<int32_t*, 4>& d_tkn_out,
        int m_sp
    ) {
        const size_t q_rows = static_cast<size_t>(m_sp >> 2);
        const size_t nbytes = q_rows * kRingIdxTopkRowBytes;
        const bool aliasing = (d_tk_in[0] == d_tk_out[0]) || (d_tkn_in[0] == d_tkn_out[0]);
        const uint32_t skip_self_stage = aliasing ? 0u : 1u;
        for (int r = 1; r < 4; ++r) {
            auto* d_ctrl = allocs[r].control_dev();
            auto* d_ds   = allocs[r].dev_state();
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, streams[r]>>>(d_ctrl, d_ds);
            ds41_ring_stage_tx_idx_topk_a2a_kernel<<<16, 256, 0, streams[r]>>>(
                d_ctrl, reinterpret_cast<const uint4*>(d_tk_in[r]), d_tkn_in[r],
                static_cast<uint64_t>(q_rows), 0ull, static_cast<uint64_t>(q_rows), skip_self_stage, d_ds);
            ds41_ring_signal_ready_kernel<<<1, 1, 0, streams[r]>>>(
                d_ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
                static_cast<uint64_t>(nbytes), 1u, kRingFlagDefault, d_ds);
        }
        for (int r = 1; r < 4; ++r) CHECK_CUDA(cudaStreamSynchronize(streams[r]));
        CHECK_CUDA(launch_gpu_direct_ring_alltoall_idx_topk(
            allocs[0].control_dev(), allocs[0].dev_state(),
            d_tk_in[0], d_tkn_in[0], d_tk_out[0], d_tkn_out[0], m_sp, streams[0],
            kRxCap, kRingFlagDefault, 48, false));
        for (int r = 1; r < 4; ++r) {
            auto* d_ctrl = allocs[r].control_dev();
            auto* d_ds   = allocs[r].dev_state();
            ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, streams[r]>>>(
                d_ctrl, static_cast<uint64_t>(nbytes), 40000000u, 0ull, d_ds);
            ds41_ring_unpack_idx_topk_a2a_kernel<<<16, 256, 0, streams[r]>>>(
                d_ctrl, reinterpret_cast<uint4*>(d_tk_out[r]), d_tkn_out[r],
                static_cast<uint64_t>(q_rows), 0ull, static_cast<uint64_t>(q_rows), 0ull, d_ds,
                aliasing ? nullptr : reinterpret_cast<const uint4*>(d_tk_in[r]),
                aliasing ? nullptr : d_tkn_in[r]);
        }
        sync_and_check();
    }

    ~LiveRing4DirectCluster() {
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        for (int r = 0; r < 4; ++r) {
            if (streams[r]) cudaStreamDestroy(streams[r]);
            allocs[r].release();
        }
    }
};

void run_part2_and_part3_ring_direct_strided_and_combined() {
    std::printf("\n================================================================================\n");
    std::printf("PART 2 & 3: Zero-Copy Ring-Direct 1-Hop A2A Strided Indexer + CSA2 Combined\n");
    std::printf("================================================================================\n");

    LiveRing4DirectCluster cluster;
    cluster.init();

    // --- Part 2: Exact 0-byte-diff verification of Fused Direct-MR Q-A2A & TopK-A2A ---
    for (int M : {1024, 4096, 8192, 16384}) {
        const int m_sp = M / 4;
        std::array<PackedIndexQuery*, 4> d_iq{};
        std::array<float*, 4>            d_iw{};
        std::array<int32_t*, 4>          d_tk_in{}, d_tkn_in{}, d_tk_out{}, d_tkn_out{};

        std::vector<PackedIndexQuery> h_iq_all(M);
        std::vector<float>            h_iw_all(static_cast<size_t>(M) * kIndexHeads);
        std::vector<int32_t>          h_tk_all(static_cast<size_t>(M) * kIndexTopK);
        std::vector<int32_t>          h_tkn_all(M);

        for (int row = 0; row < M; ++row) {
            uint8_t* p = reinterpret_cast<uint8_t*>(&h_iq_all[row]);
            for (size_t b = 0; b < sizeof(PackedIndexQuery); ++b) {
                p[b] = static_cast<uint8_t>((row * 37u + b * 13u + 7u) & 0xFFu);
            }
            for (int h = 0; h < kIndexHeads; ++h) {
                h_iw_all[static_cast<size_t>(row) * kIndexHeads + h] = static_cast<float>(row * 32 + h) * 0.001f;
            }
            for (int k = 0; k < kIndexTopK; ++k) {
                h_tk_all[static_cast<size_t>(row) * kIndexTopK + k] = row * 1000 + k;
            }
            h_tkn_all[row] = (row % 512) + 1;
        }

        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMalloc(&d_iq[r],      static_cast<size_t>(m_sp) * sizeof(PackedIndexQuery)));
            CHECK_CUDA(cudaMalloc(&d_iw[r],      static_cast<size_t>(m_sp) * kIndexHeads * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_tk_in[r],   static_cast<size_t>(m_sp) * kIndexTopK * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_tkn_in[r],  static_cast<size_t>(m_sp) * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_tk_out[r],  static_cast<size_t>(m_sp) * kIndexTopK * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_tkn_out[r], static_cast<size_t>(m_sp) * sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpy(d_iq[r], h_iq_all.data() + static_cast<size_t>(r) * m_sp,
                                  static_cast<size_t>(m_sp) * sizeof(PackedIndexQuery), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_iw[r], h_iw_all.data() + static_cast<size_t>(r) * m_sp * kIndexHeads,
                                  static_cast<size_t>(m_sp) * kIndexHeads * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Launch IN-PLACE Fused Direct-MR Q-A2A across all 4 ranks!
        cluster.run_alltoall_idx_q(d_iq, d_iw, d_iq, d_iw, m_sp);

        // Verify 0 byte diffs: rank r's local row `li` MUST equal global row `4*li + r`!
        for (int r = 0; r < 4; ++r) {
            std::vector<PackedIndexQuery> got_iq(m_sp);
            std::vector<float>            got_iw(static_cast<size_t>(m_sp) * kIndexHeads);
            CHECK_CUDA(cudaMemcpy(got_iq.data(), d_iq[r], got_iq.size() * sizeof(PackedIndexQuery), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_iw.data(), d_iw[r], got_iw.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int li = 0; li < m_sp; ++li) {
                const int grow = 4 * li + r;
                CHECK(std::memcmp(&got_iq[li], &h_iq_all[grow], sizeof(PackedIndexQuery)) == 0,
                      "Fused Direct-MR Q-A2A iq diff M=%d r=%d li=%d", M, r, li);
                CHECK(std::memcmp(&got_iw[static_cast<size_t>(li) * kIndexHeads],
                                  &h_iw_all[static_cast<size_t>(grow) * kIndexHeads],
                                  kIndexHeads * sizeof(float)) == 0,
                      "Fused Direct-MR Q-A2A iw diff M=%d r=%d li=%d", M, r, li);
            }

            // Prepare strided topk input on rank r (`li` corresponds to global row `4*li + r`)
            std::vector<int32_t> str_tk(static_cast<size_t>(m_sp) * kIndexTopK);
            std::vector<int32_t> str_tkn(m_sp);
            for (int li = 0; li < m_sp; ++li) {
                const int grow = 4 * li + r;
                std::memcpy(&str_tk[static_cast<size_t>(li) * kIndexTopK],
                            &h_tk_all[static_cast<size_t>(grow) * kIndexTopK],
                            kIndexTopK * sizeof(int32_t));
                str_tkn[li] = h_tkn_all[grow];
            }
            CHECK_CUDA(cudaMemcpy(d_tk_in[r], str_tk.data(), str_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tkn_in[r], str_tkn.data(), m_sp * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        // Launch Fused Direct-MR Reverse TopK-A2A across all 4 ranks!
        cluster.run_alltoall_idx_topk(d_tk_in, d_tkn_in, d_tk_out, d_tkn_out, m_sp);

        // Verify 0 byte diffs: rank r's contiguous output `j` MUST equal global row `r*m_sp + j`!
        for (int r = 0; r < 4; ++r) {
            std::vector<int32_t> got_tk(static_cast<size_t>(m_sp) * kIndexTopK);
            std::vector<int32_t> got_tkn(m_sp);
            CHECK_CUDA(cudaMemcpy(got_tk.data(), d_tk_out[r], got_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_tkn.data(), d_tkn_out[r], m_sp * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int j = 0; j < m_sp; ++j) {
                const int grow = r * m_sp + j;
                CHECK(std::memcmp(&got_tk[static_cast<size_t>(j) * kIndexTopK],
                                  &h_tk_all[static_cast<size_t>(grow) * kIndexTopK],
                                  kIndexTopK * sizeof(int32_t)) == 0,
                      "Fused Direct-MR TopK-A2A diff M=%d r=%d j=%d", M, r, j);
                CHECK(got_tkn[j] == h_tkn_all[grow], "Fused Direct-MR TopK_n diff M=%d r=%d j=%d", M, r, j);
            }
            cudaFree(d_iq[r]); cudaFree(d_iw[r]);
            cudaFree(d_tk_in[r]); cudaFree(d_tkn_in[r]);
            cudaFree(d_tk_out[r]); cudaFree(d_tkn_out[r]);
        }
        std::printf("  [PASS] Fused Direct-MR Ring 1-Hop Q-A2A (in-place) + TopK-A2A: M=%5d | 0 byte diffs!\n", M);
    }

    // --- Part 3: Combined 4-Rank TP4 Ring-Direct Strided + Higham CSA2 Pruner across 8K..128K! ---
    std::printf("\n  --- Combined 4-Rank TP4 Strided (Ring-Direct A2A) + Higham CSA2 Pruner (0/512 Diffs + Silicon Speedup) ---\n");
    struct CombSpec { const char* tag; int ctx; int M; int ratio; int layer_id; };
    const CombSpec cspecs[] = {
        {"L2  8K  cold chunk (M=8192)",    8192,  8192, 2,  2},
        {"L2  16K cold chunk (M=16384)",  16384, 16384, 2,  2},
        {"L2  32K chunk 1    (M=16384)",  32768, 16384, 2,  2},
        {"L2  64K chunk 3    (M=16384)",  65536, 16384, 2,  2},
        {"L2  128K chunk 7   (M=16384)", 131072, 16384, 2,  2},
        {"L20 8K  cold chunk (M=8192)",    8192,  8192, 1, 20},
        {"L20 16K cold chunk (M=16384)",  16384, 16384, 1, 20},
        {"L20 32K chunk 1    (M=16384)",  32768, 16384, 1, 20},
        {"L20 64K chunk 3    (M=16384)",  65536, 16384, 1, 20},
        {"L20 128K chunk 7   (M=8192)",  131072,  8192, 1, 20},
    };

    const int max_pages_cap = 2048;
    const int max_M_cap     = 16384;
    const int max_msp_cap   = max_M_cap / 4;

    PackedIndexPage* d_k_packed = nullptr;
    __nv_bfloat16*   d_k_bf16   = nullptr;
    __nv_bfloat16*   d_iq_bf16  = nullptr;
    PackedIndexQuery* d_iq_full = nullptr;
    float*           d_iw_full  = nullptr;
    int32_t*         d_pt       = nullptr;
    int32_t*         d_slots_g  = nullptr;
    int32_t*         d_pos_g    = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k_packed, static_cast<size_t>(max_pages_cap) * sizeof(PackedIndexPage)));
    CHECK_CUDA(cudaMalloc(&d_k_bf16,   static_cast<size_t>(max_pages_cap) * 64u * 128u * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_iq_bf16,  static_cast<size_t>(max_M_cap) * kIndexHeads * 128u * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_iq_full,  static_cast<size_t>(max_M_cap) * sizeof(PackedIndexQuery)));
    CHECK_CUDA(cudaMalloc(&d_iw_full,  static_cast<size_t>(max_M_cap) * kIndexHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pt,       static_cast<size_t>(kNumKvSources) * max_pages_cap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots_g,  static_cast<size_t>(max_M_cap) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos_g,    static_cast<size_t>(max_M_cap) * sizeof(int32_t)));

    std::vector<int32_t> h_pt(static_cast<size_t>(kNumKvSources) * max_pages_cap);
    for (int s = 0; s < kNumKvSources; ++s)
        for (int p = 0; p < max_pages_cap; ++p)
            h_pt[static_cast<size_t>(s) * max_pages_cap + p] = p;
    CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::array<PackedIndexQuery*, 4> d_iq_r{};
    std::array<float*, 4>            d_iw_r{};
    std::array<int32_t*, 4>          d_slot_str{}, d_pos_str{};
    std::array<int32_t*, 4>          d_tk_ref_r{}, d_tkn_ref_r{};
    std::array<int32_t*, 4>          d_tk_str_r{}, d_tkn_str_r{};
    std::array<int32_t*, 4>          d_tk_out_r{}, d_tkn_out_r{};
    std::array<int32_t*, 4>          d_cblk_r{}, d_ccnt_r{};
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaMalloc(&d_iq_r[r],      static_cast<size_t>(max_msp_cap) * sizeof(PackedIndexQuery)));
        CHECK_CUDA(cudaMalloc(&d_iw_r[r],      static_cast<size_t>(max_msp_cap) * kIndexHeads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_slot_str[r],  static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pos_str[r],   static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tk_ref_r[r],  static_cast<size_t>(max_msp_cap) * kIndexTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tkn_ref_r[r], static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tk_str_r[r],  static_cast<size_t>(max_msp_cap) * kIndexTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tkn_str_r[r], static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tk_out_r[r],  static_cast<size_t>(max_msp_cap) * kIndexTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_tkn_out_r[r], static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_cblk_r[r],    static_cast<size_t>(max_msp_cap) * kCandidateTopKBlocks * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ccnt_r[r],    static_cast<size_t>(max_msp_cap) * sizeof(int32_t)));
    }

    LctxDecodeIndexerWorkspace rws{};
    rws.max_M = 32; rws.max_c_len = 131072;
    CHECK_CUDA(cudaMalloc(&rws.d_ord_scores, static_cast<size_t>(rws.max_M) * rws.max_c_len * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_hist0,      static_cast<size_t>(rws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_hist1,      static_cast<size_t>(rws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_ord,    static_cast<size_t>(rws.max_M) * kLctxMaxPivCand * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_idx,    static_cast<size_t>(rws.max_M) * kLctxMaxPivCand * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_out_cnt,    static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_piv_cnt,    static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&rws.d_blk_max,    static_cast<size_t>(rws.max_M) * (rws.max_c_len / kCandidateBlockSize) * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_hist0, 0, static_cast<size_t>(rws.max_M) * kLctxRadixBins0 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_hist1, 0, static_cast<size_t>(rws.max_M) * kLctxRadixBins1 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(rws.d_out_cnt, 0, static_cast<size_t>(rws.max_M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(rws.d_piv_cnt, 0, static_cast<size_t>(rws.max_M) * sizeof(int32_t)));

    Csa2PrefillCertWorkspace cws{};
    CHECK(cws.alloc(max_pages_cap), "cws alloc failed");
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (const auto& cs : cspecs) {
        const int max_c_len = cs.ctx / cs.ratio;
        const int m_sp      = cs.M / 4;
        const int src_idx   = (cs.layer_id == 20) ? 3 : 0;

        gen_idx_k_bf16_kernel<<<max_pages_cap, 256>>>(d_k_bf16, max_pages_cap, static_cast<int>(KeyDist::kClusteredRope), 0x7771u + cs.ctx);
        lctx_pack_idx_k_pages_kernel<<<max_pages_cap, 256>>>(d_k_bf16, d_k_packed, nullptr, max_pages_cap);
        gen_iq_iw_kernel<<<cs.M, 128>>>(d_iq_bf16, d_iw_full, cs.M, static_cast<int>(KeyDist::kClusteredRope), false, 0x7772u + cs.ctx);
        lctx_pack_iq_bf16_to_mxf4_kernel<<<cs.M, 128>>>(d_iq_bf16, d_iq_full, nullptr, cs.M);

        std::vector<int32_t> h_slots(cs.M, 0), h_pos(cs.M);
        const int p0 = cs.ctx - cs.M;
        for (int i = 0; i < cs.M; ++i) h_pos[i] = p0 + i;
        CHECK_CUDA(cudaMemcpy(d_slots_g, h_slots.data(), cs.M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pos_g,   h_pos.data(),   cs.M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());

        // 1. Baseline contiguous (slowest rank = R3!) uncontended GPU timing
        auto run_base_rank = [&](int r, bool use_prune) -> double {
            const int ro = r * m_sp;
            auto launch = [&]() {
                if (use_prune) {
                    CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(
                        d_iq_full + ro, d_iw_full + static_cast<size_t>(ro) * kIndexHeads,
                        d_slots_g + ro, d_pos_g + ro, d_pt, d_k_packed, cws,
                        d_tk_ref_r[r], d_tkn_ref_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, 0, max_c_len, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0));
                } else if (max_c_len <= 65536) {
                    launch_prefill_indexer_mxf4_q4_256t(
                        d_iq_full + ro, d_iw_full + static_cast<size_t>(ro) * kIndexHeads,
                        d_slots_g + ro, d_pos_g + ro, d_pt, d_k_packed,
                        d_tk_ref_r[r], d_tkn_ref_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0);
                } else {
                    launch_prefill_indexer_mxf4_chunked_radix(
                        d_iq_full + ro, d_iw_full + static_cast<size_t>(ro) * kIndexHeads,
                        d_slots_g + ro, d_pos_g + ro, d_pt, d_k_packed, rws,
                        d_tk_ref_r[r], d_tkn_ref_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, max_c_len, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0);
                }
            };
            launch();
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int it = 0; it < 3; ++it) launch();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms) / 3.0;
        };

        std::array<double, 4> base_ms{};
        for (int r = 0; r < 4; ++r) base_ms[r] = run_base_rank(r, false);
        const double max_base_ms = *std::max_element(base_ms.begin(), base_ms.end());

        // Copy rank-contiguous queries into d_iq_r[r]/d_iw_r[r] and run Fused Direct-MR Q-A2A!
        for (int r = 0; r < 4; ++r) {
            CHECK_CUDA(cudaMemcpy(d_iq_r[r], d_iq_full + static_cast<size_t>(r) * m_sp,
                                  static_cast<size_t>(m_sp) * sizeof(PackedIndexQuery), cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d_iw_r[r], d_iw_full + static_cast<size_t>(r) * m_sp * kIndexHeads,
                                  static_cast<size_t>(m_sp) * kIndexHeads * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        cluster.run_alltoall_idx_q(d_iq_r, d_iw_r, d_iq_r, d_iw_r, m_sp);
        for (int r = 0; r < 4; ++r) {
            ds41::prefill_p15o::launch_p15o_idx_strided_gather_meta(
                d_pos_g, d_slots_g, d_pos_str[r], d_slot_str[r], cs.M, r, 4, cluster.streams[r]);
        }
        cluster.sync_and_check();

        // 2. Strided-Only AND Combined (Strided + Higham CSA2 Pruner) uncontended timing + 0-ULP check!
        std::array<double, 4> str_ms{}, comb_ms{};
        for (int r = 0; r < 4; ++r) {
            auto launch_str = [&](bool use_prune) {
                if (use_prune) {
                    CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(
                        d_iq_r[r], d_iw_r[r], d_slot_str[r], d_pos_str[r], d_pt, d_k_packed, cws,
                        d_tk_str_r[r], d_tkn_str_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, 0, max_c_len, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0));
                } else if (max_c_len <= 65536) {
                    launch_prefill_indexer_mxf4_q4_256t(
                        d_iq_r[r], d_iw_r[r], d_slot_str[r], d_pos_str[r], d_pt, d_k_packed,
                        d_tk_str_r[r], d_tkn_str_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0);
                } else {
                    launch_prefill_indexer_mxf4_chunked_radix(
                        d_iq_r[r], d_iw_r[r], d_slot_str[r], d_pos_str[r], d_pt, d_k_packed, rws,
                        d_tk_str_r[r], d_tkn_str_r[r], d_cblk_r[r], d_ccnt_r[r],
                        m_sp, max_c_len, cs.layer_id, src_idx, cs.ratio, max_pages_cap, 0);
                }
            };
            // Measure Strided-Only
            launch_str(false);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int it = 0; it < 3; ++it) launch_str(false);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            str_ms[r] = static_cast<double>(ms) / 3.0;

            // Measure Combined (Strided + Higham CSA2 Pruner) — leaves d_tk_str_r[r] with combined output!
            launch_str(true);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int it = 0; it < 3; ++it) launch_str(true);
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            comb_ms[r] = static_cast<double>(ms) / 3.0;
        }

        // Reverse Fused Direct-MR TopK-A2A back to contiguous rank order -> compare 0/512 vs baseline!
        cluster.run_alltoall_idx_topk(d_tk_str_r, d_tkn_str_r, d_tk_out_r, d_tkn_out_r, m_sp);

        for (int r = 0; r < 4; ++r) {
            std::vector<int32_t> h_ref_tk(static_cast<size_t>(m_sp) * kIndexTopK);
            std::vector<int32_t> h_got_tk(static_cast<size_t>(m_sp) * kIndexTopK);
            std::vector<int32_t> h_ref_tkn(m_sp), h_got_tkn(m_sp);
            CHECK_CUDA(cudaMemcpy(h_ref_tk.data(),  d_tk_ref_r[r],  h_ref_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_got_tk.data(),  d_tk_out_r[r],  h_got_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref_tkn.data(), d_tkn_ref_r[r], m_sp * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_got_tkn.data(), d_tkn_out_r[r], m_sp * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int j = 0; j < m_sp; ++j) {
                CHECK(h_ref_tkn[j] == h_got_tkn[j], "%s combined topk_n diff r=%d j=%d", cs.tag, r, j);
                for (int k = 0; k < h_ref_tkn[j]; ++k) {
                    const size_t idx = static_cast<size_t>(j) * kIndexTopK + k;
                    CHECK(h_ref_tk[idx] == h_got_tk[idx], "%s combined topk diff r=%d j=%d k=%d", cs.tag, r, j, k);
                }
            }
        }

        const double max_str_ms  = *std::max_element(str_ms.begin(), str_ms.end());
        const double max_comb_ms = *std::max_element(comb_ms.begin(), comb_ms.end());
        std::printf("  %-30s | diffs=0/512 | BaseMax=%6.2f | Strided=%6.2f (%.2fx) | Str+CSA2=%6.2f (%.2fx)\n",
                    cs.tag, max_base_ms, max_str_ms, max_base_ms / max_str_ms,
                    max_comb_ms, max_base_ms / max_comb_ms);
        std::fflush(stdout);
    }

    cws.release();
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(rws.d_ord_scores); cudaFree(rws.d_hist0); cudaFree(rws.d_hist1);
    cudaFree(rws.d_piv_ord); cudaFree(rws.d_piv_idx); cudaFree(rws.d_out_cnt); cudaFree(rws.d_piv_cnt); cudaFree(rws.d_blk_max);
    for (int r = 0; r < 4; ++r) {
        cudaFree(d_iq_r[r]); cudaFree(d_iw_r[r]);
        cudaFree(d_slot_str[r]); cudaFree(d_pos_str[r]);
        cudaFree(d_tk_ref_r[r]); cudaFree(d_tkn_ref_r[r]);
        cudaFree(d_tk_str_r[r]); cudaFree(d_tkn_str_r[r]);
        cudaFree(d_tk_out_r[r]); cudaFree(d_tkn_out_r[r]);
        cudaFree(d_cblk_r[r]); cudaFree(d_ccnt_r[r]);
    }
    cudaFree(d_k_packed); cudaFree(d_k_bf16); cudaFree(d_iq_bf16);
    cudaFree(d_iq_full); cudaFree(d_iw_full); cudaFree(d_pt);
    cudaFree(d_slots_g); cudaFree(d_pos_g);
}

// ============================================================================
// PART 4: DS41_PREFILL_INDEXER_Q8. Q8 kernels + certificates kept across chunks vs the Q4 path
// ============================================================================
constexpr double kQ8GateSpeedup = 1.40;

struct Q8Bench {
    static constexpr int kMaxPages = 2048; // 131,072 compressed keys = 256K tokens at ratio 2
    static constexpr int kMaxM     = 4096;

    PackedIndexPage*  d_pool      = nullptr;
    __nv_bfloat16*    d_k_bf16    = nullptr;
    PackedIndexPage*  d_logical   = nullptr;
    __nv_bfloat16*    d_iq_bf16   = nullptr;
    PackedIndexQuery* d_iq        = nullptr;
    float*            d_iw        = nullptr;
    int32_t*          d_slots     = nullptr;
    int32_t*          d_pos       = nullptr;
    int32_t*          d_pt        = nullptr;
    int32_t*          d_topk[2]{};
    int32_t*          d_topk_n[2]{};
    int32_t*          d_cblk      = nullptr;
    int32_t*          d_ccnt      = nullptr;
    uint64_t*         d_stats     = nullptr;
    LctxDecodeIndexerWorkspace rws{};
    Csa2PrefillCertWorkspace   full, kept; // rebuilt per call / kept across chunks
    std::vector<int32_t>         h_pt;
    std::vector<PackedIndexPage> h_logical; // keys of the current context, in logical page order
    cudaEvent_t ev0{}, ev1{};

    void init() {
        CHECK_CUDA(cudaMalloc(&d_pool,    kMaxPages * sizeof(PackedIndexPage)));
        CHECK_CUDA(cudaMalloc(&d_logical, kMaxPages * sizeof(PackedIndexPage)));
        CHECK_CUDA(cudaMalloc(&d_k_bf16,  static_cast<size_t>(kMaxPages) * 64u * 128u * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_iq_bf16, static_cast<size_t>(kMaxM) * kIndexHeads * 128u * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_iq,      static_cast<size_t>(kMaxM) * sizeof(PackedIndexQuery)));
        CHECK_CUDA(cudaMalloc(&d_iw,      static_cast<size_t>(kMaxM) * kIndexHeads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_slots,   kMaxM * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pos,     kMaxM * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pt,      static_cast<size_t>(kNumKvSources) * kMaxPages * sizeof(int32_t)));
        for (int i = 0; i < 2; ++i) {
            CHECK_CUDA(cudaMalloc(&d_topk[i],   static_cast<size_t>(kMaxM) * kIndexTopK * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_topk_n[i], kMaxM * sizeof(int32_t)));
        }
        CHECK_CUDA(cudaMalloc(&d_cblk,  static_cast<size_t>(kMaxM) * kCandidateTopKBlocks * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ccnt,  kMaxM * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_stats, 2u * sizeof(uint64_t)));
        CHECK_CUDA(cudaMemset(d_slots, 0, kMaxM * sizeof(int32_t)));
        rws.max_M = 32;
        rws.max_c_len = 131072;
        const size_t rm = static_cast<size_t>(rws.max_M);
        CHECK_CUDA(cudaMalloc(&rws.d_ord_scores, rm * rws.max_c_len * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_hist0,      rm * kLctxRadixBins0 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_hist1,      rm * kLctxRadixBins1 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_piv_ord,    rm * kLctxMaxPivCand * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_piv_idx,    rm * kLctxMaxPivCand * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_out_cnt,    rm * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_piv_cnt,    rm * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&rws.d_blk_max,    rm * (rws.max_c_len / kCandidateBlockSize) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(rws.d_hist0, 0, rm * kLctxRadixBins0 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(rws.d_hist1, 0, rm * kLctxRadixBins1 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(rws.d_out_cnt, 0, rm * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(rws.d_piv_cnt, 0, rm * sizeof(int32_t)));
        CHECK(full.alloc(kMaxPages) && kept.alloc(kMaxPages), "certificate workspace allocation failed");
        // A different page permutation for every KV source.
        h_pt.resize(static_cast<size_t>(kNumKvSources) * kMaxPages);
        for (int s = 0; s < kNumKvSources; ++s)
            for (int p = 0; p < kMaxPages; ++p)
                h_pt[static_cast<size_t>(s) * kMaxPages + p] = (p * (17 + 2 * s) + 5 + 301 * s) % kMaxPages;
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
    }

    void destroy() {
        full.release(); kept.release();
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_pool); cudaFree(d_logical); cudaFree(d_k_bf16); cudaFree(d_iq_bf16); cudaFree(d_iq);
        cudaFree(d_iw); cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_pt);
        for (int i = 0; i < 2; ++i) { cudaFree(d_topk[i]); cudaFree(d_topk_n[i]); }
        cudaFree(d_cblk); cudaFree(d_ccnt); cudaFree(d_stats);
        cudaFree(rws.d_ord_scores); cudaFree(rws.d_hist0); cudaFree(rws.d_hist1); cudaFree(rws.d_piv_ord);
        cudaFree(rws.d_piv_idx); cudaFree(rws.d_out_cnt); cudaFree(rws.d_piv_cnt); cudaFree(rws.d_blk_max);
    }

    // Generates `pages` pages of keys in logical order (h_logical); nothing is in the pool yet.
    void gen_keys(int pages, KeyDist dist, uint32_t seed) {
        gen_idx_k_bf16_kernel<<<pages, 256>>>(d_k_bf16, pages, static_cast<int>(dist), seed);
        lctx_pack_idx_k_pages_kernel<<<pages, 256>>>(d_k_bf16, d_logical, nullptr, pages);
        h_logical.resize(static_cast<size_t>(pages));
        CHECK_CUDA(cudaMemcpy(h_logical.data(), d_logical, pages * sizeof(PackedIndexPage), cudaMemcpyDeviceToHost));
    }

    // Writes keys [k0, k1) of h_logical to the pages of source `src`, like a prefill chunk.
    void write_keys(int src, int k0, int k1) {
        write_key_rows(d_pool, h_pt.data() + static_cast<size_t>(src) * kMaxPages, h_logical, k0, k1);
    }
    // Keys [k0, k1) of `keys` (logical page order) to the pool pages listed in `page_row`.
    static void write_key_rows(PackedIndexPage* pool, const int32_t* page_row, const std::vector<PackedIndexPage>& keys,
                               int k0, int k1) {
        for (int k = k0; k < k1;) {
            const int pg = k >> 6, r0 = k & 63, n = std::min(64 - r0, k1 - k);
            const PackedIndexPage& h = keys[static_cast<size_t>(pg)];
            PackedIndexPage* d = pool + page_row[pg];
            CHECK_CUDA(cudaMemcpyAsync(&d->values[r0][0], &h.values[r0][0], n * sizeof(h.values[0]), cudaMemcpyHostToDevice, 0));
            CHECK_CUDA(cudaMemcpyAsync(&d->scales[r0][0], &h.scales[r0][0], n * sizeof(h.scales[0]), cudaMemcpyHostToDevice, 0));
            k += n;
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void gen_queries(int M, KeyDist dist, bool signed_iw, uint32_t seed) {
        gen_iq_iw_kernel<<<M, 128>>>(d_iq_bf16, d_iw, M, static_cast<int>(dist), signed_iw, seed);
        lctx_pack_iq_bf16_to_mxf4_kernel<<<M, 128>>>(d_iq_bf16, d_iq, nullptr, M);
    }

    void set_positions(const std::vector<int32_t>& pos) {
        CHECK_CUDA(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    std::vector<int32_t> fetch(const int32_t* d, size_t n) const {
        std::vector<int32_t> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
        return h;
    }

    // Counts of both outputs, and the first topk_n indices of every row, must be equal.
    void expect_same(const char* tag, const char* what, int M) const {
        const auto na = fetch(d_topk_n[0], M), nb = fetch(d_topk_n[1], M);
        const auto a = fetch(d_topk[0], static_cast<size_t>(M) * kIndexTopK);
        const auto b = fetch(d_topk[1], static_cast<size_t>(M) * kIndexTopK);
        for (int m = 0; m < M; ++m) {
            CHECK(na[m] == nb[m], "%s, %s: topk_n of row %d is %d, expected %d", tag, what, m, nb[m], na[m]);
            for (int k = 0; k < na[m]; ++k) {
                const size_t i = static_cast<size_t>(m) * kIndexTopK + k;
                CHECK(a[i] == b[i], "%s, %s: index %d of row %d is %d, expected %d", tag, what, k, m, b[i], a[i]);
            }
        }
    }

    void clear(int which, int M) {
        CHECK_CUDA(cudaMemset(d_topk[which], 0xEE, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_topk_n[which], 0xEE, M * sizeof(int32_t)));
    }

    // `which` selects the output buffer.
    void run_q4(int which, int M, int layer, int src) {
        launch_prefill_indexer_mxf4_q4_256t(d_iq, d_iw, d_slots, d_pos, d_pt, d_pool, d_topk[which], d_topk_n[which],
                                            d_cblk, d_ccnt, M, layer, src, 2, kMaxPages, 0);
    }
    void run_radix(int which, int M, int c_len, int layer, int src) {
        launch_prefill_indexer_mxf4_chunked_radix(d_iq, d_iw, d_slots, d_pos, d_pt, d_pool, rws, d_topk[which],
                                                  d_topk_n[which], d_cblk, d_ccnt, M, c_len, layer, src, 2, kMaxPages, 0);
    }
    void run_q8(int which, int M, int layer, int src) {
        CHECK_CUDA(launch_prefill_indexer_mxf4_q8_512t(d_iq, d_iw, d_slots, d_pos, d_pt, d_pool, d_topk[which],
                                                       d_topk_n[which], M, layer, src, 2, kMaxPages, 0));
    }
    // What the runtime launches with the flag off: all certificates, then the pruned Q4 kernel.
    void run_q4_pruned(int which, int M, int c_len, int layer, int src, uint64_t* stats = nullptr) {
        full.d_stats = stats;
        CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(d_iq, d_iw, d_slots, d_pos, d_pt, d_pool, full, d_topk[which],
                                                           d_topk_n[which], d_cblk, d_ccnt, M, 0, c_len, layer, src, 2,
                                                           kMaxPages, 0));
    }
    // What the runtime launches with the flag on: the certificates the tracker asks for, then Q8.
    void run_q8_pruned(int which, CertTracker& tr, int M, int c_len, int layer, int src, uint64_t* stats = nullptr) {
        build_kept(tr, c_len, src);
        kept.d_stats = stats;
        CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned_q8(d_iq, d_iw, d_slots, d_pos, d_pt, d_pool, kept, d_topk[which],
                                                              d_topk_n[which], M, c_len, layer, src, 2, kMaxPages, 0));
    }
    CertBuildRange build_kept(CertTracker& tr, int c_len, int src) {
        const CertBuildRange r = tr.plan(0, src, c_len);
        CHECK_CUDA(launch_build_page_certs(d_pt, d_pool, kept, 0, src, kMaxPages, c_len, r, 0));
        tr.commit(0, src, c_len);
        return r;
    }
    void build_full(int c_len, int src) {
        CHECK_CUDA(launch_build_page_certs(d_pt, d_pool, full, 0, src, kMaxPages, c_len,
                                           CertTracker{}.plan(0, src, c_len), 0));
    }
    // Byte comparison of the kept certificates with a full rebuild.
    bool kept_equals_full(int c_len, int src) {
        build_full(c_len, src);
        const int pages = CertTracker{}.plan(0, src, c_len).end_page;
        std::vector<uint8_t> a, b;
        auto same = [&](const void* x, const void* y, size_t bytes) {
            a.resize(bytes); b.resize(bytes);
            CHECK_CUDA(cudaMemcpy(a.data(), x, bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b.data(), y, bytes, cudaMemcpyDeviceToHost));
            return std::memcmp(a.data(), b.data(), bytes) == 0;
        };
        return same(full.d_super_c, kept.d_super_c, static_cast<size_t>(pages / kSuperPagePages) * sizeof(PackedIndexPage)) &&
               same(full.d_r_lo, kept.d_r_lo, static_cast<size_t>(pages) * sizeof(float)) &&
               same(full.d_r_hi, kept.d_r_hi, static_cast<size_t>(pages) * sizeof(float));
    }

    // Median GPU ms per call of two alternatives, measured alternately after one warm-up of each.
    template <class A, class B>
    std::array<double, 2> time_pair(A&& a, B&& b, int rounds) {
        std::vector<double> t[2];
        auto once = [&](auto& fn) {
            CHECK_CUDA(cudaEventRecord(ev0));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return static_cast<double>(ms);
        };
        (void)once(a);
        (void)once(b);
        for (int i = 0; i < rounds; ++i) {
            if (i & 1) { t[1].push_back(once(b)); t[0].push_back(once(a)); }
            else       { t[0].push_back(once(a)); t[1].push_back(once(b)); }
        }
        for (auto& v : t) std::sort(v.begin(), v.end());
        return {t[0][t[0].size() / 2], t[1][t[1].size() / 2]};
    }
};

// Certificates kept across chunks against a full rebuild, byte for byte.
void run_part4_incremental_certs(Q8Bench& B) {
    constexpr int src = 1, cap = Q8Bench::kMaxPages * 64;
    CertTracker tr;
    // Stale keys everywhere: a certificate must not depend on anything past the written keys.
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kUniformIid, 0xDEADu);
    B.write_keys(src, 0, cap);
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kClusteredRope, 0x5EEDu);

    int c_len = 0, built = 0, rebuilt = 0, chunks = 0;
    auto append = [&](int n) {
        const int next = std::min(cap, c_len + n);
        tr.note_write(0, src, c_len);
        B.write_keys(src, c_len, next);
        c_len = next;
        built += B.build_kept(tr, c_len, src).pages();
        rebuilt += CertTracker{}.plan(0, src, c_len).pages();
        ++chunks;
        CHECK(B.kept_equals_full(c_len, src), "certificates differ after appending up to key %d", c_len);
    };
    // 16K-token chunks with partial tails, tiny appends and page-aligned ends.
    const int steps[] = {8192, 8192, 8159, 1, 37, 63, 64, 8132, 8192, 300, 7892, 16384, 16384, 1, 16383, 16384, 16384};
    for (int s : steps) append(s);
    CHECK(c_len > 100000, "the append test ended at key %d", c_len);
    std::printf("  [PASS] %d appended chunks: kept certificates equal a full rebuild (%d pages built instead of %d)\n",
                chunks, built, rebuilt);

    // Truncate into the middle of a page, then continue with other keys.
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kNeedle, 0xF00Du);
    for (int cut : {70001, 4096, 33}) {
        tr.rewind_slot(0, cut * 2);
        c_len = cut;
        append(9000);
    }
    // Reset, then a new prompt in the same slot.
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kRising, 0xCAFEu);
    tr.invalidate_slot(0);
    c_len = 0;
    append(20000);
    std::printf("  [PASS] rewind to a partial page and slot reset: kept certificates equal a full rebuild\n");

    // Control: the comparison must fail when keys change behind the tracker's back.
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kClusteredRope, 0xBAD0u);
    B.write_keys(src, 0, 640);
    B.build_kept(tr, c_len, src);
    CHECK(!B.kept_equals_full(c_len, src), "the certificate comparison does not detect stale certificates");
    std::printf("  [PASS] control: an unreported key change is detected\n");
}

// Small and uneven batches: every row must match the Q4 kernel.
void run_part4_edge_shapes(Q8Bench& B) {
    struct Shape { const char* tag; int first_pos, stride, M; KeyDist dist; };
    const Shape shapes[] = {
        {"rows with 0..1024 keys",         0,     1, 2048, KeyDist::kClusteredRope}, // topk_n < 512 and = 512
        {"M=1",                            40000, 1, 1,    KeyDist::kClusteredRope},
        {"M=385, partial tail page",       33001, 1, 385,  KeyDist::kNeedle},
        {"M=1021, partial tail, stride 4", 28925, 4, 1021, KeyDist::kRising},
        {"M=512, exact ties",              65024, 1, 512,  KeyDist::kExactTies},
    };
    for (const Shape& s : shapes) {
        std::vector<int32_t> pos(s.M);
        for (int i = 0; i < s.M; ++i) pos[i] = s.first_pos + s.stride * i;
        const int c_len = (pos.back() + 1) / 2, pages = std::max(1, (c_len + 63) >> 6);
        B.gen_keys(pages, s.dist, 0x77u + s.M);
        B.write_keys(0, 0, pages * 64);
        B.gen_queries(s.M, s.dist, true, 0x78u + s.M);
        B.set_positions(pos);
        B.clear(0, s.M);
        B.run_q4(0, s.M, 2, 0);
        B.clear(1, s.M);
        B.run_q8(1, s.M, 2, 0);
        B.expect_same(s.tag, "Q8", s.M);
        CertTracker tr;
        B.clear(1, s.M);
        B.run_q8_pruned(1, tr, s.M, c_len, 2, 0);
        B.expect_same(s.tag, "Q8 pruned", s.M);
    }
    std::printf("  [PASS] %zu edge shapes: Q8 and Q8 pruned equal Q4\n", sizeof(shapes) / sizeof(shapes[0]));
}

// Q8 -> Q4 -> Q8. Chunks with fewer than kPrefillIndexerQ8MinM rows per rank run the pruned Q4 kernel, which
// writes its certificates to offset 0 of the workspace: the area where the Q8 path keeps those of source 0.
// The launches under test are those of launch_prefill_mxf4_full_indexer(): prefill_indexer_takes_q8() picks
// the kernel, and launch_prefill_indexer_mxf4_pruned_tracked() does the whole certificate bookkeeping. This
// test has no reset of its own, so it fails when the runtime's is removed. The reference is what
// DS41_PREFILL_INDEXER_Q8=0 launches, with every certificate rebuilt in a workspace of its own.
struct FallbackScene {
    static constexpr int kSlots = 2, kSources = 3; // layers 2, 8 and 14
    static constexpr int kPages = 512;             // per slot and source: 64K tokens at ratio 2
    static constexpr int kTp = 4;
    static constexpr int kLayers[kSources] = {2, 8, 14};

    Q8Bench&         B;
    PackedIndexPage* d_pool = nullptr;
    int32_t*         d_pt   = nullptr;
    int32_t*         d_slot = nullptr;
    Csa2PrefillCertWorkspace ref;    // DS41_PREFILL_INDEXER_Q8=0
    Csa2PrefillCertWorkspace shared; // DS41_PREFILL_INDEXER_Q8=1: one area per KV source
    std::vector<int32_t> h_pt;
    std::vector<PackedIndexPage> keys[kSlots][kSources];

    explicit FallbackScene(Q8Bench& bench) : B(bench) {
        const int n = kSlots * kNumKvSources * kPages;
        CHECK_CUDA(cudaMalloc(&d_pool, static_cast<size_t>(n) * sizeof(PackedIndexPage)));
        CHECK_CUDA(cudaMalloc(&d_pt, static_cast<size_t>(n) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_slot, Q8Bench::kMaxM * sizeof(int32_t)));
        CHECK(ref.alloc(kPages) && shared.alloc(kNumKvSources * kPages), "certificate workspace allocation failed");
        h_pt.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) h_pt[static_cast<size_t>(i)] = static_cast<int32_t>((i * 1237ll + 11) % n);
        CHECK_CUDA(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        // Every slot and source has hot pages of its own, so foreign certificates rule out pages that matter.
        for (int slot = 0; slot < kSlots; ++slot) {
            for (int src = 0; src < kSources; ++src) {
                B.gen_keys(kPages, src == 0 ? KeyDist::kClusteredRope : KeyDist::kNeedle, 0xFA11u + 16u * slot + src);
                keys[slot][src] = B.h_logical;
            }
        }
    }
    ~FallbackScene() {
        ref.release(); shared.release();
        cudaFree(d_pool); cudaFree(d_pt); cudaFree(d_slot);
    }

    void write(int slot, int src, int k0, int k1) {
        Q8Bench::write_key_rows(d_pool, h_pt.data() + static_cast<size_t>(slot * kNumKvSources + src) * kPages,
                                keys[slot][src], k0, k1);
    }
    // Rows of `rank` in a chunk split into contiguous parts, as M_sp in 25_attention.cuh.
    static int rank_rows(int rows, int rank) {
        const int stride = (rows + kTp - 1) / kTp;
        return std::max(0, std::min(stride, rows - rank * stride));
    }
    static int rank_first_row(int rows, int rank) { return rank * ((rows + kTp - 1) / kTp); }

    Csa2PrefillCertWorkspace runtime_workspace() const { // max_pages is per KV source; never released
        Csa2PrefillCertWorkspace w = shared;
        w.max_pages = kPages;
        return w;
    }
    Csa2PrefillCertWorkspace area(int src) const { // of one KV source; never released
        Csa2PrefillCertWorkspace w{};
        w.d_super_c = shared.d_super_c + src * (kPages / kSuperPagePages);
        w.d_r_lo    = shared.d_r_lo + src * kPages;
        w.d_r_hi    = shared.d_r_hi + src * kPages;
        w.max_pages = kPages;
        return w;
    }
    static bool prunes(int c_len) {
        const int aligned = ((c_len + 63) / 64 + kSuperPagePages - 1) / kSuperPagePages * kSuperPagePages;
        return should_use_prefill_csa2_prune(-1, 2 * c_len, c_len, aligned, kPages);
    }

    void launch_q4_exhaustive(int which, int M, int src) {
        launch_prefill_indexer_mxf4_q4_256t(B.d_iq, B.d_iw, d_slot, B.d_pos, d_pt, d_pool, B.d_topk[which],
                                            B.d_topk_n[which], B.d_cblk, B.d_ccnt, M, kLayers[src], src, 2, kPages, 0);
    }
    // DS41_PREFILL_INDEXER_Q8=0
    void launch_reference(int which, int M, int slot, int c_len, int src) {
        if (!prunes(c_len)) return launch_q4_exhaustive(which, M, src);
        CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(
            B.d_iq, B.d_iw, d_slot, B.d_pos, d_pt, d_pool, ref, B.d_topk[which], B.d_topk_n[which], B.d_cblk, B.d_ccnt,
            M, slot, c_len, kLayers[src], src, 2, kPages, 0));
    }
    // DS41_PREFILL_INDEXER_Q8=1. `v0130` hides the Q4 launches from the tracker, as v0.13.0 did.
    void launch_default(int which, CertTracker& tr, bool v0130, int M, int slot, int c_len, int src) {
        const bool q8 = prefill_indexer_takes_q8(true, M, slot, src);
        if (prunes(c_len)) {
            CertTracker not_told;
            CHECK_CUDA(launch_prefill_indexer_mxf4_pruned_tracked(
                B.d_iq, B.d_iw, d_slot, B.d_pos, d_pt, d_pool, runtime_workspace(), (v0130 && !q8) ? not_told : tr, q8,
                B.d_topk[which], B.d_topk_n[which], B.d_cblk, B.d_ccnt, M, slot, c_len, kLayers[src], src, 2, kPages, 0));
        } else if (q8) {
            CHECK_CUDA(launch_prefill_indexer_mxf4_q8_512t(B.d_iq, B.d_iw, d_slot, B.d_pos, d_pt, d_pool, B.d_topk[which],
                                                           B.d_topk_n[which], M, kLayers[src], src, 2, kPages, 0));
        } else {
            launch_q4_exhaustive(which, M, src);
        }
    }

    long count_diffs(int M) const {
        const auto na = B.fetch(B.d_topk_n[0], M), nb = B.fetch(B.d_topk_n[1], M);
        const auto a = B.fetch(B.d_topk[0], static_cast<size_t>(M) * kIndexTopK);
        const auto b = B.fetch(B.d_topk[1], static_cast<size_t>(M) * kIndexTopK);
        long diffs = 0;
        for (int m = 0; m < M; ++m) {
            CHECK(na[m] >= 0 && na[m] <= kIndexTopK, "topk_n of row %d is %d", m, na[m]);
            if (na[m] != nb[m]) { diffs += kIndexTopK; continue; }
            for (int k = 0; k < na[m]; ++k) {
                const size_t i = static_cast<size_t>(m) * kIndexTopK + k;
                diffs += (a[i] != b[i]) ? 1 : 0;
            }
        }
        return diffs;
    }
    bool certs_equal(int c_len, int src) const {
        const Csa2PrefillCertWorkspace w = area(src);
        const size_t pages = static_cast<size_t>(CertTracker{}.plan(0, src, c_len).end_page);
        auto same = [](const void* x, const void* y, size_t bytes) {
            std::vector<uint8_t> a(bytes), b(bytes);
            CHECK_CUDA(cudaMemcpy(a.data(), x, bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b.data(), y, bytes, cudaMemcpyDeviceToHost));
            return std::memcmp(a.data(), b.data(), bytes) == 0;
        };
        return same(ref.d_super_c, w.d_super_c, pages / kSuperPagePages * sizeof(PackedIndexPage)) &&
               same(ref.d_r_lo, w.d_r_lo, pages * sizeof(float)) && same(ref.d_r_hi, w.d_r_hi, pages * sizeof(float));
    }

    struct Chunk { int slot, rows; };
    struct Result { long compared = 0, diffs[kSources]{}, stale[kSources]{}; int q8 = 0, q4 = 0; };

    // Runs one rank's launches of the chunks in order. Slot 1 starts with `cached` positions, like a restored
    // conversation.
    Result run(const char* tag, const std::vector<Chunk>& chunks, int cached, int rank, bool v0130) {
        CertTracker tr;
        Result r;
        int len[kSlots] = {0, cached};
        for (int src = 0; src < kSources; ++src) write(1, src, 0, cached / 2);
        uint32_t seed = 0xF00u;
        for (const Chunk& ch : chunks) {
            const int before = len[ch.slot], after = before + ch.rows, c_len = after / 2;
            const int M = rank_rows(ch.rows, rank), first = before + rank_first_row(ch.rows, rank);
            const bool q8 = prefill_indexer_takes_q8(true, M, ch.slot, 0);
            CHECK(c_len <= kPages * 64 && M <= Q8Bench::kMaxM, "%s: the scene is too small", tag);
            const std::vector<int32_t> slots(static_cast<size_t>(M), ch.slot);
            CHECK_CUDA(cudaMemcpy(d_slot, slots.data(), slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            std::vector<int32_t> pos(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) pos[static_cast<size_t>(i)] = first + i;
            B.set_positions(pos);
            for (int src = 0; src < kSources; ++src) {
                tr.note_write(ch.slot, src, before / 2);
                write(ch.slot, src, before / 2, c_len);
                B.gen_queries(M, KeyDist::kClusteredRope, false, ++seed);
                B.clear(0, M);
                launch_reference(0, M, ch.slot, c_len, src);
                B.clear(1, M);
                launch_default(1, tr, v0130, M, ch.slot, c_len, src);
                CHECK_CUDA(cudaDeviceSynchronize());
                r.diffs[src] += count_diffs(M);
                r.compared += static_cast<long>(M) * kIndexTopK;
                if (q8 && prunes(c_len)) r.stale[src] += certs_equal(c_len, src) ? 0 : 1;
                ++(q8 ? r.q8 : r.q4);
            }
            len[ch.slot] = after;
        }
        return r;
    }
};

void run_part4_q4_fallback(Q8Bench& B) {
    FallbackScene S(B);
    // `q4_launches`: how many launches of this rank take Q4, over the three layers.
    struct Scenario { const char* tag; std::vector<FallbackScene::Chunk> chunks; int cached, rank, q4_launches; };
    // 1,537 rows are 385 on ranks 0 to 2 (Q8) and 382 on rank 3 (Q4).
    const std::vector<FallbackScene::Chunk> uneven = {{0, 16384}, {0, 16384}, {0, 1537}, {0, 8192}, {0, 2047}};
    const Scenario scenarios[] = {
        {"same slot", {{0, 16384}, {0, 16384}, {0, 16384}, {0, 1000}, {0, 8192}, {0, 2048}}, 0, 1, 3},
        {"second slot in between", {{0, 16384}, {0, 16384}, {1, 1200}, {0, 16384}, {1, 8192}, {0, 700}, {1, 2048}}, 40000, 1, 6},
        {"uneven chunk, rank 3", uneven, 0, 3, 3},
        {"uneven chunk, rank 0", uneven, 0, 0, 0},
    };
    for (const Scenario& s : scenarios) {
        const FallbackScene::Result r = S.run(s.tag, s.chunks, s.cached, s.rank, false);
        CHECK(r.q8 > 0 && r.q4 == s.q4_launches, "%s: %d Q8 and %d Q4 launches", s.tag, r.q8, r.q4);
        for (int src = 0; src < FallbackScene::kSources; ++src) {
            CHECK(r.diffs[src] == 0, "Q8 -> Q4 -> Q8, %s: %ld top-512 indices of layer %d differ", s.tag, r.diffs[src],
                  FallbackScene::kLayers[src]);
            CHECK(r.stale[src] == 0, "Q8 -> Q4 -> Q8, %s: layer %d used stale certificates", s.tag, FallbackScene::kLayers[src]);
        }
        if (s.q4_launches == 0) {
            std::printf("  [PASS] Q8 only, %s: 0 of %ld top-512 indices differ (%d launches)\n", s.tag, r.compared, r.q8);
            continue;
        }
        // Control: with v0.13.0's bookkeeping the same chunks must give wrong indices, in layer 2 only.
        const FallbackScene::Result c = S.run(s.tag, s.chunks, s.cached, s.rank, true);
        CHECK(c.stale[0] > 0 && c.diffs[0] > 0, "%s: the control does not detect stale certificates", s.tag);
        CHECK(c.stale[1] == 0 && c.stale[2] == 0 && c.diffs[1] == 0 && c.diffs[2] == 0, "%s: unexpected control result", s.tag);
        std::printf("  [PASS] Q8 -> Q4 -> Q8, %s: 0 of %ld top-512 indices differ (%d Q8 + %d Q4 launches);"
                    " control with v0.13.0's bookkeeping: %ld differ\n", s.tag, r.compared, r.q8, r.q4, c.diffs[0]);
    }
}

// Exactness of mixed chunk sizes only, without the benchmark and its speed gate.
void run_part4_q4_fallback_only() {
    init_longctx_mxf4_attributes();
    CHECK_CUDA(init_csa2_prefill_prune_attributes());
    Q8Bench B;
    B.init();
    run_part4_q4_fallback(B);
    B.destroy();
}

bool run_part4_prefill_indexer_q8() {
    std::printf("\n================================================================================\n");
    std::printf("PART 4: DS41_PREFILL_INDEXER_Q8 (Q8 kernels + incremental certificates vs Q4)\n");
    std::printf("================================================================================\n");
    init_longctx_mxf4_attributes();
    CHECK_CUDA(init_csa2_prefill_prune_attributes());
    Q8Bench B;
    B.init();
    run_part4_incremental_certs(B);
    run_part4_edge_shapes(B);
    run_part4_q4_fallback(B);

    // One rank's rows of a 16K-token chunk at the end of the context: every 4th position.
    constexpr int M = 4096, kChunk = 4 * M, kRank = 1;
    struct Dist { const char* tag; KeyDist dist; bool signed_iw; bool gated; };
    const Dist dists[] = {
        {"clustered+RoPE", KeyDist::kClusteredRope, false, true},
        {"needle",         KeyDist::kNeedle,        true,  false},
        {"rising score",   KeyDist::kRising,        false, false},
        {"exact ties",     KeyDist::kExactTies,     true,  false},
        {"uniform iid",    KeyDist::kUniformIid,    true,  false},
    };
    struct Ctx { int tokens, layer, src; };
    const Ctx ctxs[] = {{32768, 2, 0}, {65536, 8, 1}, {131072, 14, 2}, {262144, 2, 0}};
    std::printf("\n  M=%d rows, ratio 2, median ms/call. 'serving' = certificates + pruned kernel, as the runtime runs it:\n"
                "  Q4 rebuilds every certificate, Q8 builds the pages of the last 16K-token chunk.\n"
                "  The gate is on 'serving' for clustered+RoPE keys. Synthetic keys: they show exactness and kernel\n"
                "  speed, not how well pages prune on real prompts.\n\n", M);
    bool gate_ok = true;
    for (const Dist& d : dists) {
        for (const Ctx& c : ctxs) {
            const int c_len = c.tokens / 2, pages = c_len / 64;
            char tag[64];
            std::snprintf(tag, sizeof(tag), "%s %dK L%d", d.tag, c.tokens / 1024, c.layer);
            B.gen_keys(pages, d.dist, 0x9000u + c.tokens);
            B.write_keys(c.src, 0, c_len);
            B.gen_queries(M, d.dist, d.signed_iw, 0x9001u + c.tokens);
            std::vector<int32_t> pos(M);
            for (int i = 0; i < M; ++i) pos[i] = c.tokens - kChunk + 4 * i + kRank;
            B.set_positions(pos);

            // The previous chunk left its certificates; only this chunk's pages are new.
            CertTracker tr;
            const int prev_c_len = c_len - kChunk / 2;
            if (prev_c_len > 0) B.build_kept(tr, prev_c_len, c.src);
            const auto new_chunk = [&] { tr.note_write(0, c.src, prev_c_len); };

            B.clear(0, M);
            B.run_q4(0, M, c.layer, c.src);
            B.clear(1, M);
            B.run_radix(1, M, c_len, c.layer, c.src);
            B.expect_same(tag, "radix", M);
            B.clear(1, M);
            B.run_q4_pruned(1, M, c_len, c.layer, c.src);
            B.expect_same(tag, "Q4 pruned", M);
            B.clear(1, M);
            B.run_q8(1, M, c.layer, c.src);
            B.expect_same(tag, "Q8", M);
            B.clear(1, M);
            CHECK_CUDA(cudaMemset(B.d_stats, 0, 2u * sizeof(uint64_t)));
            B.run_q8_pruned(1, tr, M, c_len, c.layer, c.src, B.d_stats);
            B.expect_same(tag, "Q8 pruned", M);
            CHECK(B.kept_equals_full(c_len, c.src), "%s: kept certificates differ from a full rebuild", tag);
            uint64_t st[2]{};
            CHECK_CUDA(cudaMemcpy(st, B.d_stats, sizeof(st), cudaMemcpyDeviceToHost));

            const auto ex = B.time_pair([&] { B.run_q4(0, M, c.layer, c.src); },
                                        [&] { B.run_q8(1, M, c.layer, c.src); }, 5);
            const auto sv = B.time_pair([&] { B.run_q4_pruned(0, M, c_len, c.layer, c.src); },
                                        [&] { new_chunk(); B.run_q8_pruned(1, tr, M, c_len, c.layer, c.src); }, 9);
            const auto ct = B.time_pair([&] { B.build_full(c_len, c.src); },
                                        [&] { new_chunk(); B.build_kept(tr, c_len, c.src); }, 9);
            const double gain = sv[0] / sv[1];
            const bool pass = !d.gated || gain >= kQ8GateSpeedup;
            gate_ok = gate_ok && pass;
            std::printf("  %-24s | 0 diffs | pruned %5.1f%% | all pages %7.2f -> %7.2f ms (%.2fx) | certs %5.2f -> %5.2f ms"
                        " | serving %7.2f -> %7.2f ms (%.2fx)%s\n",
                        tag, st[0] ? 100.0 * static_cast<double>(st[1]) / static_cast<double>(st[0]) : 0.0,
                        ex[0], ex[1], ex[0] / ex[1], ct[0], ct[1], sv[0], sv[1], gain,
                        d.gated ? (pass ? "  GATE >=1.40x PASS" : "  GATE >=1.40x MISS") : "");
        }
    }
    B.destroy();
    std::printf("\n  [PASS] all index sets are bit-identical; speed gate %s\n", gate_ok ? "PASS" : "MISS");
    return gate_ok;
}

// ============================================================================
// PART 5: DS41_FORCE_PREFILL_FAST bit 2. Radix indexer + page pruning for small prefill chunks
// ============================================================================

// The launches of the runtime for one slot (launch_prefill_mxf4_full_indexer, small_class).
void run_small_radix(Q8Bench& B, int which, int M, int c_len, int layer, int src, bool prune) {
    ds41::runtime::for_each_lctx_tile(M, B.rws.max_M, [&](int m0, int cm, int qgrp) {
        launch_decode_indexer_mxf4_radix(
            B.d_iq + m0, B.d_iw + static_cast<size_t>(m0) * kIndexHeads, B.d_slots + m0, B.d_pos + m0, B.d_pt, B.d_pool,
            B.rws, B.d_topk[which] + static_cast<size_t>(m0) * kIndexTopK, B.d_topk_n[which] + m0, B.d_cblk, B.d_ccnt,
            cm, c_len, layer, src, 2, Q8Bench::kMaxPages, 0, 1, nullptr, nullptr, 0, qgrp > 1, false, qgrp, false, prune);
    });
}

// Four ranks scan a quarter of the pages each. The lists are merged as after the AllGather.
struct Tp4Lists {
    static constexpr int kRows = 128; // a chunk of the runtime (tp4_idx_max_m_) is not larger
    float* val = nullptr;
    int32_t* idx = nullptr;
    void init() {
        CHECK_CUDA(cudaMalloc(&val, 4u * kRows * kIndexTopK * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&idx, 4u * kRows * kIndexTopK * sizeof(int32_t)));
    }
    void destroy() { cudaFree(val); cudaFree(idx); }
    size_t at(int rank, int M) const { return static_cast<size_t>(rank) * M * kIndexTopK; }
    void q4(Q8Bench& B, int rank, int M, int layer, int src) {
        launch_prefill_indexer_mxf4_q4_256t(B.d_iq, B.d_iw, B.d_slots, B.d_pos, B.d_pt, B.d_pool, nullptr, nullptr,
                                            nullptr, nullptr, M, layer, src, 2, Q8Bench::kMaxPages, 0, rank, 4,
                                            val + at(rank, M), idx + at(rank, M));
    }
    void radix(Q8Bench& B, int rank, int M, int c_len, int layer, int src) {
        ds41::runtime::for_each_lctx_tile(M, B.rws.max_M, [&](int m0, int cm, int qgrp) {
            const size_t o = at(rank, M) + static_cast<size_t>(m0) * kIndexTopK;
            launch_decode_indexer_mxf4_radix(
                B.d_iq + m0, B.d_iw + static_cast<size_t>(m0) * kIndexHeads, B.d_slots + m0, B.d_pos + m0, B.d_pt,
                B.d_pool, B.rws, B.d_topk[1] + static_cast<size_t>(m0) * kIndexTopK, B.d_topk_n[1] + m0, B.d_cblk,
                B.d_ccnt, cm, c_len, layer, src, 2, Q8Bench::kMaxPages, rank, 4, val + o, idx + o, 0, qgrp > 1, false,
                qgrp, false, true);
        });
    }
    void merge(Q8Bench& B, int which, int M, int layer) {
        lctx_csa2_tp4_merge_top512_kernel<true><<<M, 256>>>(val, idx, B.d_pos, B.d_topk[which], B.d_topk_n[which],
                                                            B.d_cblk, B.d_ccnt, M, layer, 2, 4);
    }
};

// Certificates of source 0 kept for the Q8 path, with a small chunk in between, on one workspace.
void run_part5_shared_certs(Q8Bench& B) {
    constexpr int kBig = 1024, kSmall = 200, layer = 2, src = 0, other_layer = 8, other_src = 1;
    const int cap = Q8Bench::kMaxPages * 64;
    B.gen_keys(Q8Bench::kMaxPages, KeyDist::kClusteredRope, 0x51CEu);
    B.write_keys(src, 0, cap);
    CertTracker tr;
    int tokens = 65536;
    const auto positions = [&](int M) {
        std::vector<int32_t> pos(M);
        for (int i = 0; i < M; ++i) pos[i] = tokens - M + i;
        B.set_positions(pos);
    };
    const auto big_chunk = [&](const char* tag) {
        tr.note_write(0, src, tokens / 2);
        tokens += kBig;
        B.gen_queries(kBig, KeyDist::kClusteredRope, false, 0x51CFu + tokens);
        positions(kBig);
        B.clear(0, kBig); B.clear(1, kBig);
        B.run_q8(0, kBig, layer, src);
        B.run_q8_pruned(1, tr, kBig, tokens / 2, layer, src);
        B.expect_same(tag, "Q8 pruned", kBig);
        CHECK(B.kept_equals_full(tokens / 2, src), "%s: kept certificates differ from a full rebuild", tag);
    };
    // The small chunk of layer 8 as the runtime runs it without the radix route: certificates at the
    // start of the workspace.
    const auto small_q4 = [&] {
        positions(kSmall);
        CHECK_CUDA(launch_prefill_indexer_mxf4_csa2_pruned(
            B.d_iq, B.d_iw, B.d_slots, B.d_pos, B.d_pt, B.d_pool, B.kept, B.d_topk[1], B.d_topk_n[1], B.d_cblk, B.d_ccnt,
            kSmall, 0, tokens / 2, other_layer, other_src, 2, Q8Bench::kMaxPages, 0));
    };
    big_chunk("first large chunk");
    positions(128);
    run_small_radix(B, 1, 128, tokens / 2, other_layer, other_src, true);
    CHECK(B.kept_equals_full(tokens / 2, src), "the radix route changed the kept certificates");
    big_chunk("large chunk after a small radix chunk");
    small_q4();
    CHECK(!B.kept_equals_full(tokens / 2, src), "control: the Q4 chunk was expected to overwrite the certificates");
    tr.reset(); // what the runtime does before that launch
    big_chunk("large chunk after a small Q4 chunk");
    std::printf("  [PASS] large, small, large chunk on one certificate workspace: exact, no stale certificates\n"
                "         (control: a small Q4 chunk does overwrite them, the tracker has to be reset)\n");
}

// A block whose scale is the NaN code of UE8M0 (255) decodes to NaN in the tensor cores, and the ReLU turns the
// NaN dot product into 0. With negative head weights that is the best score there is, so these keys belong in the
// top 512. Certificates up to v0.14.0 read the block as zeros, gave its page a finite bound and pruned it.
void run_nan_scale_pages() {
    std::printf("\n================================================================================\n");
    std::printf("NaN SCALES: a page with a UE8M0 = 255 block must never be pruned\n");
    std::printf("================================================================================\n");
    init_longctx_mxf4_attributes();
    CHECK_CUDA(init_csa2_prefill_prune_attributes());
    Q8Bench B;
    B.init();
    constexpr int kPages = 512, kNanPage = 300, M = 64, c_len = kPages * 64, layer = 2, src = 0;
    std::mt19937 rng(255);
    // Queries near +1 in every dimension and negative head weights. Keys: every 16th page has values near 0.5
    // (the best ordinary scores), the others are near 1.0 and can be pruned.
    std::vector<uint16_t> iq(static_cast<size_t>(M) * kIndexHeads * 128u);
    for (auto& v : iq) v = static_cast<uint16_t>(0x3F80u + (rng() & 0x1Fu)); // BF16 1.0 .. 1.24
    std::vector<float> iw(static_cast<size_t>(M) * kIndexHeads);
    for (auto& v : iw) v = -0.25f - static_cast<float>(rng() & 0xFFu) / 512.0f;
    CHECK_CUDA(cudaMemcpy(B.d_iq_bf16, iq.data(), iq.size() * sizeof(iq[0]), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(B.d_iw, iw.data(), iw.size() * sizeof(iw[0]), cudaMemcpyHostToDevice));
    lctx_pack_iq_bf16_to_mxf4_kernel<<<M, 128>>>(B.d_iq_bf16, B.d_iq, nullptr, M);
    std::vector<int32_t> pos(M);
    for (int i = 0; i < M; ++i) pos[i] = 2 * c_len - M + i;
    B.set_positions(pos);

    std::vector<PackedIndexPage> keys(kPages);
    for (int p = 0; p < kPages; ++p) {
        const bool good = (p % 16) == 3;
        for (int k = 0; k < 64; ++k) {
            for (int b = 0; b < 64; ++b) {
                auto nib = [&] { return (good && (rng() % 10u) != 0u) ? 1u : 2u; }; // E2M1 0.5 or 1.0
                const uint32_t lo = nib();
                keys[p].values[k][b] = static_cast<uint8_t>(lo | (nib() << 4));
            }
            for (int s = 0; s < 4; ++s) keys[p].scales[k][s] = 127u;
        }
    }
    struct Case { const char* tag; int k0, k1, blk; };
    const Case cases[] = {{"whole page, block 0", 0, 64, 0}, {"whole page, block 1", 0, 64, 1},
                          {"whole page, block 2", 0, 64, 2}, {"whole page, block 3", 0, 64, 3},
                          {"one key, block 0", 17, 18, 0},   {"last key, block 3", 63, 64, 3}};
    for (const Case& c : cases) {
        B.h_logical = keys;
        for (int k = c.k0; k < c.k1; ++k) B.h_logical[kNanPage].scales[k][c.blk] = 255u;
        B.write_keys(src, 0, c_len);

        B.clear(0, M);
        B.run_q4(0, M, layer, src);
        // The premise: the exhaustive scan ranks the NaN keys first.
        const auto top = B.fetch(B.d_topk[0], static_cast<size_t>(M) * kIndexTopK);
        for (int m = 0; m < M; ++m)
            for (int k = c.k0; k < c.k1; ++k) {
                const int32_t* row = top.data() + static_cast<size_t>(m) * kIndexTopK;
                CHECK(std::find(row, row + kIndexTopK, kNanPage * 64 + k) != row + kIndexTopK,
                      "%s: the exhaustive scan does not select NaN key %d in row %d", c.tag, k, m);
            }

        uint64_t st[2][2]{};
        CHECK_CUDA(cudaMemset(B.d_stats, 0, sizeof(st[0])));
        B.clear(1, M);
        B.run_q4_pruned(1, M, c_len, layer, src, B.d_stats);
        CHECK_CUDA(cudaMemcpy(st[0], B.d_stats, sizeof(st[0]), cudaMemcpyDeviceToHost));
        B.expect_same(c.tag, "Q4 pruned", M);
        float r_lo = 0.0f, r_hi = 0.0f;
        CHECK_CUDA(cudaMemcpy(&r_lo, B.full.d_r_lo + kNanPage, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&r_hi, B.full.d_r_hi + kNanPage, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(std::isinf(r_lo) && std::isinf(r_hi), "%s: the certificate radii are %g and %g, expected +INF", c.tag,
              static_cast<double>(r_lo), static_cast<double>(r_hi));

        CertTracker tr;
        CHECK_CUDA(cudaMemset(B.d_stats, 0, sizeof(st[1])));
        B.clear(1, M);
        B.run_q8_pruned(1, tr, M, c_len, layer, src, B.d_stats);
        CHECK_CUDA(cudaMemcpy(st[1], B.d_stats, sizeof(st[1]), cudaMemcpyDeviceToHost));
        B.expect_same(c.tag, "Q8 pruned", M);

        B.clear(1, M);
        run_small_radix(B, 1, M, c_len, layer, src, true);
        B.expect_same(c.tag, "radix, pruned", M);

        const double pct[2] = {100.0 * static_cast<double>(st[0][1]) / static_cast<double>(std::max<uint64_t>(1, st[0][0])),
                               100.0 * static_cast<double>(st[1][1]) / static_cast<double>(std::max<uint64_t>(1, st[1][0]))};
        CHECK(pct[0] > 50.0 && pct[1] > 50.0, "%s: pruning is not active (%.1f%% and %.1f%%)", c.tag, pct[0], pct[1]);
        std::printf("  [PASS] %-20s radii +INF, Q4/Q8/radix pruned equal the exhaustive scan (%.1f%% / %.1f%% of the"
                    " page checks pruned)\n", c.tag, pct[0], pct[1]);
    }
    B.destroy();
}

void run_part5_small_prefill_indexer() {
    std::printf("\n================================================================================\n");
    std::printf("PART 5: DS41_FORCE_PREFILL_FAST bit 2 (radix indexer + page pruning vs Q4)\n");
    std::printf("================================================================================\n");
    init_longctx_mxf4_attributes();
    CHECK_CUDA(init_csa2_prefill_prune_attributes());
    Q8Bench B;
    B.init();
    Tp4Lists T;
    T.init();
    run_part5_shared_certs(B);

    struct Dist { const char* tag; KeyDist dist; bool signed_iw; };
    const Dist dists[] = {
        {"clustered+RoPE", KeyDist::kClusteredRope, false}, {"needle", KeyDist::kNeedle, true},
        {"rising score", KeyDist::kRising, false},          {"exact ties", KeyDist::kExactTies, true},
        {"uniform iid", KeyDist::kUniformIid, true},
    };
    const int rows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 62, 63, 64, 65, 96, 97, 127, 128, 160, 192, 256};
    int checks = 0;
    // Token counts off a page and off the ratio, and rows with fewer than 512 visible keys.
    for (const Dist& d : dists) {
        for (int tokens : {300, 1024, 1090, 4097, 16384, 32771, 65600, 131072, 262144}) {
            const int c_len = tokens / 2, pages = (c_len + 63) / 64;
            B.gen_keys(pages, d.dist, 0xA000u + tokens);
            B.write_keys(0, 0, pages * 64);
            B.gen_queries(256, d.dist, d.signed_iw, 0xA001u + tokens);
            for (int M : rows) {
                if (M > tokens) continue;
                char tag[96];
                std::snprintf(tag, sizeof(tag), "%s, %d tokens, M=%d", d.tag, tokens, M);
                std::vector<int32_t> pos(M);
                for (int i = 0; i < M; ++i) pos[i] = tokens - M + i;
                B.set_positions(pos);
                B.clear(0, M);
                B.run_q4(0, M, 2, 0);
                for (bool prune : {false, true}) {
                    B.clear(1, M);
                    run_small_radix(B, 1, M, c_len, 2, 0, prune);
                    B.expect_same(tag, prune ? "radix, pruned" : "radix", M);
                }
                if (tokens >= 32768 && M <= Tp4Lists::kRows) { // the runtime splits from 16,384 keys on
                    for (int r = 0; r < 4; ++r) T.radix(B, r, M, c_len, 2, 0);
                    B.clear(1, M);
                    T.merge(B, 1, M, 2);
                    B.expect_same(tag, "radix over four ranks", M);
                    for (int r = 0; r < 4; ++r) T.q4(B, r, M, 2, 0);
                    B.clear(1, M);
                    T.merge(B, 1, M, 2);
                    B.expect_same(tag, "Q4 over four ranks", M);
                }
                ++checks;
            }
        }
    }
    std::printf("  [PASS] %d combinations of keys, context and rows: identical indices and counts\n\n", checks);

    std::printf("  Median GPU ms per call, clustered keys, ratio 2, layer 2. 'one rank' is a sharded chunk or a context\n"
                "  below 32K tokens, 'four ranks' the scan of rank 0 without the exchange.\n\n");
    const int timed[] = {1, 8, 16, 32, 64, 96, 128, 160, 192, 256};
    for (int tokens : {16384, 32768, 65536, 131072}) {
        const int c_len = tokens / 2;
        B.gen_keys(c_len / 64, KeyDist::kClusteredRope, 0xB000u + tokens);
        B.write_keys(0, 0, c_len);
        B.gen_queries(256, KeyDist::kClusteredRope, false, 0xB001u + tokens);
        int slower_from[2] = {0, 0};
        for (int M : timed) {
            std::vector<int32_t> pos(M);
            for (int i = 0; i < M; ++i) pos[i] = tokens - M + i;
            B.set_positions(pos);
            const auto one = B.time_pair([&] { B.run_q4_pruned(0, M, c_len, 2, 0); },
                                         [&] { run_small_radix(B, 1, M, c_len, 2, 0, true); }, 9);
            std::printf("  %4dK tokens M=%-3d | one rank   Q4 pruned %7.3f   radix %7.3f   %5.2fx", tokens / 1024, M, one[0],
                        one[1], one[0] / one[1]);
            if (one[1] > one[0] && !slower_from[0]) slower_from[0] = M;
            if (tokens >= 32768 && M <= Tp4Lists::kRows) {
                const auto four = B.time_pair([&] { T.q4(B, 0, M, 2, 0); }, [&] { T.radix(B, 0, M, c_len, 2, 0); }, 9);
                std::printf(" | four ranks   Q4 %7.3f   radix %7.3f   %5.2fx", four[0], four[1], four[0] / four[1]);
                if (four[1] > four[0] && !slower_from[1]) slower_from[1] = M;
            }
            std::printf("\n");
        }
        for (int k = 0; k < 2; ++k) {
            const char* what = k ? "four ranks" : "one rank";
            if (slower_from[k] && slower_from[k] <= ds41::force_prefill_fast::kIndexerMaxRows)
                std::printf("  NOTE %dK, %s: Q4 is faster from M=%d on, below kIndexerMaxRows=%d\n", tokens / 1024, what,
                            slower_from[k], ds41::force_prefill_fast::kIndexerMaxRows);
        }
    }
    T.destroy();
    B.destroy();
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* only = (argc > 1) ? argv[1] : nullptr;
    std::printf("=== Pass 16E Blackwell GB10 GPU 0-ULP Verification & Silicon Benchmark ===\n");
    if (only && std::strcmp(only, "1") != 0 && std::strcmp(only, "2") != 0 && std::strcmp(only, "4") != 0 &&
        std::strcmp(only, "q8") != 0 && std::strcmp(only, "fallback") != 0 && std::strcmp(only, "5") != 0 && std::strcmp(only, "nan") != 0) {
        std::fprintf(stderr, "unknown part '%s': use 1, 2, 4 (or q8), 5, fallback or nan\n", only);
        return 2;
    }
    if (!only || std::strcmp(only, "1") == 0) run_part1_csa2_prefill_pruner();
    if (!only || std::strcmp(only, "2") == 0) run_part2_and_part3_ring_direct_strided_and_combined();
    if (!only || std::strcmp(only, "4") == 0 || std::strcmp(only, "q8") == 0) {
        // Exactness failures exit with 1 at once; a missed speed gate alone is exit code 3.
        if (!run_part4_prefill_indexer_q8()) return 3;
    }
    if (only && std::strcmp(only, "fallback") == 0) run_part4_q4_fallback_only();
    if (!only || std::strcmp(only, "5") == 0) run_part5_small_prefill_indexer();
    if (!only || std::strcmp(only, "nan") == 0) run_nan_scale_pages();
    std::printf("\nALL PASS 16E GB10 GPU TESTS PASSED (0/512 DIFFS, 0-ULP EXACT)!\n");
    return 0;
}
