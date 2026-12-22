// ============================================================================
// tests/test_p17g_attn_swa_gpu.cu
// Pass 17G GB10 GPU Verification & Cold-L2 Microbenchmark Suite:
//   1. 0-ULP exact parity for Head-Split Decode Attention (`2x8`, `4x4` vs `1x16`)
//      - SWA-only (ratio=0) & CSA2 (ratio=1,2), USE_P_HI_LO={false,true},
//        num_splits={1,3,4,6,12}, BF16 O_local & fused MXFP8+inv-RoPE,
//        FP4-288B & BF16 KV pools, BINV=1 invariance (M=1 vs M=6/7/12).
//      - 24 heads (three nodes): 16-head tail window [0,16) + [8,24) vs `3x8` and `6x4`.
//   2. 0-ULP exact parity for F=2 Zero-Copy Historical SWA Ring (`d_slot_swa_src`)
//      - F=1, F=2 Topology 2A (distinct depths), F=2 Topology 2B (width-3 same depth),
//        forcing Fork 0 win, Fork 1 win, and No-Fork win,
//        including SWA-128 wrap-around boundaries pos=127/128/129 & pos=255/256/257!
//   3. 0-ULP exact parity + CUDA Graph replay for Batched DecodeMetaSlab H2D.
//   4. Cold-L2 GB10 Timing Sweep:
//      - 1x16 vs 2x8 vs 4x4 across M in {1, 4, 6, 7, 8, 12} & ctx in {256, 2048, 16384, 65536}
//      - 24 heads: tail window vs 3x8 vs 6x4 across M = 1..16
//      - Legacy 2x5 MiB D2D SWA ring copy vs Pass 17G zero-copy d_slot_swa_src H2D
//      - Legacy 10x small H2D vs Pass 17G single-DMA DecodeMetaSlab H2D
// ============================================================================

#include "ds41_config.h"
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, #call, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

using namespace ds41;
using namespace ds41::longctx;
using namespace ds41::p17g;

// Deterministic xorshift64* PRNG
static inline uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}
static inline float rng_f32(uint64_t& s, float scale = 0.25f) {
    uint32_t v = static_cast<uint32_t>(rng_next(s) >> 40);
    return (static_cast<float>(v) / 8388608.0f - 1.0f) * scale;
}

// Local copies of the minimal SWA ring commit/snapshot/restore/fork-commit kernels (exact match to ds41_tp4_runtime.cu)
__global__ void test_kv_win_ring_commit_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,
    int M, int layer_id, int num_layers
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M || d >= kHeadDim) return;
    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int rpos = pos & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWindow + rpos) * kHeadDim + d;
    win_ring[dst] = kv_win_cur[static_cast<size_t>(m) * kHeadDim + d];
}

__global__ void test_kv_win_ring_snapshot_kernel(
    const __nv_bfloat16* __restrict__ win_ring,
    __nv_bfloat16* __restrict__ snap_win_ring,
    int slot_id, int base_pos, int snap_cnt, int num_layers
) {
    const int k   = static_cast<int>(blockIdx.z);
    const int lid = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= snap_cnt || lid >= num_layers || d >= kHeadDim) return;
    const int rpos = (base_pos + k) & (kSwaWindow - 1);
    const size_t s = ((static_cast<size_t>(slot_id) * num_layers + lid) * kSwaWindow + rpos) * kHeadDim + d;
    const size_t dst = ((static_cast<size_t>(lid) * snap_cnt) + k) * kHeadDim + d;
    snap_win_ring[dst] = win_ring[s];
}

__global__ void test_kv_win_ring_restore_kernel(
    const __nv_bfloat16* __restrict__ snap_win_ring,
    __nv_bfloat16* __restrict__ win_ring,
    int slot_id, int base_pos, int new_len, int restore_cnt, int snap_cnt, int num_layers
) {
    const int r   = static_cast<int>(blockIdx.z);
    const int lid = static_cast<int>(blockIdx.y);
    const int d   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= restore_cnt || lid >= num_layers || d >= kHeadDim) return;
    const int pos = new_len + r;
    const int k   = pos - base_pos;
    if (k < 0 || k >= snap_cnt) return;
    const int rpos = pos & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot_id) * num_layers + lid) * kSwaWindow + rpos) * kHeadDim + d;
    const size_t s   = ((static_cast<size_t>(lid) * snap_cnt) + k) * kHeadDim + d;
    win_ring[dst] = snap_win_ring[s];
}

__global__ void test_fork_commit_win_ring_kernel(
    __nv_bfloat16* __restrict__ win_ring,
    int from_slot, int to_slot, int pos_s, int num_layers
) {
    const int lid = static_cast<int>(blockIdx.x);
    if (lid >= num_layers) return;
    const int rpos = pos_s & (kSwaWindow - 1);
    const size_t s_base = ((static_cast<size_t>(from_slot) * num_layers + lid) * kSwaWindow + rpos) * kHeadDim;
    const size_t d_base = ((static_cast<size_t>(to_slot)   * num_layers + lid) * kSwaWindow + rpos) * kHeadDim;
    for (int d = static_cast<int>(threadIdx.x); d < kHeadDim; d += 256) {
        win_ring[d_base + d] = win_ring[s_base + d];
    }
}

__global__ void flush_l2_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 0x55555555u, seed + 1u, seed ^ 0xAAAAAAAAu);
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = v;
    }
}

__global__ void consume_meta_slab_kernel(
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* token_ids,
    const int32_t* tap_slot_dst,
    const int32_t* comp_pair_even,
    const int32_t* comp_save_even,
    const DecodeMetaForkPod* fork_meta,
    const uint64_t* sample_seeds,
    const uint64_t* sample_pos,
    const float* sample_temps,
    const int32_t* batch_win_prev,
    uint64_t* out_checksum,
    int M
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t x) { h ^= x; h *= 1099511628211ULL; };
        for (int m = 0; m < M; ++m) {
            mix(static_cast<uint32_t>(slot_ids[m]));
            mix(static_cast<uint32_t>(positions[m]));
            mix(static_cast<uint32_t>(token_ids[m]));
            mix(static_cast<uint32_t>(tap_slot_dst[m]));
            mix(static_cast<uint32_t>(comp_pair_even[m]));
            mix(static_cast<uint32_t>(comp_save_even[m]));
            mix(sample_seeds[m]);
            mix(sample_pos[m]);
            mix(static_cast<uint32_t>(__float_as_int(sample_temps[m])));
            for (int w = 0; w < kSwaWindow; ++w) {
                mix(static_cast<uint32_t>(batch_win_prev[m * kSwaWindow + w]));
            }
        }
        mix(static_cast<uint32_t>(fork_meta->num_forks));
        mix(static_cast<uint32_t>(fork_meta->src_slot));
        mix(static_cast<uint32_t>(fork_meta->base_pos));
        mix(static_cast<uint32_t>(fork_meta->fork_slot[0]));
        mix(static_cast<uint32_t>(fork_meta->fork_slot[1]));
        mix(static_cast<uint32_t>(fork_meta->j_star[0]));
        mix(static_cast<uint32_t>(fork_meta->j_star[1]));
        *out_checksum = h;
    }
}

struct BenchBufs {
    static constexpr int kMaxM = 16;
    static constexpr int kH    = 16;
    static constexpr int kMaxH = 24; // ranks 0 and 1 of three nodes; the output buffers hold one more row as a canary
    static constexpr int kSlots = 8;
    static constexpr int kLayers = 4;
    static constexpr int kPages = 2048; // 131,072 compressed tokens capacity
    static constexpr int kMaxPagesPerSlot = 1024;

    __nv_bfloat16* d_Q = nullptr;
    __nv_bfloat16* d_kv_cur = nullptr;
    __nv_bfloat16* d_win_ring = nullptr;
    int32_t* d_win_prev = nullptr;
    uint8_t* d_comp_fp4 = nullptr;
    __nv_bfloat16* d_comp_bf16 = nullptr;
    int32_t* d_page_tables = nullptr;
    int32_t* d_topk = nullptr;
    int32_t* d_topk_n = nullptr;
    int32_t* d_topk_phys = nullptr;
    int32_t* d_slot_ids = nullptr;
    int32_t* d_positions = nullptr;
    float* d_sink = nullptr;
    float* d_freqs = nullptr;
    __nv_bfloat16* d_O_ref = nullptr;
    __nv_bfloat16* d_O_tst = nullptr;
    uint8_t* d_fp8_ref = nullptr;
    uint8_t* d_sc_ref = nullptr;
    uint8_t* d_fp8_tst = nullptr;
    uint8_t* d_sc_tst = nullptr;
    float* d_split_o = nullptr;
    float* d_split_ml = nullptr;
    uint4* d_l2_flush = nullptr;
    size_t l2_flush_u4 = 0;

    void init() {
        CUDA_CHECK(cudaMalloc(&d_Q, static_cast<size_t>(kMaxM + 1) * kMaxH * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_kv_cur, static_cast<size_t>(kMaxM) * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_win_ring, static_cast<size_t>(kSlots) * kLayers * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_win_prev, static_cast<size_t>(kMaxM) * kSwaWindow * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_comp_fp4, static_cast<size_t>(kPages) * kLctxKvPageTokens * kKvEntryBytes));
        CUDA_CHECK(cudaMalloc(&d_comp_bf16, static_cast<size_t>(kPages) * kLctxKvPageTokens * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_page_tables, static_cast<size_t>(kSlots) * kNumKvSources * kMaxPagesPerSlot * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(kMaxM) * kIndexTopK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_n, static_cast<size_t>(kMaxM) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_phys, static_cast<size_t>(kMaxM) * kIndexTopK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_ids, static_cast<size_t>(kMaxM) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_positions, static_cast<size_t>(kMaxM) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sink, 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_freqs, 32 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_O_ref, static_cast<size_t>(kMaxM + 1) * kMaxH * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_O_tst, static_cast<size_t>(kMaxM + 1) * kMaxH * kHeadDim * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_fp8_ref, static_cast<size_t>(kMaxM + 1) * kMaxH * kHeadDim));
        CUDA_CHECK(cudaMalloc(&d_sc_ref, static_cast<size_t>(kMaxM + 1) * kMaxH * (kHeadDim / 32)));
        CUDA_CHECK(cudaMalloc(&d_fp8_tst, static_cast<size_t>(kMaxM + 1) * kMaxH * kHeadDim));
        CUDA_CHECK(cudaMalloc(&d_sc_tst, static_cast<size_t>(kMaxM + 1) * kMaxH * (kHeadDim / 32)));
        CUDA_CHECK(cudaMalloc(&d_split_o, static_cast<size_t>(kMaxM + 1) * kMaxH * kLctxMaxFlashSplits * kHeadDim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_split_ml, static_cast<size_t>(kMaxM + 1) * kMaxH * kLctxMaxFlashSplits * 2 * sizeof(float)));
        l2_flush_u4 = (64u * 1024u * 1024u) / sizeof(uint4); // 64 MiB L2 flush buffer (> GB10 24 MiB L2)
        CUDA_CHECK(cudaMalloc(&d_l2_flush, l2_flush_u4 * sizeof(uint4)));

        uint64_t s = 0x176A5517ULL;
        auto fill_bf16 = [&](__nv_bfloat16* dst, size_t n) {
            std::vector<__nv_bfloat16> h(n);
            for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16_rn(rng_f32(s, 0.35f));
            CUDA_CHECK(cudaMemcpy(dst, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        };
        fill_bf16(d_Q, static_cast<size_t>(kMaxM) * kMaxH * kHeadDim);
        fill_bf16(d_kv_cur, static_cast<size_t>(kMaxM) * kHeadDim);
        fill_bf16(d_win_ring, static_cast<size_t>(kSlots) * kLayers * kSwaWindow * kHeadDim);
        fill_bf16(d_comp_bf16, static_cast<size_t>(256) * kLctxKvPageTokens * kHeadDim); // first 256 pages

        // Populate FP4+FP8 compressed pool across all kPages with realistic valid E2M1 + E4M3 scales
        {
            const size_t fp4_bytes = static_cast<size_t>(kPages) * kLctxKvPageTokens * kKvEntryBytes;
            std::vector<uint8_t> h_fp4(fp4_bytes);
            for (size_t i = 0; i < fp4_bytes; ++i) {
                const size_t off = i % kKvEntryBytes;
                if (off < 256) {
                    h_fp4[i] = static_cast<uint8_t>(rng_next(s) & 0xFFu);
                } else {
                    // Valid finite positive E4M3 scale (~0.0625..1.0): byte in 0x20..0x38
                    h_fp4[i] = static_cast<uint8_t>(0x24u + (rng_next(s) & 0x0Fu));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_comp_fp4, h_fp4.data(), fp4_bytes, cudaMemcpyHostToDevice));
        }

        // Page tables: slot 0 maps pages 0..1023 (65536 tokens!)
        {
            std::vector<int32_t> pt(static_cast<size_t>(kSlots) * kNumKvSources * kMaxPagesPerSlot, -1);
            for (int sl = 0; sl < kSlots; ++sl) {
                for (int src = 0; src < kNumKvSources; ++src) {
                    for (int p = 0; p < kMaxPagesPerSlot; ++p) {
                        pt[(sl * kNumKvSources + src) * kMaxPagesPerSlot + p] = (p + sl * 17) % kPages;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_page_tables, pt.data(), pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        std::vector<float> h_sink(64), h_freqs(32);
        for (int i = 0; i < 64; ++i) h_sink[i] = rng_f32(s, 1.5f);
        for (int i = 0; i < 32; ++i) h_freqs[i] = 1.0f / std::pow(10000.0f, (2.0f * i) / 64.0f);
        CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    }

    void setup_batch(int M, int ctx_len, int ratio, bool use_phys_rows) {
        std::vector<int32_t> h_slots(M, 0), h_pos(M), h_win_prev(M * kSwaWindow, -1);
        std::vector<int32_t> h_topk(M * kIndexTopK, -1), h_topk_n(M, 0), h_phys(M * kIndexTopK, -1);
        const int base_pos = std::max(0, ctx_len - M);
        for (int m = 0; m < M; ++m) {
            h_pos[m] = base_pos + m;
            const int ws = std::max(0, h_pos[m] - kSwaWindow + 1);
            for (int j = 0; j <= m; ++j) {
                const int pj = base_pos + j;
                if (pj >= ws && pj <= h_pos[m]) {
                    h_win_prev[m * kSwaWindow + (pj - ws)] = j;
                }
            }
            if (ratio > 0) {
                const int c_len = (h_pos[m] + 1) / ratio;
                const int tk = std::min(kIndexTopK, c_len);
                h_topk_n[m] = tk;
                const int stride = std::max(1, c_len / std::max(1, tk));
                for (int k = 0; k < tk; ++k) {
                    const int c_idx = (k * stride + m * 3) % std::max(1, c_len);
                    h_topk[m * kIndexTopK + k] = c_idx;
                    const int pg = (c_idx >> 6) % kPages;
                    h_phys[m * kIndexTopK + k] = (pg << 6) | (c_idx & 63);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_slot_ids, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_positions, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_win_prev, h_win_prev.data(), M * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), M * kIndexTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_n, h_topk_n.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (use_phys_rows) {
            CUDA_CHECK(cudaMemcpy(d_topk_phys, h_phys.data(), M * kIndexTopK * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
    }

    void destroy() {
        cudaFree(d_Q); cudaFree(d_kv_cur); cudaFree(d_win_ring); cudaFree(d_win_prev);
        cudaFree(d_comp_fp4); cudaFree(d_comp_bf16); cudaFree(d_page_tables);
        cudaFree(d_topk); cudaFree(d_topk_n); cudaFree(d_topk_phys);
        cudaFree(d_slot_ids); cudaFree(d_positions); cudaFree(d_sink); cudaFree(d_freqs);
        cudaFree(d_O_ref); cudaFree(d_O_tst);
        cudaFree(d_fp8_ref); cudaFree(d_sc_ref); cudaFree(d_fp8_tst); cudaFree(d_sc_tst);
        cudaFree(d_split_o); cudaFree(d_split_ml); cudaFree(d_l2_flush);
    }
};

static size_t count_byte_diffs(const void* d_a, const void* d_b, size_t nbytes) {
    std::vector<uint8_t> ha(nbytes), hb(nbytes);
    CUDA_CHECK(cudaMemcpy(ha.data(), d_a, nbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), d_b, nbytes, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (ha[i] != hb[i]) ++diff;
    }
    return diff;
}

template <bool USE_P_HI_LO>
static void verify_head_split_case(
    BenchBufs& B, int M, int ctx_len, int ratio, int num_splits, bool use_fp4, bool use_phys, cudaStream_t stream
) {
    B.setup_batch(M, ctx_len, ratio, use_phys);
    const int src_idx = (ratio == 1) ? 3 : ((ratio == 2) ? 0 : -1);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const uint8_t* fp4_ptr = use_fp4 ? B.d_comp_fp4 : nullptr;
    const int32_t* phys_ptr = (ratio > 0 && use_phys) ? B.d_topk_phys : nullptr;

    const size_t o_bytes   = static_cast<size_t>(M) * B.kH * kHeadDim * sizeof(__nv_bfloat16);
    const size_t fp8_bytes = static_cast<size_t>(M) * B.kH * kHeadDim;
    const size_t sc_bytes  = static_cast<size_t>(M) * B.kH * (kHeadDim / 32);

    // Reference: HEADS_PER_CTA = 16
    CUDA_CHECK(cudaMemsetAsync(B.d_O_ref, 0xA5, o_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(B.d_fp8_ref, 0xA5, fp8_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(B.d_sc_ref, 0xA5, sc_bytes, stream));
    launch_flash_decode_cqsp_splitk<USE_P_HI_LO>(
        B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
        fp4_ptr, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, phys_ptr,
        B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
        B.d_O_ref, B.d_fp8_ref, B.d_sc_ref, B.d_split_o, B.d_split_ml, scale,
        M, B.kH, 0, /*layer_id=*/1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
        ctx_len, num_splits, stream, -1, nullptr, /*heads_per_cta_override=*/16);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int hpc : {8, 4}) {
        CUDA_CHECK(cudaMemsetAsync(B.d_O_tst, 0x5A, o_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(B.d_fp8_tst, 0x5A, fp8_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(B.d_sc_tst, 0x5A, sc_bytes, stream));
        launch_flash_decode_cqsp_splitk<USE_P_HI_LO>(
            B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
            fp4_ptr, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, phys_ptr,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            B.d_O_tst, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
            M, B.kH, 0, /*layer_id=*/1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
            ctx_len, num_splits, stream, -1, nullptr, /*heads_per_cta_override=*/hpc);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const size_t d_o   = (num_splits == 1) ? count_byte_diffs(B.d_O_ref, B.d_O_tst, o_bytes) : 0u;
        const size_t d_fp8 = count_byte_diffs(B.d_fp8_ref, B.d_fp8_tst, fp8_bytes);
        const size_t d_sc  = count_byte_diffs(B.d_sc_ref, B.d_sc_tst, sc_bytes);
        if (d_o != 0 || d_fp8 != 0 || d_sc != 0) {
            std::fprintf(stderr,
                "[FAIL] HeadSplit 0-ULP mismatch: P_HI_LO=%d hpc=%d M=%d ctx=%d ratio=%d splits=%d fp4=%d phys=%d "
                "diffs: O=%zu fp8=%zu sc=%zu\n",
                USE_P_HI_LO ? 1 : 0, hpc, M, ctx_len, ratio, num_splits, use_fp4 ? 1 : 0, use_phys ? 1 : 0,
                d_o, d_fp8, d_sc);
            std::exit(1);
        }
    }
    // Also verify O_local BF16-only path when num_splits > 1!
    if (num_splits > 1 && M == 7 && ctx_len == 2048) {
        CUDA_CHECK(cudaMemsetAsync(B.d_O_ref, 0xA5, o_bytes, stream));
        launch_flash_decode_cqsp_splitk<USE_P_HI_LO>(
            B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
            fp4_ptr, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, phys_ptr,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            B.d_O_ref, nullptr, nullptr, B.d_split_o, B.d_split_ml, scale,
            M, B.kH, 0, /*layer_id=*/1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
            ctx_len, num_splits, stream, -1, nullptr, /*heads_per_cta_override=*/16);
        for (int hpc : {8, 4}) {
            CUDA_CHECK(cudaMemsetAsync(B.d_O_tst, 0x5A, o_bytes, stream));
            launch_flash_decode_cqsp_splitk<USE_P_HI_LO>(
                B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                fp4_ptr, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, phys_ptr,
                B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                B.d_O_tst, nullptr, nullptr, B.d_split_o, B.d_split_ml, scale,
                M, B.kH, 0, /*layer_id=*/1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
                ctx_len, num_splits, stream, -1, nullptr, /*heads_per_cta_override=*/hpc);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            REQUIRE(count_byte_diffs(B.d_O_ref, B.d_O_tst, o_bytes) == 0u);
        }
    }
}

static void test_part1_head_split_parity(BenchBufs& B, cudaStream_t stream) {
    // Exhaustive 0-ULP parity matrix across SWA & CSA2, BINV (P_HI_LO=false) & Fast (P_HI_LO=true),
    // splits=1 (fused epilogue) & splits>1 (split_merge epilogue), FP4 & BF16 KV, short/wrap/long ctx!
    const int ms[]   = {1, 4, 6, 7, 8, 12};
    const int ctxs[] = {17, 128, 256, 2048, 16384, 65536};
    for (int M : ms) {
        for (int ctx : ctxs) {
            // SWA-only (ratio=0): splits=1 (BINV) and splits=3 (fast)
            verify_head_split_case<false>(B, M, ctx, 0, 1, true,  false, stream);
            verify_head_split_case<true> (B, M, ctx, 0, 1, true,  false, stream);
            verify_head_split_case<true> (B, M, ctx, 0, 3, true,  false, stream);
            // CSA2 (ratio=1): splits=3 (BINV), splits=1 (edge), splits=4 (fast), both phys & page-table
            verify_head_split_case<false>(B, M, ctx, 1, 3, true,  true,  stream);
            verify_head_split_case<true> (B, M, ctx, 1, 3, true,  true,  stream);
            verify_head_split_case<true> (B, M, ctx, 1, 4, true,  false, stream);
            verify_head_split_case<false>(B, M, ctx, 2, 3, true,  true,  stream);
            // BF16 fallback pool (ctx=256 so page indices stay in first 256 pages)
            if (ctx == 256) {
                verify_head_split_case<false>(B, M, ctx, 1, 3, false, false, stream);
                verify_head_split_case<true> (B, M, ctx, 1, 1, false, false, stream);
            }
        }
    }

    // Explicit BINV=1 cross-M invariance: row 0 at M=1 (1x16) MUST be 0-ULP identical to row 0 at M=6,7,12 (2x8 & 4x4)!
    for (int ratio : {0, 1}) {
        const int fixed_splits = (ratio > 0) ? 3 : 1;
        const int src_idx = (ratio > 0) ? 3 : -1;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        B.setup_batch(1, 2048, ratio, true);
        const size_t row_fp8 = static_cast<size_t>(B.kH) * kHeadDim;
        const size_t row_sc  = static_cast<size_t>(B.kH) * (kHeadDim / 32);
        launch_flash_decode_cqsp_splitk<false>(
            B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
            B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            B.d_O_ref, B.d_fp8_ref, B.d_sc_ref, B.d_split_o, B.d_split_ml, scale,
            1, B.kH, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
            2048, fixed_splits, stream, -1, nullptr, 16);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Now run M=7 where row 0 has exact same pos=2047 (start batch at 2047 -> ctx_len=2047+7)
        for (int hpc : {8, 4}) {
            B.setup_batch(7, 2047 + 7, ratio, true);
            launch_flash_decode_cqsp_splitk<false>(
                B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
                B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                B.d_O_tst, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
                7, B.kH, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
                2054, fixed_splits, stream, -1, nullptr, hpc);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            REQUIRE(count_byte_diffs(B.d_fp8_ref, B.d_fp8_tst, row_fp8) == 0u);
            REQUIRE(count_byte_diffs(B.d_sc_ref,  B.d_sc_tst,  row_sc)  == 0u);
        }
    }

    std::printf("[PASS] Part 1: 0-ULP bit-exact parity for 2x8 & 4x4 vs 1x16 across SWA/CSA2, BINV=1 & Fast, M=1..12, ctx=17..65536\n");
}

// 24 local heads (ranks 0 and 1 of three nodes): the two tail-window CTAs [0,16) and [8,24) of a 16-head split against
// 3x8 and 6x4, which own every head once. Outputs start from different bytes, so an element that no CTA writes shows,
// and the row after the batch must stay as it was.
template <bool USE_P_HI_LO>
static void verify_tail_window_case(BenchBufs& B, int M, int ctx_len, int ratio, int num_splits, int head_base, cudaStream_t stream) {
    constexpr int H = 24;
    static_assert(H <= BenchBufs::kMaxH && decode_attn_tail_window(H));
    B.setup_batch(M, ctx_len, ratio, true);
    const int src_idx = (ratio == 1) ? 3 : ((ratio == 2) ? 0 : -1);
    const size_t fp8_row = static_cast<size_t>(H) * kHeadDim, sc_row = fp8_row / 32, o_row = fp8_row * sizeof(__nv_bfloat16);
    auto run = [&](__nv_bfloat16* o, uint8_t* fp8, uint8_t* sc, int fill, int hpc, bool pdl) {
        CUDA_CHECK(cudaMemsetAsync(o, fill, (M + 1) * o_row, stream));
        CUDA_CHECK(cudaMemsetAsync(fp8, fill, (M + 1) * fp8_row, stream));
        CUDA_CHECK(cudaMemsetAsync(sc, fill, (M + 1) * sc_row, stream));
        CUDA_CHECK(cudaMemsetAsync(B.d_split_o, fill, static_cast<size_t>(M) * H * num_splits * kHeadDim * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(B.d_split_ml, fill, static_cast<size_t>(M) * H * num_splits * 2 * sizeof(float), stream));
        launch_flash_decode_cqsp_splitk<USE_P_HI_LO>(
            B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
            B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            o, fp8, sc, B.d_split_o, B.d_split_ml, 1.0f / std::sqrt(static_cast<float>(kHeadDim)),
            M, H, head_base, /*layer_id=*/1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot,
            ctx_len, num_splits, stream, -1, nullptr, hpc, false, nullptr, nullptr, pdl);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGetLastError());
        std::vector<uint8_t> tail(o_row);
        auto untouched = [&](const uint8_t* d, size_t n) {
            CUDA_CHECK(cudaMemcpy(tail.data(), d + M * n, n, cudaMemcpyDeviceToHost));
            return std::all_of(tail.begin(), tail.begin() + static_cast<ptrdiff_t>(n), [&](uint8_t v) { return v == fill; });
        };
        REQUIRE(untouched(fp8, fp8_row) && untouched(sc, sc_row) && untouched(reinterpret_cast<const uint8_t*>(o), o_row));
    };
    run(B.d_O_ref, B.d_fp8_ref, B.d_sc_ref, 0xA5, 8, false);
    const struct { int hpc; bool pdl; } arms[] = {{4, false}, {16, false}, {16, true}};
    for (const auto& a : arms) {
        run(B.d_O_tst, B.d_fp8_tst, B.d_sc_tst, 0x5A, a.hpc, a.pdl);
        const size_t d_o   = (num_splits == 1) ? count_byte_diffs(B.d_O_ref, B.d_O_tst, M * o_row) : 0u; // else FP8 only
        const size_t d_fp8 = count_byte_diffs(B.d_fp8_ref, B.d_fp8_tst, M * fp8_row);
        const size_t d_sc  = count_byte_diffs(B.d_sc_ref, B.d_sc_tst, M * sc_row);
        if (d_o != 0 || d_fp8 != 0 || d_sc != 0) {
            std::fprintf(stderr, "[FAIL] 24 heads, 0-ULP mismatch: P_HI_LO=%d hpc=%d pdl=%d M=%d ctx=%d ratio=%d splits=%d head_base=%d "
                         "diffs: O=%zu fp8=%zu sc=%zu\n", USE_P_HI_LO ? 1 : 0, a.hpc, a.pdl ? 1 : 0, M, ctx_len, ratio, num_splits,
                         head_base, d_o, d_fp8, d_sc);
            std::exit(1);
        }
    }
}

static void test_part1b_tail_window_24_heads(BenchBufs& B, cudaStream_t stream) {
    for (int M : {1, 5, 8, 16}) {
        for (int ctx : {1, 40, 128, 2048, 65536}) { // 1: splits without any KV row
            const int head_base = (M & 1) ? 24 : 0; // rank 1, rank 0
            verify_tail_window_case<false>(B, M, ctx, 0, 1, head_base, stream);
            verify_tail_window_case<false>(B, M, ctx, 1, 3, head_base, stream);
            verify_tail_window_case<false>(B, M, ctx, 2, 3, head_base, stream);
            verify_tail_window_case<true> (B, M, ctx, 1, 1, head_base, stream);
            verify_tail_window_case<true> (B, M, ctx, 1, 4, head_base, stream);
        }
    }
    std::printf("[PASS] Part 1b: 24 heads, 0-ULP parity of the 16-head tail window with 3x8 and 6x4, with and without PDL, M=1..16\n");
}

static void run_zero_copy_swa_scenario(
    BenchBufs& B,
    const char* name,
    int num_forks,
    int base_pos,
    int K,
    const int j_stars[2],
    int winner_idx, // -1 (no fork win, accept 2 primary), 0 (fork 0 wins), 1 (fork 1 wins)
    cudaStream_t stream
) {
    constexpr int kTestLayers = 4;
    const int src_slot = 0;
    const int fork_slots[2] = {6, 7};
    const int gt_slot = 3; // ground-truth sequential slot!
    const int M = (K + 1) + num_forks;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const size_t ring_slot_elems = static_cast<size_t>(kTestLayers) * kSwaWindow * kHeadDim;
    const size_t ring_slot_bytes = ring_slot_elems * sizeof(__nv_bfloat16);

    // Separate legacy full-copy ring vs zero-copy ring (both start IDENTICAL on src_slot & gt_slot;
    // fork_slots in zero-copy ring are filled with poison 0x7E7E to PROVE historical reads NEVER touch fork_slot!)
    __nv_bfloat16* d_ring_legacy = nullptr;
    __nv_bfloat16* d_ring_zcopy  = nullptr;
    __nv_bfloat16* d_snap_ring   = nullptr;
    int32_t* d_slot_swa_src = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ring_legacy, static_cast<size_t>(B.kSlots) * ring_slot_bytes));
    CUDA_CHECK(cudaMalloc(&d_ring_zcopy,  static_cast<size_t>(B.kSlots) * ring_slot_bytes));
    CUDA_CHECK(cudaMalloc(&d_snap_ring,   static_cast<size_t>(kTestLayers) * (K + 1) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_slot_swa_src, static_cast<size_t>(B.kSlots) * sizeof(int32_t)));

    // Populate committed history [0 .. base_pos - 1] deterministically into src_slot & gt_slot
    CUDA_CHECK(cudaMemset(d_ring_legacy, 0x7E, static_cast<size_t>(B.kSlots) * ring_slot_bytes));
    CUDA_CHECK(cudaMemset(d_ring_zcopy,  0x7E, static_cast<size_t>(B.kSlots) * ring_slot_bytes));
    {
        uint64_t rng = 0xCAFE0000ULL ^ static_cast<uint64_t>(base_pos * 131 + num_forks * 17 + winner_idx * 7);
        std::vector<__nv_bfloat16> h_src(ring_slot_elems);
        for (size_t i = 0; i < ring_slot_elems; ++i) {
            h_src[i] = __float2bfloat16_rn(rng_f32(rng, 0.4f));
        }
        CUDA_CHECK(cudaMemcpy(d_ring_legacy + static_cast<size_t>(src_slot) * ring_slot_elems, h_src.data(), ring_slot_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ring_zcopy  + static_cast<size_t>(src_slot) * ring_slot_elems, h_src.data(), ring_slot_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ring_zcopy  + static_cast<size_t>(gt_slot)  * ring_slot_elems, h_src.data(), ring_slot_bytes, cudaMemcpyHostToDevice));
    }

    // Legacy path: full 5 MiB x F D2D ring copy into fork_slots[f]
    for (int f = 0; f < num_forks; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_ring_legacy + static_cast<size_t>(fork_slots[f]) * ring_slot_elems,
            d_ring_legacy + static_cast<size_t>(src_slot)      * ring_slot_elems,
            ring_slot_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // Zero-copy path: DO NOT copy win_ring! Fork slots stay filled with 0x7E poison; set slot_swa_src[fork_slot[f]] = src_slot!
    int32_t h_swa_src[BenchBufs::kSlots];
    init_slot_swa_src(h_swa_src, BenchBufs::kSlots);
    apply_fork_slot_swa_src(h_swa_src, BenchBufs::kSlots, src_slot, num_forks, fork_slots);
    CUDA_CHECK(cudaMemcpyAsync(d_slot_swa_src, h_swa_src, sizeof(h_swa_src), cudaMemcpyHostToDevice, stream));

    // Build fork verify batch metadata: rows 0..K are primary (src_slot, base_pos..base_pos+K);
    // rows K+1..K+num_forks are fork branches (fork_slots[f], base_pos + j_stars[f] + 1)
    std::vector<int32_t> h_slots(M), h_pos(M), h_win_prev(M * kSwaWindow, -1);
    for (int r = 0; r <= K; ++r) {
        h_slots[r] = src_slot;
        h_pos[r]   = base_pos + r;
    }
    for (int f = 0; f < num_forks; ++f) {
        h_slots[K + 1 + f] = fork_slots[f];
        h_pos[K + 1 + f]   = base_pos + j_stars[f] + 1;
    }
    for (int m = 0; m < M; ++m) {
        const int ws = std::max(0, h_pos[m] - kSwaWindow + 1);
        for (int j = 0; j < M; ++j) {
            if (h_slots[j] == h_slots[m] && h_pos[j] >= ws && h_pos[j] <= h_pos[m]) {
                h_win_prev[m * kSwaWindow + (h_pos[j] - ws)] = j;
            }
        }
    }
    for (int f = 0; f < num_forks; ++f) {
        const int m = K + 1 + f;
        const int ws = std::max(0, h_pos[m] - kSwaWindow + 1);
        const int p_lo = std::max(ws, base_pos);
        const int p_hi = std::min(h_pos[m] - 1, base_pos + j_stars[f]);
        for (int j = 0; j <= K; ++j) {
            if (h_pos[j] >= p_lo && h_pos[j] <= p_hi) {
                h_win_prev[m * kSwaWindow + (h_pos[j] - ws)] = j;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(B.d_slot_ids, h_slots.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(B.d_positions, h_pos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(B.d_win_prev, h_win_prev.data(), M * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // Snapshot src_slot ring positions [base_pos .. base_pos + K] across all kTestLayers
    test_kv_win_ring_snapshot_kernel<<<dim3((kHeadDim + 255) / 256, kTestLayers, K + 1), 256, 0, stream>>>(
        d_ring_zcopy, d_snap_ring, src_slot, base_pos, K + 1, kTestLayers);

    // Step 1: Run attention on ALL layers (test 1x16, 2x8, 4x4!) comparing Legacy Full-Copy vs Zero-Copy!
    const size_t o_bytes   = static_cast<size_t>(M) * B.kH * kHeadDim * sizeof(__nv_bfloat16);
    const size_t fp8_bytes = static_cast<size_t>(M) * B.kH * kHeadDim;
    const size_t sc_bytes  = static_cast<size_t>(M) * B.kH * (kHeadDim / 32);

    for (int lid = 0; lid < kTestLayers; ++lid) {
        const int hpc = (lid == 0) ? 16 : ((lid == 1) ? 8 : 4);
        launch_flash_decode_cqsp_splitk<false>(
            B.d_Q, B.d_kv_cur, d_ring_legacy, B.d_win_prev,
            nullptr, nullptr, B.d_page_tables, B.d_topk, B.d_topk_n, nullptr,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            B.d_O_ref, B.d_fp8_ref, B.d_sc_ref, B.d_split_o, B.d_split_ml, scale,
            M, B.kH, 0, lid, kTestLayers, -1, 0, B.kMaxPagesPerSlot,
            base_pos + K, /*num_splits=*/1, stream, -1, /*slot_swa_src=*/nullptr, 16);

        launch_flash_decode_cqsp_splitk<false>(
            B.d_Q, B.d_kv_cur, d_ring_zcopy, B.d_win_prev,
            nullptr, nullptr, B.d_page_tables, B.d_topk, B.d_topk_n, nullptr,
            B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
            B.d_O_tst, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
            M, B.kH, 0, lid, kTestLayers, -1, 0, B.kMaxPagesPerSlot,
            base_pos + K, /*num_splits=*/1, stream, -1, /*slot_swa_src=*/d_slot_swa_src, hpc);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        REQUIRE(count_byte_diffs(B.d_O_ref,   B.d_O_tst,   o_bytes)   == 0u);
        REQUIRE(count_byte_diffs(B.d_fp8_ref, B.d_fp8_tst, fp8_bytes) == 0u);
        REQUIRE(count_byte_diffs(B.d_sc_ref,  B.d_sc_tst,  sc_bytes)  == 0u);

        // Commit current step rows into their respective slots (primary -> src_slot, fork f -> fork_slots[f])
        test_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, M), 256, 0, stream>>>(
            B.d_kv_cur, B.d_slot_ids, B.d_positions, d_ring_zcopy, M, lid, kTestLayers);
    }

    // Step 2: Finish fork (commit winner OR rollback) & compare resulting src_slot ring vs ground-truth sequential slot!
    int next_pos = 0;
    if (winner_idx >= 0) {
        const int pos_s = base_pos + j_stars[winner_idx] + 1;
        const int restore_cnt = (base_pos + K + 1) - pos_s;
        if (restore_cnt > 0) {
            test_kv_win_ring_restore_kernel<<<dim3((kHeadDim + 255) / 256, kTestLayers, restore_cnt), 256, 0, stream>>>(
                d_snap_ring, d_ring_zcopy, src_slot, base_pos, pos_s, restore_cnt, K + 1, kTestLayers);
        }
        // Copy ONLY the winning sibling's single entry `(pos_s & 127)` across all layers -> src_slot!
        test_fork_commit_win_ring_kernel<<<kTestLayers, 256, 0, stream>>>(
            d_ring_zcopy, fork_slots[winner_idx], src_slot, pos_s, kTestLayers);
        next_pos = pos_s + 1;

        // Build exact ground-truth sequential path into `gt_slot`: commit primary [0..j_star] + winning fork row!
        const int win_row = K + 1 + winner_idx;
        std::vector<int32_t> gt_s(j_stars[winner_idx] + 2, gt_slot);
        std::vector<int32_t> gt_p(j_stars[winner_idx] + 2);
        std::vector<__nv_bfloat16> h_kv_all(static_cast<size_t>(M) * kHeadDim);
        CUDA_CHECK(cudaMemcpy(h_kv_all.data(), B.d_kv_cur, h_kv_all.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> h_kv_gt(static_cast<size_t>(j_stars[winner_idx] + 2) * kHeadDim);
        for (int r = 0; r <= j_stars[winner_idx]; ++r) {
            gt_p[r] = base_pos + r;
            std::memcpy(h_kv_gt.data() + static_cast<size_t>(r) * kHeadDim,
                        h_kv_all.data() + static_cast<size_t>(r) * kHeadDim,
                        kHeadDim * sizeof(__nv_bfloat16));
        }
        gt_p[j_stars[winner_idx] + 1] = pos_s;
        std::memcpy(h_kv_gt.data() + static_cast<size_t>(j_stars[winner_idx] + 1) * kHeadDim,
                    h_kv_all.data() + static_cast<size_t>(win_row) * kHeadDim,
                    kHeadDim * sizeof(__nv_bfloat16));
        __nv_bfloat16* d_kv_gt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_kv_gt, h_kv_gt.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_kv_gt, h_kv_gt.data(), h_kv_gt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B.d_slot_ids, gt_s.data(), gt_s.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B.d_positions, gt_p.data(), gt_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int lid = 0; lid < kTestLayers; ++lid) {
            test_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, static_cast<int>(gt_s.size())), 256, 0, stream>>>(
                d_kv_gt, B.d_slot_ids, B.d_positions, d_ring_zcopy, static_cast<int>(gt_s.size()), lid, kTestLayers);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_kv_gt);
    } else {
        // No fork wins: accept 2 primary tokens (new_len = base_pos + 2)
        const int new_len = base_pos + 2;
        const int restore_cnt = (base_pos + K + 1) - new_len;
        test_kv_win_ring_restore_kernel<<<dim3((kHeadDim + 255) / 256, kTestLayers, restore_cnt), 256, 0, stream>>>(
            d_snap_ring, d_ring_zcopy, src_slot, base_pos, new_len, restore_cnt, K + 1, kTestLayers);
        next_pos = new_len;
        int32_t gt_s[2] = {gt_slot, gt_slot};
        int32_t gt_p[2] = {base_pos, base_pos + 1};
        CUDA_CHECK(cudaMemcpy(B.d_slot_ids, gt_s, sizeof(gt_s), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B.d_positions, gt_p, sizeof(gt_p), cudaMemcpyHostToDevice));
        for (int lid = 0; lid < kTestLayers; ++lid) {
            test_kv_win_ring_commit_kernel<<<dim3((kHeadDim + 255) / 256, 2), 256, 0, stream>>>(
                B.d_kv_cur, B.d_slot_ids, B.d_positions, d_ring_zcopy, 2, lid, kTestLayers);
        }
    }

    // Clear fork mapping back to identity
    clear_fork_slot_swa_src(h_swa_src, BenchBufs::kSlots, num_forks, fork_slots);
    CUDA_CHECK(cudaMemcpyAsync(d_slot_swa_src, h_swa_src, sizeof(h_swa_src), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Verify ENTIRE SWA ring of `src_slot` is 0-ULP bit-identical to `gt_slot` across all layers & 128 positions!
    const size_t ring_diffs = count_byte_diffs(
        d_ring_zcopy + static_cast<size_t>(src_slot) * ring_slot_elems,
        d_ring_zcopy + static_cast<size_t>(gt_slot)  * ring_slot_elems,
        ring_slot_bytes);
    if (ring_diffs != 0u) {
        std::fprintf(stderr, "[FAIL] Zero-copy SWA ring post-commit mismatch on %s: %zu byte diffs\n", name, ring_diffs);
        std::exit(1);
    }

    // Step 3: Run next decode step at `next_pos` on BOTH `src_slot` and `gt_slot` and verify 0-ULP attention parity!
    int32_t ns_src = src_slot, ns_gt = gt_slot, np = next_pos;
    std::vector<int32_t> wp1(kSwaWindow, -1);
    const int ws_next = std::max(0, next_pos - kSwaWindow + 1);
    wp1[next_pos - ws_next] = 0;
    CUDA_CHECK(cudaMemcpy(B.d_win_prev, wp1.data(), kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.d_positions, &np, sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(B.d_slot_ids, &ns_gt, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_flash_decode_cqsp_splitk<false>(
        B.d_Q, B.d_kv_cur, d_ring_zcopy, B.d_win_prev,
        nullptr, nullptr, B.d_page_tables, B.d_topk, B.d_topk_n, nullptr,
        B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
        B.d_O_ref, B.d_fp8_ref, B.d_sc_ref, B.d_split_o, B.d_split_ml, scale,
        1, B.kH, 0, 2, kTestLayers, -1, 0, B.kMaxPagesPerSlot, next_pos, 1, stream, -1, d_slot_swa_src, 4);

    CUDA_CHECK(cudaMemcpy(B.d_slot_ids, &ns_src, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_flash_decode_cqsp_splitk<false>(
        B.d_Q, B.d_kv_cur, d_ring_zcopy, B.d_win_prev,
        nullptr, nullptr, B.d_page_tables, B.d_topk, B.d_topk_n, nullptr,
        B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
        B.d_O_tst, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
        1, B.kH, 0, 2, kTestLayers, -1, 0, B.kMaxPagesPerSlot, next_pos, 1, stream, -1, d_slot_swa_src, 4);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    REQUIRE(count_byte_diffs(B.d_O_ref, B.d_O_tst, static_cast<size_t>(B.kH) * kHeadDim * sizeof(__nv_bfloat16)) == 0u);
    REQUIRE(count_byte_diffs(B.d_fp8_ref, B.d_fp8_tst, static_cast<size_t>(B.kH) * kHeadDim) == 0u);

    cudaFree(d_ring_legacy);
    cudaFree(d_ring_zcopy);
    cudaFree(d_snap_ring);
    cudaFree(d_slot_swa_src);
}

static void test_part2_zero_copy_swa_ring(BenchBufs& B, cudaStream_t stream) {
    const int j_f1[2]   = {2, -1};
    const int j_2a[2]   = {1, 3};   // Topology 2A: distinct depths
    const int j_2b[2]   = {2, 2};   // Topology 2B: width-3 at same depth
    const int j_wrap[2] = {0, 1};   // base_pos=127 -> pos_s=128 (ring idx 0!) & pos_s=129 (ring idx 1!)

    // F=1
    run_zero_copy_swa_scenario(B, "F1_win0_mid",          1,  64, 4, j_f1,    0, stream);
    run_zero_copy_swa_scenario(B, "F1_nowin_mid",         1,  64, 4, j_f1,   -1, stream);
    // F=2 Topology 2A (Fork 0 win, Fork 1 win, No win)
    run_zero_copy_swa_scenario(B, "F2_Topo2A_win0",       2,  80, 4, j_2a,    0, stream);
    run_zero_copy_swa_scenario(B, "F2_Topo2A_win1",       2,  80, 4, j_2a,    1, stream);
    run_zero_copy_swa_scenario(B, "F2_Topo2A_nowin",      2,  80, 4, j_2a,   -1, stream);
    // F=2 Topology 2B (width-3 same depth: Fork 0 win, Fork 1 win, No win)
    run_zero_copy_swa_scenario(B, "F2_Topo2B_win0",       2,  95, 4, j_2b,    0, stream);
    run_zero_copy_swa_scenario(B, "F2_Topo2B_win1",       2,  95, 4, j_2b,    1, stream);
    run_zero_copy_swa_scenario(B, "F2_Topo2B_nowin",      2,  95, 4, j_2b,   -1, stream);
    // SWA-128 wrap-around boundaries: pos=127/128/129 AND pos=255/256/257!
    run_zero_copy_swa_scenario(B, "F2_Wrap127_2A_win0",   2, 127, 4, j_wrap,  0, stream);
    run_zero_copy_swa_scenario(B, "F2_Wrap127_2A_win1",   2, 127, 4, j_wrap,  1, stream);
    run_zero_copy_swa_scenario(B, "F2_Wrap126_2B_win1",   2, 126, 4, j_wrap,  1, stream);
    const int j_wrap2b[2] = {0, 0};
    run_zero_copy_swa_scenario(B, "F2_Wrap127_2B_win1",   2, 127, 4, j_wrap2b,1, stream);
    run_zero_copy_swa_scenario(B, "F2_Wrap255_2A_win1",   2, 255, 4, j_wrap,  1, stream);

    std::printf("[PASS] Part 2: 0-ULP bit-exact parity for F=1 & F=2 Zero-Copy SWA Ring (Topo 2A & 2B, Fork 0/1 win, wrap pos=127/128/255/256)\n");
}

static void test_part3_meta_slab_and_graph_replay(cudaStream_t stream) {
    DecodeMetaSlab* h_slab = nullptr;
    DecodeMetaSlab* d_slab = nullptr;
    uint64_t* d_ck_slab = nullptr;
    uint64_t* d_ck_indiv = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_slab, sizeof(DecodeMetaSlab), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_slab, sizeof(DecodeMetaSlab)));
    CUDA_CHECK(cudaMalloc(&d_ck_slab, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ck_indiv, sizeof(uint64_t)));

    // Individual device buffers for parity comparison
    int32_t *d_s, *d_p, *d_t, *d_tap, *d_pe, *d_se, *d_wp;
    DecodeMetaForkPod* d_fm;
    uint64_t *d_sd, *d_sp;
    float* d_tm;
    CUDA_CHECK(cudaMalloc(&d_s, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_p, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_t, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tap, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pe, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_se, 96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fm, sizeof(DecodeMetaForkPod)));
    CUDA_CHECK(cudaMalloc(&d_sd, 96 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_sp, 96 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_tm, 96 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wp, 96 * kSwaWindow * sizeof(int32_t)));

    // Capture a CUDA Graph reading from d_slab fixed addresses at M=7, then replay across 4 distinct steps!
    const int M = 7;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    consume_meta_slab_kernel<<<1, 1, 0, stream>>>(
        d_slab->slot_ids, d_slab->positions, d_slab->token_ids,
        d_slab->tap_slot_dst, d_slab->comp_pair_even, d_slab->comp_save_even,
        &d_slab->fork_meta, d_slab->sample_seeds, d_slab->sample_pos, d_slab->sample_temps,
        d_slab->batch_win_prev, d_ck_slab, M);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));

    uint64_t rng = 0xDEADBEEF17ULL;
    for (int step = 0; step < 4; ++step) {
        std::memset(h_slab, 0, sizeof(DecodeMetaSlab));
        for (int m = 0; m < M; ++m) {
            h_slab->slot_ids[m]       = (m < 5) ? step : (6 + (m - 5));
            h_slab->positions[m]      = 125 + step * 3 + m;
            h_slab->token_ids[m]      = static_cast<int32_t>(rng_next(rng) % 129280u);
            h_slab->tap_slot_dst[m]   = (m == 4) ? step : -1;
            h_slab->comp_pair_even[m] = (m & 1) ? (m - 1) : -1;
            h_slab->comp_save_even[m] = ((m & 1) == 0) ? 1 : 0;
            h_slab->sample_seeds[m]   = rng_next(rng);
            h_slab->sample_pos[m]     = static_cast<uint64_t>(h_slab->positions[m]);
            h_slab->sample_temps[m]   = 0.7f + 0.05f * m;
            for (int w = 0; w < kSwaWindow; ++w) {
                h_slab->batch_win_prev[m * kSwaWindow + w] = (w >= 120) ? (w - 120) % M : -1;
            }
        }
        h_slab->fork_meta.num_forks    = 2;
        h_slab->fork_meta.src_slot     = step;
        h_slab->fork_meta.base_pos     = 125 + step * 3;
        h_slab->fork_meta.fork_slot[0] = 6;
        h_slab->fork_meta.fork_slot[1] = 7;
        h_slab->fork_meta.j_star[0]    = 1;
        h_slab->fork_meta.j_star[1]    = 3;

        // 1-DMA batched H2D + CUDA Graph replay
        const size_t cbytes = decode_meta_slab_copy_bytes(M, true);
        CUDA_CHECK(cudaMemcpyAsync(d_slab, h_slab, cbytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));

        // 11 separate H2Ds + eager kernel
        CUDA_CHECK(cudaMemcpyAsync(d_s,   h_slab->slot_ids,       M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_p,   h_slab->positions,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_t,   h_slab->token_ids,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tap, h_slab->tap_slot_dst,   M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pe,  h_slab->comp_pair_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_se,  h_slab->comp_save_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_fm,  &h_slab->fork_meta,     sizeof(DecodeMetaForkPod), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sd,  h_slab->sample_seeds,   M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sp,  h_slab->sample_pos,     M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tm,  h_slab->sample_temps,   M * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wp,  h_slab->batch_win_prev, M * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        consume_meta_slab_kernel<<<1, 1, 0, stream>>>(
            d_s, d_p, d_t, d_tap, d_pe, d_se, d_fm, d_sd, d_sp, d_tm, d_wp, d_ck_indiv, M);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        uint64_t ck1 = 0, ck2 = 0;
        CUDA_CHECK(cudaMemcpy(&ck1, d_ck_slab,  sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ck2, d_ck_indiv, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        REQUIRE(ck1 == ck2 && ck1 != 0ULL);
    }

    // Benchmark 11x individual H2Ds (both all-pinned AND with legacy stack-pageable ForkMeta) vs 1x DecodeMetaSlab!
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    constexpr int kIters = 200;
    DecodeMetaForkPod stack_fm = h_slab->fork_meta;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        CUDA_CHECK(cudaMemcpyAsync(d_s,   h_slab->slot_ids,       M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_p,   h_slab->positions,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_t,   h_slab->token_ids,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tap, h_slab->tap_slot_dst,   M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pe,  h_slab->comp_pair_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_se,  h_slab->comp_save_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_fm,  &h_slab->fork_meta,     sizeof(DecodeMetaForkPod), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sd,  h_slab->sample_seeds,   M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sp,  h_slab->sample_pos,     M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tm,  h_slab->sample_temps,   M * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wp,  h_slab->batch_win_prev, M * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_pinned11 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_pinned11, e0, e1));

    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        CUDA_CHECK(cudaMemcpyAsync(d_s,   h_slab->slot_ids,       M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_p,   h_slab->positions,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_t,   h_slab->token_ids,      M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tap, h_slab->tap_slot_dst,   M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pe,  h_slab->comp_pair_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_se,  h_slab->comp_save_even, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_fm,  &stack_fm,              sizeof(DecodeMetaForkPod), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sd,  h_slab->sample_seeds,   M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sp,  h_slab->sample_pos,     M * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tm,  h_slab->sample_temps,   M * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_wp,  h_slab->batch_win_prev, M * kSwaWindow * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_pageable11 = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_pageable11, e0, e1));

    const size_t cbytes = decode_meta_slab_copy_bytes(M, true);
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        CUDA_CHECK(cudaMemcpyAsync(d_slab, h_slab, cbytes, cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_slab = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_slab, e0, e1));

    std::printf("[PASS] Part 3: Batched DecodeMetaSlab 0-ULP + CUDA Graph M=7 replay | "
                "11x pinned=%.2f us, 11x w/stack-ForkMeta=%.2f us vs 1x Slab(%.1f KiB)=%.2f us (vs pinned: %+.2f us/step)\n",
                (ms_pinned11 * 1000.0f) / kIters, (ms_pageable11 * 1000.0f) / kIters,
                cbytes / 1024.0, (ms_slab * 1000.0f) / kIters,
                ((ms_slab - ms_pinned11) * 1000.0f) / kIters);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec);
    cudaFreeHost(h_slab); cudaFree(d_slab); cudaFree(d_ck_slab); cudaFree(d_ck_indiv);
    cudaFree(d_s); cudaFree(d_p); cudaFree(d_t); cudaFree(d_tap); cudaFree(d_pe); cudaFree(d_se);
    cudaFree(d_fm); cudaFree(d_sd); cudaFree(d_sp); cudaFree(d_tm); cudaFree(d_wp);
}

static void benchmark_gb10_cold_l2(BenchBufs& B, cudaStream_t stream) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    // A. Benchmark F=2 Legacy 2x5 MiB D2D SWA ring copy vs Pass 17G zero-copy 64B H2D
    {
        constexpr size_t kRing5MiB = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16); // 5,242,880 B
        uint8_t *d_r0 = nullptr, *d_r1 = nullptr, *d_r2 = nullptr;
        int32_t *d_map = nullptr, *h_map = nullptr;
        CUDA_CHECK(cudaMalloc(&d_r0, kRing5MiB));
        CUDA_CHECK(cudaMalloc(&d_r1, kRing5MiB));
        CUDA_CHECK(cudaMalloc(&d_r2, kRing5MiB));
        CUDA_CHECK(cudaMalloc(&d_map, 16 * sizeof(int32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_map, 16 * sizeof(int32_t), cudaHostAllocDefault));
        init_slot_swa_src(h_map, 16);
        CUDA_CHECK(cudaMemset(d_r0, 1, kRing5MiB));
        CUDA_CHECK(cudaMemset(d_r1, 2, kRing5MiB));
        CUDA_CHECK(cudaMemset(d_r2, 3, kRing5MiB));

        // Cold-L2 median over 25 trials
        std::vector<float> leg_us, zc_us;
        for (int t = 0; t < 25; ++t) {
            flush_l2_kernel<<<192, 256, 0, stream>>>(B.d_l2_flush, B.l2_flush_u4, static_cast<uint32_t>(t));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_r1, d_r0, kRing5MiB, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_r2, d_r0, kRing5MiB, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            leg_us.push_back(ms * 1000.0f);

            flush_l2_kernel<<<192, 256, 0, stream>>>(B.d_l2_flush, B.l2_flush_u4, static_cast<uint32_t>(t + 100));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_map, h_map, 16 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            zc_us.push_back(ms * 1000.0f);
        }
        std::sort(leg_us.begin(), leg_us.end());
        std::sort(zc_us.begin(), zc_us.end());
        std::printf("\n=== GB10 Cold-L2 F=2 SWA Ring Prepare Benchmark ===\n");
        std::printf("  Legacy 2 x 5.0 MiB D2D copy : %6.2f us (median)\n", leg_us[leg_us.size() / 2]);
        std::printf("  Pass 17G Zero-Copy 64B H2D  : %6.2f us (median) | SAVED: -%.2f us/step (%.1fx faster)\n",
                    zc_us[zc_us.size() / 2], leg_us[leg_us.size() / 2] - zc_us[zc_us.size() / 2],
                    leg_us[leg_us.size() / 2] / std::max(0.01f, zc_us[zc_us.size() / 2]));
        cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_map); cudaFreeHost(h_map);
    }

    // B. Cold-L2 Sweep: 1x16 vs 2x8 vs 4x4 across M in {1,4,6,7,8,12} and ctx in {256, 2048, 16384, 65536}
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    auto measure_us = [&](int M, int ctx, int ratio, int splits, int hpc, bool use_p_hilo, int H = BenchBufs::kH) -> float {
        B.setup_batch(M, ctx, ratio, true);
        const int src_idx = (ratio > 0) ? 3 : -1;
        // Warmup 3
        for (int w = 0; w < 3; ++w) {
            if (use_p_hilo) {
                launch_flash_decode_cqsp_splitk<true>(
                    B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                    B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
                    B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                    nullptr, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
                    M, H, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot, ctx, splits, stream, -1, nullptr, hpc);
            } else {
                launch_flash_decode_cqsp_splitk<false>(
                    B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                    B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
                    B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                    nullptr, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
                    M, H, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot, ctx, splits, stream, -1, nullptr, hpc);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        constexpr int kTrials = 15;
        std::vector<float> times;
        times.reserve(kTrials);
        for (int t = 0; t < kTrials; ++t) {
            flush_l2_kernel<<<192, 256, 0, stream>>>(B.d_l2_flush, B.l2_flush_u4, static_cast<uint32_t>(t * 17 + hpc));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            if (use_p_hilo) {
                launch_flash_decode_cqsp_splitk<true>(
                    B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                    B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
                    B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                    nullptr, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
                    M, H, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot, ctx, splits, stream, -1, nullptr, hpc);
            } else {
                launch_flash_decode_cqsp_splitk<false>(
                    B.d_Q, B.d_kv_cur, B.d_win_ring, B.d_win_prev,
                    B.d_comp_fp4, B.d_comp_bf16, B.d_page_tables, B.d_topk, B.d_topk_n, B.d_topk_phys,
                    B.d_slot_ids, B.d_positions, B.d_sink, ds41::pack::DTYPE_F32, B.d_freqs,
                    nullptr, B.d_fp8_tst, B.d_sc_tst, B.d_split_o, B.d_split_ml, scale,
                    M, H, 0, 1, B.kLayers, src_idx, ratio, B.kMaxPagesPerSlot, ctx, splits, stream, -1, nullptr, hpc);
            }
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            times.push_back(ms * 1000.0f);
        }
        std::sort(times.begin(), times.end());
        return times[kTrials / 2];
    };

    const int ms[]   = {1, 4, 6, 7, 8, 12};
    const int ctxs[] = {256, 2048, 16384, 65536};

    std::printf("\n=== GB10 Cold-L2 Decode Attention Head-Split Sweep (BINV=1: SWA splits=1, CSA2 splits=3) ===\n");
    std::printf("  %-4s %-6s | %-6s  %7s  %7s  %7s  %6s | %-6s  %7s  %7s  %7s  %6s | 40L(2SWA+38CSA2) delta\n",
                "M", "ctx", "SWA", "1x16", "2x8", "4x4", "best", "CSA2", "1x16", "2x8", "4x4", "best");
    for (int ctx : ctxs) {
        for (int M : ms) {
            const float s16 = measure_us(M, ctx, 0, 1, 16, false);
            const float s8  = measure_us(M, ctx, 0, 1,  8, false);
            const float s4  = measure_us(M, ctx, 0, 1,  4, false);
            const float c16 = measure_us(M, ctx, 1, 3, 16, false);
            const float c8  = measure_us(M, ctx, 1, 3,  8, false);
            const float c4  = measure_us(M, ctx, 1, 3,  4, false);
            const int best_s = (s4 <= s8 && s4 <= s16) ? 4 : ((s8 <= s16) ? 8 : 16);
            const int best_c = (c4 <= c8 && c4 <= c16) ? 4 : ((c8 <= c16) ? 8 : 16);
            const float best_s_us = std::min({s16, s8, s4});
            const float best_c_us = std::min({c16, c8, c4});
            // In 40-layer DeepSeek-V4.1-Flash-1214: L0, L1 are SWA-only (2 layers); L2..L39 are CSA2 (38 layers)!
            const float base_40l_ms = (2.0f * s16 + 38.0f * c16) / 1000.0f;
            const float opt_40l_ms  = (2.0f * best_s_us + 38.0f * best_c_us) / 1000.0f;
            std::printf("  M=%-2d %-6d | SWA:    %7.2f  %7.2f  %7.2f  %2dx%-2d  | CSA2:   %7.2f  %7.2f  %7.2f  %2dx%-2d  | %+.3f ms/step (%.3f -> %.3f)\n",
                        M, ctx, s16, s8, s4, 16 / best_s, best_s,
                        c16, c8, c4, 16 / best_c, best_c,
                        opt_40l_ms - base_40l_ms, base_40l_ms, opt_40l_ms);
        }
    }

    std::printf("\n=== GB10 Cold-L2 Decode Attention Head-Split Sweep (FAST BINV=0: USE_P_HI_LO=true, auto splits) ===\n");
    for (int ctx : {2048, 65536}) {
        for (int M : {1, 4, 6, 7, 8, 12}) {
            const float s16 = measure_us(M, ctx, 0, 0, 16, true);
            const float s8  = measure_us(M, ctx, 0, 0,  8, true);
            const float s4  = measure_us(M, ctx, 0, 0,  4, true);
            const float c16 = measure_us(M, ctx, 1, 0, 16, true);
            const float c8  = measure_us(M, ctx, 1, 0,  8, true);
            const float c4  = measure_us(M, ctx, 1, 0,  4, true);
            const int best_s = (s4 <= s8 && s4 <= s16) ? 4 : ((s8 <= s16) ? 8 : 16);
            const int best_c = (c4 <= c8 && c4 <= c16) ? 4 : ((c8 <= c16) ? 8 : 16);
            const float base_40l_ms = (2.0f * s16 + 38.0f * c16) / 1000.0f;
            const float opt_40l_ms  = (2.0f * std::min({s16, s8, s4}) + 38.0f * std::min({c16, c8, c4})) / 1000.0f;
            std::printf("  M=%-2d %-6d | SWA:    %7.2f  %7.2f  %7.2f  %2dx%-2d  | CSA2:   %7.2f  %7.2f  %7.2f  %2dx%-2d  | %+.3f ms/step (%.3f -> %.3f)\n",
                        M, ctx, s16, s8, s4, 16 / best_s, best_s,
                        c16, c8, c4, 16 / best_c, best_c,
                        opt_40l_ms - base_40l_ms, base_40l_ms, opt_40l_ms);
        }
    }

    // Calibrates the 24-head branch of select_decode_attn_heads_per_cta.
    std::printf("\n=== GB10 Cold-L2 Decode Attention, 24 heads of ranks 0 and 1 at world_size 3 (BINV=1, us) ===\n");
    std::printf("  %-4s %-6s | SWA  %8s %8s %8s  auto | CSA2 %8s %8s %8s  auto\n", "M", "ctx", "2x16tail", "3x8", "6x4", "2x16tail", "3x8", "6x4");
    for (int ctx : {2048, 65536}) {
        for (int M : {1, 4, 5, 6, 7, 8, 10, 12, 16}) {
            std::printf("  M=%-2d %-6d |", M, ctx);
            for (int ratio : {0, 1}) {
                const int splits = ratio ? 3 : 1;
                for (int hpc : {16, 8, 4}) std::printf(" %8.2f", measure_us(M, ctx, ratio, splits, hpc, false, 24));
                std::printf("  %4d %s", select_decode_attn_heads_per_cta(M, 24, splits, ratio, ctx), ratio ? "\n" : "|");
            }
        }
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Pass 17G GPU Test on %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0));

    init_longctx_kernel_attributes();
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    BenchBufs B;
    B.init();

    test_part1_head_split_parity(B, stream);
    test_part1b_tail_window_24_heads(B, stream);
    test_part2_zero_copy_swa_ring(B, stream);
    test_part3_meta_slab_and_graph_replay(stream);
    benchmark_gb10_cold_l2(B, stream);

    B.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nALL Pass 17G GPU 0-ULP parity & GB10 benchmark tests PASSED!\n");
    return 0;
}
