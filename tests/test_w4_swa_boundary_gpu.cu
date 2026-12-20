// ============================================================================
// tests/test_w4_swa_boundary_gpu.cu — Wave-4 Astra High 5-Minute Poison-Omitted-
//   Rows Falsifier + Cold-L2 Timing Verification for `DS41_PREFILL_SWA_BOUNDARY_AG`
//
// Proves 0-ULP (0 bit differences) on GB10 (sm_121a) across:
//   - All 4 ranks (R = 0, 1, 2, 3)
//   - Live A -> B microbatch transitions (B reads A's committed win_ring!)
//   - Balanced (8192+8192 @ p0=0, 16384, 114688), odd (8192+8193, 4096+4095),
//     and minimal odd boundary (516+515 @ p0=513) geometries
//   - All CQSP-64 FlashAttention paths:
//       * Baseline Q=4 with explicit rebased batch_win_prev (stock v0.8.0 default)
//       * Baseline Q=4 with inline_win_p0 >= 0
//       * HalfRegQ P48Swa (SWA-only L0/L1, ratio=0) with & without prepare_swa_bf16
//       * HalfRegQ Q4Csa2 (SWA+CSA2 L2..L19, ratio=2) with & without prepare_swa_bf16
//   - Explicitly poisons EVERY omitted non-local / non-boundary row with 0x7F
//     (FP8 E4M3 NaN + high-magnitude UE8M0 scale) and asserts:
//       1. 0 bit differences in O_fp8_out, O_sc_out, O_sp (BF16), AND win_ring
//          after BOTH Microbatch A and Microbatch B on ALL 4 ranks!
//       2. Every omitted row remains untouched 0x7F after scatter!
//       3. Negative meta-falsifier: poisoning a single required boundary row
//          (a_R - 1 or m - 1) MUST trigger non-zero diffs!
//   - Cold-L2 (64 MiB flush) timing of boundary scatter and staging reduction.
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_swa_boundary.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__,                    \
                         cudaGetErrorString(_e));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define REQ(cond, msg)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

constexpr uint8_t kPoisonByte = 0x7Fu; // FP8 E4M3 NaN (0x7F) + UE8M0 exponent 127 (1.0 / high)
constexpr uint16_t kBf16Nan   = 0x7FC0u;

__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) buf[i] = make_uint4(salt, salt + 1u, salt + 2u, salt + 3u);
}

__global__ void fill_bf16_det_kernel(__nv_bfloat16* dst, size_t n, uint32_t seed, float scale) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 2654435761u + seed * 1013904223u);
    x ^= x >> 13;
    float v = (static_cast<float>(static_cast<int>(x & 1023u) - 512) / 512.0f) * scale;
    dst[i] = __float2bfloat16(v);
}

__global__ void fill_u8_det_kernel(uint8_t* dst, size_t n, uint32_t seed, uint8_t lo, uint8_t hi) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 2654435761u + seed * 1013904223u);
    dst[i] = static_cast<uint8_t>(lo + ((x >> 16) % (hi - lo + 1u)));
}

__global__ void fill_u16_const_kernel(uint16_t* dst, size_t n, uint16_t val) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void count_u8_diffs_kernel(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* diffs) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long loc = 0;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) ++loc;
    }
    if (loc) atomicAdd(diffs, loc);
}

__global__ void verify_omitted_rows_poisoned_kernel(
    const uint8_t* kv_win_mxfp8,
    int rank,
    int m,
    int m_sp_stride,
    unsigned long long* bad_bytes
) {
    constexpr int kRowB = ds41::prefill_cqsp64::kKvWinMxfp8RowBytes;
    const int m_pad = 4 * m_sp_stride;
    const size_t total = static_cast<size_t>(m_pad) * kRowB;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long loc = 0;
    for (; idx < total; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / kRowB);
        const int a = rank * m_sp_stride;
        const int rem = m - a;
        const int valid = (rem <= 0) ? 0 : ((rem < m_sp_stride) ? rem : m_sp_stride);
        const int b = a + valid;
        const bool req = (row >= a && row < b) ||
                         (rank > 0 && row >= a - ds41::kSwaWindow && row < a) ||
                         (row >= m - ds41::kSwaWindow && row < m);
        if (!req && kv_win_mxfp8[idx] != kPoisonByte) {
            ++loc;
        }
    }
    if (loc) atomicAdd(bad_bytes, loc);
}

__global__ void copy_u4_bulk_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n_u4; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4 = 0;
    uint32_t salt = 1;
    explicit L2Flusher(size_t bytes = 64ull * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CHECK_CUDA(cudaMalloc(&d_buf, bytes));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t s) {
        ++salt;
        l2_flush_kernel<<<static_cast<unsigned int>((n_u4 + 255u) / 256u), 256, 0, s>>>(d_buf, n_u4, salt);
    }
};

unsigned long long count_diffs(const void* a, const void* b, size_t nbytes, unsigned long long* d_cnt, cudaStream_t s) {
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned long long), s));
    count_u8_diffs_kernel<<<256, 256, 0, s>>>(
        static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), nbytes, d_cnt);
    unsigned long long h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    return h_cnt;
}

unsigned long long check_omitted_poison(
    const uint8_t* cand_kv, int rank, int m, int s_stride, unsigned long long* d_cnt, cudaStream_t s
) {
    CHECK_CUDA(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned long long), s));
    verify_omitted_rows_poisoned_kernel<<<256, 256, 0, s>>>(cand_kv, rank, m, s_stride, d_cnt);
    unsigned long long h_cnt = 0;
    CHECK_CUDA(cudaMemcpyAsync(&h_cnt, d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    return h_cnt;
}

template <typename Fn>
double bench_cold_l2_us(L2Flusher& fl, cudaStream_t s, Fn&& fn, int warmup = 4, int iters = 20) {
    for (int i = 0; i < warmup; ++i) { fl.flush(s); fn(); }
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    double tot_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        fl.flush(s);
        CHECK_CUDA(cudaEventRecord(e0, s));
        fn();
        CHECK_CUDA(cudaEventRecord(e1, s));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        tot_ms += ms;
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return (tot_ms / iters) * 1000.0;
}

struct CaseSpec {
    const char* name;
    int ma;
    int mb;
    int p0;
    int ratio;        // 0 = SWA-only (L0/L1), 2 = SWA+CSA2 (L2..L19)
    int qtiled_mode;  // 0 = Baseline, 1 = HalfRegQ P48Swa, 2 = HalfRegQ Q4Csa2
    bool explicit_wp; // true => use explicit rebased batch_win_prev (inline_p0 = -1)
    bool use_bf16_swa;// true => exercise prepare_swa_bf16 (`DS41_CQSP64_SWA_BF16_REUSE=1`)
};

void run_poison_falsifier(cudaStream_t stream) {
    using namespace ds41::prefill_cqsp64;
    namespace swa = ds41::prefill_swa_boundary;
    CHECK_CUDA(init_cqsp64_kernel_attributes());

    constexpr int kMaxHalfM    = 8196; // >= 8193 padded to 4
    constexpr int kMaxSpM      = (kMaxHalfM + 3) / 4;
    constexpr int kNumLayers   = 20;
    constexpr int kLayerId     = 2;
    constexpr int kSrcIdx      = 0;
    constexpr int kTotalPages  = 1792; // 114,688 compressed rows (112K ctx)
    constexpr int kMaxPages    = 2048;
    constexpr size_t kQkvCapB  = static_cast<size_t>(kMaxHalfM) * 2352u;
    const float softmax_scale  = 1.0f / std::sqrt(static_cast<float>(ds41::kHeadDim));

    __nv_bfloat16 *d_Q = nullptr, *d_kv_raw = nullptr, *d_kv_norm = nullptr;
    __nv_bfloat16 *d_swa_bf16_ref = nullptr, *d_swa_bf16_cand = nullptr;
    __nv_bfloat16 *d_ring_ref[4]{}, *d_ring_cand[4]{};
    __nv_bfloat16 *d_Obf_ref = nullptr, *d_Obf_cand = nullptr;
    uint8_t *d_full_kv = nullptr, *d_cand_kv_buf = nullptr, *d_comp_fp4 = nullptr;
    uint8_t *d_Of_ref = nullptr, *d_Os_ref = nullptr, *d_Of_cand = nullptr, *d_Os_cand = nullptr;
    int32_t *d_pt = nullptr, *d_topk = nullptr, *d_phys = nullptr, *d_tkn = nullptr;
    int32_t *d_slots = nullptr, *d_pos = nullptr, *d_win_prev = nullptr;
    float *d_sink = nullptr, *d_freqs = nullptr;
    unsigned long long* d_cnt = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q,        static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_raw,   static_cast<size_t>(kMaxHalfM) * ds41::kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_norm,  ds41::kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_swa_bf16_ref,  static_cast<size_t>(kMaxHalfM) * ds41::kHeadDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_swa_bf16_cand, static_cast<size_t>(kMaxHalfM) * ds41::kHeadDim * sizeof(__nv_bfloat16)));
    const size_t ring_bytes = static_cast<size_t>(kNumLayers) * ds41::kSwaWindow * ds41::kHeadDim * sizeof(__nv_bfloat16);
    for (int r = 0; r < 4; ++r) {
        CHECK_CUDA(cudaMalloc(&d_ring_ref[r],  ring_bytes));
        CHECK_CUDA(cudaMalloc(&d_ring_cand[r], ring_bytes));
    }
    CHECK_CUDA(cudaMalloc(&d_full_kv,      kQkvCapB));
    CHECK_CUDA(cudaMalloc(&d_cand_kv_buf,  kQkvCapB));
    CHECK_CUDA(cudaMalloc(&d_comp_fp4,     static_cast<size_t>(kTotalPages) * 64u * ds41::kKvEntryBytes));
    CHECK_CUDA(cudaMalloc(&d_pt,           static_cast<size_t>(ds41::kNumKvSources) * kMaxPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk,         static_cast<size_t>(kMaxSpM) * ds41::kIndexTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_phys,         static_cast<size_t>(kMaxSpM) * ds41::kIndexTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tkn,          static_cast<size_t>(kMaxSpM) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots,        static_cast<size_t>(kMaxHalfM) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos,          static_cast<size_t>(kMaxHalfM) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_win_prev,     static_cast<size_t>(kMaxHalfM) * ds41::kSwaWindow * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sink,         ds41::kNumHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_freqs,        32u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Of_ref,       static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim));
    CHECK_CUDA(cudaMalloc(&d_Os_ref,       static_cast<size_t>(kMaxSpM) * (kCqsp64OFlatAllDim / 32)));
    CHECK_CUDA(cudaMalloc(&d_Of_cand,      static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim));
    CHECK_CUDA(cudaMalloc(&d_Os_cand,      static_cast<size_t>(kMaxSpM) * (kCqsp64OFlatAllDim / 32)));
    CHECK_CUDA(cudaMalloc(&d_Obf_ref,      static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Obf_cand,     static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cnt,          sizeof(unsigned long long)));

    // Populate deterministic static tensors (Q, kv_norm, comp_fp4, page_tables, sink, freqs32).
    {
        const size_t q_n = static_cast<size_t>(kMaxSpM) * kCqsp64OFlatAllDim;
        fill_bf16_det_kernel<<<static_cast<unsigned int>((q_n + 255u) / 256u), 256, 0, stream>>>(d_Q, q_n, 11u, 0.25f);
        fill_bf16_det_kernel<<<2, 256, 0, stream>>>(d_kv_norm, ds41::kHeadDim, 29u, 1.0f);
        const size_t fp4_n = static_cast<size_t>(kTotalPages) * 64u * ds41::kKvEntryBytes;
        fill_u8_det_kernel<<<static_cast<unsigned int>((fp4_n + 255u) / 256u), 256, 0, stream>>>(d_comp_fp4, fp4_n, 37u, 1u, 120u);

        std::vector<int32_t> h_pt(static_cast<size_t>(ds41::kNumKvSources) * kMaxPages, -1);
        for (int p = 0; p < kTotalPages; ++p) h_pt[p] = (p * 17 + 5) % kTotalPages;
        CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        std::vector<float> h_sink(ds41::kNumHeads), h_freqs(32);
        for (int h = 0; h < ds41::kNumHeads; ++h) h_sink[h] = -0.5f + 0.02f * static_cast<float>(h);
        for (int i = 0; i < 32; ++i) h_freqs[i] = std::pow(10000.0f, -static_cast<float>(i) / 32.0f);
        CHECK_CUDA(cudaMemcpyAsync(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_freqs, h_freqs.data(), h_freqs.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    const CaseSpec cases[] = {
        {"8192+8192_p0_0_SWA_HalfRegQ",         8192, 8192,      0, 0, 1, false, false},
        {"8192+8192_p0_0_SWA_Bf16Reuse",        8192, 8192,      0, 0, 1, false, true },
        {"8192+8192_p0_16384_CSA2_BaseWinPrev", 8192, 8192,  16384, 2, 0, true,  false},
        {"8192+8192_p0_114688_CSA2_HalfRegQ",   8192, 8192, 114688, 2, 2, false, false},
        {"8192+8192_p0_114688_CSA2_Bf16Reuse",  8192, 8192, 114688, 2, 2, false, true },
        {"8192+8193_p0_12345_Odd_CSA2_Base",    8192, 8193,  12345, 2, 0, false, false},
        {"8192+8193_p0_12345_Odd_CSA2_WinPrev", 8192, 8193,  12345, 2, 0, true,  false},
        {"4096+4095_p0_7_Odd_SWA_HalfRegQ",     4096, 4095,      7, 0, 1, false, true },
        {"516+515_p0_513_MinOdd_CSA2_Base",      516,  515,    513, 2, 0, true,  false},
    };

    std::vector<int32_t> h_slots(kMaxHalfM, 0);
    std::vector<int32_t> h_pos(kMaxHalfM, 0);
    std::vector<int32_t> h_wp(static_cast<size_t>(kMaxHalfM) * ds41::kSwaWindow, -1);
    std::vector<int32_t> h_topk(static_cast<size_t>(kMaxSpM) * ds41::kIndexTopK, 0);
    std::vector<int32_t> h_phys(static_cast<size_t>(kMaxSpM) * ds41::kIndexTopK, 0);
    std::vector<int32_t> h_tkn(kMaxSpM, 0);
    std::vector<int32_t> h_pt_copy(kTotalPages);
    for (int p = 0; p < kTotalPages; ++p) h_pt_copy[p] = (p * 17 + 5) % kTotalPages;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const CaseSpec& tc = cases[ci];
        // Initialize identical non-zero prior win_ring across all 4 ranks for ref & cand.
        const size_t ring_elems = ring_bytes / sizeof(__nv_bfloat16);
        fill_bf16_det_kernel<<<static_cast<unsigned int>((ring_elems + 255u) / 256u), 256, 0, stream>>>(
            d_ring_ref[0], ring_elems, static_cast<uint32_t>(100u + ci * 7u), 0.35f);
        for (int r = 0; r < 4; ++r) {
            if (r > 0) CHECK_CUDA(cudaMemcpyAsync(d_ring_ref[r], d_ring_ref[0], ring_bytes, cudaMemcpyDeviceToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ring_cand[r], d_ring_ref[0], ring_bytes, cudaMemcpyDeviceToDevice, stream));
        }

        const int half_m[2]  = {tc.ma, tc.mb};
        const int half_p0[2] = {tc.p0, tc.p0 + tc.ma};

        for (int half = 0; half < 2; ++half) {
            const int m  = half_m[half];
            const int p0 = half_p0[half];
            const auto plan = swa::plan_microbatch(true, true, true, 4, m, kQkvCapB);
            REQ(plan.valid, "test case must be admissible for boundary-only AG");

            // Prepare host metadata for this microbatch.
            for (int i = 0; i < m; ++i) {
                h_slots[i] = 0;
                h_pos[i]   = p0 + i;
            }
            CHECK_CUDA(cudaMemcpyAsync(d_slots, h_slots.data(), static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pos,   h_pos.data(),   static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            if (tc.explicit_wp) {
                std::fill(h_wp.begin(), h_wp.begin() + static_cast<size_t>(m) * ds41::kSwaWindow, -1);
                for (int i = 0; i < m; ++i) {
                    const int pm = p0 + i;
                    const int ws = std::max(0, pm - ds41::kSwaWindow + 1);
                    const int wl = pm - ws + 1;
                    const int first_in = std::max(0, p0 - ws);
                    for (int w = first_in; w < wl; ++w) {
                        h_wp[static_cast<size_t>(i) * ds41::kSwaWindow + w] = (ws + w) - p0;
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(
                    d_win_prev, h_wp.data(),
                    static_cast<size_t>(m) * ds41::kSwaWindow * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
            }

            // Emit full ground-truth 528 B MXFP8 KV rows [0..m) via real production kernel!
            const size_t kv_raw_n = static_cast<size_t>(m) * ds41::kHeadDim;
            fill_bf16_det_kernel<<<static_cast<unsigned int>((kv_raw_n + 255u) / 256u), 256, 0, stream>>>(
                d_kv_raw, kv_raw_n, static_cast<uint32_t>(500u + ci * 13u + half * 3u), 0.40f);
            CHECK_CUDA(cudaMemsetAsync(d_full_kv, kPoisonByte, static_cast<size_t>(plan.m_pad) * kKvWinMxfp8RowBytes, stream));
            rt_kv_win_norm_rope_mxfp8_emit_kernel<<<m, 256, 0, stream>>>(
                d_kv_raw, d_kv_norm, ds41::pack::DTYPE_BF16, d_pos, d_freqs,
                d_full_kv, nullptr, m, 1e-6f);
            CHECK_CUDA(cudaGetLastError());

            // Simulate the 4-rank boundary-only AllGather into d_cand_kv_buf + plan.scratch_off!
            // Each rank r contributes ONLY its last 128 valid rows [rank_tail0[r], rank_tail0[r] + 128).
            uint8_t* d_rx_bnd = d_cand_kv_buf + plan.scratch_off;
            for (int r = 0; r < 4; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(
                    d_rx_bnd + static_cast<size_t>(r) * plan.quarter_bytes,
                    d_full_kv + static_cast<size_t>(plan.rank_tail0[r]) * kKvWinMxfp8RowBytes,
                    plan.quarter_bytes, cudaMemcpyDeviceToDevice, stream));
            }

            // Verify ALL 4 ranks on this microbatch!
            for (int r = 0; r < 4; ++r) {
                const int a = plan.rank_row0[r];
                const int m_sp = plan.rank_valid[r];

                // Build deterministic CSA2 top-k for this rank's queries.
                if (tc.ratio > 0) {
                    const int max_c = std::min(kTotalPages * 64, std::max(1, (p0 + m) / tc.ratio));
                    for (int q = 0; q < m_sp; ++q) {
                        const int pos = p0 + a + q;
                        const int c_len = std::min(max_c, (pos + 1) / tc.ratio);
                        const int tk = std::min(ds41::kIndexTopK, c_len);
                        h_tkn[q] = tk;
                        for (int k = 0; k < tk; ++k) {
                            const int cidx = (q * 13 + k * 29) % std::max(1, c_len);
                            h_topk[static_cast<size_t>(q) * ds41::kIndexTopK + k] = cidx;
                            h_phys[static_cast<size_t>(q) * ds41::kIndexTopK + k] =
                                (h_pt_copy[cidx >> 6] << 6) + (cidx & 63);
                        }
                    }
                    CHECK_CUDA(cudaMemcpyAsync(d_topk, h_topk.data(), static_cast<size_t>(m_sp) * ds41::kIndexTopK * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_phys, h_phys.data(), static_cast<size_t>(m_sp) * ds41::kIndexTopK * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_tkn,  h_tkn.data(),  static_cast<size_t>(m_sp) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }

                // 1. POISON EVERY ROW in candidate KV view [0..m_pad) with 0x7F!
                CHECK_CUDA(cudaMemsetAsync(d_cand_kv_buf, kPoisonByte, plan.kv_view_bytes, stream));
                // 2. Copy ONLY rank r's own local rows [a, a + m_sp).
                CHECK_CUDA(cudaMemcpyAsync(
                    d_cand_kv_buf + static_cast<size_t>(a) * kKvWinMxfp8RowBytes,
                    d_full_kv     + static_cast<size_t>(a) * kKvWinMxfp8RowBytes,
                    static_cast<size_t>(m_sp) * kKvWinMxfp8RowBytes,
                    cudaMemcpyDeviceToDevice, stream));
                // 3. Scatter ONLY preceding rank's 128-row boundary (r>0) and rank 3's final 128 rows (r<3)!
                CHECK_CUDA(launch_swa_boundary_scatter_mxfp8(
                    d_rx_bnd, d_cand_kv_buf, r, m, plan.m_sp_stride, stream));

                // 4. Assert EVERY omitted row in [0..m_pad) is STILL 100% poisoned with 0x7F!
                const unsigned long long leaked = check_omitted_poison(d_cand_kv_buf, r, m, plan.m_sp_stride, d_cnt, stream);
                REQ(leaked == 0ULL, "scatter must never overwrite omitted rows");

                // 5. Optional prepare_swa_bf16 path (`DS41_CQSP64_SWA_BF16_REUSE=1`): poison BF16 scratch with NaN first!
                const __nv_bfloat16* swa_bf16_ref_ptr  = nullptr;
                const __nv_bfloat16* swa_bf16_cand_ptr = nullptr;
                if (tc.use_bf16_swa) {
                    const size_t bf_n = static_cast<size_t>(plan.m_pad) * ds41::kHeadDim;
                    fill_u16_const_kernel<<<static_cast<unsigned int>((bf_n + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<uint16_t*>(d_swa_bf16_ref), bf_n, kBf16Nan);
                    fill_u16_const_kernel<<<static_cast<unsigned int>((bf_n + 255u) / 256u), 256, 0, stream>>>(
                        reinterpret_cast<uint16_t*>(d_swa_bf16_cand), bf_n, kBf16Nan);
                    prepare_swa_bf16(d_full_kv,     d_swa_bf16_ref,  a, m_sp, stream);
                    prepare_swa_bf16(d_cand_kv_buf, d_swa_bf16_cand, a, m_sp, stream);
                    swa_bf16_ref_ptr  = d_swa_bf16_ref;
                    swa_bf16_cand_ptr = d_swa_bf16_cand;
                }

                // 6. Run FlashAttention (REF on full_kv vs CAND on poisoned boundary-only kv)!
                const int inline_p0 = tc.explicit_wp ? -1 : p0;
                const int32_t* wp_sp = tc.explicit_wp ? (d_win_prev + static_cast<size_t>(a) * ds41::kSwaWindow) : nullptr;
                const int src_arg = (tc.ratio > 0) ? kSrcIdx : -1;
                const uint8_t* fp4_arg = (tc.ratio > 0) ? d_comp_fp4 : nullptr;
                const int32_t* phys_arg = (tc.ratio > 0) ? d_phys : nullptr;

                CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
                    d_Q, d_full_kv, nullptr, d_ring_ref[r], wp_sp,
                    fp4_arg, d_pt, d_topk, d_tkn,
                    d_slots + a, d_pos + a,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs,
                    d_Obf_ref, d_Of_ref, d_Os_ref, softmax_scale,
                    m_sp, kLayerId, kNumLayers, src_arg, tc.ratio, kMaxPages,
                    stream, 0, inline_p0, phys_arg, tc.qtiled_mode, swa_bf16_ref_ptr));

                CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
                    d_Q, d_cand_kv_buf, nullptr, d_ring_cand[r], wp_sp,
                    fp4_arg, d_pt, d_topk, d_tkn,
                    d_slots + a, d_pos + a,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs,
                    d_Obf_cand, d_Of_cand, d_Os_cand, softmax_scale,
                    m_sp, kLayerId, kNumLayers, src_arg, tc.ratio, kMaxPages,
                    stream, 0, inline_p0, phys_arg, tc.qtiled_mode, swa_bf16_cand_ptr));

                // 7. Commit SWA ring from BOTH ref and cand (MUST feed Microbatch B on next iteration!)
                rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, ds41::kSwaWindow), 32, 0, stream>>>(
                    d_full_kv, d_slots, d_pos, d_ring_ref[r], m, kLayerId, kNumLayers);
                rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, ds41::kSwaWindow), 32, 0, stream>>>(
                    d_cand_kv_buf, d_slots, d_pos, d_ring_cand[r], m, kLayerId, kNumLayers);
                CHECK_CUDA(cudaGetLastError());

                // 8. Assert EXACT 0 bit differences across ALL outputs AND committed win_ring!
                const unsigned long long d_fp8 = count_diffs(d_Of_ref, d_Of_cand, static_cast<size_t>(m_sp) * kCqsp64OFlatAllDim, d_cnt, stream);
                const unsigned long long d_sc  = count_diffs(d_Os_ref, d_Os_cand, static_cast<size_t>(m_sp) * (kCqsp64OFlatAllDim / 32), d_cnt, stream);
                const unsigned long long d_bf  = count_diffs(d_Obf_ref, d_Obf_cand, static_cast<size_t>(m_sp) * kCqsp64OFlatAllDim * sizeof(__nv_bfloat16), d_cnt, stream);
                const unsigned long long d_rng = count_diffs(d_ring_ref[r], d_ring_cand[r], ring_bytes, d_cnt, stream);

                if (d_fp8 || d_sc || d_bf || d_rng) {
                    std::fprintf(stderr,
                        "[FAIL] case=%s half=%d rank=%d: diffs fp8=%llu sc=%llu bf16=%llu ring=%llu\n",
                        tc.name, half, r, d_fp8, d_sc, d_bf, d_rng);
                    std::exit(1);
                }
            }
            // Cross-rank ring equality check after each half!
            for (int r = 1; r < 4; ++r) {
                const unsigned long long d_xr = count_diffs(d_ring_cand[0], d_ring_cand[r], ring_bytes, d_cnt, stream);
                REQ(d_xr == 0ULL, "all 4 ranks must commit bit-identical win_ring");
            }
        }
        std::printf("[PASS 0-ULP POISON] %-36s (A=%4d -> B=%4d, p0=%6d): 0 bit diffs (fp8/sc/bf16/ring, 4 ranks)\n",
                    tc.name, tc.ma, tc.mb, tc.p0);
    }

    // ========================================================================
    // Negative meta-falsifier: poison ONE required boundary row and verify
    // that the detector MUST catch non-zero diffs in attention AND ring commit!
    // ========================================================================
    {
        const int m = 8192, p0 = 16384;
        const auto plan = swa::plan_microbatch(true, true, true, 4, m, kQkvCapB);
        for (int i = 0; i < m; ++i) { h_slots[i] = 0; h_pos[i] = p0 + i; }
        CHECK_CUDA(cudaMemcpyAsync(d_slots, h_slots.data(), static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_pos,   h_pos.data(),   static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const size_t kv_raw_n = static_cast<size_t>(m) * ds41::kHeadDim;
        fill_bf16_det_kernel<<<static_cast<unsigned int>((kv_raw_n + 255u) / 256u), 256, 0, stream>>>(d_kv_raw, kv_raw_n, 999u, 0.40f);
        rt_kv_win_norm_rope_mxfp8_emit_kernel<<<m, 256, 0, stream>>>(
            d_kv_raw, d_kv_norm, ds41::pack::DTYPE_BF16, d_pos, d_freqs, d_full_kv, nullptr, m, 1e-6f);

        // (a) Poison row a_1 - 1 = 2047 on rank 1 -> attention MUST detect non-zero diffs!
        CHECK_CUDA(cudaMemcpyAsync(d_cand_kv_buf, d_full_kv, plan.kv_view_bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_cand_kv_buf + static_cast<size_t>(plan.rank_row0[1] - 1) * kKvWinMxfp8RowBytes,
                                   kPoisonByte, kKvWinMxfp8RowBytes, stream));
        const int a1 = plan.rank_row0[1], m1 = plan.rank_valid[1];
        CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
            d_Q, d_full_kv, nullptr, d_ring_ref[1], nullptr, nullptr, d_pt, d_topk, d_tkn,
            d_slots + a1, d_pos + a1, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            d_Obf_ref, d_Of_ref, d_Os_ref, softmax_scale,
            m1, kLayerId, kNumLayers, -1, 0, kMaxPages, stream, 0, p0, nullptr, 1, nullptr));
        CHECK_CUDA(launch_prefill_csa2_flash_attn_cqsp64(
            d_Q, d_cand_kv_buf, nullptr, d_ring_ref[1], nullptr, nullptr, d_pt, d_topk, d_tkn,
            d_slots + a1, d_pos + a1, d_sink, ds41::pack::DTYPE_F32, d_freqs,
            d_Obf_cand, d_Of_cand, d_Os_cand, softmax_scale,
            m1, kLayerId, kNumLayers, -1, 0, kMaxPages, stream, 0, p0, nullptr, 1, nullptr));
        const unsigned long long attn_catch = count_diffs(
            d_Obf_ref, d_Obf_cand, static_cast<size_t>(m1) * kCqsp64OFlatAllDim * sizeof(__nv_bfloat16), d_cnt, stream);
        REQ(attn_catch > 0ULL, "meta-falsifier: poisoning boundary row a_1-1 MUST change rank 1 attention output!");

        // (b) Poison row m - 1 = 8191 on rank 0 -> ring commit MUST detect non-zero diffs!
        CHECK_CUDA(cudaMemcpyAsync(d_cand_kv_buf, d_full_kv, plan.kv_view_bytes, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_cand_kv_buf + static_cast<size_t>(m - 1) * kKvWinMxfp8RowBytes,
                                   kPoisonByte, kKvWinMxfp8RowBytes, stream));
        rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, ds41::kSwaWindow), 32, 0, stream>>>(
            d_full_kv, d_slots, d_pos, d_ring_ref[0], m, kLayerId, kNumLayers);
        rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel<<<dim3(1, ds41::kSwaWindow), 32, 0, stream>>>(
            d_cand_kv_buf, d_slots, d_pos, d_ring_cand[0], m, kLayerId, kNumLayers);
        const unsigned long long ring_catch = count_diffs(d_ring_ref[0], d_ring_cand[0], ring_bytes, d_cnt, stream);
        REQ(ring_catch > 0ULL, "meta-falsifier: poisoning tail row m-1 MUST change committed win_ring!");
        std::printf("[PASS META-FALSIFIER] Caught injected boundary faults (attn_diffs=%llu, ring_diffs=%llu)\n",
                    attn_catch, ring_catch);
    }

    // ========================================================================
    // Cold-L2 Microbenchmark (64 MiB flush): Scatter overhead & DRAM staging
    // ========================================================================
    {
        L2Flusher fl;
        const int m = 8192;
        const auto plan = swa::plan_microbatch(true, true, true, 4, m, kQkvCapB);
        uint8_t* d_rx_bnd = d_cand_kv_buf + plan.scratch_off;

        const double scatter_r0_us = bench_cold_l2_us(fl, stream, [&] {
            CHECK_CUDA(launch_swa_boundary_scatter_mxfp8(d_rx_bnd, d_cand_kv_buf, 0, m, plan.m_sp_stride, stream));
        });
        const double scatter_r1_us = bench_cold_l2_us(fl, stream, [&] {
            CHECK_CUDA(launch_swa_boundary_scatter_mxfp8(d_rx_bnd, d_cand_kv_buf, 1, m, plan.m_sp_stride, stream));
        });
        const double scatter_r3_us = bench_cold_l2_us(fl, stream, [&] {
            CHECK_CUDA(launch_swa_boundary_scatter_mxfp8(d_rx_bnd, d_cand_kv_buf, 3, m, plan.m_sp_stride, stream));
        });

        // Compare cold-L2 local staging copy of 3 peer quarters (3 * 1,081,344 B vs 4 * 67,584 B + scatter)
        const size_t full_3peers_u4 = (3u * plan.full_ag_bytes) / 16u;
        const size_t bnd_4ranks_u4  = swa::kBoundaryAllBytes / 16u;
        const double full_stage_us = bench_cold_l2_us(fl, stream, [&] {
            copy_u4_bulk_kernel<<<48, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(d_full_kv),
                reinterpret_cast<uint4*>(d_cand_kv_buf), full_3peers_u4);
        });
        const double bnd_stage_and_scatter_us = bench_cold_l2_us(fl, stream, [&] {
            copy_u4_bulk_kernel<<<48, 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(d_full_kv),
                reinterpret_cast<uint4*>(d_rx_bnd), bnd_4ranks_u4);
            CHECK_CUDA(launch_swa_boundary_scatter_mxfp8(d_rx_bnd, d_cand_kv_buf, 1, m, plan.m_sp_stride, stream));
        });

        const double wire_red_pct = 100.0 * (1.0 - static_cast<double>(plan.quarter_bytes) / static_cast<double>(plan.full_ag_bytes));
        std::printf("[TIMING Cold-L2 M_half=8192] wire_per_rank: %zu B -> %zu B (-%.2f%%)\n",
                    plan.full_ag_bytes, plan.quarter_bytes, wire_red_pct);
        std::printf("[TIMING Cold-L2 M_half=8192] scatter_us: R0=%.2f us, R1/R2=%.2f us, R3=%.2f us\n",
                    scatter_r0_us, scatter_r1_us, scatter_r3_us);
        std::printf("[TIMING Cold-L2 M_half=8192] local_unpack_proxy: full_3peers(3.24MB)=%.2f us vs bnd_4ranks+scatter(405KB)=%.2f us (%.2fx)\n",
                    full_stage_us, bnd_stage_and_scatter_us, full_stage_us / std::max(0.01, bnd_stage_and_scatter_us));
    }

    // Cleanup
    cudaFree(d_Q); cudaFree(d_kv_raw); cudaFree(d_kv_norm);
    cudaFree(d_swa_bf16_ref); cudaFree(d_swa_bf16_cand);
    for (int r = 0; r < 4; ++r) { cudaFree(d_ring_ref[r]); cudaFree(d_ring_cand[r]); }
    cudaFree(d_full_kv); cudaFree(d_cand_kv_buf); cudaFree(d_comp_fp4);
    cudaFree(d_pt); cudaFree(d_topk); cudaFree(d_phys); cudaFree(d_tkn);
    cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_win_prev);
    cudaFree(d_sink); cudaFree(d_freqs);
    cudaFree(d_Of_ref); cudaFree(d_Os_ref); cudaFree(d_Of_cand); cudaFree(d_Os_cand);
    cudaFree(d_Obf_ref); cudaFree(d_Obf_cand); cudaFree(d_cnt);
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    run_poison_falsifier(stream);
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("[PASS] test_w4_swa_boundary_gpu: ALL poison-omitted-rows 0-ULP checks & Cold-L2 timings passed.\n");
    return 0;
}
