// ============================================================================
// tests/test_p16i_tma_gemm_gpu.cu — Pass 16I Blackwell sm_121a (GB10)
//   Production Wired Cold-L2 Silicon Benchmark & Strict 0-ULP Verifier
//   Tests `allow_tma=false` (baseline) vs `allow_tma=true` (Pass 16I TMA)
//   across ALL 5 prefill dense GEMMs + tail-M OOB + w_row_off != 0!
// ============================================================================

#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call) do {                                            \
    cudaError_t _e = (call);                                             \
    if (_e != cudaSuccess) {                                             \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(_e));                                 \
        std::exit(1);                                                    \
    }                                                                    \
} while (0)

static unsigned long long g_total_diffs = 0;

__global__ void fill_det_fp8_kernel(uint8_t* dst, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 2654435761u + seed * 1013904223u);
    uint8_t b = static_cast<uint8_t>((x >> 24) ^ (x >> 13));
    if ((b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
    uint8_t sign = b & 0x80u;
    uint8_t exp  = ((b >> 3) & 0x0Fu);
    if (exp > 10u) exp = (exp % 10u);
    uint8_t mant = b & 0x07u;
    dst[i] = static_cast<uint8_t>(sign | (exp << 3) | mant);
}

__global__ void fill_det_ue8m0_kernel(uint8_t* dst, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i * 1664525u + seed * 2246822519u);
    dst[i] = static_cast<uint8_t>(124u + ((x >> 20) % 6u));
}

__global__ void fill_l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t salt) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) buf[i] = make_uint4(salt, salt + 1u, salt + 2u, salt + 3u);
}

__global__ void count_u16_diffs_kernel(const uint16_t* a, const uint16_t* b, size_t n, unsigned long long* diffs) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local = 0;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) if (a[i] != b[i]) ++local;
    if (local) atomicAdd(diffs, local);
}

__global__ void count_u32_diffs_kernel(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* diffs) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local = 0;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) if (a[i] != b[i]) ++local;
    if (local) atomicAdd(diffs, local);
}

__global__ void count_u8_diffs_kernel(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* diffs) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long local = 0;
    for (; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) if (a[i] != b[i]) ++local;
    if (local) atomicAdd(diffs, local);
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t salt = 1;
    L2Flusher(size_t bytes = 64ull * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CHECK_CUDA(cudaMalloc(&d_buf, bytes));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t stream = nullptr) {
        ++salt;
        fill_l2_flush_kernel<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_buf, n_u4, salt);
    }
};

template <typename Fn>
double bench_cold_l2_ms(L2Flusher& flusher, Fn&& fn, int warmup = 2, int iters = 10) {
    for (int i = 0; i < warmup; ++i) { flusher.flush(); fn(); }
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CHECK_CUDA(cudaEventRecord(ev0));
        fn();
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        total_ms += static_cast<double>(ms);
    }
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    return total_ms / static_cast<double>(iters);
}

unsigned long long check_u16_diffs(const void* a, const void* b, size_t n) {
    unsigned long long* d_cnt; CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(unsigned long long)));
    count_u16_diffs_kernel<<<256, 256>>>(static_cast<const uint16_t*>(a), static_cast<const uint16_t*>(b), n, d_cnt);
    unsigned long long h = 0; CHECK_CUDA(cudaMemcpy(&h, d_cnt, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d_cnt); g_total_diffs += h; return h;
}
unsigned long long check_u32_diffs(const void* a, const void* b, size_t n) {
    unsigned long long* d_cnt; CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(unsigned long long)));
    count_u32_diffs_kernel<<<256, 256>>>(static_cast<const uint32_t*>(a), static_cast<const uint32_t*>(b), n, d_cnt);
    unsigned long long h = 0; CHECK_CUDA(cudaMemcpy(&h, d_cnt, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d_cnt); g_total_diffs += h; return h;
}
unsigned long long check_u8_diffs(const void* a, const void* b, size_t n) {
    unsigned long long* d_cnt; CHECK_CUDA(cudaMalloc(&d_cnt, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_cnt, 0, sizeof(unsigned long long)));
    count_u8_diffs_kernel<<<256, 256>>>(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), n, d_cnt);
    unsigned long long h = 0; CHECK_CUDA(cudaMemcpy(&h, d_cnt, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d_cnt); g_total_diffs += h; return h;
}
void fill_fp8(uint8_t* p, size_t n, uint32_t seed) { fill_det_fp8_kernel<<<(n + 255) / 256, 256>>>(p, n, seed); }
void fill_sc(uint8_t* p, size_t n, uint32_t seed)  { fill_det_ue8m0_kernel<<<(n + 255) / 256, 256>>>(p, n, seed); }

static void print_row(const char* name, double base_ms, double tma_ms, double flops, unsigned long long diffs) {
    double base_tf = (flops / (base_ms * 1e-3)) * 1e-12;
    double tma_tf  = (flops / (tma_ms  * 1e-3)) * 1e-12;
    double b20 = base_ms * 20.0, t20 = tma_ms * 20.0;
    printf("  %-34s | %6.2f -> %6.2f ms/20L | %5.1f -> %5.1f TF | %+6.2f ms/20L (%4.2fx) | diffs=%llu\n",
           name, b20, t20, base_tf, tma_tf, t20 - b20, base_ms / tma_ms, diffs);
}

void test_wq_b(L2Flusher& flusher, int M, int N, int w_row_off, bool bench, const char* label) {
    constexpr int K = 1280;
    const int W_rows = w_row_off + N;
    uint8_t *dA, *dAs, *dW, *dWs; __nv_bfloat16 *dRef, *dOut; int32_t* dPos; float* dFreq;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW, static_cast<size_t>(W_rows) * K));
    CHECK_CUDA(cudaMalloc(&dWs, static_cast<size_t>(W_rows / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dOut, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dPos, static_cast<size_t>(M) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&dFreq, 32 * sizeof(float)));

    fill_fp8(dA, static_cast<size_t>(M) * K, 11); fill_sc(dAs, static_cast<size_t>(M) * (K / 32), 12);
    fill_fp8(dW, static_cast<size_t>(W_rows) * K, 13); fill_sc(dWs, static_cast<size_t>(W_rows / 32) * (K / 32), 14);
    std::vector<int32_t> hPos(M); for (int i = 0; i < M; ++i) hPos[i] = i;
    std::vector<float> hFreq(32); for (int i = 0; i < 32; ++i) hFreq[i] = powf(10000.0f, -2.0f * i / 64.0f);
    CHECK_CUDA(cudaMemcpy(dPos, hPos.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dFreq, hFreq.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(dRef, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(dOut, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto run_base = [&]() {
        ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(dA, dAs, dW, dWs, dRef, dPos, dFreq, M, N, K, w_row_off, nullptr, /*allow_tma=*/false);
    };
    auto run_tma = [&]() {
        ds41::prefill_attn_opt::launch_prefill_wq_b_rope_fused(dA, dAs, dW, dWs, dOut, dPos, dFreq, M, N, K, w_row_off, nullptr, /*allow_tma=*/true);
    };
    run_base(); run_tma(); CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long diffs = check_u16_diffs(dRef, dOut, static_cast<size_t>(M) * N);
    if (bench) {
        double b_ms = bench_cold_l2_ms(flusher, run_base);
        double t_ms = bench_cold_l2_ms(flusher, run_tma);
        print_row(label, b_ms, t_ms, 2.0 * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    cudaFree(dA); cudaFree(dAs); cudaFree(dW); cudaFree(dWs);
    cudaFree(dRef); cudaFree(dOut); cudaFree(dPos); cudaFree(dFreq);
}

void test_wo_a(L2Flusher& flusher, int M, bool bench, const char* label) {
    constexpr int G = 8, N = 1024, K = 4096, A_STRIDE = G * K, C_STRIDE = G * N;
    uint8_t *dA, *dAs, *dW, *dWs, *dRefFp8, *dRefSc, *dOutFp8, *dOutSc;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * A_STRIDE));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (A_STRIDE / 32)));
    CHECK_CUDA(cudaMalloc(&dW, static_cast<size_t>(G * N) * K));
    CHECK_CUDA(cudaMalloc(&dWs, static_cast<size_t>((G * N) / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dRefFp8, static_cast<size_t>(M) * C_STRIDE));
    CHECK_CUDA(cudaMalloc(&dRefSc, static_cast<size_t>(M) * (C_STRIDE / 32)));
    CHECK_CUDA(cudaMalloc(&dOutFp8, static_cast<size_t>(M) * C_STRIDE));
    CHECK_CUDA(cudaMalloc(&dOutSc, static_cast<size_t>(M) * (C_STRIDE / 32)));

    fill_fp8(dA, static_cast<size_t>(M) * A_STRIDE, 21); fill_sc(dAs, static_cast<size_t>(M) * (A_STRIDE / 32), 22);
    fill_fp8(dW, static_cast<size_t>(G * N) * K, 23);    fill_sc(dWs, static_cast<size_t>((G * N) / 32) * (K / 32), 24);
    CHECK_CUDA(cudaMemset(dOutFp8, 0, static_cast<size_t>(M) * C_STRIDE));
    CHECK_CUDA(cudaMemset(dOutSc, 0, static_cast<size_t>(M) * (C_STRIDE / 32)));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto run_base = [&]() {
        ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
            dA, dAs, dW, dWs, dRefFp8, dRefSc, M, N, K, G, A_STRIDE, K, C_STRIDE, N, 0, N, nullptr, false, /*allow_tma=*/false);
    };
    auto run_tma = [&]() {
        ds41::prefill_attn_opt::launch_prefill_wo_a_quant(
            dA, dAs, dW, dWs, dOutFp8, dOutSc, M, N, K, G, A_STRIDE, K, C_STRIDE, N, 0, N, nullptr, false, /*allow_tma=*/true);
    };
    run_base(); run_tma(); CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long diffs = check_u8_diffs(dRefFp8, dOutFp8, static_cast<size_t>(M) * C_STRIDE)
                             + check_u8_diffs(dRefSc, dOutSc, static_cast<size_t>(M) * (C_STRIDE / 32));
    if (bench) {
        double b_ms = bench_cold_l2_ms(flusher, run_base);
        double t_ms = bench_cold_l2_ms(flusher, run_tma);
        print_row(label, b_ms, t_ms, 2.0 * G * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    cudaFree(dA); cudaFree(dAs); cudaFree(dW); cudaFree(dWs);
    cudaFree(dRefFp8); cudaFree(dRefSc); cudaFree(dOutFp8); cudaFree(dOutSc);
}

void test_wo_b(L2Flusher& flusher, int M, bool use_scratch, bool bench, const char* label) {
    constexpr int N = 5120, K_SLICE = 2048, K = 4 * K_SLICE;
    uint8_t *dA, *dAs, *dW, *dWs; __nv_bfloat16 *dRef, *dOut; float* dScratch = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&dWs, static_cast<size_t>(N / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dOut, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    if (use_scratch) CHECK_CUDA(cudaMalloc(&dScratch, ds41::prefill_wob_canon4::kPersistScratchBytes));

    fill_fp8(dA, static_cast<size_t>(M) * K, 31); fill_sc(dAs, static_cast<size_t>(M) * (K / 32), 32);
    fill_fp8(dW, static_cast<size_t>(N) * K, 33); fill_sc(dWs, static_cast<size_t>(N / 32) * (K / 32), 34);
    CHECK_CUDA(cudaMemset(dOut, 0, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto run_base = [&]() {
        ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
            dA, dAs, dW, dWs, dRef, M, N, K_SLICE, dScratch, nullptr, ds41::prefill_wob_canon4::TileVariant::Auto, /*allow_tma=*/false);
    };
    auto run_tma = [&]() {
        ds41::prefill_wob_canon4::launch_prefill_wob_canon4_contig(
            dA, dAs, dW, dWs, dOut, M, N, K_SLICE, dScratch, nullptr, ds41::prefill_wob_canon4::TileVariant::Auto, /*allow_tma=*/true);
    };
    run_base(); run_tma(); CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long diffs = check_u16_diffs(dRef, dOut, static_cast<size_t>(M) * N);
    if (bench) {
        double b_ms = bench_cold_l2_ms(flusher, run_base);
        double t_ms = bench_cold_l2_ms(flusher, run_tma);
        print_row(label, b_ms, t_ms, 2.0 * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    cudaFree(dA); cudaFree(dAs); cudaFree(dW); cudaFree(dWs);
    cudaFree(dRef); cudaFree(dOut); if (dScratch) cudaFree(dScratch);
}

void test_shared_w1w3(L2Flusher& flusher, int M, int N, bool bench, const char* label) {
    constexpr int K = 5120;
    uint8_t *dA, *dAs, *dW1, *dW1s, *dW3, *dW3s, *dRefFp8, *dRefSc, *dOutFp8, *dOutSc;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW1, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&dW1s, static_cast<size_t>(N / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW3, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&dW3s, static_cast<size_t>(N / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dRefFp8, static_cast<size_t>(M) * N));
    CHECK_CUDA(cudaMalloc(&dRefSc, static_cast<size_t>(M) * (N / 32)));
    CHECK_CUDA(cudaMalloc(&dOutFp8, static_cast<size_t>(M) * N));
    CHECK_CUDA(cudaMalloc(&dOutSc, static_cast<size_t>(M) * (N / 32)));

    fill_fp8(dA, static_cast<size_t>(M) * K, 41); fill_sc(dAs, static_cast<size_t>(M) * (K / 32), 42);
    fill_fp8(dW1, static_cast<size_t>(N) * K, 43); fill_sc(dW1s, static_cast<size_t>(N / 32) * (K / 32), 44);
    fill_fp8(dW3, static_cast<size_t>(N) * K, 45); fill_sc(dW3s, static_cast<size_t>(N / 32) * (K / 32), 46);
    CHECK_CUDA(cudaMemset(dOutFp8, 0, static_cast<size_t>(M) * N));
    CHECK_CUDA(cudaMemset(dOutSc, 0, static_cast<size_t>(M) * (N / 32)));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto run_base = [&]() {
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            dA, dAs, dW1, dW1s, dW3, dW3s, dRefFp8, dRefSc, M, N, K, nullptr, /*allow_tma=*/false);
    };
    auto run_tma = [&]() {
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            dA, dAs, dW1, dW1s, dW3, dW3s, dOutFp8, dOutSc, M, N, K, nullptr, /*allow_tma=*/true);
    };
    run_base(); run_tma(); CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long diffs = check_u8_diffs(dRefFp8, dOutFp8, static_cast<size_t>(M) * N)
                             + check_u8_diffs(dRefSc, dOutSc, static_cast<size_t>(M) * (N / 32));
    if (bench) {
        double b_ms = bench_cold_l2_ms(flusher, run_base);
        double t_ms = bench_cold_l2_ms(flusher, run_tma);
        print_row(label, b_ms, t_ms, 4.0 * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    cudaFree(dA); cudaFree(dAs); cudaFree(dW1); cudaFree(dW1s); cudaFree(dW3); cudaFree(dW3s);
    cudaFree(dRefFp8); cudaFree(dRefSc); cudaFree(dOutFp8); cudaFree(dOutSc);
}

void test_shared_w2(L2Flusher& flusher, int M, int K, bool bench, const char* label) {
    constexpr int N = 5120;
    uint8_t *dA, *dAs, *dW, *dWs; float *dRef, *dOut;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&dWs, static_cast<size_t>(N / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dOut, static_cast<size_t>(M) * N * sizeof(float)));

    fill_fp8(dA, static_cast<size_t>(M) * K, 51); fill_sc(dAs, static_cast<size_t>(M) * (K / 32), 52);
    fill_fp8(dW, static_cast<size_t>(N) * K, 53); fill_sc(dWs, static_cast<size_t>(N / 32) * (K / 32), 54);
    CHECK_CUDA(cudaMemset(dOut, 0, static_cast<size_t>(M) * N * sizeof(float)));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto run_base = [&]() {
        ds41::prefill_attn_opt::launch_prefill_mxfp8_128x128(
            dA, dAs, dW, dWs, dRef, false, M, N, K, 0, 0, K, K, N, false, nullptr, /*allow_tma=*/false);
    };
    auto run_tma = [&]() {
        ds41::prefill_attn_opt::launch_prefill_mxfp8_128x128(
            dA, dAs, dW, dWs, dOut, false, M, N, K, 0, 0, K, K, N, false, nullptr, /*allow_tma=*/true);
    };
    run_base(); run_tma(); CHECK_CUDA(cudaDeviceSynchronize());
    unsigned long long diffs = check_u32_diffs(dRef, dOut, static_cast<size_t>(M) * N);
    if (bench) {
        double b_ms = bench_cold_l2_ms(flusher, run_base);
        double t_ms = bench_cold_l2_ms(flusher, run_tma);
        print_row(label, b_ms, t_ms, 2.0 * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    cudaFree(dA); cudaFree(dAs); cudaFree(dW); cudaFree(dWs);
    cudaFree(dRef); cudaFree(dOut);
}

__global__ void round_bf16_kernel(const float* in, __nv_bfloat16* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

// wo_b of one rank: BF16 output against the rounded FP32 output.
void test_wo_b_bf16(L2Flusher& flusher, int M, bool bench, const char* label) {
    constexpr int N = 5120, K = 8192;
    const size_t n = static_cast<size_t>(M) * N;
    uint8_t *dA, *dAs, *dW, *dWs; float* dF32; __nv_bfloat16 *dRef, *dOut;
    CHECK_CUDA(cudaMalloc(&dA, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&dAs, static_cast<size_t>(M) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dW, static_cast<size_t>(N) * K));
    CHECK_CUDA(cudaMalloc(&dWs, static_cast<size_t>(N / 32) * (K / 32)));
    CHECK_CUDA(cudaMalloc(&dF32, n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dRef, n * 2)); CHECK_CUDA(cudaMalloc(&dOut, n * 2));
    fill_fp8(dA, static_cast<size_t>(M) * K, 61); fill_sc(dAs, static_cast<size_t>(M) * (K / 32), 62);
    fill_fp8(dW, static_cast<size_t>(N) * K, 63); fill_sc(dWs, static_cast<size_t>(N / 32) * (K / 32), 64);
    CHECK_CUDA(cudaMemset(dF32, 0x55, n * sizeof(float))); CHECK_CUDA(cudaMemset(dOut, 0x33, n * 2));
    const auto run = [&](void* out, bool bf16) {
        if (!ds41::prefill_tma::try_launch_dense_fp32_tma(dA, dAs, dW, dWs, out, M, N, K, 0, 0, K, K, N, false, nullptr, -999, bf16)) {
            printf("  %s: the shape was refused\n", label);
            ++g_total_diffs;
        }
    };
    run(dF32, false); run(dOut, true);
    round_bf16_kernel<<<(n + 255) / 256, 256>>>(dF32, dRef, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    const unsigned long long diffs = check_u16_diffs(dRef, dOut, n);
    if (bench) {
        const double b_ms = bench_cold_l2_ms(flusher, [&] { run(dF32, false); });
        const double t_ms = bench_cold_l2_ms(flusher, [&] { run(dOut, true); });
        print_row(label, b_ms, t_ms, 2.0 * M * N * K, diffs);
    } else {
        printf("  [PARITY] %-36s diffs=%llu\n", label, diffs);
    }
    for (void* p : {(void*)dA, (void*)dAs, (void*)dW, (void*)dWs, (void*)dF32, (void*)dRef, (void*)dOut}) cudaFree(p);
}

int main() {
    cudaDeviceProp p{};
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    ds41::prefill_tma::init_prefill_tma_kernel_attributes();

    printf("=== Pass 16I Blackwell sm_121a Wired Production TMA Verification & Cold-L2 Benchmark ===\n");
    printf("GPU: %s (CC %d.%d, %d SMs, %d KiB L2, DS41_PREFILL_TMA=%d)\n\n",
           p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1024,
           ds41::prefill_tma::env_prefill_tma_mode());

    L2Flusher flusher(64ull * 1024 * 1024);

    printf("--- Cold-L2 Production Wired Speedups (20 Encoder Layers) ---\n");
    test_wq_b(flusher, 2048, 32768, 0, true, "wq_b+RoPE CQSP64 M=2048 N=32768");
    test_wq_b(flusher, 4096, 32768, 0, true, "wq_b+RoPE CQSP64 M=4096 N=32768");
    test_wq_b(flusher, 8192,  8192, 0, true, "wq_b+RoPE TP4    M=8192 N=8192");

    test_wo_a(flusher, 2048, true, "wo_a+quant 8x    M=2048 N=1024");
    test_wo_a(flusher, 4096, true, "wo_a+quant 8x    M=4096 N=1024");

    test_wo_b(flusher, 1024, true,  true, "wo_b canon4 6MiB M=1024 N=5120");
    test_wo_b(flusher, 2048, true,  true, "wo_b canon4 6MiB M=2048 N=5120");
    test_wo_b(flusher, 4096, true,  true, "wo_b canon4 6MiB M=4096 N=5120");
    test_wo_b(flusher, 4096, false, true, "wo_b canon4 0WS  M=4096 N=5120");

    test_shared_w1w3(flusher,  8192, 2304, true, "shared_w1w3      M=8192  N=2304");
    test_shared_w1w3(flusher,  8192, 2048, true, "shared_w1w3      M=8192  N=2048");
    test_shared_w1w3(flusher, 16384, 2048, true, "shared_w1w3      M=16384 N=2048");

    test_shared_w2(flusher,  8192, 2304, true, "shared_w2 FP32   M=8192  K=2304");
    test_shared_w2(flusher,  8192, 2048, true, "shared_w2 FP32   M=8192  K=2048");
    test_shared_w2(flusher, 16384, 2048, true, "shared_w2 FP32   M=16384 K=2048");

    test_wo_b_bf16(flusher, 16384, true, "wo_b FP32 -> BF16 M=16384");
    test_wo_b_bf16(flusher,  4096, true, "wo_b FP32 -> BF16 M=4096");

    printf("\n--- Edge-Case 0-ULP Parity (Non-Multiple-of-128 M Tail & w_row_off != 0) ---\n");
    test_wq_b(flusher, 517, 8192, 8192, false, "wq_b+RoPE M=517 N=8192 w_row_off=8192");
    test_wo_a(flusher, 517,             false, "wo_a+quant M=517 (OOB zero-fill)");
    test_wo_b(flusher, 517, true,       false, "wo_b canon4 6MiB M=517");
    test_wo_b(flusher, 517, false,      false, "wo_b canon4 0WS  M=517");
    test_shared_w1w3(flusher, 2053, 2048, false, "shared_w1w3 M=2053 N=2048");
    test_shared_w2(flusher, 1031, 2048,   false, "shared_w2 FP32 M=1031 K=2048");

    test_wo_b_bf16(flusher, 1031,         false, "wo_b FP32 -> BF16 M=1031");

    printf("\nTOTAL BIT DIFFS = %llu -> %s\n", g_total_diffs, g_total_diffs == 0 ? "PASS (0-ULP BIT-EXACT!)" : "FAIL!");
    return (g_total_diffs == 0) ? 0 : 1;
}
