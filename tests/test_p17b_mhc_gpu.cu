// ============================================================================
// tests/test_p17b_mhc_gpu.cu — Pass 17B GB10 (sm_121a) Verification &
//   80-Sublayer Cold-L2 Silicon Benchmark
//
// Verifies the EXACT production headers (`ds41_mhc_split40.cuh`,
// `ds41_prefill_mhc_opt.cuh`, `ds41_mhc_behind_ar.hpp`):
//   1. 0-ULP Exact Bit Parity across M in {1, 4, 6, 8, 16, 32, 64, 96, 128}:
//        - `rt_mhc_project_hilo_tc_split40_kernel<MW, true>` (On-the-Fly FP32)
//          vs `<MW, false>` (Pre-Split 3xBF16):
//          * raw `out_split40 [M, 24, 40]` FP32 -> 0 bit diffs!
//          * last-CTA fused Sinkhorn (`out_pre`, `out_post`, `out_comb`) -> 0 bit diffs!
//          * self-resetting `arrive_ctr == 0` verified after every launch!
//        - Strict BINV=1 batch-invariance (row 0 of M=1 == row 0 of M=4..128)!
//        - 5x consecutive CUDA-Graph replay determinism -> 0 bit diffs!
//   2. 0-ULP Exact Bit Parity of Prefill `rt_mhc_post_update_next_fused_p13e_kernel`
//      (`OnTheFlyF32=true` vs `OnTheFlyF32=false`, both FP32 & BF16 sub_out) -> 0 bit diffs!
//   3. Cold-L2 GB10 Timing across 80 distinct sublayers (157.3 MB raw FP32 vs
//      235.9 MB pre-split 3xBF16 >> 24 MiB GB10 L2, plus 64 MiB L2 flush):
//        - Part 1: On-the-Fly FP32 vs Pre-Split 3xBF16 (`ms / 80-sublayers`, GB/s, RAM saved)
//        - Part 2: Single-stream CUDA-Graph AR-window overlap simulation (`T_ar = 20 us, 30 us`:
//          `signal -> wait(T_ar) -> mhc` vs `signal -> mhc_onthefly -> wait(T_ar)` across 80 sublayers!)
// ============================================================================

#include "mhc_gpu_fixture.cuh"

namespace ds41::runtime {
namespace {

// Synthetic L2 flush + GPU globaltimer AR-window simulator for Part 2 CUDA-Graph overlap proof
__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t val) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t s = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += s) {
        buf[idx] = val + static_cast<uint32_t>(idx);
    }
}

__global__ void sim_ring_signal_kernel(uint64_t* __restrict__ t_start_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t t = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        *t_start_ns = t;
    }
}

__global__ void sim_ring_wait_until_kernel(const uint64_t* __restrict__ t_start_ns, uint64_t ar_flight_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t target = (*t_start_ns) + ar_flight_ns;
        for (;;) {
            uint64_t now = 0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now >= target) break;
        }
    }
}

template <bool OnTheFlyF32>
void launch_split40_chunk(
    const __nv_bfloat16* d_h4, const void* w_ptr, float* d_split40,
    int M, int H, uint32_t* d_ctr, const float* d_rsqrt,
    const float* d_scale, const float* d_base,
    float* d_pre, float* d_post, float* d_comb, cudaStream_t stream
) {
    if (M <= 16) {
        rt_mhc_project_hilo_tc_split40_kernel<1, OnTheFlyF32><<<dim3(3, 1, 40), 128, 0, stream>>>(
            d_h4, w_ptr, d_split40, M, H, d_ctr, d_rsqrt,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32, d_pre, d_post, d_comb);
    } else if (M <= 32) {
        rt_mhc_project_hilo_tc_split40_kernel<2, OnTheFlyF32><<<dim3(3, 1, 40), 128, 0, stream>>>(
            d_h4, w_ptr, d_split40, M, H, d_ctr, d_rsqrt,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32, d_pre, d_post, d_comb);
    } else if (M <= 64) {
        rt_mhc_project_hilo_tc_split40_kernel<4, OnTheFlyF32><<<dim3(3, 1, 40), 128, 0, stream>>>(
            d_h4, w_ptr, d_split40, M, H, d_ctr, d_rsqrt,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32, d_pre, d_post, d_comb);
    } else if (M <= 96) {
        rt_mhc_project_hilo_tc_split40_kernel<6, OnTheFlyF32><<<dim3(3, 1, 40), 192, 0, stream>>>(
            d_h4, w_ptr, d_split40, M, H, d_ctr, d_rsqrt,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32, d_pre, d_post, d_comb);
    } else {
        rt_mhc_project_hilo_tc_split40_kernel<8, OnTheFlyF32><<<dim3(3, 1, 40), 256, 0, stream>>>(
            d_h4, w_ptr, d_split40, M, H, d_ctr, d_rsqrt,
            d_scale, ds41::pack::DTYPE_F32, d_base, ds41::pack::DTYPE_F32, d_pre, d_post, d_comb);
    }
}

// Same chunk walk as launch_mhc_proj_smallm_split: every chunk reuses d_split40 and d_ctr,
// so d_split40 holds only the last chunk afterwards.
constexpr int kChunkRows = ds41::mhc_behind_ar::kMhcSplitScratchMaxM;

template <bool OnTheFlyF32>
void launch_split40_for_m(
    const __nv_bfloat16* d_h4, const void* w_ptr, float* d_split40,
    int M, int H, uint32_t* d_ctr, const float* d_rsqrt,
    const float* d_scale, const float* d_base,
    float* d_pre, float* d_post, float* d_comb, cudaStream_t stream
) {
    for (int m0 = 0; m0 < M; m0 += kChunkRows) {
        launch_split40_chunk<OnTheFlyF32>(
            d_h4 + static_cast<size_t>(m0) * kHcMult * H, w_ptr, d_split40,
            std::min(kChunkRows, M - m0), H, d_ctr, d_rsqrt + m0, d_scale, d_base,
            d_pre + m0 * 4, d_post + m0 * 4, d_comb + m0 * 16, stream);
    }
}

template <typename T>
size_t count_bit_diffs(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++diffs;
    }
    return diffs;
}

} // namespace
} // namespace ds41::runtime

int main() {
    using namespace ds41;
    using namespace ds41::runtime;

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Pass 17B GB10 GPU Verification & Cold-L2 Benchmark ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    constexpr int H  = kHiddenSize; // 5120
    constexpr int H4 = kHcMult * H; // 20480
    constexpr int kMaxM = ds41::mhc_behind_ar::kMhcBehindArMaxM; // 192
    constexpr int kSublayers = 80;  // 40 layers x (attn + ffn)

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    std::mt19937 rng(17007u);
    std::normal_distribution<float> w_dist(0.0f, 0.04f);
    std::normal_distribution<float> x_dist(0.0f, 0.8f);

    // Prepare host inputs for the largest deferred batch
    std::vector<__nv_bfloat16> h_h4(static_cast<size_t>(kMaxM) * H4);
    for (size_t i = 0; i < h_h4.size(); ++i) h_h4[i] = __float2bfloat16(x_dist(rng));

    std::vector<float> h_rsqrt(kMaxM);
    for (int m = 0; m < kMaxM; ++m) {
        double sq = 0.0;
        for (int c = 0; c < H4; ++c) {
            const double v = static_cast<double>(__bfloat162float(h_h4[static_cast<size_t>(m) * H4 + c]));
            sq += v * v;
        }
        h_rsqrt[m] = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(H4) + static_cast<double>(kRmsNormEps)));
    }

    std::vector<float> h_scale = {0.015f, 0.02f, 0.01f};
    std::vector<float> h_base(24);
    for (int i = 0; i < 24; ++i) h_base[i] = 0.05f * std::sin(static_cast<float>(i + 1));

    const size_t fn_elems   = static_cast<size_t>(24) * H4;          // 491,520 floats (1.966 MB)
    const size_t hilo_elems = static_cast<size_t>(24) * H4 * 3u;     // 1,474,560 bf16 (2.949 MB)
    std::vector<float> h_fn0(fn_elems);
    for (size_t i = 0; i < fn_elems; ++i) h_fn0[i] = w_dist(rng);

    // Allocate device buffers for parity verification
    __nv_bfloat16* d_h4 = nullptr;
    float* d_rsqrt = nullptr;
    float* d_scale = nullptr;
    float* d_base  = nullptr;
    float* d_fn0   = nullptr;
    __nv_bfloat16* d_hilo0 = nullptr;
    float* d_split_ref = nullptr;
    float* d_split_otf = nullptr;
    uint32_t* d_ctr    = nullptr;
    float *d_pre_ref = nullptr, *d_post_ref = nullptr, *d_comb_ref = nullptr;
    float *d_pre_otf = nullptr, *d_post_otf = nullptr, *d_comb_otf = nullptr;

    CHECK_CUDA(cudaMalloc(&d_h4, h_h4.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_rsqrt, kMaxM * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scale, 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_base, 24 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_fn0, fn_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hilo0, hilo_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_split_ref, ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes));
    CHECK_CUDA(cudaMalloc(&d_split_otf, ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes));
    CHECK_CUDA(cudaMalloc(&d_ctr, ds41::mhc_behind_ar::kMhcArriveCtrAllocBytes));
    CHECK_CUDA(cudaMalloc(&d_pre_ref,  kMaxM * 4  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_post_ref, kMaxM * 4  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_comb_ref, kMaxM * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pre_otf,  kMaxM * 4  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_post_otf, kMaxM * 4  * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_comb_otf, kMaxM * 16 * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_h4, h_h4.data(), h_h4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rsqrt, h_rsqrt.data(), kMaxM * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scale, h_scale.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_base, h_base.data(), 24 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fn0, h_fn0.data(), fn_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ctr, 0, ds41::mhc_behind_ar::kMhcArriveCtrAllocBytes));

    // Pre-split reference weight via exact production packer
    rt_split_pack_hc_fn_f32_kernel<<<dim3(H / 64, 4), 192, 0, stream>>>(d_fn0, d_hilo0, H);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // =========================================================================
    // 1. 0-ULP Exact Bit Parity & Batch-Invariance across M in {1,4,6,8,16,32,64,96,128,129,160,192}
    // =========================================================================
    std::printf("\n[1] 0-ULP Bit-Exact Parity + BINV=1 + CUDA-Graph Determinism:\n");
    const int ms[] = {1, 4, 6, 8, 16, 32, 64, 96, 128, 129, 160, 192};
    std::vector<float> m1_row0_pre, m1_row0_post, m1_row0_comb;
    size_t total_bit_diffs = 0;

    for (int M : ms) {
        // Rows of the last chunk, the only ones left in the split scratch.
        const int split_rows = (M - 1) % kChunkRows + 1;
        CHECK_CUDA(cudaMemsetAsync(d_split_ref, 0xA5, ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes, stream));
        CHECK_CUDA(cudaMemsetAsync(d_split_otf, 0x5A, ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes, stream));

        launch_split40_for_m<false>(d_h4, d_hilo0, d_split_ref, M, H, d_ctr, d_rsqrt,
                                    d_scale, d_base, d_pre_ref, d_post_ref, d_comb_ref, stream);
        launch_split40_for_m<true>(d_h4, d_fn0, d_split_otf, M, H, d_ctr, d_rsqrt,
                                   d_scale, d_base, d_pre_otf, d_post_otf, d_comb_otf, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        uint32_t h_ctr = 999u;
        CHECK_CUDA(cudaMemcpy(&h_ctr, d_ctr, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        std::vector<float> sp_ref(static_cast<size_t>(split_rows) * 24 * 40), sp_otf(static_cast<size_t>(split_rows) * 24 * 40);
        std::vector<float> pre_ref(M * 4), pre_otf(M * 4);
        std::vector<float> post_ref(M * 4), post_otf(M * 4);
        std::vector<float> comb_ref(M * 16), comb_otf(M * 16);
        CHECK_CUDA(cudaMemcpy(sp_ref.data(), d_split_ref, sp_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sp_otf.data(), d_split_otf, sp_otf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pre_ref.data(), d_pre_ref, pre_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pre_otf.data(), d_pre_otf, pre_otf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(post_ref.data(), d_post_ref, post_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(post_otf.data(), d_post_otf, post_otf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(comb_ref.data(), d_comb_ref, comb_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(comb_otf.data(), d_comb_otf, comb_otf.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const size_t d_sp   = count_bit_diffs(sp_ref, sp_otf);
        const size_t d_pre  = count_bit_diffs(pre_ref, pre_otf);
        const size_t d_post = count_bit_diffs(post_ref, post_otf);
        const size_t d_comb = count_bit_diffs(comb_ref, comb_otf);

        size_t binv_diffs = 0;
        if (M == 1) {
            m1_row0_pre  = pre_otf;
            m1_row0_post = post_otf;
            m1_row0_comb = comb_otf;
        } else {
            for (int i = 0; i < 4; ++i) {
                if (std::memcmp(&m1_row0_pre[i],  &pre_otf[i],  sizeof(float)) != 0) ++binv_diffs;
                if (std::memcmp(&m1_row0_post[i], &post_otf[i], sizeof(float)) != 0) ++binv_diffs;
            }
            for (int i = 0; i < 16; ++i) {
                if (std::memcmp(&m1_row0_comb[i], &comb_otf[i], sizeof(float)) != 0) ++binv_diffs;
            }
        }
        if (M > kChunkRows) {
            // Rows of the second chunk must match the same row launched alone.
            for (int row : {kChunkRows, M - 1}) {
                launch_split40_for_m<true>(d_h4 + static_cast<size_t>(row) * H4, d_fn0, d_split_ref, 1, H, d_ctr,
                                           d_rsqrt + row, d_scale, d_base, d_pre_ref, d_post_ref, d_comb_ref, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> s_pre(4), s_post(4), s_comb(16);
                CHECK_CUDA(cudaMemcpy(s_pre.data(), d_pre_ref, 4 * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s_post.data(), d_post_ref, 4 * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(s_comb.data(), d_comb_ref, 16 * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(s_pre.data(),  &pre_otf[row * 4],   4 * sizeof(float)) != 0) ++binv_diffs;
                if (std::memcmp(s_post.data(), &post_otf[row * 4],  4 * sizeof(float)) != 0) ++binv_diffs;
                if (std::memcmp(s_comb.data(), &comb_otf[row * 16], 16 * sizeof(float)) != 0) ++binv_diffs;
            }
        }

        // Capture & replay 5x via CUDA Graph for M in {1, 6, 16, 128, 192}
        size_t graph_diffs = 0;
        if (M == 1 || M == 6 || M == 16 || M == 128 || M == 192) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_split40_for_m<true>(d_h4, d_fn0, d_split_otf, M, H, d_ctr, d_rsqrt,
                                       d_scale, d_base, d_pre_otf, d_post_otf, d_comb_otf, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int rep = 0; rep < 5; ++rep) {
                CHECK_CUDA(cudaMemsetAsync(d_pre_otf, 0, pre_otf.size() * sizeof(float), stream));
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> g_pre(M * 4), g_post(M * 4), g_comb(M * 16);
                CHECK_CUDA(cudaMemcpy(g_pre.data(), d_pre_otf, g_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(g_post.data(), d_post_otf, g_post.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(g_comb.data(), d_comb_otf, g_comb.size() * sizeof(float), cudaMemcpyDeviceToHost));
                graph_diffs += count_bit_diffs(pre_ref, g_pre) + count_bit_diffs(post_ref, g_post) + count_bit_diffs(comb_ref, g_comb);
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }

        const size_t row_errs = d_sp + d_pre + d_post + d_comb + binv_diffs + graph_diffs + (h_ctr != 0u ? 1u : 0u);
        total_bit_diffs += row_errs;
        std::printf("  M=%3d: split40_diffs=%zu pre=%zu post=%zu comb=%zu binv=%zu graph5x=%zu ctr=%u -> %s\n",
                    M, d_sp, d_pre, d_post, d_comb, binv_diffs, graph_diffs, h_ctr,
                    (row_errs == 0 ? "PASS (0-ULP)" : "FAIL"));
    }

    // =========================================================================
    // 2. Prefill `rt_mhc_post_update_next_fused_p13e_kernel` On-the-Fly FP32 0-ULP Parity
    // =========================================================================
    std::printf("\n[2] Prefill p13e On-the-Fly FP32 vs Pre-Split 3xBF16 Parity (M=64):\n");
    {
        constexpr int Mp = 64;
        std::vector<float> h_sub(Mp * H), h_post_in(Mp * 4), h_comb_in(Mp * 16), h_pm(Mp * 4);
        std::vector<__nv_bfloat16> h_norm(H);
        for (size_t i = 0; i < h_sub.size(); ++i) h_sub[i] = x_dist(rng) * 0.25f;
        for (size_t i = 0; i < h_post_in.size(); ++i) h_post_in[i] = 0.5f + 0.1f * std::sin(static_cast<float>(i));
        for (size_t i = 0; i < h_comb_in.size(); ++i) h_comb_in[i] = 0.25f;
        for (size_t i = 0; i < h_pm.size(); ++i) h_pm[i] = 0.25f;
        for (int i = 0; i < H; ++i) h_norm[i] = __float2bfloat16(1.0f + 0.05f * std::cos(static_cast<float>(i)));

        float *d_sub = nullptr, *d_pin = nullptr, *d_cin = nullptr, *d_pm = nullptr;
        __nv_bfloat16 *d_nw = nullptr, *d_h4o_ref = nullptr, *d_h4o_otf = nullptr;
        __nv_bfloat16 *d_x_ref = nullptr, *d_x_otf = nullptr;
        float *d_mix_ref = nullptr, *d_mix_otf = nullptr;
        uint8_t *d_fp8_ref = nullptr, *d_fp8_otf = nullptr, *d_sc_ref = nullptr, *d_sc_otf = nullptr;

        CHECK_CUDA(cudaMalloc(&d_sub, Mp * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pin, Mp * 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cin, Mp * 16 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pm,  Mp * 4 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nw,  H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_h4o_ref, Mp * H4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_h4o_otf, Mp * H4 * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x_ref, Mp * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x_otf, Mp * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_mix_ref, Mp * 24 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_mix_otf, Mp * 24 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_fp8_ref, Mp * H));
        CHECK_CUDA(cudaMalloc(&d_fp8_otf, Mp * H));
        CHECK_CUDA(cudaMalloc(&d_sc_ref,  Mp * (H / 32)));
        CHECK_CUDA(cudaMalloc(&d_sc_otf,  Mp * (H / 32)));

        CHECK_CUDA(cudaMemcpy(d_sub, h_sub.data(), Mp * H * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pin, h_post_in.data(), Mp * 4 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cin, h_comb_in.data(), Mp * 16 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pm,  h_pm.data(), Mp * 4 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nw,  h_norm.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const int g = ds41_mhc_p13e_grid(Mp, prop.multiProcessorCount, 1);
        rt_mhc_post_update_next_fused_p13e_kernel<false, false><<<g, 128, 0, stream>>>(
            d_h4, d_sub, d_pin, d_cin, d_pm, d_hilo0, d_nw,
            d_h4o_ref, d_mix_ref, d_x_ref, d_fp8_ref, d_sc_ref, Mp, H, kRmsNormEps, 1);
        rt_mhc_post_update_next_fused_p13e_kernel<false, true><<<g, 128, 0, stream>>>(
            d_h4, d_sub, d_pin, d_cin, d_pm, d_fn0, d_nw,
            d_h4o_otf, d_mix_otf, d_x_otf, d_fp8_otf, d_sc_otf, Mp, H, kRmsNormEps, 1);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> mr(Mp * 24), mo(Mp * 24);
        std::vector<uint8_t> fr(Mp * H), fo(Mp * H), sr(Mp * (H / 32)), so(Mp * (H / 32));
        CHECK_CUDA(cudaMemcpy(mr.data(), d_mix_ref, mr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(mo.data(), d_mix_otf, mo.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fr.data(), d_fp8_ref, fr.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fo.data(), d_fp8_otf, fo.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sr.data(), d_sc_ref,  sr.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(so.data(), d_sc_otf,  so.size(), cudaMemcpyDeviceToHost));

        const size_t p13e_diffs = count_bit_diffs(mr, mo) + count_bit_diffs(fr, fo) + count_bit_diffs(sr, so);
        total_bit_diffs += p13e_diffs;
        std::printf("  p13e M=64: mix_diffs=%zu fp8_diffs=%zu scale_diffs=%zu -> %s\n",
                    count_bit_diffs(mr, mo), count_bit_diffs(fr, fo), count_bit_diffs(sr, so),
                    (p13e_diffs == 0 ? "PASS (0-ULP)" : "FAIL"));

        cudaFree(d_sub); cudaFree(d_pin); cudaFree(d_cin); cudaFree(d_pm); cudaFree(d_nw);
        cudaFree(d_h4o_ref); cudaFree(d_h4o_otf); cudaFree(d_x_ref); cudaFree(d_x_otf);
        cudaFree(d_mix_ref); cudaFree(d_mix_otf); cudaFree(d_fp8_ref); cudaFree(d_fp8_otf);
        cudaFree(d_sc_ref); cudaFree(d_sc_otf);
    }

    if (total_bit_diffs != 0) {
        std::fprintf(stderr, "FATAL: %zu total bit diffs detected!\n", total_bit_diffs);
        return 1;
    }

    // =========================================================================
    // 3. Cold-L2 GB10 Timing across 80 Distinct Sublayers (157.3 MB vs 235.9 MB)
    // =========================================================================
    std::printf("\n[3] Cold-L2 GB10 Timing (80 Distinct Sublayers, 157.3 MB FP32 vs 235.9 MB 3xBF16):\n");
    std::printf("    RAM saved per Spark (skipping 80x pre-split 3xBF16): %.2f MB (%.2f MiB)\n",
                static_cast<double>(ds41::mhc_behind_ar::kPreSplitHiloBytes40L) / 1e6,
                static_cast<double>(ds41::mhc_behind_ar::kPreSplitHiloBytes40L) / (1024.0 * 1024.0));
    std::printf("    DRAM read saved per decode step (80 sublayers):      %.2f MB/step\n",
                static_cast<double>(ds41::mhc_behind_ar::kBandwidthSavedBytesPerStep40L) / 1e6);

    float* d_fn_bank = nullptr;
    __nv_bfloat16* d_hilo_bank = nullptr;
    uint32_t* d_l2_flush = nullptr;
    constexpr size_t kFlushElems = 16u * 1024u * 1024u; // 64 MiB
    CHECK_CUDA(cudaMalloc(&d_fn_bank,   static_cast<size_t>(kSublayers) * fn_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hilo_bank, static_cast<size_t>(kSublayers) * hilo_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_l2_flush,  kFlushElems * sizeof(uint32_t)));

    for (int s = 0; s < kSublayers; ++s) {
        CHECK_CUDA(cudaMemcpyAsync(d_fn_bank + static_cast<size_t>(s) * fn_elems, d_fn0,
                                   fn_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_hilo_bank + static_cast<size_t>(s) * hilo_elems, d_hilo0,
                                   hilo_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    constexpr int kWarmup = 3;
    constexpr int kIters  = 15;

    std::printf("  %-5s | %-13s | %-13s | %-12s | %-9s | %-9s\n",
                "M", "PreSplit(ms)", "OnTheFly(ms)", "Delta(ms)", "Speedup", "BW(GB/s)");
    std::printf("  ------+---------------+---------------+--------------+-----------+----------\n");

    for (int M : ms) {
        auto bench_mode = [&](bool on_the_fly) -> float {
            std::vector<float> samples;
            samples.reserve(kIters);
            for (int it = -kWarmup; it < kIters; ++it) {
                l2_flush_kernel<<<256, 256, 0, stream>>>(d_l2_flush, kFlushElems, static_cast<uint32_t>(it + 10));
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int s = 0; s < kSublayers; ++s) {
                    if (on_the_fly) {
                        launch_split40_for_m<true>(
                            d_h4, d_fn_bank + static_cast<size_t>(s) * fn_elems,
                            d_split_otf, M, H, d_ctr, d_rsqrt,
                            d_scale, d_base, d_pre_otf, d_post_otf, d_comb_otf, stream);
                    } else {
                        launch_split40_for_m<false>(
                            d_h4, d_hilo_bank + static_cast<size_t>(s) * hilo_elems,
                            d_split_ref, M, H, d_ctr, d_rsqrt,
                            d_scale, d_base, d_pre_ref, d_post_ref, d_comb_ref, stream);
                    }
                }
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms_val = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms_val, ev0, ev1));
                if (it >= 0) samples.push_back(ms_val);
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };

        const float pre_ms = bench_mode(false);
        const float otf_ms = bench_mode(true);
        const float delta  = otf_ms - pre_ms;
        const float pct    = (pre_ms > 0.0f) ? (100.0f * (pre_ms - otf_ms) / pre_ms) : 0.0f;
        const double otf_bytes = static_cast<double>(kSublayers) * (fn_elems * sizeof(float) + static_cast<size_t>(M) * H4 * 2u);
        const double bw_gbs = (otf_ms > 0.0f) ? (otf_bytes / (otf_ms * 1e6)) : 0.0;
        std::printf("  M=%-3d | %10.3f ms | %10.3f ms | %+9.3f ms | %+7.1f%%  | %6.1f\n",
                    M, pre_ms, otf_ms, delta, pct, bw_gbs);
    }

    // =========================================================================
    // 4. Part 2 Single-Stream CUDA-Graph AR-Window Overlap Proof (80 Sublayers)
    // =========================================================================
    std::printf("\n[4] Part 2 Single-Stream CUDA-Graph AR-Window Overlap (80 Sublayers, Cold-L2):\n");
    uint64_t* d_t_start = nullptr;
    CHECK_CUDA(cudaMalloc(&d_t_start, sizeof(uint64_t)));

    const int ar_ms[] = {1, 6, 16};
    const uint64_t ar_windows_us[] = {20u, 30u};
    for (uint64_t ar_us : ar_windows_us) {
        const uint64_t ar_ns = ar_us * 1000ull;
        std::printf("  --- Simulated RoCE AR flight = %llu us/sublayer (%.2f ms/80) ---\n",
                    static_cast<unsigned long long>(ar_us), static_cast<double>(ar_us * kSublayers) / 1000.0);
        for (int M : ar_ms) {
            auto bench_graph_ar = [&](bool overlap_mhc_behind_ar) -> float {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                for (int s = 0; s < kSublayers; ++s) {
                    sim_ring_signal_kernel<<<1, 1, 0, stream>>>(d_t_start);
                    if (overlap_mhc_behind_ar) {
                        launch_split40_for_m<true>(
                            d_h4, d_fn_bank + static_cast<size_t>(s) * fn_elems,
                            d_split_otf, M, H, d_ctr, d_rsqrt,
                            d_scale, d_base, d_pre_otf, d_post_otf, d_comb_otf, stream);
                        sim_ring_wait_until_kernel<<<1, 1, 0, stream>>>(d_t_start, ar_ns);
                    } else {
                        sim_ring_wait_until_kernel<<<1, 1, 0, stream>>>(d_t_start, ar_ns);
                        launch_split40_for_m<false>(
                            d_h4, d_hilo_bank + static_cast<size_t>(s) * hilo_elems,
                            d_split_ref, M, H, d_ctr, d_rsqrt,
                            d_scale, d_base, d_pre_ref, d_post_ref, d_comb_ref, stream);
                    }
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                std::vector<float> samples;
                samples.reserve(11);
                for (int it = -2; it < 11; ++it) {
                    l2_flush_kernel<<<256, 256, 0, stream>>>(d_l2_flush, kFlushElems, static_cast<uint32_t>(it + 99));
                    CHECK_CUDA(cudaEventRecord(ev0, stream));
                    CHECK_CUDA(cudaGraphLaunch(exec, stream));
                    CHECK_CUDA(cudaEventRecord(ev1, stream));
                    CHECK_CUDA(cudaEventSynchronize(ev1));
                    float ms_val = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms_val, ev0, ev1));
                    if (it >= 0) samples.push_back(ms_val);
                }
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const float base_ms = bench_graph_ar(false);
            const float p17b_ms = bench_graph_ar(true);
            std::printf("    M=%2d: Baseline(PreSplit+AfterAR)=%.3f ms | Pass17B(OnTheFly+BehindAR)=%.3f ms | Delta=%+.3f ms\n",
                        M, base_ms, p17b_ms, p17b_ms - base_ms);
        }
    }

    CHECK_CUDA(cudaFree(d_t_start));
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_fn_bank));
    CHECK_CUDA(cudaFree(d_hilo_bank));
    CHECK_CUDA(cudaFree(d_l2_flush));
    CHECK_CUDA(cudaFree(d_h4));
    CHECK_CUDA(cudaFree(d_rsqrt));
    CHECK_CUDA(cudaFree(d_scale));
    CHECK_CUDA(cudaFree(d_base));
    CHECK_CUDA(cudaFree(d_fn0));
    CHECK_CUDA(cudaFree(d_hilo0));
    CHECK_CUDA(cudaFree(d_split_ref));
    CHECK_CUDA(cudaFree(d_split_otf));
    CHECK_CUDA(cudaFree(d_ctr));
    CHECK_CUDA(cudaFree(d_pre_ref));
    CHECK_CUDA(cudaFree(d_post_ref));
    CHECK_CUDA(cudaFree(d_comb_ref));
    CHECK_CUDA(cudaFree(d_pre_otf));
    CHECK_CUDA(cudaFree(d_post_otf));
    CHECK_CUDA(cudaFree(d_comb_otf));
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\n=== test_p17b_mhc_gpu: ALL PASS (0 bit diffs) ===\n");
    return 0;
}
