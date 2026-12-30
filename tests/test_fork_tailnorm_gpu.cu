// tests/test_fork_tailnorm_gpu.cu — GB10 0-ULP GPU verification for:
//   1. `rt_mhc_pre_mix_rmsnorm_tail_gather_kernel` vs independent 1-row
//      `rt_mhc_pre_mix_rmsnorm_kernel` launches at production width H = 5120,
//      eps = 1e-20f, ragged runs, cancellation / rounding-boundary values,
//      both weight paths (DTYPE_BF16 and DTYPE_F32), sizes {1, 63, 64, 65, 96, 127, 128},
//      and poisoned guard regions before & after `x_out` (0 bit differences!).
//   2. `rt_kv_update_slot_swa_src_kernel` stream-ordered back-to-back
//      reset -> immediate fork -> clear stress (1,000 iterations, zero host sync
//      between ops) proving zero pinned-H2D race on deferred fork slot reuse.
//
// Run on GB10: make test-fork-tailnorm-gpu
#include "ds41_tp4_runtime.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_glp.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_mhc_prefill_premix.cuh"
#include "src/runtime/05_embed_mhc.cuh"
#include "src/runtime/18_dspark_kernels.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

#define GPU_CHECK(expr)                                                                    \
    do {                                                                                   \
        cudaError_t err__ = (expr);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n",                                  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                   \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define REQUIRE(cond, msg)                                                                 \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));           \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

void test_tail_gather_rmsnorm_0ulp_gpu() {
    using ds41::fork_tail::TailRowMap;
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr float kEps = 1e-20f;
    constexpr size_t kGuardRows = 4u;
    constexpr uint16_t kGuardSentinel = 0xA55Au;
    const int sizes[] = {1, 63, 64, 65, 96, 127, 128};

    std::mt19937_64 rng(2026123001ULL);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // Prepare both BF16 and FP32 norm weight vectors at width H=5120, including edge magnitudes.
    std::vector<uint16_t> h_w_bf16(H);
    std::vector<float> h_w_fp32(H);
    for (int d = 0; d < H; ++d) {
        float w = 0.75f + 0.25f * dist(rng);
        if (d % 257 == 0) w = -0.0f;
        else if (d % 257 == 1) w = 1e-4f;
        else if (d % 257 == 2) w = 64.0f;
        h_w_fp32[d] = w;
        h_w_bf16[d] = f32_to_bf16_rn(w);
    }

    __nv_bfloat16* d_w_bf16 = nullptr;
    float* d_w_fp32 = nullptr;
    GPU_CHECK(cudaMalloc(&d_w_bf16, H * sizeof(__nv_bfloat16)));
    GPU_CHECK(cudaMalloc(&d_w_fp32, H * sizeof(float)));
    GPU_CHECK(cudaMemcpy(d_w_bf16, h_w_bf16.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(d_w_fp32, h_w_fp32.data(), H * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    GPU_CHECK(cudaStreamCreate(&stream));

    for (const int B : sizes) {
        // Ragged prompt lengths in [1..23] with slot IDs spanning 0..127.
        std::vector<int32_t> slot_ids;
        for (int b = 0; b < B; ++b) {
            const int len = 1 + static_cast<int>(rng() % 23u);
            int32_t sid = static_cast<int32_t>((b * 29 + 7) % 128);
            if (!slot_ids.empty() && slot_ids.back() == sid) sid = (sid + 1) % 128;
            for (int k = 0; k < len; ++k) slot_ids.push_back(sid);
        }
        const int M = static_cast<int>(slot_ids.size());
        std::vector<int32_t> head_rows;
        ds41::fork_tail::collect_slice_tail_rows(slot_ids.data(), M, head_rows);
        REQUIRE(static_cast<int>(head_rows.size()) == B, "tail row count must equal B");

        std::vector<uint16_t> h_h4(static_cast<size_t>(M) * 4u * H);
        std::vector<float> h_pm(static_cast<size_t>(M) * 4u);
        for (int m = 0; m < M; ++m) {
            for (int s = 0; s < 4; ++s) {
                h_pm[m * 4 + s] = dist(rng);
                for (int d = 0; d < H; ++d) {
                    float v = dist(rng);
                    // Inject cancellation pairs, negative zeros, subnormals, and BF16 tie boundaries.
                    if (m % 7 == 0 && (d & 7) == 0) v = (s & 1) ? -128.0f : 128.0f;
                    else if (m % 7 == 1 && (d & 7) == 1) v = -0.0f;
                    else if (m % 7 == 2 && (d & 7) == 2) v = 1.0f + std::ldexp(1.0f, -8); // exact tie-to-even
                    else if (m % 7 == 3 && (d & 7) == 3) v = 1e-18f;
                    h_h4[(static_cast<size_t>(m) * 4u + s) * H + d] = f32_to_bf16_rn(v);
                }
            }
        }

        __nv_bfloat16* d_h4 = nullptr;
        float* d_pm = nullptr;
        const size_t total_out_rows = static_cast<size_t>(B) + 2u * kGuardRows;
        __nv_bfloat16* d_ref_buf = nullptr;
        __nv_bfloat16* d_got_buf = nullptr;
        GPU_CHECK(cudaMalloc(&d_h4, h_h4.size() * sizeof(__nv_bfloat16)));
        GPU_CHECK(cudaMalloc(&d_pm, h_pm.size() * sizeof(float)));
        GPU_CHECK(cudaMalloc(&d_ref_buf, total_out_rows * H * sizeof(__nv_bfloat16)));
        GPU_CHECK(cudaMalloc(&d_got_buf, total_out_rows * H * sizeof(__nv_bfloat16)));
        GPU_CHECK(cudaMemcpy(d_h4, h_h4.data(), h_h4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        GPU_CHECK(cudaMemcpy(d_pm, h_pm.data(), h_pm.size() * sizeof(float), cudaMemcpyHostToDevice));

        const std::vector<uint16_t> guard_init(total_out_rows * H, kGuardSentinel);
        std::vector<uint16_t> h_ref(total_out_rows * H);
        std::vector<uint16_t> h_got(total_out_rows * H);

        const uint32_t dtypes[2] = {ds41::pack::DTYPE_BF16, ds41::pack::DTYPE_F32};
        const void* w_ptrs[2]    = {d_w_bf16, d_w_fp32};

        for (int wp = 0; wp < 2; ++wp) {
            GPU_CHECK(cudaMemcpy(d_ref_buf, guard_init.data(), guard_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            GPU_CHECK(cudaMemcpy(d_got_buf, guard_init.data(), guard_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            __nv_bfloat16* d_ref = d_ref_buf + kGuardRows * H;
            __nv_bfloat16* d_got = d_got_buf + kGuardRows * H;

            // Reference: independent 1-row `rt_mhc_pre_mix_rmsnorm_kernel` launches.
            for (int i = 0; i < B; ++i) {
                const int m = head_rows[static_cast<size_t>(i)];
                ds41::runtime::rt_mhc_pre_mix_rmsnorm_kernel<<<1, 256, 0, stream>>>(
                    d_h4 + static_cast<size_t>(m) * 4u * H,
                    d_pm + static_cast<size_t>(m) * 4u,
                    w_ptrs[wp], dtypes[wp],
                    d_ref + static_cast<size_t>(i) * H,
                    1, H, kEps);
            }

            // Batched: chunked `rt_mhc_pre_mix_rmsnorm_tail_gather_kernel` launches via TailRowMap.
            for (int base = 0; base < B; base += TailRowMap::kMaxRows) {
                TailRowMap map{};
                const int chunk = ds41::fork_tail::pack_tail_row_chunk(head_rows.data(), B, base, map);
                ds41::runtime::rt_mhc_pre_mix_rmsnorm_tail_gather_kernel<<<chunk, 256, 0, stream>>>(
                    d_h4, d_pm, w_ptrs[wp], dtypes[wp],
                    d_got + static_cast<size_t>(base) * H,
                    map, chunk, H, kEps);
            }
            GPU_CHECK(cudaStreamSynchronize(stream));
            GPU_CHECK(cudaMemcpy(h_ref.data(), d_ref_buf, h_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            GPU_CHECK(cudaMemcpy(h_got.data(), d_got_buf, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            // Verify guard regions untouched and 0 bit differences across all B * 5120 outputs!
            for (size_t idx = 0; idx < kGuardRows * H; ++idx) {
                REQUIRE(h_got[idx] == kGuardSentinel, "leading guard corrupted");
                REQUIRE(h_got[(kGuardRows + B) * H + idx] == kGuardSentinel, "trailing guard corrupted");
            }
            size_t diffs = 0;
            for (size_t idx = 0; idx < static_cast<size_t>(B) * H; ++idx) {
                if (h_got[kGuardRows * H + idx] != h_ref[kGuardRows * H + idx]) ++diffs;
            }
            REQUIRE(diffs == 0u, "rt_mhc_pre_mix_rmsnorm_tail_gather_kernel must have 0 bit diffs vs 1-row launches");
        }

        GPU_CHECK(cudaFree(d_h4));
        GPU_CHECK(cudaFree(d_pm));
        GPU_CHECK(cudaFree(d_ref_buf));
        GPU_CHECK(cudaFree(d_got_buf));
    }

    GPU_CHECK(cudaStreamDestroy(stream));
    GPU_CHECK(cudaFree(d_w_bf16));
    GPU_CHECK(cudaFree(d_w_fp32));
    std::printf("[PASS] tail_gather_rmsnorm_0ulp_gpu (H=%d, eps=%.1e, B={1,63,64,65,96,127,128}, BF16+FP32, 0 bit diffs)\n",
                H, kEps);
}

void test_swa_src_byval_reset_to_fork_stress_gpu() {
    constexpr int kSlots = 128;
    int32_t* d_swa_src = nullptr;
    GPU_CHECK(cudaMalloc(&d_swa_src, kSlots * sizeof(int32_t)));
    std::vector<int32_t> h_init(kSlots);
    for (int i = 0; i < kSlots; ++i) h_init[i] = i;
    GPU_CHECK(cudaMemcpy(d_swa_src, h_init.data(), kSlots * sizeof(int32_t), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    GPU_CHECK(cudaStreamCreate(&stream));

    // Back-to-back reset(v) -> immediate prepare_fork(src, {v, ...}) -> verify -> clear({v, ...})
    // with ZERO host sync between operations, verifying stream-ordered exactness (no pinned H2D race!).
    std::vector<int32_t> h_got(kSlots);
    for (int iter = 0; iter < 1000; ++iter) {
        const int32_t src = iter % kSlots;
        const int32_t nf = 1 + (iter % 4);
        int32_t fslots[4] = {};
        for (int f = 0; f < nf; ++f) {
            fslots[f] = (src + 1 + f * 7) % kSlots;
            const auto r_upd = ds41::fork_tail::make_swa_src_reset_update(fslots[f], kSlots);
            ds41::runtime::rt_kv_update_slot_swa_src_kernel<<<1, 4, 0, stream>>>(d_swa_src, r_upd);
        }
        // Immediately queue fork update WITHOUT any host sync after reset!
        const auto f_upd = ds41::fork_tail::make_swa_src_fork_update(kSlots, src, nf, fslots);
        ds41::runtime::rt_kv_update_slot_swa_src_kernel<<<1, 4, 0, stream>>>(d_swa_src, f_upd);

        // Periodically verify mid-fork device state before clearing.
        if (iter % 100 == 0 || iter == 999) {
            GPU_CHECK(cudaMemcpyAsync(h_got.data(), d_swa_src, kSlots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            GPU_CHECK(cudaStreamSynchronize(stream));
            for (int f = 0; f < nf; ++f) {
                REQUIRE(h_got[fslots[f]] == src, "d_slot_swa_src[fork_slot] must equal src_slot after reset->fork");
            }
        }
        const auto c_upd = ds41::fork_tail::make_swa_src_clear_update(kSlots, nf, fslots);
        ds41::runtime::rt_kv_update_slot_swa_src_kernel<<<1, 4, 0, stream>>>(d_swa_src, c_upd);
    }
    GPU_CHECK(cudaMemcpyAsync(h_got.data(), d_swa_src, kSlots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    GPU_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < kSlots; ++i) {
        REQUIRE(h_got[i] == i, "all slots must return to identity mapping after clear");
    }

    GPU_CHECK(cudaStreamDestroy(stream));
    GPU_CHECK(cudaFree(d_swa_src));
    std::printf("[PASS] swa_src_byval_reset_to_fork_stress_gpu (1000 iterations, 128 slots, 0 races)\n");
}

} // namespace

int main() {
    test_tail_gather_rmsnorm_0ulp_gpu();
    test_swa_src_byval_reset_to_fork_stress_gpu();
    std::puts("test_fork_tailnorm_gpu: ALL PASS");
    return 0;
}
