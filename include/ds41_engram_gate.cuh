#pragma once
// Included inside the runtime kernel namespace (src/runtime/09_engram_csa2_kv.cuh) after
// 01_device_primitives.cuh, and by tests/test_kernel_micro_gpu.cu.
// ============================================================================
// 5. Engram Conditional Memory Gate & Residual Injection (L=1 and L=14)
//    Matches golden_teacher_1214.py:1265-1277 bit-for-bit!
// ============================================================================
__global__ void rt_engram_gate_add_kernel(
    __nv_bfloat16* __restrict__ h4,             // [M, 4, H] in-place updated
    const __nv_bfloat16* __restrict__ kv_25600, // [M_kv, 25600] = [key(4*5120), value(5120)]
    const void* __restrict__ q_weight,
    uint32_t q_dtype, bool q_is_4stream,
    const void* __restrict__ k_weight,
    uint32_t k_dtype, bool k_is_4stream,
    int M, int H, float eps,
    const int32_t* __restrict__ kv_row_map = nullptr, // Pass 24D: optional [M] -> row in kv_25600
    const uint8_t* __restrict__ row_image_mask = nullptr, // v0.7 VL: 1 => gate 0 (skip Engram residual)
    const uint32_t* __restrict__ fault_flag = nullptr // Idea #2: non-zero => skip gate on wait fault
) {
    // Grid: (4 streams, M), Block: 256
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= kHcMult) return;
    if (row_image_mask != nullptr && row_image_mask[m] != 0u) return;
    if (fault_flag != nullptr) {
        uint32_t f = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(fault_flag) : "memory");
        if (f != 0u) return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_m = (kv_row_map != nullptr) ? __ldg(kv_row_map + m) : m;

    __nv_bfloat16* hs = h4 + (static_cast<size_t>(m) * kHcMult + s) * H;
    const __nv_bfloat16* ks = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(s) * H;
    const __nv_bfloat16* val = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(kHcMult) * H;

    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    for (int d = tid; d < H; d += blockDim.x) {
        double hv = static_cast<double>(__bfloat162float(hs[d]));
        double kv = static_cast<double>(__bfloat162float(ks[d]));
        double qw = static_cast<double>(dev_load_dense_elem(q_weight, q_dtype, (q_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
        double kw = static_cast<double>(dev_load_dense_elem(k_weight, k_dtype, (k_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot  += hv * (qw * kw) * kv;
    }
    __shared__ double sm_h[256], sm_k[256], sm_d[256];
    sm_h[tid] = h_sq; sm_k[tid] = k_sq; sm_d[tid] = dot;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_h[tid] += sm_h[tid + st];
            sm_k[tid] += sm_k[tid + st];
            sm_d[tid] += sm_d[tid + st];
        }
        __syncthreads();
    }
    const double rstd = (1.0 / sqrt(sm_h[0] / static_cast<double>(H) + static_cast<double>(eps)))
                      * (1.0 / sqrt(sm_k[0] / static_cast<double>(H) + static_cast<double>(eps)));
    const double d_scaled = sm_d[0] * rstd / sqrt(static_cast<double>(H));
    const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
    const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
    const float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (int d = tid; d < H; d += blockDim.x) {
        float hv = __bfloat162float(hs[d]);
        float vv = __bfloat162float(val[d]);
        hs[d] = __float2bfloat16(hv + gate * vv);
    }
}

// Bit-identical to rt_engram_gate_add_kernel with less FP64 work (GB10 has 1/64-rate FP64):
//   - same per-thread partial sums and the same 256-leaf pairwise tree ((tid) + (tid + st),
//     st = 128..1), but one barrier: warp 0 folds the eight warps, then finishes by shuffles;
//   - one lane computes rstd / d_scaled / gate instead of all 256 threads;
//   - WPROD: reads the precomputed product q_weight * k_weight (rt_engram_weight_product_kernel), after
//     TileKernels engram_fused_weight (MIT, (c) 2026 DeepSeek). Used only when every product is
//     exactly representable in FP32.
template <bool WPROD>
__global__ void rt_engram_gate_add_fast_kernel(
    __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ kv_25600,
    const float* __restrict__ w_prod, bool w_is_4stream, // [4, H] or [H]
    const void* __restrict__ q_weight, uint32_t q_dtype, bool q_is_4stream,
    const void* __restrict__ k_weight, uint32_t k_dtype, bool k_is_4stream,
    int M, int H, float eps,
    const int32_t* __restrict__ kv_row_map = nullptr,
    const uint8_t* __restrict__ row_image_mask = nullptr,
    const uint32_t* __restrict__ fault_flag = nullptr
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= kHcMult) return;
    if (row_image_mask != nullptr && row_image_mask[m] != 0u) return;
    if (fault_flag != nullptr) {
        uint32_t f = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(fault_flag) : "memory");
        if (f != 0u) return;
    }
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int kv_m = (kv_row_map != nullptr) ? __ldg(kv_row_map + m) : m;

    __nv_bfloat16* hs = h4 + (static_cast<size_t>(m) * kHcMult + s) * H;
    const __nv_bfloat16* ks = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(s) * H;
    const __nv_bfloat16* val = kv_25600 + static_cast<size_t>(kv_m) * kEngramKvOutDim + static_cast<size_t>(kHcMult) * H;

    double h_sq = 0.0, k_sq = 0.0, dot = 0.0;
    for (int d = tid; d < H; d += 256) {
        const double hv = static_cast<double>(__bfloat162float(hs[d]));
        const double kv = static_cast<double>(__bfloat162float(__ldg(ks + d)));
        double w;
        if constexpr (WPROD) {
            w = static_cast<double>(__ldg(w_prod + (w_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
        } else {
            const double qw = static_cast<double>(dev_load_dense_elem(q_weight, q_dtype, (q_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
            const double kw = static_cast<double>(dev_load_dense_elem(k_weight, k_dtype, (k_is_4stream ? static_cast<size_t>(s) * H : 0u) + d));
            w = qw * kw;
        }
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot  += hv * w * kv;
    }
    __shared__ double sm_acc[3][256];
    __shared__ float sm_gate;
    sm_acc[0][tid] = h_sq; sm_acc[1][tid] = k_sq; sm_acc[2][tid] = dot;
    __syncthreads();
    if (tid < 32) {
        double acc[3];
        #pragma unroll
        for (int q = 0; q < 3; ++q) {
            const double* v = sm_acc[q] + lane;
            acc[q] = ((v[0] + v[128]) + (v[64] + v[192])) + ((v[32] + v[160]) + (v[96] + v[224]));
        }
        #pragma unroll
        for (int st = 16; st > 0; st >>= 1) {
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                const double o = __shfl_down_sync(0xFFFFFFFFu, acc[q], st);
                if (lane < st) acc[q] += o;
            }
        }
        if (lane == 0) {
            const double rstd = (1.0 / sqrt(acc[0] / static_cast<double>(H) + static_cast<double>(eps)))
                              * (1.0 / sqrt(acc[1] / static_cast<double>(H) + static_cast<double>(eps)));
            const double d_scaled = acc[2] * rstd / sqrt(static_cast<double>(H));
            const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_scaled)), 1e-6f));
            const float signed_mag = (d_scaled < 0.0) ? -mag : mag;
            sm_gate = 1.0f / (1.0f + expf(-signed_mag));
        }
    }
    __syncthreads();
    const float gate = sm_gate;

    for (int d = tid; d < H; d += 256) {
        const float hv = __bfloat162float(hs[d]);
        const float vv = __bfloat162float(__ldg(val + d));
        hs[d] = __float2bfloat16(hv + gate * vv);
    }
}

// out[i] = q[i] * k[i] as FP32 over `rows` x H; *inexact counts products FP32 cannot represent.
// The gate multiplies in FP64, so an exact FP32 product gives the same bits.
__global__ void rt_engram_weight_product_kernel(
    const void* __restrict__ q_weight, uint32_t q_dtype, bool q_is_4stream,
    const void* __restrict__ k_weight, uint32_t k_dtype, bool k_is_4stream,
    float* __restrict__ out, int* __restrict__ inexact, int rows, int H
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * H; i += gridDim.x * blockDim.x) {
        const int d = i % H;
        const double p = static_cast<double>(dev_load_dense_elem(q_weight, q_dtype, q_is_4stream ? i : d))
                       * static_cast<double>(dev_load_dense_elem(k_weight, k_dtype, k_is_4stream ? i : d));
        out[i] = static_cast<float>(p);
        if (static_cast<double>(out[i]) != p) atomicAdd(inexact, 1);
    }
}
