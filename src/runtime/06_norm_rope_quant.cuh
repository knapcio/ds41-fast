// src/runtime/06_norm_rope_quant.cuh — RMSNorm, RoPE, and FP8/FP4 activation quantizers
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/06_norm_rope_quant.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 3. Generic RMSNorm (in-place / out-of-place BF16), RoPE, & FP8/FP4 Quantizers
// ============================================================================
// Fused RMSNorm + Block-32 MXFP8 Quantizer for small/medium D (e.g. d_qr_ [M, 1280], D <= 2048, D%32==0)!
// Single pass over DRAM (holds normalized row in 2.5 KB SMEM -> eliminates 2nd DRAM read + 1 launch/layer!).
// Pass 24C: WRITE_BF16=false skips dead BF16 writeback when caller only consumes MXFP8+scale (e.g., SP `qr_sp`).
template <bool WRITE_BF16 = true>
__global__ void rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel(
    __nv_bfloat16* __restrict__ x,  // [M, D] in-place
    const void* __restrict__ w,     // [D]
    uint32_t w_dtype,
    uint8_t* __restrict__ x_fp8,    // [M, D]
    uint8_t* __restrict__ x_scale,  // [M, D/32]
    int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;

    __shared__ __align__(16) __nv_bfloat16 sm_x[2048];
    __shared__ double sm_sq[8];
    __shared__ float  sm_inv_rms;

    const int n8 = D >> 3;
    uint4* sm4 = reinterpret_cast<uint4*>(sm_x);
    const uint4* x4 = reinterpret_cast<const uint4*>(xm);

    double sq = 0.0;
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = __ldg(x4 + i);
        sm4[i] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        sq += static_cast<double>(lsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        const double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3])
                         + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
        sm_inv_rms = static_cast<float>(
            1.0 / sqrt(tot / static_cast<double>(D) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    // Normalize + vectorized write BF16 (uint2 = 8B) + block-32 MXFP8 quant (uint32 = 4B)!
    // 8 threads per block-32 (4 elems/thread), 32 groups per 256-thread CTA!
    const int d_blks = D >> 5;
    const int grp = tid >> 3;  // 0..31
    const int sub = tid & 7;   // 0..7
    for (int kb = grp; kb < d_blks; kb += 32) {
        const int col = kb * 32 + sub * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + col);
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        float nw0, nw1, nw2, nw3;
        if (w_dtype == ds41::pack::DTYPE_BF16) {
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(w) + col));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            nw0 = fw0.x; nw1 = fw0.y; nw2 = fw1.x; nw3 = fw1.y;
        } else {
            nw0 = dev_load_dense_elem(w, w_dtype, col + 0);
            nw1 = dev_load_dense_elem(w, w_dtype, col + 1);
            nw2 = dev_load_dense_elem(w, w_dtype, col + 2);
            nw3 = dev_load_dense_elem(w, w_dtype, col + 3);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(nw0 * (fx0.x * inv_rms), nw1 * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(nw2 * (fx1.x * inv_rms), nw3 * (fx1.y * inv_rms));
        if constexpr (WRITE_BF16) {
            ds41::prim::st_global_u2(xm + col, make_uint2(
                ds41::prim::bf16x2_to_u32(b0),
                ds41::prim::bf16x2_to_u32(b1)));
        }

#if DS41_HAS_PTX92_DEQUANT
        const __nv_bfloat162 amax_b2 = __hmax2(__habs2(b0), __habs2(b1));
        const float2 af = __bfloat1622float2(amax_b2);
        float amax = fmaxf(af.x, af.y);
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
        const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(
            ds41::prim::bf16x2_to_u32(b0), ds41::prim::bf16x2_to_u32(b1), inv_bf2);
        ds41::prim::st_global_u32(x_fp8 + static_cast<size_t>(m) * D + col, pk4);
#else
        const float2 fy0 = __bfloat1622float2(b0);
        const float2 fy1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.x * inv_s)));
        const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.y * inv_s)));
        const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.x * inv_s)));
        const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * D + col) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
#endif
        if (sub == 0) x_scale[static_cast<size_t>(m) * d_blks + kb] = s;
    }
}

// Fused Sliding-Window KV RMSNorm + Tail-64 RoPE + Block-32 FP8 Quant-Dequant for D=512!
// Replaces 3 separate kernels (80 fewer launches/step + 3x fewer DRAM passes on d_kv_win_cur_!).
__global__ void rt_kv_win_norm_rope_fp8qdq_kernel(
    __nv_bfloat16* __restrict__ x,          // [M, 512] in-place
    const void* __restrict__ w,             // [512]
    uint32_t w_dtype,
    const int32_t* __restrict__ positions,  // [M]
    const float* __restrict__ freqs32,      // [32]
    int M, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * kHeadDim;

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ double sm_sq[8];

    // 1. Load 512 BF16 (64 uint4s -> tid < 64) + exact FP64 sum_sq
    double sq = 0.0;
    if (tid < 64) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + tid);
        reinterpret_cast<uint4*>(sm_x)[tid] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        sq = static_cast<double>(lsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    const double tot = sm_sq[0] + sm_sq[1];
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(tot / static_cast<double>(kHeadDim) + static_cast<double>(eps)));

    // 2. Apply RMSNorm in SMEM (2 elems/thread)
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int d = k * 256 + tid;
        const float nw = dev_load_dense_elem(w, w_dtype, d);
        sm_x[d] = __float2bfloat16(nw * (__bfloat162float(sm_x[d]) * inv_rms));
    }
    __syncthreads();

    // 3. Apply Tail-64 RoPE in SMEM (tid < 32)
    if (tid < 32) {
        const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const int d0 = (kHeadDim - 64) + 2 * tid;
        const float x0 = __bfloat162float(sm_x[d0]);
        const float x1 = __bfloat162float(sm_x[d0 + 1]);
        sm_x[d0]     = __float2bfloat16(x0 * cs - x1 * sn);
        sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
    }
    __syncthreads();

    // 4. Block-32 FP8 Quant-Dequant in SMEM (16 blocks of 32 -> 2 blocks per warp!) + coalesced uint4 store!
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kb = it * 8 + wid;
        const int col = kb * 32 + lane;
        const __nv_bfloat16 xb = sm_x[col];
        const float v = __bfloat162float(xb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
        sm_x[col] = ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
#else
        const float sc = dev_ue8m0_to_float(s);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        sm_x[col] = __float2bfloat16(dev_fp8_e4m3_to_float(q) * sc);
#endif
    }
    __syncthreads();
    if (tid < 64) {
        reinterpret_cast<uint4*>(xm)[tid] = reinterpret_cast<const uint4*>(sm_x)[tid];
    }
}

__global__ void rt_rmsnorm_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x, // [M, D]
    const void* __restrict__ w,    // [D]
    uint32_t w_dtype,
    int M, int D, float eps,
    // Numerical quarantine: host-mapped words, set to fault_seq when a row's sum of squares is
    // NaN/Inf. Row m belongs to fault_rows[m], or to fault_slot when fault_rows is null.
    // pair_positions: 2:1 pooled rows. Only a row at an odd position holds a latent; the others
    // hold whatever was in the buffer before and must not be reported.
    uint32_t* __restrict__ slot_fault = nullptr,
    const int32_t* __restrict__ fault_rows = nullptr,
    int fault_slot = -1,
    const int32_t* __restrict__ pair_positions = nullptr,
    uint32_t fault_seq = 1u,
    uint32_t* __restrict__ slot_fault_pos = nullptr,
    const int32_t* __restrict__ fault_positions = nullptr,
    const uint32_t* __restrict__ fault_seq_ptr = nullptr
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;

    double sum_sq = 0.0;
    for (int d = tid; d < D; d += blockDim.x) {
        double v = static_cast<double>(__bfloat162float(xm[d]));
        sum_sq += v * v;
    }
    __shared__ double sm[256];
    sm[tid] = sum_sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (slot_fault != nullptr && tid == 0 && !isfinite(sm[0]) &&
        (pair_positions == nullptr || (pair_positions[m] & 1) != 0)) {
        const int slot = (fault_rows != nullptr) ? fault_rows[m] : fault_slot;
        if (slot >= 0 && slot < kMaxSlots) {
            if (slot_fault_pos != nullptr) {
                const uint32_t fpos = (fault_positions != nullptr && fault_positions[m] >= 0)
                    ? static_cast<uint32_t>(fault_positions[m])
                    : 0u;
                atomicMin_system(slot_fault_pos + slot, fpos);
                __threadfence_system();
            }
            slot_fault[slot] = (fault_seq_ptr != nullptr) ? *fault_seq_ptr : fault_seq;
        }
    }
    const float inv_rms = static_cast<float>(
        1.0 / sqrt(sm[0] / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = tid; d < D; d += blockDim.x) {
        float nw = dev_load_dense_elem(w, w_dtype, d);
        xm[d] = __float2bfloat16(nw * (__bfloat162float(xm[d]) * inv_rms));
    }
}

// Vectorized Fused RMSNorm-Scale (using precomputed x_rsqrt) + Block-32 MXFP8 Quantization!
// 8 threads per block-32 (4 BF16s/thread = uint2 load/store + 32-bit packed FP8 store!).
__global__ void rt_rmsnorm_scale_and_quant_fp8_kernel(
    __nv_bfloat16* __restrict__ x,          // [M, K] in-place: x_pre -> x_norm
    const float* __restrict__ x_rsqrt,      // [M]
    const __nv_bfloat16* __restrict__ nw,   // [K] BF16 norm weight
    uint8_t* __restrict__ x_fp8,            // [M, K]
    uint8_t* __restrict__ x_scale,          // [M, K/32]
    int M, int K
) {
    const int k_blocks = K >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 3)
                         + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7; // 0..7 (4 elems each = 32 elems!)
    if (blk_global >= M * k_blocks) return;

    const int m = blk_global / k_blocks;
    const int kb = blk_global - m * k_blocks;
    const int col = kb * 32 + sub * 4;
    const float inv_rms = __ldg(x_rsqrt + m);

    const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(m) * K + col);
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(nw + col));
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
    const uint2 yv = make_uint2(ds41::prim::bf16x2_to_u32(b0),
                                ds41::prim::bf16x2_to_u32(b1));
    ds41::prim::st_global_u2(x + static_cast<size_t>(m) * K + col, yv);

#if DS41_HAS_PTX92_DEQUANT
    const __nv_bfloat162 amax_b2 = __hmax2(__habs2(b0), __habs2(b1));
    const float2 af = __bfloat1622float2(amax_b2);
    float amax = fmaxf(af.x, af.y);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
    const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
    const uint32_t pk4 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(yv.x, yv.y, inv_bf2);
    ds41::prim::st_global_u32(x_fp8 + static_cast<size_t>(m) * K + col, pk4);
#else
    const float2 fy0 = __bfloat1622float2(b0);
    const float2 fy1 = __bfloat1622float2(b1);
    float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
    const float inv_s = dev_ue8m0_to_inv_float(s);
    const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.x * inv_s)));
    const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.y * inv_s)));
    const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.x * inv_s)));
    const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * K + col) =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
#endif
    if (sub == 0) {
        x_scale[static_cast<size_t>(m) * k_blocks + kb] = s;
    }
}

#include "ds41_tap_quant.cuh"

[[maybe_unused]] __global__ void rt_act_quant_dequant_fp8_inplace_kernel(
    __nv_bfloat16* __restrict__ x, // [M, K]
    int M, int K
) {
    const int k_blocks = K >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                         + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk_global >= M * k_blocks) return;

    const int m = blk_global / k_blocks;
    const int kb = blk_global - m * k_blocks;
    const size_t idx = static_cast<size_t>(m) * K + kb * 32 + lane;
    const __nv_bfloat16 xb = x[idx];
    const float v = __bfloat162float(xb);
    const float amax = ds41::prim::warp_amax_f32_full(v);
    const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
    const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
    x[idx] = ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
#else
    const float sc = dev_ue8m0_to_float(s);
    const float inv_s = dev_ue8m0_to_inv_float(s);
    const uint8_t q = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
    x[idx] = __float2bfloat16(dev_fp8_e4m3_to_float(q) * sc);
#endif
}

// Block-32 UE8M0 FP4 quant-dequant in-place (for index_q and index_k)
__global__ void rt_fp4_quant_dequant_ue8m0_inplace_kernel(
    __nv_bfloat16* __restrict__ x, // [N_vecs, D] (D multiple of 32)
    int N_vecs, int D
) {
    const int d_blocks = D >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                         + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk_global >= N_vecs * d_blocks) return;

    const int v_idx = blk_global / d_blocks;
    const int db = blk_global - v_idx * d_blocks;
    const size_t idx = static_cast<size_t>(v_idx) * D + db * 32 + lane;
    const float v = __bfloat162float(x[idx]);
    const float amax = ds41::prim::warp_amax_f32_full(v);
    const uint8_t s = dev_ue8m0_from_amax_fp4(amax);
    const float sc = dev_ue8m0_to_float(s);
    const float inv_s = dev_ue8m0_to_inv_float(s);
    const float q = dev_quant_fp4_e2m1_scalar(v * inv_s);
    x[idx] = __float2bfloat16(q * sc);
}

// Exact RoPE / Inverse-RoPE on the LAST 64 dims (`[D - 64 .. D)`) of BF16 tensor [M, H, D]
// Vectorized bfloat162 + sincosf + multi-head-per-CTA (threadIdx.y handles multiple heads!)
__global__ void rt_rope_tail64_bf16_kernel(
    __nv_bfloat16* __restrict__ x,        // [M, num_heads, D]
    const int32_t* __restrict__ positions,// [M]
    const float* __restrict__ freqs32,    // [32]
    int M, int num_heads, int D, bool inverse
) {
    const int m = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    const int pair = static_cast<int>(threadIdx.x); // 0..31
    if (m >= M || h >= num_heads || pair >= 32) return;

    const float angle = static_cast<float>(__ldg(positions + m)) * __ldg(freqs32 + pair);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    if (inverse) sn = -sn;

    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(
        x + (static_cast<size_t>(m) * num_heads + h) * D + (D - 64)) + pair;
    const float2 v = __bfloat1622float2(*p2);
    // Match exact rt_prefill_rope_tail64_bf16_kernel FMA contraction (0-ULP bit-exact!)
    const float out_x = __fmaf_rn(cs, v.x, -__fmul_rn(sn, v.y));
    const float out_y = __fmaf_rn(cs, v.y,  __fmul_rn(sn, v.x));
    *p2 = __floats2bfloat162_rn(out_x, out_y);
}

