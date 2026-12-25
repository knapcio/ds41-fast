#pragma once

// ============================================================================
// include/ds41_decode_moe_opt.cuh — Pass 13C Blackwell GB10 (sm_121a) 0-ULP
//   Exact Decode MoE (M=1..96) Bandwidth Optimization
//
// Target hardware: NVIDIA GB10 (sm_121a), 48 SMs, 24 MiB L2, 96 KiB SMEM/SM,
//                  ~239-262 GB/s cold DRAM (`ld.global.L2::cache_hint`).
//
// Guarantees:
//   - 100% lossless / 0-ULP bit-exact parity against baseline decode MoE
//     kernels in `src/ds41_tp4_runtime.cu` (exact FP8+UE8M0 intermediate and
//     exact FP32 canonical ascending-expert-ID accumulation).
//   - 100% strict batch-invariance (M=1 vs M=6 vs M=48 token-identical bits).
//   - 100% CUDA-Graph capture safe (self-resetting ticket buffers, dynamic
//     `*d_num_active` persistent work-stealing, zero host syncs).
//   - Supports `I_rank = 576` (DeepSeek-V4.1-Flash-1214 TP4), `I_rank = 768`
//     (world_size 3, geometry in ds41_moe_w2_geom.hpp, not yet measured on GB10)
//     and `I_rank = 512`, and BOTH hybrid `DTYPE_SCALE_HYB` (1-bit/2-bit/raw)
//     and uncompressed `F8_E8M0` (`s*_offs == nullptr`).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace ds41::decode_moe_opt {

// Critical Blackwell sm_121a PDL policy: PDL is compiled IN ONLY for M <= 16
// decode and compiled OUT completely for M >= 17.
inline constexpr int kPdlMaxM = 16;

inline bool decode_pdl_env_default() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("DS41_DECODE_PDL");
        if (!v || !*v) return true; // default ON for M <= 16
        return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

inline bool decode_pdl_enabled(int M, int pdl_override = -1) {
    if (M < 1 || M > kPdlMaxM) return false;
    if (pdl_override >= 0) return (pdl_override != 0);
    return decode_pdl_env_default();
}

namespace detail {

template <bool USE_PDL>
__device__ __forceinline__ void pdl_wait() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

template <bool USE_PDL, typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_pdl_kernel(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    void (*kernel)(ExpTypes...), ActTypes&&... args
) {
    if constexpr (USE_PDL) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
        return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
    } else {
        kernel<<<grid, block, smem, stream>>>(std::forward<ActTypes>(args)...);
        return cudaPeekAtLastError();
    }
}

using ds41::prim::evict_first_pol;
using ds41::prim::evict_last_pol;
using ds41::prim::ld_u4_pol;
using ds41::prim::ld_u4_l1na_pol;
using ds41::prim::ld_f4_cg_pol;

__device__ __forceinline__ void st_f4_pol(float4* ptr, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

using ds41::prim::st_f4_cg_pol;
using ds41::prim::st_u8_pol;

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *reinterpret_cast<volatile const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}

template <int BYTE_ID>
__device__ __forceinline__ void mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0),
          "r"(sfb_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}

using ds41::prim::ue8m0_from_amax_fp8;
using ds41::prim::ue8m0_to_inv_float;
using ds41::prim::float_to_fp8_e4m3;

__device__ __forceinline__ float exact1214_swiglu_rw(float ga, float ua, float rw) {
    float g_bf = __bfloat162float(__float2bfloat16(ga));
    float u_bf = __bfloat162float(__float2bfloat16(ua));
    g_bf = fminf(g_bf, kSwiGluLimit);
    u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
    float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
    return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(p + 0))
         | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
         | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
         | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ uint32_t read_4sc_hoisted(
    const uint8_t* sp, uint8_t mode, uint8_t base, int kb0, int k_blks
) {
    if (mode == 255u) {
        const uint8_t* p = sp + kb0;
        if (kb0 + 4 <= k_blks && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (mode == 1u) {
        const uint32_t b = base;
        const uint32_t bits = (__ldg(sp + 2 + (kb0 >> 3)) >> (kb0 & 7)) & 0x0Fu;
        uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((bits >> 0) & 1u)) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((bits >> 1) & 1u)) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((bits >> 2) & 1u)) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((bits >> 3) & 1u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if (mode == 2u) {
        const uint32_t b = base;
        const uint32_t byte = __ldg(sp + 2 + (kb0 >> 2));
        uint32_t s0 = (kb0 + 0 < k_blks) ? (b + ((byte >> 0) & 3u)) : 127u;
        uint32_t s1 = (kb0 + 1 < k_blks) ? (b + ((byte >> 2) & 3u)) : 127u;
        uint32_t s2 = (kb0 + 2 < k_blks) ? (b + ((byte >> 4) & 3u)) : 127u;
        uint32_t s3 = (kb0 + 3 < k_blks) ? (b + ((byte >> 6) & 3u)) : 127u;
        return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    const uint8_t* p = sp + 1 + kb0;
    uint32_t s0 = (kb0 + 0 < k_blks) ? __ldg(p + 0) : 127u;
    uint32_t s1 = (kb0 + 1 < k_blks) ? __ldg(p + 1) : 127u;
    uint32_t s2 = (kb0 + 2 < k_blks) ? __ldg(p + 2) : 127u;
    uint32_t s3 = (kb0 + 3 < k_blks) ? __ldg(p + 3) : 127u;
    return s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

template <int K_BLKS>
__device__ __forceinline__ void decode_row_scales_k(
    const uint8_t* s2_e, const uint32_t* o2_e, int gn, int N,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) {
    static_assert(K_BLKS == 16 || K_BLKS == 18);
    w0 = w1 = w2 = w3 = w4 = 0x7F7F7F7Fu;
    if (gn >= N) return;
    if (o2_e == nullptr) {
        const uint8_t* p = s2_e + static_cast<size_t>(gn) * K_BLKS;
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        if constexpr (K_BLKS == 18) {
            w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
        }
        return;
    }
    const uint8_t* sp = s2_e + __ldg(o2_e + gn);
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t b0 = __ldg(sp + 2), b1 = __ldg(sp + 3);
        auto p4_1 = [&](uint32_t bits) -> uint32_t {
            return (base + ((bits >> 0) & 1u)) | ((base + ((bits >> 1) & 1u)) << 8)
                 | ((base + ((bits >> 2) & 1u)) << 16) | ((base + ((bits >> 3) & 1u)) << 24);
        };
        w0 = p4_1(b0); w1 = p4_1(b0 >> 4); w2 = p4_1(b1); w3 = p4_1(b1 >> 4);
        if constexpr (K_BLKS == 18) {
            const uint32_t b2 = __ldg(sp + 4);
            w4 = (base + (b2 & 1u)) | ((base + ((b2 >> 1) & 1u)) << 8) | 0x7F7F0000u;
        }
    } else if (mode == 2u) {
        const uint32_t base = __ldg(sp + 1);
        auto p4_2 = [&](uint32_t byte) -> uint32_t {
            return (base + ((byte >> 0) & 3u)) | ((base + ((byte >> 2) & 3u)) << 8)
                 | ((base + ((byte >> 4) & 3u)) << 16) | ((base + ((byte >> 6) & 3u)) << 24);
        };
        w0 = p4_2(__ldg(sp + 2)); w1 = p4_2(__ldg(sp + 3));
        w2 = p4_2(__ldg(sp + 4)); w3 = p4_2(__ldg(sp + 5));
        if constexpr (K_BLKS == 18) {
            const uint32_t b4 = __ldg(sp + 6);
            w4 = (base + (b4 & 3u)) | ((base + ((b4 >> 2) & 3u)) << 8) | 0x7F7F0000u;
        }
    } else {
        const uint8_t* p = sp + 1;
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        if constexpr (K_BLKS == 18) {
            w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
        }
    }
}

// Same decoding for 24-block rows (I_rank = 768), six words. Rows past N read as scale 1.
__device__ __forceinline__ void decode_row_scales_24(
    const uint8_t* s2_e, const uint32_t* o2_e, int gn, int N, uint32_t (&w)[6]
) {
    if (gn >= N) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) w[i] = 0x7F7F7F7Fu;
        return;
    }
    const uint8_t* sp = (o2_e != nullptr) ? (s2_e + __ldg(o2_e + gn)) : (s2_e + static_cast<size_t>(gn) * 24u);
    const uint8_t mode = (o2_e != nullptr) ? __ldg(sp) : static_cast<uint8_t>(255u);
    const uint8_t base = (mode == 1u || mode == 2u) ? __ldg(sp + 1) : static_cast<uint8_t>(0u);
    #pragma unroll
    for (int i = 0; i < 6; ++i) w[i] = read_4sc_hoisted(sp, mode, base, i * 4, 24);
}

// Chunked decoding for multi-chunk rows (K_TOTAL_BLKS = 36 for I_rank=1152, or 72 for I_rank=2304):
// decodes 18 blocks [kc*18 .. kc*18+17] into 5 packed uint32_t words (`w0..w3` = 16 blocks,
// `w4.lo16` = blocks 16..17, `w4.hi16` = 0x7F7F).
// Supports raw UE8M0 (`o2_e == nullptr`), hybrid mode 0 (raw), mode 1 (5 or 9 bytes), and
// mode 2 (9 or 18 bytes). Rows past N read as scale 1 (0x7F).
template <int K_TOTAL_BLKS = 36>
__device__ __forceinline__ void decode_row_scales_chunk(
    const uint8_t* s2_e, const uint32_t* o2_e, int gn, int N, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) {
    static_assert(K_TOTAL_BLKS == 36 || K_TOTAL_BLKS == 72);
    w0 = w1 = w2 = w3 = w4 = 0x7F7F7F7Fu;
    if (gn >= N) return;
    const int blk_off = kc * 18;
    if (o2_e == nullptr) {
        const uint8_t* p = s2_e + static_cast<size_t>(gn) * K_TOTAL_BLKS + blk_off;
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
        return;
    }
    const uint8_t* sp = s2_e + __ldg(o2_e + gn);
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint32_t base = __ldg(sp + 1);
        const int byte_idx  = blk_off >> 3;
        const int bit_shift = blk_off & 7;
        const uint32_t raw24 = static_cast<uint32_t>(__ldg(sp + 2 + byte_idx))
                             | (static_cast<uint32_t>(__ldg(sp + 3 + byte_idx)) << 8)
                             | (static_cast<uint32_t>(__ldg(sp + 4 + byte_idx)) << 16);
        const uint32_t cb = (raw24 >> bit_shift) & 0x3FFFFu;
        auto p4_1 = [&](uint32_t b) -> uint32_t {
            return (base + ((b >> 0) & 1u)) | ((base + ((b >> 1) & 1u)) << 8)
                 | ((base + ((b >> 2) & 1u)) << 16) | ((base + ((b >> 3) & 1u)) << 24);
        };
        w0 = p4_1(cb >> 0);
        w1 = p4_1(cb >> 4);
        w2 = p4_1(cb >> 8);
        w3 = p4_1(cb >> 12);
        w4 = (base + ((cb >> 16) & 1u)) | ((base + ((cb >> 17) & 1u)) << 8) | 0x7F7F0000u;
    } else if (mode == 2u) {
        const uint32_t base = __ldg(sp + 1);
        const int byte_idx  = (kc * 9) >> 1;
        const int bit_shift = (kc & 1) * 4;
        const uint8_t* bp   = sp + 2 + byte_idx;
        const uint64_t raw40 = static_cast<uint64_t>(__ldg(bp + 0))
                             | (static_cast<uint64_t>(__ldg(bp + 1)) << 8)
                             | (static_cast<uint64_t>(__ldg(bp + 2)) << 16)
                             | (static_cast<uint64_t>(__ldg(bp + 3)) << 24)
                             | (static_cast<uint64_t>(__ldg(bp + 4)) << 32);
        const uint64_t cb = raw40 >> bit_shift;
        auto p4_2 = [&](uint32_t byte) -> uint32_t {
            return (base + ((byte >> 0) & 3u)) | ((base + ((byte >> 2) & 3u)) << 8)
                 | ((base + ((byte >> 4) & 3u)) << 16) | ((base + ((byte >> 6) & 3u)) << 24);
        };
        w0 = p4_2(static_cast<uint32_t>(cb >> 0));
        w1 = p4_2(static_cast<uint32_t>(cb >> 8));
        w2 = p4_2(static_cast<uint32_t>(cb >> 16));
        w3 = p4_2(static_cast<uint32_t>(cb >> 24));
        w4 = (base + static_cast<uint32_t>((cb >> 32) & 3u))
           | ((base + static_cast<uint32_t>((cb >> 34) & 3u)) << 8)
           | 0x7F7F0000u;
    } else {
        const uint8_t* p = sp + 1 + blk_off;
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
    }
}

__device__ __forceinline__ void decode_row_scales_36_chunk(
    const uint8_t* s2_e, const uint32_t* o2_e, int gn, int N, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) {
    decode_row_scales_chunk<36>(s2_e, o2_e, gn, N, kc, w0, w1, w2, w3, w4);
}

} // namespace detail

// ============================================================================
// 1a. Decode W1+W3 Low-M (M <= 12): Simultaneous 256B W1+W3 Burst + M_TILE=8
//     (20.7 KB SMEM -> TRUE 4 CTAs/SM on GB10 vs baseline's 3 CTAs/SM!)
//     + Warp-Register Mode-1 Hybrid Scale Preload + PTX `scale_vec::1X`
//     byte_id=0..3 + `evict_last` L2-hot output stores!
//     - 100% 0-ULP bit-exact to `rt_moe_exact1214_w1w3_swiglu_quant_kernel`!
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void rt_moe_decode_w1w3_p13c_k16_m8_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ sparse_ei_map = nullptr
) {
    using namespace detail;
    constexpr int M_TILE = 8;

    const int n_act = *d_num_active;
    if (n_act <= 0) return;
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const int total_tasks = n_act * n_ntiles;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int hw = lane >> 4;     // 0..1 (16 lanes x 16B = 256B contiguous burst!)
    const int hl = lane & 15;     // 0..15
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int k_blocks = K >> 5;  // 160
    const int k_steps = k_blocks >> 4; // 10 for K=5120
    const int row_u4_stride = K >> 5;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    // 4 KB smA + 8 KB smW1 + 8 KB smW3 = 20 KB (+ ~200 B meta = 20.7 KB -> TRUE 4 CTAs/SM!)
    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32];  // 4 KB
            uint4 smW1[32][16];     // 8 KB
            uint4 smW3[32][16];     // 8 KB
        } p;
        float smAct[M_TILE][36];    // 1.15 KB (16B-aligned, 0 bank conflicts!)
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int raw_ei = task / n_ntiles;
        const int nb = task - raw_ei * n_ntiles;
        const int ei = (sparse_ei_map != nullptr) ? __ldg(sparse_ei_map + raw_ei) : raw_ei;
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e = w1_ptrs[e];
        const uint8_t* s1_e = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e = w3_ptrs[e];
        const uint8_t* s3_e = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

        // Hoist hybrid scale row pointers ONCE per task (overlapped with smW loads before __syncthreads()!)
        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);
        const uint8_t* sp1_row = nullptr;
        const uint8_t* sp3_row = nullptr;
        uint8_t mode1_row = 255u, base1_row = 0u;
        uint8_t mode3_row = 255u, base3_row = 0u;
        if (gn_g_valid) {
            if (o1_e != nullptr) {
                sp1_row   = s1_e + __ldg(o1_e + gn_g);
                mode1_row = __ldg(sp1_row);
                if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
            } else {
                sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
            }
            if (o3_e != nullptr) {
                sp3_row   = s3_e + __ldg(o3_e + gn_g);
                mode3_row = __ldg(sp3_row);
                if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
            } else {
                sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
            }
        }

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.p.smA[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < M_TILE) {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 16;

                // 1. Load L2-hot active A rows + packed uint4 x_scale
                const int tot_a = m_valid * 32;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 5, c16 = u & 31;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                    smSFA[tid][0] = sv.x; smSFA[tid][1] = sv.y; smSFA[tid][2] = sv.z; smSFA[tid][3] = sv.w;
                }

                // 2. Simultaneous 256B contiguous W1+W3 bursts + overlapped hybrid scale loads!
                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    const int r = r2 * 2 + hw;
                    const int lr = warp_id * 8 + r;
                    const bool ok = warp_full8 || (warp_n_base + r < N);
                    uint4 v1 = ok ? ld_u4_pol(w1_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    uint4 v3 = ok ? ld_u4_pol(w3_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    const int sw = hl ^ (lr & 7);
                    sm.p.smW1[lr][sw] = v1;
                    sm.p.smW3[lr][sw] = v3;
                }
                const uint32_t my_sf1 = gn_g_valid
                    ? read_4sc_hoisted(sp1_row, mode1_row, base1_row, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = gn_g_valid
                    ? read_4sc_hoisted(sp3_row, mode3_row, base3_row, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                __syncthreads();

                // 3. Broadcast 4x packed UE8M0 scale words ONCE, then 16x PTX byte_id MMAs!
                const uint32_t sf1_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3)
                };
                const uint32_t sf3_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3)
                };
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sfa_pk  = smSFA[g][q];
                    const uint32_t sfb1_pk = sf1_q[q];
                    const uint32_t sfb3_pk = sf3_q[q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                        const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                        const uint32_t pk1 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)), 0x5410u);
                        const uint32_t pk3 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)), 0x5410u);
                        uint32_t b1_0, b1_1, b3_0, b3_1;
                        expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                        expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                        const int ar = a_lane_r & 7;
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                        a1 = 0u; a3 = 0u;
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(g0, g1, g2, g3, a0, a1, a2, a3, b1_0, b1_1, sfa_pk, sfb1_pk);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(u0, u1, u2, u3, a0, a1, a2, a3, b3_0, b3_1, sfa_pk, sfb3_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
                __syncthreads();
            }

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = sm_rw[g];
                sm.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// 1a-p15i. Decode W1+W3 M==1 / Non-1024K: K16 Sequential W1->W3 Software-Pipelined
//          `ld.global.L1::no_allocate.L2::cache_hint` (4 CTAs/SM, 16.7 KB SMEM,
//          0 spills) + Iter-0 Static (0 atomic contention) + sm_121a PDL!
// ============================================================================
template <int M_TILE = 16, bool USE_PDL = false>
__global__ __launch_bounds__(128, 4)
void rt_moe_decode_w1w3_p15i_k16seq_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ sparse_ei_map = nullptr
) {
    using namespace detail;
    static_assert(M_TILE == 8 || M_TILE == 16);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int hl = lane & 15;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_blocks = K >> 5;
    const int k_steps = k_blocks >> 4;
    const int row_u4_stride = K >> 5;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<USE_PDL>();

    const int n_act = *d_num_active;
    if (n_act <= 0) {
        pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const int total_tasks = n_act * n_ntiles;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32]; // 4 KB (M8) or 8 KB (M16)
            uint4 smW[32][16];     // 8 KB
        } p;
        float smAct[M_TILE][36];
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (first_iter) {
                task = static_cast<int>(blockIdx.x);
                first_iter = 0;
            } else {
                if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int raw_ei = task / n_ntiles;
        const int nb = task - raw_ei * n_ntiles;
        const int ei = (sparse_ei_map != nullptr) ? __ldg(sparse_ei_map + raw_ei) : raw_ei;
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e = w1_ptrs[e];
        const uint8_t* s1_e = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e = w3_ptrs[e];
        const uint8_t* s3_e = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        auto issue_w = [&](const uint4* w_base, int kb0, uint64_t pol, uint4 out_reg[4]) {
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                const int r = r2 * 2 + hw;
                out_reg[r2] = (warp_full8 || (warp_n_base + r < N))
                    ? ld_u4_l1na_pol(w_base + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_w = [&](const uint4 reg[4]) {
            #pragma unroll
            for (int r2 = 0; r2 < 4; ++r2) {
                const int lr = warp_id * 8 + r2 * 2 + hw;
                sm.p.smW[lr][hl ^ (lr & 7)] = reg[r2];
            }
        };

        // Issue W1[0] immediately before hybrid scale pointer chasing
        uint4 wreg[4];
        const uint64_t w_pol0 = (M_TILE >= m_cnt) ? ef : el;
        issue_w(w1_warp, 0, w_pol0, wreg);

        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);
        const uint8_t* sp1_row = nullptr;
        const uint8_t* sp3_row = nullptr;
        uint8_t mode1_row = 255u, base1_row = 0u;
        uint8_t mode3_row = 255u, base3_row = 0u;
        if (gn_g_valid) {
            if (o1_e != nullptr) {
                sp1_row   = s1_e + __ldg(o1_e + gn_g);
                mode1_row = __ldg(sp1_row);
                if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
            } else {
                sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
            }
            if (o3_e != nullptr) {
                sp3_row   = s3_e + __ldg(o3_e + gn_g);
                mode3_row = __ldg(sp3_row);
                if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
            } else {
                sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
            }
        }

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;
            if (m_off > 0) issue_w(w1_warp, 0, w_pol, wreg);

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.p.smA[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < M_TILE) {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a = [&](int kb0) {
                const int tot_a = m_valid * 32;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 5, c16 = u & 31;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                    smSFA[tid][0] = sv.x; smSFA[tid][1] = sv.y; smSFA[tid][2] = sv.z; smSFA[tid][3] = sv.w;
                }
            };

            const int sfa_row = (M_TILE == 8) ? g : ((t & 1) ? (g + 8) : g);
            const int ar_map  = (M_TILE == 8) ? (a_lane_r & 7) : a_lane_r;

            auto run_16_mma = [&](float& d0, float& d1, float& d2, float& d3, uint32_t my_sf) {
                const uint32_t sf_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf, g * 4 + 3)
                };
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sfa_pk = smSFA[sfa_row][q];
                    const uint32_t sfb_pk = sf_q[q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.p.smW[col_w][swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar_map][ac ^ (ar_map & 7)]);
                        if constexpr (M_TILE == 8) { a1 = 0u; a3 = 0u; }
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            load_a(0);
            uint32_t my_sf = gn_g_valid ? read_4sc_hoisted(sp1_row, mode1_row, base1_row, t * 4, k_blocks) : 0x7F7F7F7Fu;
            store_w(wreg);
            __syncthreads();

            // Pass 1: W1 sequential across all K-steps
            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 16;
                uint32_t nxt_sf;
                if (ks + 1 < k_steps) {
                    issue_w(w1_warp, kb0 + 16, w_pol, wreg);
                    nxt_sf = gn_g_valid ? read_4sc_hoisted(sp1_row, mode1_row, base1_row, kb0 + 16 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                } else {
                    issue_w(w3_warp, 0, w_pol, wreg);
                    nxt_sf = gn_g_valid ? read_4sc_hoisted(sp3_row, mode3_row, base3_row, t * 4, k_blocks) : 0x7F7F7F7Fu;
                }
                run_16_mma(g0, g1, g2, g3, my_sf);
                my_sf = nxt_sf;
                __syncthreads();
                store_w(wreg);
                load_a((ks + 1 < k_steps) ? (kb0 + 16) : 0);
                __syncthreads();
            }

            // Pass 2: W3 sequential across all K-steps
            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 16;
                uint32_t nxt_sf = 0x7F7F7F7Fu;
                if (ks + 1 < k_steps) {
                    issue_w(w3_warp, kb0 + 16, w_pol, wreg);
                    nxt_sf = gn_g_valid ? read_4sc_hoisted(sp3_row, mode3_row, base3_row, kb0 + 16 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                }
                run_16_mma(u0, u1, u2, u3, my_sf);
                my_sf = nxt_sf;
                if (ks + 1 < k_steps) {
                    __syncthreads();
                    store_w(wreg);
                    load_a(kb0 + 16);
                    __syncthreads();
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = sm_rw[g];
                sm.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            if constexpr (M_TILE == 16) {
                const int lr1 = g + 8;
                if (lr1 < m_valid) {
                    const float rw = sm_rw[lr1];
                    sm.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2, u2, rw);
                    sm.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3, u3, rw);
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
    pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 1b. Decode W1+W3 (M = 2..96): Pass 15I Sequential W1->W3 Full-Warp 512B Burst
//     + `ld.global.L1::no_allocate.L2::cache_hint` + W1[0] Pre-Scale Overlap
//     + Iter-0 Static (0 startup atomic contention) + sm_121a PDL (M <= 16)!
//     - Streaming ALL K-steps of W1 contiguously before W3 keeps LPDDR5X banks
//       open and saves -0.56 to -0.76 ms/40L at C1 M=6, -0.23 to -0.44 ms/40L
//       at M=8..16, with 0 spills and 0-ULP bit-exact parity!
// ============================================================================
template <int M_TILE, bool USE_PDL = false>
__global__ __launch_bounds__(128, (M_TILE == 4 ? 4 : 3))
void rt_moe_decode_w1w3_p13c_k32pp_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ sparse_ei_map = nullptr
) {
    using namespace detail;
    static_assert(M_TILE == 4 || M_TILE == 8 || M_TILE == 16);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31 -> 32 lanes x 16B = 512B single-row burst!
    const int g = lane >> 2;      // 0..7
    const int t = lane & 3;       // 0..3
    const int k_blocks = K >> 5;  // 160
    const int k_steps = k_blocks >> 5; // 5 for K=5120
    const int row_u4_stride = K >> 5;  // 160 uint4s/row

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<USE_PDL>();

    const int n_act = *d_num_active;
    if (n_act <= 0) {
        pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const int total_tasks = n_act * n_ntiles;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][64];   // 4 KB (M4), 8 KB (M8), or 16 KB (M16)
            uint4 smW[32][32];       // 16 KB shared W1 / W3!
        } p;
        float smAct[M_TILE][36];     // 16B-aligned bank-conflict-free epilogue
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][8];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (first_iter) {
                task = static_cast<int>(blockIdx.x);
                first_iter = 0;
            } else {
                if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int raw_ei = task / n_ntiles;
        const int nb = task - raw_ei * n_ntiles;
        const int ei = (sparse_ei_map != nullptr) ? __ldg(sparse_ei_map + raw_ei) : raw_ei;
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e = w1_ptrs[e];
        const uint8_t* s1_e = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e = w3_ptrs[e];
        const uint8_t* s3_e = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        auto issue_w = [&](const uint4* w_base, int kb0, uint64_t pol, uint4 out_reg[8]) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                out_reg[r] = (warp_full8 || (warp_n_base + r < N))
                    ? ld_u4_l1na_pol(w_base + static_cast<size_t>(r) * row_u4_stride + kb0 + lane, pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_w = [&](const uint4 reg[8]) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr = warp_id * 8 + r;
                sm.p.smW[lr][lane ^ (lr & 7)] = reg[r];
            }
        };

        // Issue W1[0] IMMEDIATELY before hybrid scale pointer chasing!
        uint4 wreg[8];
        const uint64_t w_pol0 = (M_TILE >= m_cnt) ? ef : el;
        issue_w(w1_warp, 0, w_pol0, wreg);

        // Warp-register scale preload (0 B smSF SMEM: t==0 -> s1, t==1 -> s3)
        const int gn_g = n_tile + col_w;
        const uint8_t* sp_row = nullptr;
        uint8_t mode_row = 254u, base_row = 0u;
        uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
        const bool preload_m1 = (K == 5120);
        if (gn_g < N && t < 2) {
            const bool is3 = (t == 1);
            const uint8_t* s_e = is3 ? s3_e : s1_e;
            const uint32_t* o_e = is3 ? o3_e : o1_e;
            if (o_e == nullptr) {
                sp_row = s_e + static_cast<size_t>(gn_g) * k_blocks;
                mode_row = 255u;
            } else {
                sp_row = s_e + __ldg(o_e + gn_g);
                mode_row = __ldg(sp_row);
                if (mode_row == 1u) {
                    base_row = __ldg(sp_row + 1);
                    if (preload_m1) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) hyb_w[w] = load_u32_unaligned(sp_row + 2 + w * 4);
                    }
                } else if (mode_row == 2u) {
                    base_row = __ldg(sp_row + 1);
                }
            }
        }

        auto fetch_sfb_q = [&](int want_t, int ks, int q) -> uint32_t {
            uint32_t val = 0x7F7F7F7Fu;
            if (t == want_t && mode_row != 254u) {
                if (mode_row == 1u && preload_m1) {
                    const uint32_t wv = (ks == 0) ? hyb_w[0] : ((ks == 1) ? hyb_w[1] : ((ks == 2) ? hyb_w[2] : ((ks == 3) ? hyb_w[3] : hyb_w[4])));
                    const uint32_t nb4 = (wv >> (q * 4)) & 0x0Fu;
                    const uint32_t b = base_row;
                    val = (b + ((nb4 >> 0) & 1u)) | ((b + ((nb4 >> 1) & 1u)) << 8)
                        | ((b + ((nb4 >> 2) & 1u)) << 16) | ((b + ((nb4 >> 3) & 1u)) << 24);
                } else {
                    val = read_4sc_hoisted(sp_row, mode_row, base_row, ks * 32 + q * 4, k_blocks);
                }
            }
            return __shfl_sync(0xFFFFFFFFu, val, g * 4 + want_t);
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;
            if (m_off > 0) issue_w(w1_warp, 0, w_pol, wreg);

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 64;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int r = m_valid + (u >> 6), c = u & 63;
                    sm.p.smA[r][c] = make_uint4(0u, 0u, 0u, 0u);
                }
                for (int r = m_valid + tid; r < M_TILE; r += 128) {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) smSFA[r][q] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a = [&](int kb0) {
                const int tot_a = m_valid * 64;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 6, c16 = u & 63;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0);
                    uint4 sv0 = __ldg(sp), sv1 = __ldg(sp + 1);
                    smSFA[tid][0] = sv0.x; smSFA[tid][1] = sv0.y; smSFA[tid][2] = sv0.z; smSFA[tid][3] = sv0.w;
                    smSFA[tid][4] = sv1.x; smSFA[tid][5] = sv1.y; smSFA[tid][6] = sv1.z; smSFA[tid][7] = sv1.w;
                }
            };

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            load_a(0);
            store_w(wreg);
            __syncthreads();

            const int sfa_row = (M_TILE == 4) ? (g & 3) : ((M_TILE == 8) ? g : ((t & 1) ? (g + 8) : g));

            auto run_32_mma = [&](float& d0, float& d1, float& d2, float& d3, int want_t, int ks) {
                #pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const uint32_t sfb_pk = fetch_sfb_q(want_t, ks, q);
                    const uint32_t sfa_pk = smSFA[sfa_row][q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.p.smW[col_w][swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ar = (M_TILE == 4) ? (a_lane_r & 3) : ((M_TILE == 8) ? (a_lane_r & 7) : a_lane_r);
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                        if constexpr (M_TILE <= 8) { a1 = 0u; a3 = 0u; }
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            // Pass 1: ALL K-steps of W1 sequentially (keeps LPDDR5X banks open on w1_e!)
            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w1_warp, kb0 + 32, w_pol, wreg);
                else                  issue_w(w3_warp, 0,        w_pol, wreg);
                run_32_mma(g0, g1, g2, g3, 0, ks);
                __syncthreads();
                store_w(wreg);
                load_a((ks + 1 < k_steps) ? (kb0 + 32) : 0);
                __syncthreads();
            }

            // Pass 2: ALL K-steps of W3 sequentially (keeps LPDDR5X banks open on w3_e!)
            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w3_warp, kb0 + 32, w_pol, wreg);
                run_32_mma(u0, u1, u2, u3, 1, ks);
                if (ks + 1 < k_steps) {
                    __syncthreads();
                    store_w(wreg);
                    load_a(kb0 + 32);
                    __syncthreads();
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = sm_rw[g];
                sm.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            if constexpr (M_TILE == 16) {
                const int lr1 = g + 8;
                if (lr1 < m_valid) {
                    const float rw = sm_rw[lr1];
                    sm.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2, u2, rw);
                    sm.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3, u3, rw);
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
    pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 1c. Pass 15M Prefill/CED Streaming W1+W3 (`M_TILE=32`, 128T, 2 CTAs/SM):
//     Doubles M_TILE from 16 -> 32 while staying 2 CTAs/SM on GB10 (50.4 KB SMEM),
//     reusing each loaded smW tile across 2 x 16-row subtiles -> 1x cold MXFP4
//     weight read for all experts with <=32 rows (M up to ~2048)! 0-ULP bit-exact!
// ============================================================================
inline constexpr int kMoeW1W3M32DynSmemBytes = 49152; // smA[32][64] (32 KB) + smW[32][32] (16 KB)

static __global__ __launch_bounds__(128, 2)
void rt_moe_prefill_w1w3_p15m_m32_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ sparse_ei_map = nullptr
) {
    using namespace detail;
    constexpr int M_TILE = 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_blocks = K >> 5;
    const int k_steps = k_blocks >> 5;
    const int row_u4_stride = K >> 5;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w = warp_id * 8 + g;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    const int n_act = *d_num_active;
    if (n_act <= 0) return;
    const int n_blocks = N >> 5;
    const int n_ntiles = (N + 31) >> 5;
    const int total_tasks = n_act * n_ntiles;

    extern __shared__ __align__(16) uint8_t dyn_m32[];
    uint4* smA_flat = reinterpret_cast<uint4*>(dyn_m32);           // [32][64] = 32 KB
    uint4* smW_flat = reinterpret_cast<uint4*>(dyn_m32 + 32768);   // [32][32] = 16 KB
    float* smAct_flat = reinterpret_cast<float*>(dyn_m32);         // [32][36] = 4.6 KB (aliased)

    __shared__ __align__(16) uint32_t smSFA[M_TILE][8];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (first_iter) {
                task = static_cast<int>(blockIdx.x);
                first_iter = 0;
            } else {
                if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int raw_ei = task / n_ntiles;
        const int nb = task - raw_ei * n_ntiles;
        const int ei = (sparse_ei_map != nullptr) ? __ldg(sparse_ei_map + raw_ei) : raw_ei;
        const int n_tile = nb * 32;
        if (n_tile >= N) continue;

        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w1_e = w1_ptrs[e];
        const uint8_t* s1_e = s1_ptrs[e];
        const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
        const uint8_t* w3_e = w3_ptrs[e];
        const uint8_t* s3_e = s3_ptrs[e];
        const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        auto issue_w = [&](const uint4* w_base, int kb0, uint64_t pol, uint4 out_reg[8]) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                out_reg[r] = (warp_full8 || (warp_n_base + r < N))
                    ? ld_u4_l1na_pol(w_base + static_cast<size_t>(r) * row_u4_stride + kb0 + lane, pol)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_w = [&](const uint4 reg[8]) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr = warp_id * 8 + r;
                smW_flat[lr * 32 + (lane ^ (lr & 7))] = reg[r];
            }
        };

        uint4 wreg[8];
        const uint64_t w_pol0 = (M_TILE >= m_cnt) ? ef : el;
        issue_w(w1_warp, 0, w_pol0, wreg);

        const int gn_g = n_tile + col_w;
        const uint8_t* sp_row = nullptr;
        uint8_t mode_row = 254u, base_row = 0u;
        uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
        const bool preload_m1 = (K == 5120);
        if (gn_g < N && t < 2) {
            const bool is3 = (t == 1);
            const uint8_t* s_e = is3 ? s3_e : s1_e;
            const uint32_t* o_e = is3 ? o3_e : o1_e;
            if (o_e == nullptr) {
                sp_row = s_e + static_cast<size_t>(gn_g) * k_blocks;
                mode_row = 255u;
            } else {
                sp_row = s_e + __ldg(o_e + gn_g);
                mode_row = __ldg(sp_row);
                if (mode_row == 1u) {
                    base_row = __ldg(sp_row + 1);
                    if (preload_m1) {
                        #pragma unroll
                        for (int w = 0; w < 5; ++w) hyb_w[w] = load_u32_unaligned(sp_row + 2 + w * 4);
                    }
                } else if (mode_row == 2u) {
                    base_row = __ldg(sp_row + 1);
                }
            }
        }

        auto fetch_sfb_q = [&](int want_t, int ks, int q) -> uint32_t {
            uint32_t val = 0x7F7F7F7Fu;
            if (t == want_t && mode_row != 254u) {
                if (mode_row == 1u && preload_m1) {
                    const uint32_t wv = (ks == 0) ? hyb_w[0] : ((ks == 1) ? hyb_w[1] : ((ks == 2) ? hyb_w[2] : ((ks == 3) ? hyb_w[3] : hyb_w[4])));
                    const uint32_t nb4 = (wv >> (q * 4)) & 0x0Fu;
                    const uint32_t b = base_row;
                    val = (b + ((nb4 >> 0) & 1u)) | ((b + ((nb4 >> 1) & 1u)) << 8)
                        | ((b + ((nb4 >> 2) & 1u)) << 16) | ((b + ((nb4 >> 3) & 1u)) << 24);
                } else {
                    val = read_4sc_hoisted(sp_row, mode_row, base_row, ks * 32 + q * 4, k_blocks);
                }
            }
            return __shfl_sync(0xFFFFFFFFu, val, g * 4 + want_t);
        };

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            const bool has_sub1 = (m_valid > 16);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;
            if (m_off > 0) issue_w(w1_warp, 0, w_pol, wreg);

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_rows = has_sub1 ? (M_TILE - m_valid) : (16 - m_valid);
                const int pad_u4 = pad_rows * 64;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int r = m_valid + (u >> 6), c = u & 63;
                    smA_flat[r * 64 + c] = make_uint4(0u, 0u, 0u, 0u);
                }
                const int pad_end = has_sub1 ? M_TILE : 16;
                for (int r = m_valid + tid; r < pad_end; r += 128) {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) smSFA[r][q] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a = [&](int kb0) {
                const int tot_a = m_valid * 64;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 6, c16 = u & 63;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    smA_flat[mr * 64 + (c16 ^ (mr & 7))] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0);
                    uint4 sv0 = __ldg(sp), sv1 = __ldg(sp + 1);
                    smSFA[tid][0] = sv0.x; smSFA[tid][1] = sv0.y; smSFA[tid][2] = sv0.z; smSFA[tid][3] = sv0.w;
                    smSFA[tid][4] = sv1.x; smSFA[tid][5] = sv1.y; smSFA[tid][6] = sv1.z; smSFA[tid][7] = sv1.w;
                }
            };

            float g0_0 = 0.0f, g1_0 = 0.0f, g2_0 = 0.0f, g3_0 = 0.0f;
            float g0_1 = 0.0f, g1_1 = 0.0f, g2_1 = 0.0f, g3_1 = 0.0f;
            float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f, u3_0 = 0.0f;
            float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f, u3_1 = 0.0f;

            load_a(0);
            store_w(wreg);
            __syncthreads();

            const int sfa_row = (t & 1) ? (g + 8) : g;

            auto run_32_mma = [&](float& d0_0, float& d1_0, float& d2_0, float& d3_0,
                                  float& d0_1, float& d1_1, float& d2_1, float& d3_1,
                                  int want_t, int ks) {
                #pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const uint32_t sfb_pk  = fetch_sfb_q(want_t, ks, q);
                    const uint32_t sfa_pk0 = smSFA[sfa_row][q];
                    const uint32_t sfa_pk1 = has_sub1 ? smSFA[16 + sfa_row][q] : 0x7F7F7F7Fu;
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smW_flat[col_w * 32 + swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &smA_flat[a_lane_r * 64 + (ac ^ (a_lane_r & 7))]);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0, b1, sfa_pk0, sfb_pk);
                        if (has_sub1) {
                            const int ar1 = 16 + a_lane_r;
                            ldmatrix_x4(a0, a1, a2, a3, &smA_flat[ar1 * 64 + (ac ^ (a_lane_r & 7))]);
                            mma_m16n8k32_e4m3_e2m1_bid<bid>(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0, b1, sfa_pk1, sfb_pk);
                        }
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w1_warp, kb0 + 32, w_pol, wreg);
                else                  issue_w(w3_warp, 0,        w_pol, wreg);
                run_32_mma(g0_0, g1_0, g2_0, g3_0, g0_1, g1_1, g2_1, g3_1, 0, ks);
                __syncthreads();
                store_w(wreg);
                load_a((ks + 1 < k_steps) ? (kb0 + 32) : 0);
                __syncthreads();
            }

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w3_warp, kb0 + 32, w_pol, wreg);
                run_32_mma(u0_0, u1_0, u2_0, u3_0, u0_1, u1_1, u2_1, u3_1, 1, ks);
                if (ks + 1 < k_steps) {
                    __syncthreads();
                    store_w(wreg);
                    load_a(kb0 + 32);
                    __syncthreads();
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = sm_rw[g];
                smAct_flat[g * 36 + local_c0] = exact1214_swiglu_rw(g0_0, u0_0, rw);
                smAct_flat[g * 36 + local_c1] = exact1214_swiglu_rw(g1_0, u1_0, rw);
            }
            if (g + 8 < m_valid) {
                const float rw = sm_rw[g + 8];
                smAct_flat[(g + 8) * 36 + local_c0] = exact1214_swiglu_rw(g2_0, u2_0, rw);
                smAct_flat[(g + 8) * 36 + local_c1] = exact1214_swiglu_rw(g3_0, u3_0, rw);
            }
            if (has_sub1) {
                if (16 + g < m_valid) {
                    const float rw = sm_rw[16 + g];
                    smAct_flat[(16 + g) * 36 + local_c0] = exact1214_swiglu_rw(g0_1, u0_1, rw);
                    smAct_flat[(16 + g) * 36 + local_c1] = exact1214_swiglu_rw(g1_1, u1_1, rw);
                }
                if (24 + g < m_valid) {
                    const float rw = sm_rw[24 + g];
                    smAct_flat[(24 + g) * 36 + local_c0] = exact1214_swiglu_rw(g2_1, u2_1, rw);
                    smAct_flat[(24 + g) * 36 + local_c1] = exact1214_swiglu_rw(g3_1, u3_1, rw);
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? smAct_flat[mr * 36 + lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// 2. Decode W2 (K == 576, K == 768 or K == 512): Software-Pipelined Contiguous Burst
//    + Dynamic m_sub_act Skip + PTX byte_id + Bank-Free 16B-Aligned Epilogue
//    + Fused Ticket-Ordered In-Place Canonical Combine (`FUSE_COMBINE = true`)!
//
//    Measured on GB10 (spark-01, sm_121a):
//      - `N_LOOPS = 2` (`N_CTA = 64`, 80 tiles/expert) + `FUSE_COMBINE = true`
//        achieves 229-266.9 GB/s across M=1..96 (100%+ of raw DRAM ceiling!),
//        eliminating up to 23.6 MiB/layer of `pair_out_f32` DRAM round-trip +
//        40 combine launches/step, with 0-ULP bit-exact parity!
// ============================================================================
template <int K_DIM, int M_SUB, int N_LOOPS, bool FUSE_COMBINE, bool USE_PDL = false, bool HALF_M = false>
__global__ __launch_bounds__(128, (K_DIM == 768 ? (HALF_M ? 4 : (M_SUB == 1 ? 3 : 2)) : (M_SUB == 1 ? 4 : 3)))
void rt_moe_decode_w2_fast_p13c_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, K_DIM]
    const uint8_t* __restrict__ act_scale,     // [M*6, K_DIM/32]
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    float* __restrict__ out_ptr,               // pair_out_f32 (!FUSE) or moe_out_f32 (FUSE)
    int N,
    uint32_t* __restrict__ work_ctr,
    const int32_t* __restrict__ expert_rows = nullptr,
    const uint8_t* __restrict__ pair_slot   = nullptr,
    const float*   __restrict__ shared_out       = nullptr,
    uint32_t*      __restrict__ ticket           = nullptr, // [M, N/N_CTA] zero-init, self-resetting
    uint32_t*      __restrict__ shared_done_flag = nullptr, // Pass 15M: 1-u32 device flag set by shared_w2
    uint32_t*      __restrict__ w2_arrive_ctr    = nullptr  // Pass 15M: self-resetting grid arrive counter
) {
    using namespace detail;
    static_assert(ds41::moe_w2::kP13cKernelWidth<K_DIM>);
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(!HALF_M || M_SUB == 1);
    static_assert(N_LOOPS == 1 || N_LOOPS == 2 || N_LOOPS == 4);
    using W2Geom = ds41::moe_w2::Geom<K_DIM>;
    constexpr int M_TILE       = HALF_M ? 8 : (M_SUB * 16);
    constexpr int N_CTA        = N_LOOPS * 32;
    constexpr int K_CHUNK      = W2Geom::kChunkDim;    // 512, 576, 768, or 576 (for K_DIM in {1152, 2304})
    constexpr int NUM_CHUNKS   = W2Geom::kNumChunks;   // 1, 1, 1, 2, or 4
    constexpr int K_BLKS       = W2Geom::kBlks;        // 16, 18 or 24 (per staged chunk)
    constexpr int K_TOTAL_BLKS = W2Geom::kTotalBlks;   // 16, 18, 24, 36 or 72
    constexpr int U4_ROW       = K_CHUNK >> 4;         // 32, 36 or 48 (per staged chunk)
    constexpr int SF_WORDS     = W2Geom::kSfWords;     // 5, or 6 for 24 blocks
    constexpr int SM_A_STRIDE  = W2Geom::kAStride;     // 32, 40 or 48
    constexpr int SM_B_STRIDE  = W2Geom::kBStride;     // 17, 19 or 25 (0 bank conflicts!)
    constexpr int BURST_U4     = W2Geom::kBurstU4;     // 512 (4x128), 576 (4.5x128) or 768 (6x128)
    constexpr int BURST_ITERS  = W2Geom::kBurstIters;  // 4, 5 or 6
    constexpr int W2_ROW_BYTES = K_DIM >> 1;           // 256, 288, 384 or 576

    // Pre-fetch router metadata (already written BEFORE W1W3/shared_w2!) so PDL
    // overlaps cold DRAM W2 scale + tile-0 weight fetch with predecessor tail wave!
    const int n_act = *d_num_active;
    if (n_act <= 0) {
        pdl_wait<USE_PDL>();
        if (shared_done_flag != nullptr && w2_arrive_ctr != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> ctr(*w2_arrive_ctr);
                if (ctr.fetch_add(1u, ::cuda::memory_order_acq_rel) + 1u == gridDim.x) {
                    uint32_t backoff = 16u;
                    while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(backoff);
                        if (backoff < 256u) backoff <<= 1;
                        #endif
                    }
                    ctr.store(0u, ::cuda::memory_order_relaxed);
                    st_release_gpu_u32(shared_done_flag, 0u);
                }
            }
        }
        pdl_launch_dependents<USE_PDL>();
        return;
    }
    const int n_ntiles    = (N + N_CTA - 1) / N_CTA;
    const int total_tasks = n_act * n_ntiles;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    __shared__ __align__(16) uint4    smA[M_TILE][SM_A_STRIDE];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][SF_WORDS];
    __shared__ __align__(16) union {
        uint4 smB[32][SM_B_STRIDE];
        float smOut[HALF_M ? 8 : 16][36]; // 16B-aligned stride 36 -> 0 bank conflicts!
    } smb;
    __shared__               uint32_t smSFB[N_CTA][SF_WORDS];
    __shared__               int32_t  sm_tok[M_TILE];
    __shared__               uint8_t  sm_slot[M_TILE];
    __shared__               int32_t  sm_task;
    // The host tests check residency with this formula, so it has to match the arrays above.
    static_assert(sizeof(smA) + sizeof(smSFA) + sizeof(smb) + sizeof(smSFB) + sizeof(sm_tok) + sizeof(sm_slot) +
                  sizeof(sm_task) == static_cast<size_t>(W2Geom::smem_bytes(M_TILE, N_CTA)));

    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    bool pdl_waited = false;
    bool shared_ready_seen = (shared_done_flag == nullptr);
    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if constexpr (HALF_M) {
                if (first_iter) {
                    task = static_cast<int>(blockIdx.x);
                    first_iter = 0;
                } else {
                    if (tid == 0) sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                    __syncthreads();
                    task = sm_task;
                }
            } else {
                if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        // ei OUTER, nt INNER -> strictly ascending ei per (tok, nt) -> 100% deadlock-free!
        const int ei = task / n_ntiles;
        const int nt = task - ei * n_ntiles;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) continue;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t* w2_e  = w2_ptrs[e];
        const uint8_t* s2_e  = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        if constexpr (NUM_CHUNKS == 1) {
        if (tid < N_CTA) {
            if constexpr (K_BLKS == 24) {
                uint32_t w[6];
                decode_row_scales_24(s2_e, o2_e, n_cta_base + tid, N, w);
                #pragma unroll
                for (int i = 0; i < 6; ++i) smSFB[tid][i] = w[i];
            } else {
                uint32_t w0, w1, w2, w3, w4;
                decode_row_scales_k<K_BLKS>(s2_e, o2_e, n_cta_base + tid, N, w0, w1, w2, w3, w4);
                smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
            }
        }
        }

        const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = HALF_M ? 1 : ((m_valid + 15) >> 4);
            const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

            if constexpr (FUSE_COMBINE) {
                if (tid < m_valid) {
                    sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                    sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
                }
            }

            if constexpr (NUM_CHUNKS > 1) {
                // Multi-chunk 576-wide staging (TP2: 2x576, TP1: 4x576): keeps SMEM <= 32 KiB (4/4/3 CTAs/SM),
                // loads smA/smSFA/smSFB once per chunk across all num_nl weight tiles, and
                // executes strict ascending k = 0..K_TOTAL_BLKS-1 MMAs into live FP32 regs (0-ULP!).
                float dc0[N_LOOPS][M_SUB], dc1[N_LOOPS][M_SUB], dc2[N_LOOPS][M_SUB], dc3[N_LOOPS][M_SUB];
                #pragma unroll
                for (int nl = 0; nl < N_LOOPS; ++nl)
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms)
                        dc0[nl][ms] = dc1[nl][ms] = dc2[nl][ms] = dc3[nl][ms] = 0.0f;

                auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[BURST_ITERS]) {
                    const int n_tile = n_cta_base + nl_idx * 32;
                    const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                        w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                    const bool full32 = (n_tile + 32 <= N);
                    const int kc_u4 = kc * K_BLKS; // kc * 18 uint4s
                    #pragma unroll
                    for (int it = 0; it < BURST_ITERS; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < BURST_U4) {
                            const int r  = W2Geom::burst_row(u);
                            const int kb = u - r * K_BLKS;
                            wreg[it] = (full32 || (n_tile + r < N))
                                ? ld_u4_l1na_pol(w2_tile_u4 + r * K_TOTAL_BLKS + kc_u4 + kb, w_pol)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                };
                auto store_nl_chunk = [&](const uint4 wreg[BURST_ITERS]) {
                    #pragma unroll
                    for (int it = 0; it < BURST_ITERS; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < BURST_U4) {
                            const int r  = W2Geom::burst_row(u);
                            const int kb = u - r * K_BLKS;
                            smb.smB[r][kb] = wreg[it];
                        }
                    }
                };

                const int r_end = HALF_M ? 8 : (m_sub_act * 16);
                #pragma unroll 1
                for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                    if (kc > 0) __syncthreads();
                    uint4 wreg[BURST_ITERS];
                    issue_nl_chunk(0, kc, wreg);
                    if (tid < N_CTA) {
                        uint32_t w0, w1, w2, w3, w4;
                        decode_row_scales_chunk<K_TOTAL_BLKS>(s2_e, o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
                        smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2; smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                    }
                    if constexpr (USE_PDL) {
                        if (!pdl_waited) {
                            pdl_wait<true>();
                            pdl_waited = true;
                        }
                    }
                    const int tot_a_u4 = m_valid * U4_ROW;
                    for (int u = tid; u < tot_a_u4; u += 128) {
                        const int mr  = u / U4_ROW;
                        const int c16 = u - mr * U4_ROW;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * K_CHUNK);
                        smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                    }
                    if (m_valid < r_end) {
                        const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                        for (int u = tid; u < pad_u4; u += 128) {
                            const int mr = m_valid + u / SM_A_STRIDE;
                            const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                            smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    if (tid < r_end) {
                        if (tid < m_valid) {
                            const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_TOTAL_BLKS + kc * K_BLKS;
                            smSFA[tid][0] = load_u32_unaligned(sp + 0);
                            smSFA[tid][1] = load_u32_unaligned(sp + 4);
                            smSFA[tid][2] = load_u32_unaligned(sp + 8);
                            smSFA[tid][3] = load_u32_unaligned(sp + 12);
                            smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                          | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                        } else {
                            smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                            smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                            smSFA[tid][4] = 0x7F7F7F7Fu;
                        }
                    }
                    store_nl_chunk(wreg);
                    __syncthreads();

                    uint32_t sfa[M_SUB][5];
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int r0 = ms * 16 + g;
                            const int sr = HALF_M ? g : ((t & 1) ? (r0 + 8) : r0);
                            sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                            sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                            sfa[ms][4] = smSFA[sr][4];
                        }
                    }

                    #pragma unroll 1
                    for (int nl = 0; nl < num_nl; ++nl) {
                        if (nl + 1 < num_nl) issue_nl_chunk(nl + 1, kc, wreg);
                        const int sf_row = nl * 32 + col_w;
                        const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                                       sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];
                        auto step_kb_c = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                            constexpr int bid = decltype(bid_tag)::value;
                            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                            const uint32_t pk = __byte_perm(
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                            uint32_t b0, b1;
                            expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                            #pragma unroll
                            for (int ms = 0; ms < M_SUB; ++ms) {
                                if (ms < m_sub_act) {
                                    const int ar = HALF_M ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                    const int ac = kb * 2 + a_lane_c;
                                    uint32_t a0, a1, a2, a3;
                                    ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                                    if constexpr (HALF_M) { a1 = 0u; a3 = 0u; }
                                    mma_m16n8k32_e4m3_e2m1_bid<bid>(dc0[nl][ms], dc1[nl][ms], dc2[nl][ms], dc3[nl][ms],
                                                                    a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                                }
                            }
                        };
                        step_kb_c(std::integral_constant<int, 0>{},  0, sf0, 0);
                        step_kb_c(std::integral_constant<int, 1>{},  1, sf0, 0);
                        step_kb_c(std::integral_constant<int, 2>{},  2, sf0, 0);
                        step_kb_c(std::integral_constant<int, 3>{},  3, sf0, 0);
                        step_kb_c(std::integral_constant<int, 0>{},  4, sf1, 1);
                        step_kb_c(std::integral_constant<int, 1>{},  5, sf1, 1);
                        step_kb_c(std::integral_constant<int, 2>{},  6, sf1, 1);
                        step_kb_c(std::integral_constant<int, 3>{},  7, sf1, 1);
                        step_kb_c(std::integral_constant<int, 0>{},  8, sf2, 2);
                        step_kb_c(std::integral_constant<int, 1>{},  9, sf2, 2);
                        step_kb_c(std::integral_constant<int, 2>{}, 10, sf2, 2);
                        step_kb_c(std::integral_constant<int, 3>{}, 11, sf2, 2);
                        step_kb_c(std::integral_constant<int, 0>{}, 12, sf3, 3);
                        step_kb_c(std::integral_constant<int, 1>{}, 13, sf3, 3);
                        step_kb_c(std::integral_constant<int, 2>{}, 14, sf3, 3);
                        step_kb_c(std::integral_constant<int, 3>{}, 15, sf3, 3);
                        step_kb_c(std::integral_constant<int, 0>{}, 16, sf4, 4);
                        step_kb_c(std::integral_constant<int, 1>{}, 17, sf4, 4);
                        if (nl + 1 < num_nl) {
                            __syncthreads();
                            store_nl_chunk(wreg);
                            __syncthreads();
                        }
                    }
                }

                if constexpr (FUSE_COMBINE) {
                    if (!shared_ready_seen && shared_out != nullptr) {
                        bool need_shared = false;
                        for (int i = tid; i < m_valid; i += 128) {
                            if (sm_slot[i] == 0u) need_shared = true;
                        }
                        if (__syncthreads_or(need_shared)) {
                            if (tid == 0) {
                                uint32_t backoff = 16u;
                                while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                    __nanosleep(backoff);
                                    if (backoff < 256u) backoff <<= 1;
                                    #endif
                                }
                            }
                            __syncthreads();
                            shared_ready_seen = true;
                        }
                    }
                    if (tid < m_valid) {
                        const int tok = sm_tok[tid];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                        if (slot > 0u) {
                            const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                            uint32_t backoff = 16u;
                            while (ld_acquire_gpu_u32(tptr) != slot) {
                                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                __nanosleep(backoff);
                                if (backoff < 256u) backoff <<= 1;
                                #endif
                            }
                        }
                    }
                }

                #pragma unroll 1
                for (int nl = 0; nl < num_nl; ++nl) {
                    const int n_tile = n_cta_base + nl * 32;
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r_cnt = HALF_M ? m_valid : min(16, max(0, m_valid - ms * 16));
                        if (r_cnt <= 0) break;
                        __syncthreads();
                        smb.smOut[g][local_c0 + 0]     = dc0[nl][ms];
                        smb.smOut[g][local_c0 + 1]     = dc1[nl][ms];
                        if constexpr (!HALF_M) {
                            smb.smOut[g + 8][local_c0 + 0] = dc2[nl][ms];
                            smb.smOut[g + 8][local_c0 + 1] = dc3[nl][ms];
                        }
                        __syncthreads();
                        if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                            const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                            if constexpr (!FUSE_COMBINE) {
                                float4* dst = reinterpret_cast<float4*>(
                                    out_ptr + static_cast<size_t>(p0 + m_off + ms * 16 + ep_r) * N + n_tile + ep_sub * 4);
                                st_f4_pol(dst, ov, el);
                            } else {
                                const int mr = ms * 16 + ep_r;
                                const int tok = sm_tok[mr];
                                const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                                const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                                float4* dst = reinterpret_cast<float4*>(out_ptr + off);
                                float4 acc;
                                if (slot == 0u) {
                                    acc = (shared_out != nullptr)
                                        ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                } else {
                                    acc = ld_f4_cg_pol(dst, el);
                                }
                                acc.x = __fadd_rn(acc.x, ov.x);
                                acc.y = __fadd_rn(acc.y, ov.y);
                                acc.z = __fadd_rn(acc.z, ov.z);
                                acc.w = __fadd_rn(acc.w, ov.w);
                                st_f4_cg_pol(dst, acc, el);
                            }
                        }
                    }
                }
            } else {

            auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r = W2Geom::burst_row(u);
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + u, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
                #pragma unroll
                for (int it = 0; it < BURST_ITERS; ++it) {
                    const int u = it * 128 + tid;
                    if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                        const int r  = W2Geom::burst_row(u);
                        const int kb = u - r * K_BLKS;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
            };

            // Issue cold DRAM W2 tile 0 BEFORE pdl_wait()!
            uint4 wreg[BURST_ITERS];
            issue_nl(0, wreg);
            if constexpr (USE_PDL) {
                if (!pdl_waited) {
                    pdl_wait<true>();
                    pdl_waited = true;
                }
            }

            const int tot_a_u4 = m_valid * U4_ROW;
            for (int u = tid; u < tot_a_u4; u += 128) {
                const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
                const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
                smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
            }
            const int r_end = HALF_M ? 8 : (m_sub_act * 16);
            if (m_valid < r_end) {
                const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + u / SM_A_STRIDE;
                    const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                    smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < r_end) {
                if (tid < m_valid) {
                    const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                    smSFA[tid][0] = load_u32_unaligned(sp + 0);
                    smSFA[tid][1] = load_u32_unaligned(sp + 4);
                    smSFA[tid][2] = load_u32_unaligned(sp + 8);
                    smSFA[tid][3] = load_u32_unaligned(sp + 12);
                    if constexpr (K_BLKS == 18) {
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    } else if constexpr (K_BLKS == 24) {
                        smSFA[tid][4] = load_u32_unaligned(sp + 16);
                        smSFA[tid][5] = load_u32_unaligned(sp + 20);
                    } else {
                        smSFA[tid][4] = 0x7F7F7F7Fu;
                    }
                } else {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                    smSFA[tid][4] = 0x7F7F7F7Fu;
                    if constexpr (K_BLKS == 24) smSFA[tid][5] = 0x7F7F7F7Fu;
                }
            }

            store_nl(wreg);
            __syncthreads();

            uint32_t sfa[M_SUB][SF_WORDS];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int sr = HALF_M ? g : ((t & 1) ? (r0 + 8) : r0);
                    sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                    sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    sfa[ms][4] = smSFA[sr][4];
                    if constexpr (K_BLKS == 24) sfa[ms][5] = smSFA[sr][5];
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                if (nl + 1 < num_nl) issue_nl(nl + 1, wreg);

                float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

                const int sf_row = nl * 32 + col_w;
                const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                               sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                    constexpr int bid = decltype(bid_tag)::value;
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int ar = HALF_M ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                            const int ac = kb * 2 + a_lane_c;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                            if constexpr (HALF_M) { a1 = 0u; a3 = 0u; }
                            mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[ms], d1[ms], d2[ms], d3[ms],
                                                            a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                        }
                    }
                };

                step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                if constexpr (K_BLKS == 18) {
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                } else if constexpr (K_BLKS == 24) {
                    const uint32_t sf5 = smSFB[sf_row][5];
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                    step_kb(std::integral_constant<int, 2>{}, 18, sf4, 4);
                    step_kb(std::integral_constant<int, 3>{}, 19, sf4, 4);
                    step_kb(std::integral_constant<int, 0>{}, 20, sf5, 5);
                    step_kb(std::integral_constant<int, 1>{}, 21, sf5, 5);
                    step_kb(std::integral_constant<int, 2>{}, 22, sf5, 5);
                    step_kb(std::integral_constant<int, 3>{}, 23, sf5, 5);
                }

                if constexpr (FUSE_COMBINE) {
                    if (nl == 0) {
                        if (!shared_ready_seen && shared_out != nullptr) {
                            bool need_shared = false;
                            for (int i = tid; i < m_valid; i += 128) {
                                if (sm_slot[i] == 0u) need_shared = true;
                            }
                            if (__syncthreads_or(need_shared)) {
                                if (tid == 0) {
                                    uint32_t backoff = 16u;
                                    while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                        __nanosleep(backoff);
                                        if (backoff < 256u) backoff <<= 1;
                                        #endif
                                    }
                                }
                                __syncthreads();
                                shared_ready_seen = true;
                            }
                        }
                        if (tid < m_valid) {
                            const int tok = sm_tok[tid];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                            if (slot > 0u) {
                                const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                                uint32_t backoff = 16u;
                                while (ld_acquire_gpu_u32(tptr) != slot) {
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                    __nanosleep(backoff);
                                    if (backoff < 256u) backoff <<= 1;
                                    #endif
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = HALF_M ? m_valid : min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0]     = d0[ms];
                    smb.smOut[g][local_c0 + 1]     = d1[ms];
                    if constexpr (!HALF_M) {
                        smb.smOut[g + 8][local_c0 + 0] = d2[ms];
                        smb.smOut[g + 8][local_c0 + 1] = d3[ms];
                    }
                    __syncthreads();
                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        if constexpr (!FUSE_COMBINE) {
                            float4* dst = reinterpret_cast<float4*>(
                                out_ptr + static_cast<size_t>(p0 + m_off + ms * 16 + ep_r) * N + n_tile + ep_sub * 4);
                            st_f4_pol(dst, ov, el);
                        } else {
                            const int mr = ms * 16 + ep_r;
                            const int tok = sm_tok[mr];
                            const uint32_t slot = static_cast<uint32_t>(sm_slot[mr]);
                            const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                            float4* dst = reinterpret_cast<float4*>(out_ptr + off);
                            float4 acc;
                            if (slot == 0u) {
                                acc = (shared_out != nullptr)
                                    ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            } else {
                                acc = ld_f4_cg_pol(dst, el);
                            }
                            acc.x = __fadd_rn(acc.x, ov.x);
                            acc.y = __fadd_rn(acc.y, ov.y);
                            acc.z = __fadd_rn(acc.z, ov.z);
                            acc.w = __fadd_rn(acc.w, ov.w);
                            st_f4_cg_pol(dst, acc, el);
                        }
                    }
                }

                if (nl + 1 < num_nl) {
                    __syncthreads();
                    store_nl(wreg);
                    __syncthreads();
                }
            }
            } // NUM_CHUNKS == 1

            if constexpr (FUSE_COMBINE) {
                __syncthreads();
                bool need_fence_any = false;
                for (int i = tid; i < m_valid; i += 128) {
                    if (sm_slot[i] < 5u) need_fence_any = true;
                }
                if (__syncthreads_or(need_fence_any)) {
                    __threadfence();
                }
                if (tid < m_valid) {
                    const int tok = sm_tok[tid];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[tid]);
                    uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                    if (slot < 5u) {
                        st_release_gpu_u32(tptr, slot + 1u);
                    } else {
                        st_release_gpu_u32(tptr, 0u);
                    }
                }
            }

            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
    if (shared_done_flag != nullptr && w2_arrive_ctr != nullptr) {
        __syncthreads();
        if (tid == 0) {
            ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_device> ctr(*w2_arrive_ctr);
            if (ctr.fetch_add(1u, ::cuda::memory_order_acq_rel) + 1u == gridDim.x) {
                uint32_t backoff = 16u;
                while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(backoff);
                    if (backoff < 256u) backoff <<= 1;
                    #endif
                }
                ctr.store(0u, ::cuda::memory_order_relaxed);
                st_release_gpu_u32(shared_done_flag, 0u);
            }
        }
    }
    if constexpr (USE_PDL) {
        if (!pdl_waited) pdl_wait<true>();
        pdl_launch_dependents<true>();
    }
}

// ============================================================================
// 4. Clean Drop-In Dispatch Helpers for Pass 13 / Pass 15I Integration
//    - 100% backward compatible with existing callers (pdl_override defaults to
//      -1 = auto via DS41_DECODE_PDL, default ON for M <= 16, compiled OUT
//      strictly for M >= 17!).
// ============================================================================
inline cudaError_t launch_decode_w1w3_p13c(
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw,
    const int32_t* d_expert_offs, const int32_t* d_active_exp,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    uint8_t* d_act_fp8_out, uint8_t* d_act_sc_out,
    int M, int K, int N, int sm_count,
    const int32_t* d_num_active, uint32_t* d_work_ctr,
    cudaStream_t stream,
    int pdl_override = -1,
    const int32_t* d_sparse_ei_map = nullptr
) {
    const int max_active = (M * kTopK < kNumRoutedExperts) ? (M * kTopK) : kNumRoutedExperts;
    const int w1w3_ntiles = (N + 31) / 32;
    const bool use_pdl = decode_pdl_enabled(M, pdl_override) && (d_sparse_ei_map == nullptr);
    const bool k_mult_1024 = ((K & 1023) == 0);

    if (d_sparse_ei_map != nullptr && k_mult_1024) {
        // Pass 16H: Expert-Adaptive Hybrid W1W3 sparse subset (every mapped expert has m_cnt <= 16!)
        const int grid = (max_active * w1w3_ntiles < sm_count * 2) ? (max_active * w1w3_ntiles) : (sm_count * 2);
        rt_moe_decode_w1w3_p13c_k32pp_kernel<16, false><<<grid, 128, 0, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr, d_sparse_ei_map);
        return cudaPeekAtLastError();
    }

    if (M == 1 || !k_mult_1024) {
        const int grid = (max_active * w1w3_ntiles < sm_count * 4) ? (max_active * w1w3_ntiles) : (sm_count * 4);
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(grid), dim3(128), 0, stream, rt_moe_decode_w1w3_p15i_k16seq_kernel<16, true>,
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr,
                static_cast<const int32_t*>(nullptr));
        } else {
            rt_moe_decode_w1w3_p15i_k16seq_kernel<16, false><<<grid, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr);
        }
    } else if (M <= 6) {
        const int grid = (max_active * w1w3_ntiles < sm_count * 3) ? (max_active * w1w3_ntiles) : (sm_count * 3);
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(grid), dim3(128), 0, stream, rt_moe_decode_w1w3_p13c_k32pp_kernel<8, true>,
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr,
                static_cast<const int32_t*>(nullptr));
        } else {
            rt_moe_decode_w1w3_p13c_k32pp_kernel<8, false><<<grid, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr);
        }
    } else if (M <= kPdlMaxM) {
        const int grid = (max_active * w1w3_ntiles < sm_count * 2) ? (max_active * w1w3_ntiles) : (sm_count * 2);
        if (use_pdl) {
            return detail::launch_pdl_kernel<true>(
                dim3(grid), dim3(128), 0, stream, rt_moe_decode_w1w3_p13c_k32pp_kernel<16, true>,
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr,
                static_cast<const int32_t*>(nullptr));
        } else {
            rt_moe_decode_w1w3_p13c_k32pp_kernel<16, false><<<grid, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr);
        }
    } else if (M <= 768) {
        // M = 17..768: PDL compiled completely OUT, M_TILE=16 (3 CTAs/SM)!
        const int grid = (max_active * w1w3_ntiles < sm_count * 2) ? (max_active * w1w3_ntiles) : (sm_count * 2);
        rt_moe_decode_w1w3_p13c_k32pp_kernel<16, false><<<grid, 128, 0, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr);
    } else {
        // Pass 15M: M > 768 -> M_TILE=32 (2 CTAs/SM, 1x weight read up to 32 rows/expert!)
        static bool m32_smem_set = false;
        if (!m32_smem_set) {
            (void)cudaFuncSetAttribute(
                rt_moe_prefill_w1w3_p15m_m32_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kMoeW1W3M32DynSmemBytes);
            m32_smem_set = true;
        }
        const int grid = (max_active * w1w3_ntiles < sm_count * 2) ? (max_active * w1w3_ntiles) : (sm_count * 2);
        rt_moe_prefill_w1w3_p15m_m32_kernel<<<grid, 128, kMoeW1W3M32DynSmemBytes, stream>>>(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr);
    }
    return cudaPeekAtLastError();
}

inline cudaError_t launch_decode_w2_fused_combine_p13c(
    const uint8_t* d_act_fp8, const uint8_t* d_act_scale,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    const int32_t* d_expert_rows, const uint8_t* d_pair_slot, const float* d_shared_out,
    float* d_moe_out, uint32_t* d_ticket, uint32_t* d_work_ctr,
    int M, int K, int N, int sm_count,
    cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* d_shared_done_flag = nullptr,
    uint32_t* d_w2_arrive_ctr = nullptr
) {
    const int max_active = (M * kTopK < kNumRoutedExperts) ? (M * kTopK) : kNumRoutedExperts;
    const int ntiles = (N + 63) / 64;
    const bool use_pdl = decode_pdl_enabled(M, pdl_override);
    // Reserve >=2 SMs (>=8 CTA slots) when polling d_shared_done_flag so s_aux_ shared_w2
    // can never be co-scheduling starved by W2 CTAs -> mathematically 100% deadlock-free!
    const int eff_sm = (d_shared_done_flag != nullptr && sm_count > 4) ? (sm_count - 2) : sm_count;

    auto dispatch_k = [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        using W2Geom = ds41::moe_w2::Geom<KD>; // resident CTAs per SM: 4/4/3, or 4/3/2 at K = 768
        if (M <= 8) {
            const int cap  = eff_sm * W2Geom::kCtasHalfM;
            const int grid = (max_active * ntiles < cap) ? (max_active * ntiles) : cap;
            if (use_pdl) {
                return detail::launch_pdl_kernel<true>(
                    dim3(grid), dim3(128), 0, stream, rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, true, true>,
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    d_shared_done_flag, d_w2_arrive_ctr);
            } else {
                rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, false, true><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    d_shared_done_flag, d_w2_arrive_ctr);
            }
        } else if (M <= kPdlMaxM) {
            const int cap  = eff_sm * W2Geom::kCtasSub1;
            const int grid = (max_active * ntiles < cap) ? (max_active * ntiles) : cap;
            if (use_pdl) {
                return detail::launch_pdl_kernel<true>(
                    dim3(grid), dim3(128), 0, stream, rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, true, false>,
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    d_shared_done_flag, d_w2_arrive_ctr);
            } else {
                rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, false, false><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                    d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                    d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                    d_shared_done_flag, d_w2_arrive_ctr);
            }
        } else if (M <= 48) {
            // M >= 17: PDL compiled completely OUT! Match z2b_wide_allwarp MaxShared carveout so
            // s_aux_ z2b shared_w2 can NEVER hit a carveout barrier while polling d_shared_done_flag!
            static const bool c_m48 = []() {
                cudaFuncSetAttribute(
                    rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, false, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                return true;
            }();
            (void)c_m48;
            const int cap  = eff_sm * W2Geom::kCtasSub1;
            const int grid = (max_active * ntiles < cap) ? (max_active * ntiles) : cap;
            rt_moe_decode_w2_fast_p13c_kernel<KD, 1, 2, true, false, false><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                d_shared_done_flag, d_w2_arrive_ctr);
        } else {
            const int cap  = eff_sm * W2Geom::kCtasSub2;
            const int grid = (max_active * ntiles < cap) ? (max_active * ntiles) : cap;
            rt_moe_decode_w2_fast_p13c_kernel<KD, 2, 2, true, false, false><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, d_s2_offs, d_moe_out, N, d_work_ctr,
                d_expert_rows, d_pair_slot, d_shared_out, d_ticket,
                d_shared_done_flag, d_w2_arrive_ctr);
        }
        return cudaPeekAtLastError();
    };
    if (K == 576) return dispatch_k(std::integral_constant<int, 576>{});
    else if (K == 768) return dispatch_k(std::integral_constant<int, 768>{});
    else if (K == 1152) return dispatch_k(std::integral_constant<int, 1152>{});
    else if (K == 2304) return dispatch_k(std::integral_constant<int, 2304>{});
    else if (K == 512) return dispatch_k(std::integral_constant<int, 512>{});
    return cudaErrorInvalidValue;
}

} // namespace ds41::decode_moe_opt

// Pass 41F. Keep the P17E epilogues and the separate P15I CSR launch so the
// runtime can start shared W2 on the auxiliary stream as soon as this grid ends.
#include "ds41_decode_fused.cuh"
#include "ds41_router_l2_prefetch.hpp"

namespace ds41::decode_fused {
namespace detail {

struct RouterVec { uint4 lo, hi; };

__device__ __forceinline__ RouterVec router_load32(const uint8_t* p) {
    // GB10 (sm_121a) traps on 256-bit ld.global.v8.b32; use two 128-bit read-only loads.
    const auto* q = reinterpret_cast<const uint4*>(p);
    return {__ldg(q), __ldg(q + 1)};
}

struct RouterStage {
    uint4 a[8][32], b[8][32];
    uint8_t sa[8][16], sb[16];
};

// Both MMAs consume 32 bytes per K iteration. Each CTA stages 8 rows
// of 512 bytes per operand, one aligned sector per thread. The two
// stages alternate so a single CTA barrier per iteration suffices.
template<bool Router, bool PDL>
__device__ __forceinline__ float2 router_tile(
    RouterStage (&sm)[2], const uint8_t* a, const uint8_t* b,
    const uint8_t* sa, const uint8_t* sb, int m) {
    constexpr int stride = kHiddenSize * (Router ? 2 : 1);
    constexpr int steps = stride / 512;
    static_assert(stride % 512 == 0);
    const int tid = threadIdx.x, row = tid >> 4, col = tid & 15;
    const int swz = (col * 2) ^ row;
    const int offset = row * stride + col * 32;
    const int g = tid >> 2;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    RouterVec w = router_load32(b + offset);
    pdl_wait<PDL>();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        auto& dst = sm[step & 1];
        const RouterVec x = row < m ? router_load32(a + step * 512 + offset) : RouterVec{};
        if constexpr (!Router) {
            dst.sa[row][col] = row < m ? __ldg(sa + row * (stride / 32) + step * 16 + col) : 127;
            if (row == 0) dst.sb[col] = __ldg(sb + step * 16 + col);
        }
        dst.b[row][swz] = w.lo;
        dst.b[row][swz ^ 1] = w.hi;
        if (step + 1 < steps) w = router_load32(b + (step + 1) * 512 + offset);
        dst.a[row][swz] = x.lo;
        dst.a[row][swz ^ 1] = x.hi;
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int r = tid & 7, c = (2 * j + ((tid >> 3) & 1)) ^ r;
                uint32_t a0, a2, b0, b1;
                ldmatrix_x2(a0, a2, &dst.a[r][c]);
                ldmatrix_x2(b0, b1, &dst.b[r][c]);
                if constexpr (Router)
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, 0, a2, 0, b0, b1);
                else
                    mma_m16n8k32_e4m3_e4m3(d0, d1, d2, d3, a0, 0, a2, 0, b0, b1,
                                            dst.sa[g][j], dst.sb[j]);
            }
        }
    }
    return make_float2(d0, d1);
}

template<bool PDL>
__global__ __launch_bounds__(128, 4)
void router_shared_ldg256(const uint8_t* a, const uint8_t* sa,
                          const uint8_t* w1, const uint8_t* s1,
                          const uint8_t* w3, const uint8_t* s3,
                          float* gu, uint32_t* arrive, uint8_t* out, uint8_t* scales,
                          const __nv_bfloat16* x, const __nv_bfloat16* gate,
                          float* raw, int m) {
    constexpr int I = kMoeInterPerRank, H = kHiddenSize;
    __shared__ RouterStage sm[2];
    __shared__ int last;
    const int bid = blockIdx.x, tid = threadIdx.x, row = tid >> 2, pair = 2 * (tid & 3);
    if (bid < p20bd::kRouterBlocks) {
        const int n = bid * 8;
        const float2 v = router_tile<true, PDL>(sm, reinterpret_cast<const uint8_t*>(x),
            reinterpret_cast<const uint8_t*>(gate + n * H), nullptr, nullptr, m);
        if (row < m) {
            float* dst = raw + row * kNumRoutedExperts + n + pair;
            dst[0] = p20bd::router_epilogue_f32(v.x);
            dst[1] = p20bd::router_epilogue_f32(v.y);
        }
    } else {
        const int tile = bid - p20bd::kRouterBlocks;
        const bool up = tile >= p20bd::kSharedBlocks;
        const int n = (tile - int(up) * p20bd::kSharedBlocks) * 8, group = n >> 5;
        const float2 v = router_tile<false, PDL>(sm, a, (up ? w3 : w1) + n * H, sa,
            (up ? s3 : s1) + group * (H / 32), m);
        if (row < m) {
            float* dst = gu + (int(up) * m + row) * I + n + pair;
            dst[0] = v.x;
            dst[1] = v.y;
        }
        __syncthreads();
        if (tid == 0) last = last_arrival(arrive + group, 8);
        __syncthreads();
        if (last) {
            const int lane = tid & 31;
            for (int r = tid >> 5; r < m; r += 4) {
                const int idx = r * I + group * 32 + lane;
                const float ga = __bfloat162float(__float2bfloat16_rn(ld_cg_f32(gu + idx)));
                const float ua = __bfloat162float(__float2bfloat16_rn(ld_cg_f32(gu + m * I + idx)));
                const float g = fminf(ga, kSwiGluLimit);
                const float u = fmaxf(-kSwiGluLimit, fminf(ua, kSwiGluLimit));
                const float y = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g / (1.f + expf(-g)), u)));
                float mx = fabsf(y);
                #pragma unroll
                for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                const uint8_t sc = ue8m0_from_amax_fp8(mx);
                out[idx] = float_to_fp8_e4m3(fmaxf(-448.f, fminf(448.f, y * ue8m0_to_inv_float(sc))));
                if (!lane) scales[r * (I / 32) + group] = sc;
            }
        }
    }
    pdl_launch_dependents<PDL>();
}
} // namespace detail

// Runtime-owned activation buffers select this overload. The const-input
// P17E entry point remains available as a reference and for other shapes.
inline cudaError_t launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
    uint8_t* a, uint8_t* sa, const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w3, const uint8_t* s3, float* gu, uint32_t* arrive,
    uint8_t* out, uint8_t* scales, int intermediate,
    const __nv_bfloat16* x, const __nv_bfloat16* gate, float* raw,
    int m, int k, cudaStream_t stream, int pdl_override = -1) {
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(x) |
        reinterpret_cast<uintptr_t>(w1) | reinterpret_cast<uintptr_t>(w3) | reinterpret_cast<uintptr_t>(gate);
    if (!p20bd::router_ldg256_enabled() || !p20bd::router_ldg256_shape(m, intermediate, k, addresses))
        return launch_binv_cosched_shared_w1w3_plus_router_gemv_p17e(
            static_cast<const uint8_t*>(a), sa, w1, s1, w3, s3, gu, arrive, out, scales,
            intermediate, x, gate, raw, m, k, stream, pdl_override);
    auto launch = [&](auto flag) {
        constexpr bool pdl = decltype(flag)::value;
        return detail::launch_pdl_kernel<pdl>(dim3(p20bd::kFusedBlocks), dim3(128), 0, stream,
            detail::router_shared_ldg256<pdl>, a, sa, w1, s1, w3, s3, gu, arrive, out, scales, x, gate, raw, m);
    };
    return decode_pdl_enabled(m, pdl_override) ? launch(std::true_type{}) : launch(std::false_type{});
}
} // namespace ds41::decode_fused
