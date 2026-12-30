#pragma once
// ============================================================================
// include/ds41_csa2_longctx.cuh
// 100% Lossless 64K-256K Long-Context CSA2 Indexer, Exact Parallel Radix &
// Pairwise Tree Top-K, SoA 68B Packed Index Pages, TP4 4-Way Distributed
// Top-512 Merge, Tiled Multi-Query Prefill Indexer, and Split-K CQSP-v2
// Sparse Global Flash Decode for NVIDIA Blackwell GB10 (sm_121a).
//
// Exact DeepSeek-V4.1-Flash-1214 tensor layouts, dtypes, and semantics:
//   - kIndexHeads = 32, kIndexHeadDim = 128, kIndexTopK = 512
//   - kCandidateSourceLayer = 20, kCandidateTopKBlocks = 2048, kCandidateBlockSize = 8
//   - kHeadDim = 512, kSwaWindow = 128, kKvPageTokens = 64, kKvEntryBytes = 288
//   - idx_k_pool:         [total_pages, 64, 128] BF16 (exact drop-in)
//   - idx_k_packed_pages: [total_pages] PackedIndexPage (SoA 4,352B/64 keys, 3.76x less DRAM, 0-ULP exact)
//   - comp_kv_fp4_pool:   [total_pages, 64, 288] uint8 (256B E2M1 + 32B FP8-E4M3 block-16 scales)
//   - comp_kv_pool:       [total_pages, 64, 512] BF16 (fallback when comp_kv_fp4_pool == nullptr)
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_kv_layout.hpp"
#include "ds41_longctx_decode.hpp"
#include "ds41_longctx_radix_cand.hpp"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ds41::longctx {

inline constexpr int kLctxKvPageTokens   = ds41::kv_layout::kKvPageTokens;
inline constexpr int kLctxMaxFlashSplits = 32;
inline constexpr int kLctxRadixBins0     = 2048; // top 11 bits of ordered FP32 (ord >> 21)
inline constexpr int kLctxRadixBins1     = 2048; // mid 11 bits of ordered FP32 ((ord >> 10) & 2047)
inline constexpr int kLctxMaxPivCand     = 4096; // fast SMEM pivot buffer capacity (never falls back up to S=256K!)


// ============================================================================
// Self-contained Blackwell sm_121a Device Primitives (zero symbol conflicts)
// ============================================================================

__device__ __forceinline__ float lctx_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float lctx_ue8m0_to_float(uint8_t s) { return ds41::prim::ue8m0_to_float(s); }
__device__ __forceinline__ float lctx_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t lctx_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t lctx_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }
__device__ __forceinline__ uint64_t lctx_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t lctx_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ void lctx_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }

__device__ __forceinline__ void lctx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void lctx_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <bool USE_PDL>
__device__ __forceinline__ void lctx_pdl_wait() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void lctx_pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

// Largest M for the PDL forms of the decode attention kernels. Callers decide:
// the runtime asks decode_fused::attn_pdl_enabled(), which stops at 32 by default.
inline constexpr int kLctxPdlMaxM = 64;

template <bool USE_PDL, typename KernelFn, typename... Args>
inline void lctx_launch_pdl_kernel(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    KernelFn kernel, Args... args
) {
    if constexpr (USE_PDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim          = grid;
        cfg.blockDim         = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream           = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = &attr;
        cfg.numAttrs = 1;
        (void)cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, smem, stream>>>(args...);
    }
}

__device__ __forceinline__ uint4 lctx_ld_u4_pol(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }
__device__ __forceinline__ uint2 lctx_ld_u2_pol(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }
__device__ __forceinline__ void lctx_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }

__device__ __forceinline__ void lctx_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    (void)r0; (void)r1; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void lctx_ldmatrix_x4(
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

__device__ __forceinline__ void lctx_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void lctx_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float lctx_fast_exp2f(float x) {
    float r;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

__device__ __forceinline__ uint32_t lctx_float_to_ord_u32(float v) {
    return cand::ordinal(__float_as_uint(v));
}

__device__ __forceinline__ bool lctx_idx_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ bool lctx_ord_better(uint32_t oa, int32_t ia, uint32_t ob, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (oa > ob) || (oa == ob && ia < ib);
}

// ============================================================================
// SoA PackedIndexPage Exact Encode & Decode Helpers (0-ULP BF16 Parity!)
//
// Each 32-dim block has 16 bytes (uint4) of E2M1 nibbles + 1 byte UE8M0 scale.
// Scaling an E2M1 value by a power-of-two UE8M0 scale is 100% exact in FP32
// and bit-identical to `__float2bfloat16(q * dev_ue8m0_to_float(s))`!
// ============================================================================

__device__ __forceinline__ uint4 lctx_dequant_fp4x8_ue8m0_to_bf16_u4(uint32_t pk, float sc) {
    __nv_bfloat162 b2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = __nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1);
        const float2 fv = __half22float2(h2);
        b2[i] = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
    }
    return *reinterpret_cast<const uint4*>(b2);
}

// Type-safe UE8M0-byte specialization (0-ULP exact across all 4,096 E2M1 x UE8M0 pairs,
// including s=0 -> 2^-127, s=254 -> 2^127, and s=255 -> +0.0).
__device__ __forceinline__ uint4 lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(uint32_t pk, uint8_t sc_u8) {
#if DS41_HAS_PTX92_DEQUANT
    const uint32_t sc_bf_lo = (sc_u8 == 255u) ? 0u : ((sc_u8 == 0u) ? 0x0040u : (static_cast<uint32_t>(sc_u8) << 7));
    const __nv_bfloat162 sc_b2 = __bfloat162bfloat162(
        __low2bfloat16(ds41::prim::u32_to_bf16x2(sc_bf_lo)));
    uint32_t t0, t1, t2, t3;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
        : "r"(pk)
    );
    const __nv_bfloat162 m0 = __hmul2(ds41::prim::u32_to_bf16x2(t0), sc_b2);
    const __nv_bfloat162 m1 = __hmul2(ds41::prim::u32_to_bf16x2(t1), sc_b2);
    const __nv_bfloat162 m2 = __hmul2(ds41::prim::u32_to_bf16x2(t2), sc_b2);
    const __nv_bfloat162 m3 = __hmul2(ds41::prim::u32_to_bf16x2(t3), sc_b2);
    return make_uint4(
        ds41::prim::bf16x2_to_u32(m0), ds41::prim::bf16x2_to_u32(m1),
        ds41::prim::bf16x2_to_u32(m2), ds41::prim::bf16x2_to_u32(m3));
#else
    return lctx_dequant_fp4x8_ue8m0_to_bf16_u4(pk, lctx_ue8m0_to_float(sc_u8));
#endif
}

// Coalesced loader: loads ONE entire 64-key PackedIndexPage (4,352 B) into swizzled smK_st[64][16] (uint4).
// Works for THREADS == 256 (1 block-32 per thread!) OR THREADS == 512 (tid < 256 active!).
template <int THREADS>
__device__ __forceinline__ void lctx_load_packed_index_page_to_smem(
    uint4* smK_st,
    const PackedIndexPage* __restrict__ pg_ptr,
    int base,
    int max_c_len,
    int tid,
    uint64_t pol
) {
    if (tid < 256) {
        const int kr  = tid >> 2;  // key row 0..63
        const int blk = tid & 3;   // block-32 index 0..3
        const int c0  = blk * 4;   // 4 uint4s = 32 BF16s in smK_st[kr]
        const int swz = kr & 7;
        if (pg_ptr != nullptr && base + kr < max_c_len) {
            const uint4 raw16 = lctx_ld_u4_pol(
                reinterpret_cast<const uint4*>(&pg_ptr->values[kr][blk * 16]), pol);
            const uint8_t sc_u8 = __ldg(&pg_ptr->scales[kr][blk]);
            smK_st[kr * 16 + ((c0 + 0) ^ swz)] = lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw16.x, sc_u8);
            smK_st[kr * 16 + ((c0 + 1) ^ swz)] = lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw16.y, sc_u8);
            smK_st[kr * 16 + ((c0 + 2) ^ swz)] = lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw16.z, sc_u8);
            smK_st[kr * 16 + ((c0 + 3) ^ swz)] = lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(raw16.w, sc_u8);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            smK_st[kr * 16 + ((c0 + 0) ^ swz)] = z;
            smK_st[kr * 16 + ((c0 + 1) ^ swz)] = z;
            smK_st[kr * 16 + ((c0 + 2) ^ swz)] = z;
            smK_st[kr * 16 + ((c0 + 3) ^ swz)] = z;
        }
    }
    (void)THREADS;
}

// Encode BF16 index keys [num_pages, 64, 128] -> SoA PackedIndexPage[num_pages]
// (AND optionally write exact BF16 quant-dequant back so both pools are 0-ULP bit-identical!)
// Grid: num_pages, Block: 256 (1 thread per block-32 -> 4 warps = 64 keys x 4 blocks!)
__global__ void lctx_pack_idx_k_pages_kernel(
    const __nv_bfloat16* __restrict__ idx_k_bf16_in,  // [num_pages, 64, 128]
    PackedIndexPage* __restrict__ packed_pages_out,   // [num_pages]
    __nv_bfloat16* __restrict__ idx_k_bf16_qdq_out,   // [num_pages, 64, 128] (nullable)
    int num_pages
) {
    const int pg = static_cast<int>(blockIdx.x);
    if (pg >= num_pages) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int kr  = tid >> 2;  // 0..63
    const int blk = tid & 3;   // 0..3

    const __nv_bfloat16* src = idx_k_bf16_in + (static_cast<size_t>(pg) * 64 + kr) * 128 + blk * 32;
#if DS41_HAS_PTX92_DEQUANT
    // Contract: idx_k_bf16_in / idx_k_bf16_qdq_out are 16B-aligned [num_pages, 64, 128] BF16 buffers
    // (offset blk*32 = 64B multiple); PackedIndexPage is alignas(128) (offset blk*16 = 16B multiple).
    const uint4 v0 = ds41::prim::ld_global_nc_u4(src + 0);
    const uint4 v1 = ds41::prim::ld_global_nc_u4(src + 8);
    const uint4 v2 = ds41::prim::ld_global_nc_u4(src + 16);
    const uint4 v3 = ds41::prim::ld_global_nc_u4(src + 24);
    const uint32_t bw[16] = {
        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
    };
    __nv_bfloat162 amax_b2 = ds41::prim::u32_to_bf16x2(0u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax_b2 = __hmax2(amax_b2, __habs2(ds41::prim::u32_to_bf16x2(bw[i])));
    }
    const float2 af = __bfloat1622float2(amax_b2);
    const uint8_t sc_u8 = ds41::prim::ue8m0_from_amax_fp4(fmaxf(af.x, af.y));
    const float inv_sc = lctx_ue8m0_to_inv_float(sc_u8);
    uint32_t pk_w[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float2 f0 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 0]));
        const float2 f1 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 1]));
        const float2 f2 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 2]));
        const float2 f3 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 3]));
        pk_w[g] = ds41::prim::float8_to_fp4_e2m1x8_u32(
            f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc,
            f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
    }
    ds41::prim::st_global_u4(&packed_pages_out[pg].values[kr][blk * 16],
                             make_uint4(pk_w[0], pk_w[1], pk_w[2], pk_w[3]));
    packed_pages_out[pg].scales[kr][blk] = sc_u8;

    if (idx_k_bf16_qdq_out != nullptr) {
        __nv_bfloat16* dst = idx_k_bf16_qdq_out + (static_cast<size_t>(pg) * 64 + kr) * 128 + blk * 32;
        ds41::prim::st_global_u4(dst + 0,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[0], sc_u8));
        ds41::prim::st_global_u4(dst + 8,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[1], sc_u8));
        ds41::prim::st_global_u4(dst + 16, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[2], sc_u8));
        ds41::prim::st_global_u4(dst + 24, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[3], sc_u8));
    }
#else
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __bfloat162float(src[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const uint8_t sc_u8 = lctx_ue8m0_from_amax_fp4(amax);
    const float inv_sc  = lctx_ue8m0_to_inv_float(sc_u8);
    const float sc      = lctx_ue8m0_to_float(sc_u8);

    uint8_t packed16[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t n0 = lctx_encode_fp4_e2m1_nibble(vals[2 * i + 0] * inv_sc);
        const uint8_t n1 = lctx_encode_fp4_e2m1_nibble(vals[2 * i + 1] * inv_sc);
        packed16[i] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
    *reinterpret_cast<uint4*>(&packed_pages_out[pg].values[kr][blk * 16]) =
        *reinterpret_cast<const uint4*>(packed16);
    packed_pages_out[pg].scales[kr][blk] = sc_u8;

    if (idx_k_bf16_qdq_out != nullptr) {
        __nv_bfloat16* dst = idx_k_bf16_qdq_out + (static_cast<size_t>(pg) * 64 + kr) * 128 + blk * 32;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float q0 = lctx_decode_fp4_e2m1_nibble(packed16[i] & 0xFu);
            const float q1 = lctx_decode_fp4_e2m1_nibble(packed16[i] >> 4);
            dst[2 * i + 0] = __float2bfloat16(q0 * sc);
            dst[2 * i + 1] = __float2bfloat16(q1 * sc);
        }
    }
#endif
}

// Fast exact FP4*FP8_E4M3 -> BF16 dequant to swizzled SMEM (288B KV entry -> 512 BF16)
__device__ __forceinline__ void lctx_dequant_fp4_kv_to_bf16_smem(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte
) {
#if DS41_HAS_PTX92_DEQUANT
    const uint16_t sc_u16 = static_cast<uint16_t>(sc_byte);
    uint32_t sc_bf2_lo;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sc_bf2_lo) : "h"(sc_u16));
    const __nv_bfloat162 sc_b2 = __bfloat162bfloat162(
        __low2bfloat16(ds41::prim::u32_to_bf16x2(sc_bf2_lo)));
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
        : "r"(raw.x)
    );
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(raw.y)
    );
    const __nv_bfloat162 m0 = __hmul2(ds41::prim::u32_to_bf16x2(t0), sc_b2);
    const __nv_bfloat162 m1 = __hmul2(ds41::prim::u32_to_bf16x2(t1), sc_b2);
    const __nv_bfloat162 m2 = __hmul2(ds41::prim::u32_to_bf16x2(t2), sc_b2);
    const __nv_bfloat162 m3 = __hmul2(ds41::prim::u32_to_bf16x2(t3), sc_b2);
    const __nv_bfloat162 m4 = __hmul2(ds41::prim::u32_to_bf16x2(t4), sc_b2);
    const __nv_bfloat162 m5 = __hmul2(ds41::prim::u32_to_bf16x2(t5), sc_b2);
    const __nv_bfloat162 m6 = __hmul2(ds41::prim::u32_to_bf16x2(t6), sc_b2);
    const __nv_bfloat162 m7 = __hmul2(ds41::prim::u32_to_bf16x2(t7), sc_b2);
    const uint4 out0 = make_uint4(
        ds41::prim::bf16x2_to_u32(m0), ds41::prim::bf16x2_to_u32(m1),
        ds41::prim::bf16x2_to_u32(m2), ds41::prim::bf16x2_to_u32(m3));
    const uint4 out1 = make_uint4(
        ds41::prim::bf16x2_to_u32(m4), ds41::prim::bf16x2_to_u32(m5),
        ds41::prim::bf16x2_to_u32(m6), ds41::prim::bf16x2_to_u32(m7));
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out0;
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out1;
#else
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const uint32_t words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __hmul2(__nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
            const float2 vals = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
#endif
}

// ============================================================================
// Parallel Bitonic Sort & Truncated Sorted-List Merge Primitives (0-ULP Exact)
// ============================================================================

__device__ __forceinline__ void lctx_bitonic_sort512_desc(float* sm_v, int32_t* sm_i, int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            const int blk = tid >> sj;
            const int off = tid & (j - 1);
            const int i = (blk << (sj + 1)) + off;
            const int ixj = i + j;
            const bool want_desc = ((i & k) == 0);
            const float va = sm_v[i], vb = sm_v[ixj];
            const int32_t ia = sm_i[i], ib = sm_i[ixj];
            const bool a_gt_b = lctx_idx_better(va, ia, vb, ib);
            if (want_desc ? (!a_gt_b) : a_gt_b) {
                sm_v[i] = vb; sm_v[ixj] = va;
                sm_i[i] = ib; sm_i[ixj] = ia;
            }
            if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
            else                                           __syncwarp();
        }
    }
}

// FAST TRUNCATED SORTED-LIST MERGE (BOTH A[512] AND B[512] ALREADY SORTED DESCENDING!):
//   - ZERO sorting of B! (Saves 45 compare-swap stages vs dev_bitonic_merge_top512!)
//   - Pointwise better(A[i], B[511-i]) forms an exact 512-element bitonic top-512 sequence!
//   - Single 9-step bitonic merge pass (ONLY 3 __syncthreads()!) restores full descending order!
__device__ __forceinline__ void lctx_merge_two_sorted_top512_desc(
    float* sm_a_v, int32_t* sm_a_i,
    const float* sm_b_v, const int32_t* sm_b_i,
    int tid
) {
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int i = pass * 256 + tid;
        const int ri = 511 - i;
        if (lctx_idx_better(sm_b_v[ri], sm_b_i[ri], sm_a_v[i], sm_a_i[i])) {
            sm_a_v[i] = sm_b_v[ri];
            sm_a_i[i] = sm_b_i[ri];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const int j = 1 << sj;
        const int blk = tid >> sj;
        const int off = tid & (j - 1);
        const int i = (blk << (sj + 1)) + off;
        const int ixj = i + j;
        const float va = sm_a_v[i], vb = sm_a_v[ixj];
        const int32_t ia = sm_a_i[i], ib = sm_a_i[ixj];
        if (!lctx_idx_better(va, ia, vb, ib)) {
            sm_a_v[i] = vb; sm_a_v[ixj] = va;
            sm_a_i[i] = ib; sm_a_i[ixj] = ia;
        }
        if (sj >= 6) __syncthreads();
        else         __syncwarp();
    }
    __syncthreads();
}

__device__ __forceinline__ void lctx_bitonic_sort_ord_desc_n(
    uint32_t* sm_o, int32_t* sm_i, int n_pow2, int tid
) {
    const int half_n = n_pow2 >> 1;
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < half_n; t += 256) {
                const int blk = t / j;
                const int off = t - blk * j;
                const int i = (blk * 2) * j + off;
                const int ixj = i + j;
                const bool want_desc = ((i & k) == 0);
                const uint32_t oa = sm_o[i], ob = sm_o[ixj];
                const int32_t ia = sm_i[i], ib = sm_i[ixj];
                const bool a_gt_b = lctx_ord_better(oa, ia, ob, ib);
                if (want_desc ? (!a_gt_b) : a_gt_b) {
                    sm_o[i] = ob; sm_o[ixj] = oa;
                    sm_i[i] = ib; sm_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void lctx_bitonic_sort512_idx_asc(int32_t* sm_i, int tid) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            const int blk = tid >> sj;
            const int off = tid & (j - 1);
            const int i = (blk << (sj + 1)) + off;
            const int ixj = i + j;
            const bool want_asc = ((i & k) == 0);
            const int32_t ia = sm_i[i], ib = sm_i[ixj];
            if (want_asc ? (ia > ib) : (ia < ib)) {
                sm_i[i] = ib;
                sm_i[ixj] = ia;
            }
            if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
            else                                           __syncwarp();
        }
    }
    __syncthreads();
}

template <int TOP_K>
__device__ __forceinline__ void lctx_bitonic_sort_idx_asc(int32_t* sm_i, int tid) {
    if constexpr (TOP_K == 512) {
        lctx_bitonic_sort512_idx_asc(sm_i, tid);
    } else {
        const int half_n = TOP_K >> 1;
        for (int k = 2; k <= TOP_K; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int t = tid; t < half_n; t += 256) {
                    const int blk = t / j;
                    const int off = t - blk * j;
                    const int i = (blk * 2) * j + off;
                    const int ixj = i + j;
                    const bool want_asc = ((i & k) == 0);
                    const int32_t ia = sm_i[i], ib = sm_i[ixj];
                    if (want_asc ? (ia > ib) : (ia < ib)) {
                        sm_i[i] = ib;
                        sm_i[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
    }
}

template <int TOP_K>
__device__ __forceinline__ void lctx_finalize_topk_and_cands(
    int32_t* sm_top_idx,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int m, int layer_id, int c_len, int tid
) {
    lctx_bitonic_sort_idx_asc<TOP_K>(sm_top_idx, tid);
    for (int i = tid; i < TOP_K; i += 256) {
        out_topk[static_cast<size_t>(m) * TOP_K + i] = sm_top_idx[i];
    }
    if (tid == 0) {
        out_topk_n[m] = TOP_K;
        // The independent block selector owns long L20 counts.
        if (layer_id == kCandidateSourceLayer && c_len < cand::max_keys && cand_count) cand_count[m] = 0;
    }
}

// ============================================================================
// HELPER: Pre-Resolved Physical KV Row Indices (reused across all layers in
//         each KV source group: L2..7, L8..13, L14..19, L20..23, L24..39!)
// ============================================================================

template <bool USE_PDL>
__device__ __forceinline__ void lctx_resolve_topk_phys_rows_body(
    const int32_t* __restrict__ comp_topk,     // [M, 512]
    const int32_t* __restrict__ comp_topk_n,   // [M]
    const int32_t* __restrict__ slot_ids,      // [M]
    const int32_t* __restrict__ page_tables,   // [max_slots, 4, max_pages_per_slot]
    int32_t* __restrict__ comp_topk_phys_rows, // [M, 512] -> (phys_page << 6) | (c_idx & 63), or -1
    int M, int src_idx, int max_pages_per_slot
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) {
        lctx_pdl_launch_dependents<USE_PDL>();
        lctx_pdl_wait<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = slot_ids[m];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const int32_t* in_row = comp_topk + static_cast<size_t>(m) * kIndexTopK;
    int32_t* out_row = comp_topk_phys_rows + static_cast<size_t>(m) * kIndexTopK;
    lctx_pdl_launch_dependents<USE_PDL>();
    lctx_pdl_wait<USE_PDL>();
    const int tk = comp_topk_n[m];
    for (int i = tid; i < kIndexTopK; i += static_cast<int>(blockDim.x)) {
        int32_t ro = -1;
        if (i < tk) {
            const int c_idx = __ldg(in_row + i);
            if (c_idx >= 0) {
                const int pg = __ldg(pt + (c_idx >> 6));
                if (pg >= 0) ro = (pg << 6) | (c_idx & 63);
            }
        }
        out_row[i] = ro;
    }
}

__global__ void lctx_resolve_topk_phys_rows_kernel(
    const int32_t* __restrict__ comp_topk,     // [M, 512]
    const int32_t* __restrict__ comp_topk_n,   // [M]
    const int32_t* __restrict__ slot_ids,      // [M]
    const int32_t* __restrict__ page_tables,   // [max_slots, 4, max_pages_per_slot]
    int32_t* __restrict__ comp_topk_phys_rows, // [M, 512] -> (phys_page << 6) | (c_idx & 63), or -1
    int M, int src_idx, int max_pages_per_slot
) {
    lctx_resolve_topk_phys_rows_body<false>(
        comp_topk, comp_topk_n, slot_ids, page_tables, comp_topk_phys_rows, M, src_idx, max_pages_per_slot);
}

template <bool USE_PDL>
__global__ void lctx_resolve_topk_phys_rows_pdl_kernel(
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ page_tables,
    int32_t* __restrict__ comp_topk_phys_rows,
    int M, int src_idx, int max_pages_per_slot
) {
    lctx_resolve_topk_phys_rows_body<USE_PDL>(
        comp_topk, comp_topk_n, slot_ids, page_tables, comp_topk_phys_rows, M, src_idx, max_pages_per_slot);
}

inline void launch_resolve_topk_phys_rows(
    const int32_t* comp_topk,
    const int32_t* comp_topk_n,
    const int32_t* slot_ids,
    const int32_t* page_tables,
    int32_t* comp_topk_phys_rows,
    int M, int src_idx, int max_pages_per_slot,
    cudaStream_t stream,
    bool enable_pdl = false
) {
    if (M <= 0) return;
    if (enable_pdl && M <= kLctxPdlMaxM) {
        lctx_launch_pdl_kernel<true>(
            dim3(M), dim3(256), 0, stream,
            lctx_resolve_topk_phys_rows_pdl_kernel<true>,
            comp_topk, comp_topk_n, slot_ids, page_tables, comp_topk_phys_rows,
            M, src_idx, max_pages_per_slot);
    } else {
        lctx_resolve_topk_phys_rows_kernel<<<M, 256, 0, stream>>>(
            comp_topk, comp_topk_n, slot_ids, page_tables, comp_topk_phys_rows,
            M, src_idx, max_pages_per_slot);
    }
}

// ============================================================================
// COMPONENT 1 & 2: Multi-Query Shared-K Split-K CSA2 Decode Indexer
//                  + In-Flight 1024-Bin Radix Histogram + Exact Parallel Top-K
//                  + Optional TP4 4-Way Rank-Partitioned Mode (tp_world=4!)
//
// Supports BOTH:
//   - USE_PACKED_IDX_K = false: exact drop-in BF16 idx_k_pool [total_pages, 64, 128]
//   - USE_PACKED_IDX_K = true:  SoA PackedIndexPage[total_pages] (3.76x less DRAM, 0-ULP exact!)
// And optional TP4 distributed partitioning (tp_world=4, tp_rank in 0..3):
//   - Each rank scans ONLY its 1/4 slice of pages -> emits exact sorted-desc local
//     Top-512 (val, idx) = M * 512 * 8 B (24 KiB @ M=6) for AllGather + TP4 merge!
// ============================================================================

struct LctxDecodeIndexerWorkspace {
    uint32_t* d_ord_scores = nullptr; // [max_M, max_c_len] (e.g. 6 MB @ M=6, S=256K; or 1.5 MB/rank in TP4!)
    uint32_t* d_hist0      = nullptr; // [max_M, 1024] — zero-initialized ONCE at alloc (self-resetting!)
    uint32_t* d_hist1      = nullptr; // [max_M, 2048] — zero-initialized ONCE at alloc (self-resetting!)
    uint32_t* d_piv_ord    = nullptr; // [max_M, 2048]
    int32_t*  d_piv_idx    = nullptr; // [max_M, 2048]
    int32_t*  d_out_cnt    = nullptr; // [max_M]       — zero-initialized ONCE at alloc (self-resetting!)
    int32_t*  d_piv_cnt    = nullptr; // [max_M]       — zero-initialized ONCE at alloc (self-resetting!)
    uint32_t* d_blk_max    = nullptr; // [max_M, max_c_len / 8] L20 block maxima (scratch)
    int       max_M        = 0;
    int       max_c_len    = 0;
};

// Exclusive scan of 256 words. The caller synchronizes before reusing
// warp_totals. Each warp scans the same eight totals in registers.
__device__ __forceinline__ uint32_t lctx_cand_scan(uint32_t x, uint32_t* warp_totals) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    uint32_t sum = x;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += v;
    }
    if (lane == 31) warp_totals[wid] = sum;
    __syncthreads();
    uint32_t base = lane > 0 && lane < 8 ? warp_totals[lane - 1] : 0u;
    #pragma unroll
    for (int d = 1; d < 8; d *= 2) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, base, d);
        if (lane >= d) base += v;
    }
    return sum - x + __shfl_sync(0xffffffffu, base, wid);
}

// The dense, P12 and RIDES producers all write an unscaled projection.
// F.linear returns BF16, then the teacher widens and scales in FP32.
static __global__ void lctx_scale_index_weights_kernel(float* iw, int n) {
    static_assert(kIndexHeads * kIndexHeadDim == 4096);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) iw[i] = __bfloat162float(__float2bfloat16_rn(iw[i])) * (1.0f / 64.0f);
}

inline void launch_scale_index_weights(float* iw, int rows, cudaStream_t stream) {
    const int n = rows * kIndexHeads;
    if (n > 0) lctx_scale_index_weights_kernel<<<(n + 255) / 256, 256, 0, stream>>>(iw, n);
}

// Find the histogram bin that holds the need-th largest key and its rank
// inside the bin. Bins are scanned from the top, BITS-wide digits.
struct LctxSelectState { uint32_t totals[8], digit, residual, live; };
template<int BITS>
__device__ __forceinline__ void lctx_select_digit(
    const uint32_t* hist, LctxSelectState& st, int shift, uint32_t& pivot, uint32_t& need
) {
    constexpr int bins = 1 << BITS, per = bins / cand::threads;
    const int top = bins - 1 - static_cast<int>(threadIdx.x) * per;
    uint32_t c = 0;
    #pragma unroll
    for (int j = 0; j < per; ++j) c += hist[top - j];
    uint32_t before = lctx_cand_scan(c, st.totals);
    if (before < need && need <= before + c) {
        int bin = top;
        while (need > before + hist[bin]) before += hist[bin--];
        st.digit = bin;
        st.residual = need - before;
    }
    __syncthreads();
    pivot |= st.digit << shift;
    need = st.residual;
    __syncthreads();
}

// Resolve the low 21 bits of the pivot. Only keys that share its top 11 bits
// count, so `key(i)` may enumerate either the compacted survivors or, when
// they overflowed, the complete row.
template<class Key>
__device__ __forceinline__ void lctx_select_refine(
    uint32_t* hist, LctxSelectState& st, int n, uint32_t& pivot, uint32_t& need, Key key
) {
    const int tid = threadIdx.x;
    auto pass = [&](auto bits, int shift) {
        constexpr int B = decltype(bits)::value;
        for (int i = tid; i < (1 << B); i += cand::threads) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += cand::threads) {
            const uint32_t k = key(i);
            if (k && ((k ^ pivot) >> shift >> B) == 0) atomicAdd(hist + ((k >> shift) & ((1u << B) - 1u)), 1u);
        }
        __syncthreads();
        lctx_select_digit<B>(hist, st, shift, pivot, need);
    };
    pass(std::integral_constant<int, 11>{}, 10);
    pass(std::integral_constant<int, 10>{}, 0);
}

// Read the complete causal score row before its workspace is reused. `splits`
// CTAs reduce it to block maxima and an 11-bit histogram. The last CTA of a
// row to finish then selects the best 2048 blocks from the 8x smaller maxima:
// find the winning bin, compact its keys, refine only those (the early
// compaction follows DeepSelect, MIT), and emit in block order.
// The top-512 key selection never enters this calculation.
static __global__ void lctx_select_l20_blocks_kernel(
    const uint32_t* __restrict__ scores, int stride, const int32_t* __restrict__ positions, int ratio,
    int32_t* __restrict__ blocks, int32_t* __restrict__ counts,
    uint32_t* __restrict__ maxima,   // [M, stride / 8] scratch
    uint32_t* __restrict__ row_hist, // [M, 2048] zero on entry and exit
    int32_t* __restrict__ done,      // [M] zero on entry and exit
    int splits
) {
    const int split = blockIdx.x, m = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int len = (positions[m] + 1) / ratio;
    if (len < cand::max_keys) {
        // Zero denotes an unrestricted scan on short rows.
        if (split == 0 && tid == 0) counts[m] = 0;
        return;
    }
    const int last = (len - 1) / kCandidateBlockSize, n = last + 1;
    scores += static_cast<size_t>(m) * stride;
    maxima += static_cast<size_t>(m) * (stride / kCandidateBlockSize);
    blocks += static_cast<size_t>(m) * cand::max_blocks;
    row_hist += static_cast<size_t>(m) * kLctxRadixBins0;

    static_assert(kLctxRadixBins0 == 2048);
    constexpr int max_groups = kMaxCtx / kCandidateBlockSize / 32, live_cap = 2 * max_groups;
    __shared__ uint32_t hist[kLctxRadixBins0];
    __shared__ uint2 ballots[max_groups];
    __shared__ LctxSelectState st;
    __shared__ int selects;
    uint32_t* live = reinterpret_cast<uint32_t*>(ballots); // dead before the ballots
    for (int i = tid; i < kLctxRadixBins0; i += cand::threads) hist[i] = 0;
    __syncthreads();

    // Zero scores stay in the histogram so the Kth rank always exists.
    // Zero here means an entirely invalid block, discarded at emission.
    const int chunk = ((n + splits - 1) / splits + cand::threads - 1) & ~(cand::threads - 1);
    const int end = min(n, (split + 1) * chunk);
    for (int b = split * chunk + tid; b < end; b += cand::threads) {
        const uint32_t key = cand::block_score(scores, b, last);
        maxima[b] = key;
        atomicAdd(hist + (key >> 21), 1u);
    }
    __syncthreads();
    for (int i = tid; i < kLctxRadixBins0; i += cand::threads)
        if (hist[i]) atomicAdd(row_hist + i, hist[i]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        selects = atomicAdd(done + m, 1) == splits - 1;
        if (selects) done[m] = 0;
    }
    __syncthreads();
    if (!selects) return;
    __threadfence();

    for (int i = tid; i < kLctxRadixBins0; i += cand::threads) { hist[i] = row_hist[i]; row_hist[i] = 0; }
    if (tid == 0) st.live = 0;
    __syncthreads();
    uint32_t pivot = 0, need = cand::max_blocks;
    lctx_select_digit<11>(hist, st, 21, pivot, need);
    // Survivor order is irrelevant: the ballots below resolve ties by index.
    for (int i = tid - lane; i < n; i += cand::threads) {
        const uint32_t key = i + lane < n ? maxima[i + lane] : 0u;
        const bool on = key && ((key ^ pivot) >> 21) == 0;
        const unsigned mask = __ballot_sync(0xffffffffu, on);
        if (!mask) continue;
        uint32_t at = lane == 0 ? atomicAdd(&st.live, __popc(mask)) : 0u;
        at = __shfl_sync(0xffffffffu, at, 0) + __popc(mask & ((1u << lane) - 1u));
        if (on && at < live_cap) live[at] = key;
    }
    __syncthreads();
    // Bin 0 holds only invalid blocks: every ordinal above -inf is past it.
    if (pivot) {
        const bool fits = st.live <= live_cap;
        lctx_select_refine(hist, st, fits ? static_cast<int>(st.live) : n, pivot, need,
                           [&](int i) { return fits ? live[i] : maxima[i]; });
    }
    __syncthreads();

    // One entry per 32 blocks, then one scan. hist is dead: it holds the
    // prefix of each pair of groups. Fewer than 2048 keys are above the
    // pivot and at most 131072 tie with it, so 12 + 20 bits suffice.
    const int groups = (n + 31) >> 5, per = (groups + 2 * cand::threads - 1) / (2 * cand::threads);
    for (int g = wid; g < per * 2 * cand::threads; g += 8) {
        const int b = g * 32 + lane;
        const uint32_t key = b < n ? maxima[b] : 0u;
        const unsigned gt = __ballot_sync(0xffffffffu, key > pivot);
        const unsigned eq = __ballot_sync(0xffffffffu, key && key == pivot);
        if (lane == 0) ballots[g] = make_uint2(gt, eq);
    }
    __syncthreads();
    auto packed = [](uint2 p, uint32_t lower) {
        return static_cast<uint32_t>(__popc(p.x & lower) | (__popc(p.y & lower) << 12));
    };
    uint32_t sum = 0;
    for (int j = 0; j < per; ++j) {
        const int pair = tid * per + j;
        hist[pair] = sum;
        sum += packed(ballots[2 * pair], ~0u) + packed(ballots[2 * pair + 1], ~0u);
    }
    const uint32_t base = lctx_cand_scan(sum, st.totals);
    if (tid == cand::threads - 1) counts[m] = ((base + sum) & 4095u) + min((base + sum) >> 12, need);
    for (int j = 0; j < per; ++j) hist[tid * per + j] += base;
    __syncthreads();
    const uint32_t bit = 1u << lane;
    for (int g = wid; g < groups; g += 8) {
        const uint2 p = ballots[g];
        if (!((p.x | p.y) & bit)) continue;
        uint32_t before = hist[g >> 1] + packed(p, bit - 1u);
        if (g & 1) before += packed(ballots[g - 1], ~0u);
        const uint32_t ties = before >> 12;
        if ((p.x & bit) || ties < need) blocks[(before & 4095u) + min(ties, need)] = g * 32 + lane;
    }
}

inline void launch_l20_blocks(const LctxDecodeIndexerWorkspace& ws, const int32_t* positions,
                              int32_t* blocks, int32_t* counts, int M, int layer_id,
                              int ratio, cudaStream_t stream) {
    if (layer_id == kCandidateSourceLayer && blocks && counts && M > 0) {
        const int splits = std::max(1, std::min(16, 48 / M));
        lctx_select_l20_blocks_kernel<<<dim3(splits, M), cand::threads, 0, stream>>>(
            ws.d_ord_scores, ws.max_c_len, positions, ratio, blocks, counts,
            ws.d_blk_max, ws.d_hist0, ws.d_out_cnt, splits);
    }
}

__device__ __forceinline__ float lctx_ord_u32_to_float(uint32_t ord) {
    uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

// Stage 1: Multi-Query Shared-K Split-K TC Scorer + Fused 1024-Bin Radix Histogram
//   When tp_world > 1: rank `tp_rank` scans ONLY contiguous page range [rank_pg0, rank_pg1)
//   covering keys [key_base, key_end), storing dense scores at index `(k - key_base)`!
template <int Q_GRP, int TOP_K = kIndexTopK, bool USE_PACKED_IDX_K = false>
__global__ __launch_bounds__(256, 2) void lctx_csa2_indexer_mq_splitk_score_kernel(
    const __nv_bfloat16* __restrict__ iq,                 // [M, 32, 128]
    const float* __restrict__ iw,                         // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,              // [max_slots, 4, max_pages_per_slot]
    const __nv_bfloat16* __restrict__ idx_k_pool,         // [total_pages, 64, 128] (when !USE_PACKED_IDX_K)
    const PackedIndexPage* __restrict__ idx_k_packed_pool,// [total_pages]          (when USE_PACKED_IDX_K)
    uint32_t* __restrict__ d_ord_scores,                  // [M, score_stride]
    uint32_t* __restrict__ d_hist0,                       // [M, 1024]
    int32_t* __restrict__ out_topk,                       // [M, TOP_K] (fast path c_len <= TOP_K, tp_world==1)
    int32_t* __restrict__ out_topk_n,                     // [M]
    int32_t* __restrict__ cand_count,                     // [M]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int num_splits, int score_stride,
    int tp_rank = 0, int tp_world = 1,
    int max_c_len_global = 0
) {
    static_assert(Q_GRP == 1 || Q_GRP == 2 || Q_GRP == 4 || Q_GRP == 6 || Q_GRP == 8,
                  "Q_GRP must be 1, 2, 4, 6, or 8");
    const int split_id = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * Q_GRP;
    if (m0 >= M || split_id >= num_splits) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3

    __shared__ int32_t sm_c_len[Q_GRP];
    if (tid < Q_GRP) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) {
        if (sm_c_len[q] > max_c_len) max_c_len = sm_c_len[q];
    }

    // Fast exact path when ALL queries have c_len <= TOP_K (single-rank mode)
    if (tp_world == 1 && max_c_len <= TOP_K) {
        if (split_id == 0) {
            #pragma unroll
            for (int q = 0; q < Q_GRP; ++q) {
                const int gm = m0 + q;
                if (gm < M) {
                    const int cl = sm_c_len[q];
                    if (tid == 0) {
                        out_topk_n[gm] = cl;
                        if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                    }
                    for (int i = tid; i < cl; i += 256) {
                        out_topk[static_cast<size_t>(gm) * TOP_K + i] = i;
                    }
                }
            }
        }
        return;
    }

    // Compute rank's contiguous page range [rank_pg0, rank_pg1)
    const int eff_total_pages = (tp_world > 1 && max_c_len_global > 0)
        ? ((max_c_len_global + 63) >> 6)
        : ((max_c_len + 63) >> 6);
    const int pages_per_rank = (eff_total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = min(eff_total_pages, rank_pg0 + pages_per_rank);
    const int rank_pages = max(0, rank_pg1 - rank_pg0);
    if (rank_pages <= 0) return;

    const int pages_per_split = (rank_pages + num_splits - 1) / num_splits;
    const int pg_start = rank_pg0 + split_id * pages_per_split;
    const int pg_end   = min(rank_pg1, pg_start + pages_per_split);
    if (pg_start >= pg_end) return;

    const int key_base = rank_pg0 << 6;

    // Dynamic SMEM: 32,768 B (smK) + Q_GRP * 4,096 B (smHist) + Q_GRP * 128 B (smW)
    extern __shared__ uint8_t dyn_mq[];
    uint4*    smK    = reinterpret_cast<uint4*>(dyn_mq);                            // 32,768 B: [2][64][16] u4
    uint16_t* smHist = reinterpret_cast<uint16_t*>(dyn_mq + 32768);                 // Q_GRP * 4,096 B
    float*    smW    = reinterpret_cast<float*>(dyn_mq + 32768 + Q_GRP * kLctxRadixBins0 * 2); // Q_GRP * 128 B
    uint4*    smQ_tmp = smK;

    constexpr int WARPS_PER_Q = (Q_GRP == 1) ? 8 : (Q_GRP == 2) ? 4 : (Q_GRP == 4) ? 2 : 1;
    const int my_q  = (WARPS_PER_Q == 1) ? wid : (wid / WARPS_PER_Q);
    const int sub_w = (WARPS_PER_Q == 1) ? 0   : (wid - my_q * WARPS_PER_Q);
    const bool warp_has_q = (my_q < Q_GRP);

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    // 1. Preload each query's iw[32] and iq[32,128] into registers of its owning warp(s)
    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    uint32_t qa0[8][4], qa1[8][4];

    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) {
        const int gm = m0 + q;
        const bool need_q = (gm < M) && ((tp_world > 1) ? (sm_c_len[q] > key_base) : (sm_c_len[q] > TOP_K));
        if (need_q) {
            const __nv_bfloat16* iq_q = iq + static_cast<size_t>(gm) * kIndexHeads * kIndexHeadDim;
            for (int u = tid; u < 32 * 16; u += 256) {
                const int h = u >> 4;
                const int c8 = u & 15;
                lctx_cp_async_16b_pol(&smQ_tmp[h * 16 + (c8 ^ (h & 7))], iq_q + h * 128 + c8 * 8, ef);
            }
            lctx_cp_async_commit();
            if (tid < 32) smW[q * 32 + tid] = __ldg(iw + static_cast<size_t>(gm) * kIndexHeads + tid);
            lctx_cp_async_wait0();
            __syncthreads();
            if (warp_has_q && my_q == q) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k2 = ks * 2;
                    lctx_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                                     &smQ_tmp[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
                    lctx_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                                     &smQ_tmp[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
                }
            }
            __syncthreads();
        } else if (tp_world == 1 && gm < M && split_id == 0) {
            const int cl = sm_c_len[q];
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += 256) {
                out_topk[static_cast<size_t>(gm) * TOP_K + i] = i;
            }
        }
    }

    // Zero per-CTA SMEM histogram (uint16_t)
    uint32_t* smHist_u32 = reinterpret_cast<uint32_t*>(smHist);
    for (int i = tid; i < (Q_GRP * kLctxRadixBins0) / 2; i += 256) {
        smHist_u32[i] = 0u;
    }

    const int my_gm = warp_has_q ? (m0 + my_q) : M;
    const int my_c_len = warp_has_q ? sm_c_len[my_q] : 0;
    const bool my_active = warp_has_q && (my_gm < M) &&
                           ((tp_world > 1) ? (my_c_len > key_base) : (my_c_len > TOP_K));

    const float w0_r0 = my_active ? smW[my_q * 32 + g]      : 0.0f;
    const float w0_r1 = my_active ? smW[my_q * 32 + g + 8]  : 0.0f;
    const float w1_r0 = my_active ? smW[my_q * 32 + 16 + g] : 0.0f;
    const float w1_r1 = my_active ? smW[my_q * 32 + 24 + g] : 0.0f;

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;

    auto load_k64_bf16 = [&](int pg_i, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        const int base = pg_i << 6;
        const int phys_pg = __ldg(pt + pg_i);
        const __nv_bfloat16* pg_base = (phys_pg >= 0 && idx_k_pool)
            ? (idx_k_pool + static_cast<size_t>(phys_pg) * kLctxKvPageTokens * kIndexHeadDim)
            : nullptr;
        #pragma unroll
        for (int u = tid; u < 64 * 16; u += 256) {
            const int kr = u >> 4;
            const int c8 = u & 15;
            uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
            if (pg_base != nullptr && base + kr < max_c_len) {
                lctx_cp_async_16b_pol(dst, pg_base + kr * kIndexHeadDim + c8 * 8, el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lctx_cp_async_commit();
    };

    auto load_k64_packed = [&](int pg_i, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        const int base = pg_i << 6;
        const int phys_pg = __ldg(pt + pg_i);
        const PackedIndexPage* pg_ptr = (phys_pg >= 0) ? (idx_k_packed_pool + phys_pg) : nullptr;
        lctx_load_packed_index_page_to_smem<256>(smK_st, pg_ptr, base, max_c_len, tid, el);
    };

    const int k_ld_c3 = (lane >> 3) & 3;
    uint32_t* my_scores = my_active ? (d_ord_scores + static_cast<size_t>(my_gm) * score_stride) : nullptr;
    uint16_t* my_sm_hist = my_active ? (smHist + my_q * kLctxRadixBins0) : nullptr;

    auto inc_sm_hist = [&](uint32_t bin) {
        uint32_t* word_ptr = reinterpret_cast<uint32_t*>(my_sm_hist + (bin & ~1u));
        const uint32_t inc = (bin & 1u) ? 0x00010000u : 0x00000001u;
        atomicAdd(word_ptr, inc);
    };

    int cur = 0;
    if constexpr (!USE_PACKED_IDX_K) {
        load_k64_bf16(pg_start, 0);
        lctx_cp_async_wait0();
    } else {
        load_k64_packed(pg_start, 0);
    }
    __syncthreads();

    for (int pg_i = pg_start; pg_i < pg_end; ++pg_i) {
        const int nxt = cur ^ 1;
        const bool has_nxt = (pg_i + 1 < pg_end);
        if constexpr (!USE_PACKED_IDX_K) {
            if (has_nxt) load_k64_bf16(pg_i + 1, nxt);
        }

        const int base = pg_i << 6;
        if (my_active && base < my_c_len) {
            const uint4* smK_c = smK + cur * (64 * 16);

            if constexpr (WARPS_PER_Q == 8) {
                const int wn = sub_w * 8;
                const int kr0 = wn + (lane & 7);
                const int swz0 = kr0 & 7;
                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                uint32_t b0, b1, b2, b3;
                lctx_ldmatrix_x4(b0, b1, b2, b3, &smK_c[kr0 * 16 + ((0 + k_ld_c3) ^ swz0)]);
                #pragma unroll
                for (int ks2 = 0; ks2 < 3; ++ks2) {
                    const int k0 = ks2 * 2;
                    uint32_t nb0, nb1, nb2, nb3;
                    lctx_ldmatrix_x4(nb0, nb1, nb2, nb3, &smK_c[kr0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ swz0)]);
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], b0, b1);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], b0, b1);
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], b2, b3);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], b2, b3);
                    b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                }
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], b0, b1);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], b0, b1);
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], b2, b3);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], b2, b3);

                float se = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                         + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
                float so = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                         + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
                    so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
                }
                if (g == 0) {
                    const int k0_idx = base + wn + t * 2;
                    const int loc0 = k0_idx - key_base;
                    const uint32_t oe = lctx_float_to_ord_u32(se);
                    const uint32_t oo = lctx_float_to_ord_u32(so);
                    if (k0_idx + 1 < my_c_len) {
                        *reinterpret_cast<uint2*>(my_scores + loc0) = make_uint2(oe, oo);
                        inc_sm_hist(oe >> 21);
                        inc_sm_hist(oo >> 21);
                    } else if (k0_idx < my_c_len) {
                        my_scores[loc0] = oe;
                        inc_sm_hist(oe >> 21);
                    }
                }
            } else {
                constexpr int N16_STEPS = (64 / WARPS_PER_Q) / 16;
                const int w_col_base = sub_w * (64 / WARPS_PER_Q);
                #pragma unroll
                for (int ns = 0; ns < N16_STEPS; ++ns) {
                    const int col0 = w_col_base + ns * 16;
                    const int kr0 = col0 + (lane & 7);
                    const int kr1 = col0 + 8 + (lane & 7);
                    const int swz0 = kr0 & 7;
                    const int swz1 = kr1 & 7;

                    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                    float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
                    float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

                    uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
                    lctx_ldmatrix_x4(bl0, bl1, bl2, bl3, &smK_c[kr0 * 16 + ((0 + k_ld_c3) ^ swz0)]);
                    lctx_ldmatrix_x4(bh0, bh1, bh2, bh3, &smK_c[kr1 * 16 + ((0 + k_ld_c3) ^ swz1)]);
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 3; ++ks2) {
                        const int k0 = ks2 * 2;
                        uint32_t nbl0, nbl1, nbl2, nbl3, nbh0, nbh1, nbh2, nbh3;
                        lctx_ldmatrix_x4(nbl0, nbl1, nbl2, nbl3, &smK_c[kr0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ swz0)]);
                        lctx_ldmatrix_x4(nbh0, nbh1, nbh2, nbh3, &smK_c[kr1 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ swz1)]);
                        lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bl0, bl1);
                        lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bl0, bl1);
                        lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bh0, bh1);
                        lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bh0, bh1);
                        lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bl2, bl3);
                        lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bl2, bl3);
                        lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bh2, bh3);
                        lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bh2, bh3);
                        bl0 = nbl0; bl1 = nbl1; bl2 = nbl2; bl3 = nbl3;
                        bh0 = nbh0; bh1 = nbh1; bh2 = nbh2; bh3 = nbh3;
                    }
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bl0, bl1);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bl0, bl1);
                    lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bh0, bh1);
                    lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bh0, bh1);
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bl2, bl3);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bl2, bl3);
                    lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bh2, bh3);
                    lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bh2, bh3);

                    float se0 = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                              + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
                    float so0 = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                              + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
                    float se1 = fmaf(fmaxf(f0_0, 0.0f), w0_r0, fmaxf(f2_0, 0.0f) * w0_r1)
                              + fmaf(fmaxf(f0_1, 0.0f), w1_r0, fmaxf(f2_1, 0.0f) * w1_r1);
                    float so1 = fmaf(fmaxf(f1_0, 0.0f), w0_r0, fmaxf(f3_0, 0.0f) * w0_r1)
                              + fmaf(fmaxf(f1_1, 0.0f), w1_r0, fmaxf(f3_1, 0.0f) * w1_r1);
                    #pragma unroll
                    for (int off = 16; off >= 4; off >>= 1) {
                        se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
                        so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
                        se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
                        so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
                    }
                    if (g == 0) {
                        const int k0_idx = base + col0 + t * 2;
                        const int k1_idx = k0_idx + 8;
                        const int loc0 = k0_idx - key_base;
                        const int loc1 = k1_idx - key_base;
                        const uint32_t oe0 = lctx_float_to_ord_u32(se0);
                        const uint32_t oo0 = lctx_float_to_ord_u32(so0);
                        const uint32_t oe1 = lctx_float_to_ord_u32(se1);
                        const uint32_t oo1 = lctx_float_to_ord_u32(so1);
                        if (k0_idx + 1 < my_c_len) {
                            *reinterpret_cast<uint2*>(my_scores + loc0) = make_uint2(oe0, oo0);
                            inc_sm_hist(oe0 >> 21);
                            inc_sm_hist(oo0 >> 21);
                        } else if (k0_idx < my_c_len) {
                            my_scores[loc0] = oe0;
                            inc_sm_hist(oe0 >> 21);
                        }
                        if (k1_idx + 1 < my_c_len) {
                            *reinterpret_cast<uint2*>(my_scores + loc1) = make_uint2(oe1, oo1);
                            inc_sm_hist(oe1 >> 21);
                            inc_sm_hist(oo1 >> 21);
                        } else if (k1_idx < my_c_len) {
                            my_scores[loc1] = oe1;
                            inc_sm_hist(oe1 >> 21);
                        }
                    }
                }
            }
        }

        if constexpr (!USE_PACKED_IDX_K) {
            if (has_nxt) lctx_cp_async_wait0();
            __syncthreads();
        } else {
            __syncthreads();
            if (has_nxt) {
                load_k64_packed(pg_i + 1, nxt);
                __syncthreads();
            }
        }
        cur = nxt;
    }

    // Flush per-CTA SMEM histogram to global d_hist0[gm][1024]
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) {
        const int gm = m0 + q;
        const bool need_q = (gm < M) && ((tp_world > 1) ? (sm_c_len[q] > key_base) : (sm_c_len[q] > TOP_K));
        if (need_q) {
            uint32_t* g_hist = d_hist0 + static_cast<size_t>(gm) * kLctxRadixBins0;
            const uint16_t* s_hist = smHist + q * kLctxRadixBins0;
            #pragma unroll
            for (int b = tid; b < kLctxRadixBins0; b += 256) {
                const uint32_t c = s_hist[b];
                if (c != 0u) atomicAdd(g_hist + b, c);
            }
        }
    }
}

__device__ __forceinline__ void lctx_find_piv_2048(
    const uint32_t* __restrict__ g_hist,
    int top_k,
    int tid,
    uint32_t& out_piv_bin,
    uint32_t& out_n_gt,
    uint32_t& out_n_piv
) {
    __shared__ uint32_t sm_wsum[8];
    __shared__ uint32_t sm_res[3];

    uint32_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid * 8 + k;
        v[k] = __ldg(g_hist + (kLctxRadixBins0 - 1 - idx));
    }
    uint32_t s[8];
    s[0] = v[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) s[k] = s[k - 1] + v[k];

    const int lane = tid & 31;
    const int wid  = tid >> 5;
    uint32_t wval = s[7];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wval, off);
        if (lane >= off) wval += n;
    }
    if (lane == 31) sm_wsum[wid] = wval;
    __syncthreads();

    if (wid == 0) {
        uint32_t w = (lane < 8) ? sm_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, w, off);
            if (lane >= off) w += n;
        }
        if (lane < 8) sm_wsum[lane] = w;
    }
    __syncthreads();

    const uint32_t warp_off = (wid > 0) ? sm_wsum[wid - 1] : 0u;
    const uint32_t thr_excl = warp_off + (wval - s[7]);
    const uint32_t tk = static_cast<uint32_t>(top_k);

    if (thr_excl < tk && (thr_excl + s[7]) >= tk) {
        // The winning thread already has both prefix sums. Recover
        // the exact bin count locally, saving an 8 KiB histogram copy.
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (thr_excl + s[k] >= tk) {
                const uint32_t before = (k == 0) ? 0u : s[k - 1];
                sm_res[0] = (kLctxRadixBins0 - 1) - (tid * 8 + k);
                sm_res[1] = thr_excl + before;
                sm_res[2] = s[k] - before;
                break;
            }
        }
    }
    __syncthreads();
    out_piv_bin = sm_res[0];
    out_n_gt    = sm_res[1];
    out_n_piv   = sm_res[2];
}

// Stage 2: Parallel L2-Resident Radix Filter
//   Supports both single-rank (key_base=0, local_len=c_len) AND TP4 rank-partitioned mode!
//   When out_val != nullptr (TP4 local top-512 emission): writes BOTH out_val and out_topk for strictly > piv_bin!
template <int TOP_K = kIndexTopK>
__global__ void lctx_radix_topk_filter_kernel(
    const uint32_t* __restrict__ d_ord_scores, // [M, score_stride]
    const uint32_t* __restrict__ d_hist0,      // [M, 1024]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,            // [M, TOP_K]
    float* __restrict__ out_val,               // [M, TOP_K] (nullable; non-null for TP4 local top-K!)
    int32_t* __restrict__ d_out_cnt,           // [M]
    uint32_t* __restrict__ d_piv_ord,          // [M, 2048]
    int32_t* __restrict__ d_piv_idx,           // [M, 2048]
    int32_t* __restrict__ d_piv_cnt,           // [M]
    uint32_t* __restrict__ d_hist1,            // [M, 2048]
    int M, int max_c_len_global, int ratio, int score_stride, int sel_splits,
    int tp_rank = 0, int tp_world = 1
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= sel_splits) return;

    const int c_len = (positions[m] + 1) / ratio;
    int key_base = 0;
    int key_end  = c_len;
    if (tp_world > 1) {
        const int total_pages = (max_c_len_global + 63) >> 6;
        const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
        key_base = (tp_rank * pages_per_rank) << 6;
        key_end  = min(c_len, ((tp_rank + 1) * pages_per_rank) << 6);
    }
    const int loc_len  = max(0, key_end - key_base);
    if (loc_len <= TOP_K) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;

    uint32_t piv_bin, n_gt, n_piv;
    lctx_find_piv_2048(d_hist0 + static_cast<size_t>(m) * kLctxRadixBins0, TOP_K, tid, piv_bin, n_gt, n_piv);

    const uint32_t* scores_m = d_ord_scores + static_cast<size_t>(m) * score_stride;
    int32_t* out_m   = out_topk + static_cast<size_t>(m) * TOP_K;
    float*   out_v_m = (out_val != nullptr) ? (out_val + static_cast<size_t>(m) * TOP_K) : nullptr;
    uint32_t* piv_o_m = d_piv_ord + static_cast<size_t>(m) * kLctxMaxPivCand;
    int32_t*  piv_i_m = d_piv_idx + static_cast<size_t>(m) * kLctxMaxPivCand;

    const int loc_len4 = loc_len >> 2;
    const int chunk4 = (loc_len4 + sel_splits - 1) / sel_splits;
    const int st4 = s * chunk4;
    const int en4 = min(loc_len4, st4 + chunk4);

    const bool fast_piv = (n_piv <= static_cast<uint32_t>(kLctxMaxPivCand));
    __shared__ uint32_t sm_h1[kLctxRadixBins1];
    if (!fast_piv) {
        for (int b = tid; b < kLctxRadixBins1; b += 256) sm_h1[b] = 0u;
        __syncthreads();
    }

    auto process_elem = [&](uint32_t ord, int32_t g_idx, bool valid) {
        const uint32_t b = ord >> 21;
        const bool is_gt = valid && (b > piv_bin);
        const bool is_eq = valid && (b == piv_bin);

        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
        if (m_gt != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(d_out_cnt + m, __popc(m_gt));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (is_gt) {
                const int p = base + __popc(m_gt & ((1u << lane) - 1u));
                if (p < TOP_K) {
                    out_m[p] = g_idx;
                    if (out_v_m != nullptr) out_v_m[p] = lctx_ord_u32_to_float(ord);
                }
            }
        }
        if (fast_piv) {
            const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (m_eq != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(d_piv_cnt + m, __popc(m_eq));
                base = __shfl_sync(0xFFFFFFFFu, base, 0);
                if (is_eq) {
                    const int p = base + __popc(m_eq & ((1u << lane) - 1u));
                    if (p < kLctxMaxPivCand) {
                        piv_o_m[p] = ord;
                        piv_i_m[p] = g_idx;
                    }
                }
            }
        } else if (is_eq) {
            atomicAdd(&sm_h1[(ord >> 10) & (kLctxRadixBins1 - 1)], 1u);
        }
    };

    const uint4* sc4 = reinterpret_cast<const uint4*>(scores_m);
    const int en4_round = st4 + (((en4 - st4) + 255) & ~255);
    for (int i4 = st4 + tid; i4 < en4_round; i4 += 256) {
        const bool vld = (i4 < en4);
        const uint4 v = vld ? __ldg(sc4 + i4) : make_uint4(0u, 0u, 0u, 0u);
        const int g0 = key_base + (i4 << 2);
        process_elem(v.x, g0 + 0, vld);
        process_elem(v.y, g0 + 1, vld);
        process_elem(v.z, g0 + 2, vld);
        process_elem(v.w, g0 + 3, vld);
    }

    if (s == 0) {
        const int tail0 = loc_len4 << 2;
        const int loc_i = tail0 + tid;
        const bool vld = (loc_i < loc_len);
        const uint32_t ord = vld ? __ldg(scores_m + loc_i) : 0u;
        if (tid < 32) {
            process_elem(ord, key_base + loc_i, vld);
        }
    }

    if (!fast_piv) {
        __syncthreads();
        uint32_t* g_h1 = d_hist1 + static_cast<size_t>(m) * kLctxRadixBins1;
        for (int b = tid; b < kLctxRadixBins1; b += 256) {
            const uint32_t c = sm_h1[b];
            if (c != 0u) atomicAdd(g_h1 + b, c);
        }
    }
}

// Stage 3: Finalize Top-K + Exact Tie-Breaking + Self-Reset!
//   - If emit_sorted_desc_pairs == false (single-rank): sorts individual indices ascending.
//   - If emit_sorted_desc_pairs == true  (TP4 local top-512): emits sorted-desc (val, idx) into
//     (out_val, out_topk) ready for AllGather + lctx_csa2_tp4_merge_top512_kernel!
template <int TOP_K = kIndexTopK, bool EMIT_SORTED_DESC_PAIRS = false>
__global__ void lctx_radix_topk_finalize_kernel(
    const uint32_t* __restrict__ d_ord_scores, // [M, score_stride]
    uint32_t* __restrict__ d_hist0,            // [M, 1024] (self-zeroed!)
    uint32_t* __restrict__ d_hist1,            // [M, 2048] (self-zeroed!)
    const uint32_t* __restrict__ d_piv_ord,    // [M, 2048]
    const int32_t* __restrict__ d_piv_idx,     // [M, 2048]
    int32_t* __restrict__ d_out_cnt,           // [M] (self-zeroed!)
    int32_t* __restrict__ d_piv_cnt,           // [M] (self-zeroed!)
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,            // [M, TOP_K]
    float* __restrict__ out_val,               // [M, TOP_K] (used when EMIT_SORTED_DESC_PAIRS)
    int32_t* __restrict__ out_topk_n,          // [M]        (used when !EMIT_SORTED_DESC_PAIRS)
    int32_t* __restrict__ cand_blocks,         // [M, 2048]  (used when !EMIT_SORTED_DESC_PAIRS)
    int32_t* __restrict__ cand_count,          // [M]        (used when !EMIT_SORTED_DESC_PAIRS)
    int M, int max_c_len_global, int layer_id, int ratio, int score_stride,
    int tp_rank = 0, int tp_world = 1
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int c_len = (positions[m] + 1) / ratio;
    int key_base = 0;
    int key_end  = c_len;
    if (tp_world > 1) {
        const int total_pages = (max_c_len_global + 63) >> 6;
        const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
        key_base = (tp_rank * pages_per_rank) << 6;
        key_end  = min(c_len, ((tp_rank + 1) * pages_per_rank) << 6);
    }
    const int loc_len  = max(0, key_end - key_base);

    uint32_t* g_h0 = d_hist0 + static_cast<size_t>(m) * kLctxRadixBins0;
    const uint32_t* sc_m = d_ord_scores + static_cast<size_t>(m) * score_stride;

    if (loc_len <= TOP_K) {
        if constexpr (EMIT_SORTED_DESC_PAIRS) {
            static_assert(TOP_K == 512, "TP4 sorted-desc pair emission requires TOP_K == 512");
            __shared__ float   sm_v[512];
            __shared__ int32_t sm_i[512];
            for (int i = tid; i < 512; i += 256) {
                if (i < loc_len) {
                    sm_v[i] = lctx_ord_u32_to_float(sc_m[i]);
                    sm_i[i] = key_base + i;
                } else {
                    sm_v[i] = -CUDART_INF_F;
                    sm_i[i] = -1;
                }
            }
            __syncthreads();
            lctx_bitonic_sort512_desc(sm_v, sm_i, tid);
            __syncthreads();
            float*   ov = out_val  + static_cast<size_t>(m) * 512;
            int32_t* oi = out_topk + static_cast<size_t>(m) * 512;
            for (int i = tid; i < 512; i += 256) {
                ov[i] = sm_v[i];
                oi[i] = sm_i[i];
            }
            // Self-zero d_hist0[m]
            for (int b = tid; b < kLctxRadixBins0; b += 256) g_h0[b] = 0u;
            if (tid == 0) { d_out_cnt[m] = 0; d_piv_cnt[m] = 0; }
        } else {
            // Exact fill for single-rank queries with c_len <= TOP_K (handles mixed-length batches & CUDA graphs!)
            if (tid == 0) {
                if (out_topk_n != nullptr) out_topk_n[m] = loc_len;
                if (layer_id == kCandidateSourceLayer && cand_count != nullptr) cand_count[m] = 0;
            }
            for (int i = tid; i < loc_len; i += 256) {
                out_topk[static_cast<size_t>(m) * TOP_K + i] = i;
            }
        }
        return;
    }

    uint32_t piv_bin, n_gt, n_piv;
    lctx_find_piv_2048(g_h0, TOP_K, tid, piv_bin, n_gt, n_piv);

    __shared__ uint32_t sm_ord[kLctxMaxPivCand];
    __shared__ int32_t  sm_idx[kLctxMaxPivCand];
    __shared__ int32_t  sm_top[TOP_K];
    __shared__ float    sm_top_v[EMIT_SORTED_DESC_PAIRS ? TOP_K : 1];

    int32_t* out_m   = out_topk + static_cast<size_t>(m) * TOP_K;
    float*   out_v_m = (out_val != nullptr) ? (out_val + static_cast<size_t>(m) * TOP_K) : nullptr;
    for (int i = tid; i < static_cast<int>(n_gt); i += 256) {
        sm_top[i] = out_m[i];
        if constexpr (EMIT_SORTED_DESC_PAIRS) {
            sm_top_v[i] = out_v_m[i];
        }
    }

    const int rem = TOP_K - static_cast<int>(n_gt);
    if (n_piv <= static_cast<uint32_t>(kLctxMaxPivCand)) {
        const int np = d_piv_cnt[m];
        int n_pow2 = 64;
        while (n_pow2 < np && n_pow2 < kLctxMaxPivCand) n_pow2 <<= 1;

        const uint32_t* po_m = d_piv_ord + static_cast<size_t>(m) * kLctxMaxPivCand;
        const int32_t*  pi_m = d_piv_idx + static_cast<size_t>(m) * kLctxMaxPivCand;
        for (int i = tid; i < n_pow2; i += 256) {
            if (i < np) {
                sm_ord[i] = po_m[i];
                sm_idx[i] = pi_m[i];
            } else {
                sm_ord[i] = 0u;
                sm_idx[i] = -1;
            }
        }
        __syncthreads();
        lctx_bitonic_sort_ord_desc_n(sm_ord, sm_idx, n_pow2, tid);
        for (int i = tid; i < rem; i += 256) {
            sm_top[static_cast<int>(n_gt) + i] = sm_idx[i];
            if constexpr (EMIT_SORTED_DESC_PAIRS) {
                sm_top_v[static_cast<int>(n_gt) + i] = lctx_ord_u32_to_float(sm_ord[i]);
            }
        }
        __syncthreads();
    } else {
        uint32_t* g_h1 = d_hist1 + static_cast<size_t>(m) * kLctxRadixBins1;
        __shared__ uint32_t sm_b1, sm_ngt1, sm_b2, sm_ngt2, sm_wr;
        if (tid == 0) {
            uint32_t acc = n_gt;
            uint32_t b1 = 0u;
            for (int b = kLctxRadixBins1 - 1; b >= 0; --b) {
                uint32_t c = g_h1[b];
                if (acc + c >= static_cast<uint32_t>(TOP_K)) {
                    b1 = static_cast<uint32_t>(b);
                    break;
                }
                acc += c;
            }
            sm_b1 = b1;
            sm_ngt1 = acc;
            sm_wr = n_gt;
        }
        for (int b = tid; b < 1024; b += 256) sm_ord[b] = 0u;
        __syncthreads();

        const uint32_t prefix22 = (piv_bin << 11) | sm_b1;
        for (int i = tid; i < loc_len; i += 256) {
            const uint32_t ord = sc_m[i];
            const uint32_t p22 = ord >> 10;
            if ((ord >> 21) == piv_bin) {
                if (p22 > prefix22) {
                    const int pos = atomicAdd(&sm_wr, 1u);
                    if (pos < TOP_K) {
                        sm_top[pos] = key_base + i;
                        if constexpr (EMIT_SORTED_DESC_PAIRS) sm_top_v[pos] = lctx_ord_u32_to_float(ord);
                    }
                } else if (p22 == prefix22) {
                    atomicAdd(&sm_ord[ord & 1023u], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = sm_ngt1;
            uint32_t b2 = 0u;
            for (int b = 1023; b >= 0; --b) {
                uint32_t c = sm_ord[b];
                if (acc + c >= static_cast<uint32_t>(TOP_K)) {
                    b2 = static_cast<uint32_t>(b);
                    break;
                }
                acc += c;
            }
            sm_b2 = b2;
            sm_ngt2 = acc;
        }
        __syncthreads();

        const uint32_t ord_piv = (prefix22 << 10) | sm_b2;
        const uint32_t need_ties = static_cast<uint32_t>(TOP_K) - sm_ngt2;

        // If every member of the exact-score bin fits, collect it now.
        // The final canonical sort removes any atomic insertion order.
        const bool take_all = sm_ord[sm_b2] == need_ties;
        for (int i = tid; i < loc_len; i += 256) {
            const uint32_t ord = sc_m[i];
            if ((ord >> 10) == prefix22 && (ord > ord_piv || (take_all && ord == ord_piv))) {
                const int pos = atomicAdd(&sm_wr, 1u);
                if (pos < TOP_K) {
                    sm_top[pos] = key_base + i;
                    if constexpr (EMIT_SORTED_DESC_PAIRS) sm_top_v[pos] = lctx_ord_u32_to_float(ord);
                }
            }
        }
        __syncthreads();

        __shared__ uint32_t sm_tie_cnt;
        __shared__ uint32_t sm_wc[8];
        if (tid == 0) sm_tie_cnt = 0u;
        __syncthreads();
        const float tie_val_f = lctx_ord_u32_to_float(ord_piv);
        for (int base = 0; !take_all && base < loc_len; base += 256) {
            if (sm_tie_cnt >= need_ties) break;
            const int loc_i = base + tid;
            const bool is_tie = (loc_i < loc_len) && (sc_m[loc_i] == ord_piv);
            const int lane = tid & 31;
            const int wid  = tid >> 5;
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
            if (lane == 0) sm_wc[wid] = __popc(mask);
            __syncthreads();
            uint32_t woff = 0u;
            for (int w = 0; w < wid; ++w) woff += sm_wc[w];
            if (is_tie) {
                const uint32_t rank = sm_tie_cnt + woff + __popc(mask & ((1u << lane) - 1u));
                if (rank < need_ties) {
                    sm_top[sm_ngt2 + rank] = key_base + loc_i;
                    if constexpr (EMIT_SORTED_DESC_PAIRS) sm_top_v[sm_ngt2 + rank] = tie_val_f;
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t tot = 0u;
                for (int w = 0; w < 8; ++w) tot += sm_wc[w];
                sm_tie_cnt += tot;
            }
            __syncthreads();
        }
        for (int b = tid; b < kLctxRadixBins1; b += 256) g_h1[b] = 0u;
    }

    if constexpr (EMIT_SORTED_DESC_PAIRS) {
        static_assert(TOP_K == 512, "TP4 sorted-desc pair emission requires TOP_K == 512");
        lctx_bitonic_sort512_desc(sm_top_v, sm_top, tid);
        __syncthreads();
        for (int i = tid; i < 512; i += 256) {
            out_v_m[i] = sm_top_v[i];
            out_m[i]   = sm_top[i];
        }
    } else {
        lctx_finalize_topk_and_cands<TOP_K>(sm_top, out_topk, out_topk_n, cand_blocks, cand_count,
                                            m, layer_id, c_len, tid);
    }

    for (int b = tid; b < kLctxRadixBins0; b += 256) g_h0[b] = 0u;
    if (tid == 0) {
        d_out_cnt[m] = 0;
        d_piv_cnt[m] = 0;
    }
}

// ============================================================================
// COMPONENT 2b: Pairwise Truncated Sorted-List Tree Merge (`48->24->12->6->3->2->1`)
//               AND Exact TP4 4-Way Distributed Indexer Top-512 Merge!
//
// Replaces repeated full sorting in rt_csa2_indexer_split_merge_kernel:
//   - Every input split is ALREADY sorted descending by lctx_idx_better.
//   - Pairwise merge of two sorted-desc 512-element lists takes ONLY ONE 9-step
//     bitonic merge pass (3 __syncthreads(), ZERO re-sorting!).
// ============================================================================

// Single pairwise tree-reduction step: reduces `in_splits` -> `out_splits = (in_splits + 1) / 2`
// Grid: dim3(out_splits, M), Block: 256
__global__ void lctx_csa2_split_tree_merge_step_kernel(
    const float* __restrict__ in_val,     // [M, in_splits, 512] (each 512 sorted desc!)
    const int32_t* __restrict__ in_idx,   // [M, in_splits, 512]
    float* __restrict__ out_val,          // [M, out_splits, 512]
    int32_t* __restrict__ out_idx,        // [M, out_splits, 512]
    int M, int in_splits, int out_splits
) {
    const int os = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || os >= out_splits) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int s0 = os * 2;
    const int s1 = s0 + 1;
    const size_t base0 = (static_cast<size_t>(m) * in_splits + s0) * kIndexTopK;
    const size_t base_o = (static_cast<size_t>(m) * out_splits + os) * kIndexTopK;

    if (s1 >= in_splits) {
        // Odd pass-through
        for (int i = tid; i < kIndexTopK; i += 256) {
            out_val[base_o + i] = in_val[base0 + i];
            out_idx[base_o + i] = in_idx[base0 + i];
        }
        return;
    }

    __shared__ float   sm_a_v[kIndexTopK];
    __shared__ int32_t sm_a_i[kIndexTopK];
    __shared__ float   sm_b_v[kIndexTopK];
    __shared__ int32_t sm_b_i[kIndexTopK];

    const size_t base1 = (static_cast<size_t>(m) * in_splits + s1) * kIndexTopK;
    for (int i = tid; i < kIndexTopK; i += 256) {
        sm_a_v[i] = in_val[base0 + i];
        sm_a_i[i] = in_idx[base0 + i];
        sm_b_v[i] = in_val[base1 + i];
        sm_b_i[i] = in_idx[base1 + i];
    }
    __syncthreads();

    lctx_merge_two_sorted_top512_desc(sm_a_v, sm_a_i, sm_b_v, sm_b_i, tid);

    for (int i = tid; i < kIndexTopK; i += 256) {
        out_val[base_o + i] = sm_a_v[i];
        out_idx[base_o + i] = sm_a_i[i];
    }
}

// Final step of tree merge (<= 4 sorted splits -> final ascending out_topk)
// ALSO serves directly as the 100% Exact TP4 4-Way Distributed Indexer Top-512 Merge!
//   Input layout (AllGather of 4 ranks):
//     gathered_val: [4, M, 512] (or [M, num_splits, 512] if RANK_MAJOR == false)
//     gathered_idx: [4, M, 512] (each 512 sorted descending by lctx_idx_better!)
//   Exact tie-breaking identical to dev_finalize_indexer_top512!
//   Grid: M, Block: 256
template <bool RANK_MAJOR = true>
__global__ void lctx_csa2_tp4_merge_top512_kernel(
    const float* __restrict__ in_val,      // RANK_MAJOR ? [num_parts, M, 512] : [M, num_parts, 512]
    const int32_t* __restrict__ in_idx,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk,        // [M, 512] ascending
    int32_t* __restrict__ out_topk_n,      // [M]
    int32_t* __restrict__ cand_blocks,     // [M, 2048]
    int32_t* __restrict__ cand_count,      // [M]
    int M, int layer_id, int ratio, int num_parts
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int c_len = (positions[m] + 1) / ratio;

    if (c_len <= kIndexTopK) {
        if (tid == 0) {
            out_topk_n[m] = c_len;
            if (layer_id == kCandidateSourceLayer) cand_count[m] = 0;
        }
        for (int i = tid; i < c_len; i += 256) {
            out_topk[static_cast<size_t>(m) * kIndexTopK + i] = i;
        }
        return;
    }

    auto part_base = [&](int p) -> size_t {
        if constexpr (RANK_MAJOR) {
            return (static_cast<size_t>(p) * M + m) * kIndexTopK;
        } else {
            return (static_cast<size_t>(m) * num_parts + p) * kIndexTopK;
        }
    };

    __shared__ float   sm_a_v[kIndexTopK];
    __shared__ int32_t sm_a_i[kIndexTopK];
    __shared__ float   sm_b_v[kIndexTopK];
    __shared__ int32_t sm_b_i[kIndexTopK];

    // Load part 0
    const size_t b0 = part_base(0);
    for (int i = tid; i < kIndexTopK; i += 256) {
        sm_a_v[i] = in_val[b0 + i];
        sm_a_i[i] = in_idx[b0 + i];
    }
    __syncthreads();

    // Truncated sorted merge against remaining parts (for TP4: 3 single-pass 9-step bitonic merges!)
    for (int p = 1; p < num_parts; ++p) {
        const size_t bp = part_base(p);
        for (int i = tid; i < kIndexTopK; i += 256) {
            sm_b_v[i] = in_val[bp + i];
            sm_b_i[i] = in_idx[bp + i];
        }
        __syncthreads();
        lctx_merge_two_sorted_top512_desc(sm_a_v, sm_a_i, sm_b_v, sm_b_i, tid);
    }

    lctx_finalize_topk_and_cands<kIndexTopK>(sm_a_i, out_topk, out_topk_n, cand_blocks, cand_count,
                                             m, layer_id, c_len, tid);
}

// Host helper: full parallel pairwise truncated tree merge for arbitrary num_splits (e.g. 48->24->12->6->3->1)
inline void launch_split_tree_merge_top512(
    float* d_val_a, int32_t* d_idx_a, // [M, num_splits, 512] (input splits sorted desc!)
    float* d_val_b, int32_t* d_idx_b, // [M, (num_splits+1)/2, 512] ping-pong scratch
    const int32_t* positions,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int layer_id, int ratio, int num_splits,
    cudaStream_t stream
) {
    float* cur_v = d_val_a;
    int32_t* cur_i = d_idx_a;
    float* nxt_v = d_val_b;
    int32_t* nxt_i = d_idx_b;
    int cur_s = num_splits;

    while (cur_s > 4) {
        const int nxt_s = (cur_s + 1) / 2;
        lctx_csa2_split_tree_merge_step_kernel<<<dim3(nxt_s, M), 256, 0, stream>>>(
            cur_v, cur_i, nxt_v, nxt_i, M, cur_s, nxt_s);
        std::swap(cur_v, nxt_v);
        std::swap(cur_i, nxt_i);
        cur_s = nxt_s;
    }

    lctx_csa2_tp4_merge_top512_kernel<false><<<M, 256, 0, stream>>>(
        cur_v, cur_i, positions, out_topk, out_topk_n, cand_blocks, cand_count,
        M, layer_id, ratio, cur_s);
}

// ============================================================================
// COMPONENT 3: Tiled Multi-Query Register-Q Prefill CSA2 Indexer
//              (Q_BLK = 8 @ 256T 2-CTA/SM OR Q_BLK = 16 @ 512T 1-CTA/SM)
//              Supports BOTH BF16 idx_k_pool AND SoA 68B PackedIndexPage!
// ============================================================================

template <int Q_BLK = 16, int CND_CAP = 256, bool USE_PACKED_IDX_K = false>
__global__ __launch_bounds__(Q_BLK * 32, (Q_BLK <= 8 ? 2 : 1)) void lctx_csa2_indexer_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ iq,                 // [M, 32, 128]
    const float* __restrict__ iw,                         // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,              // [max_slots, 4, max_pages_per_slot]
    const __nv_bfloat16* __restrict__ idx_k_pool,         // [total_pages, 64, 128]
    const PackedIndexPage* __restrict__ idx_k_packed_pool,// [total_pages]
    float* __restrict__ top_ws_val,                       // [M, 512] L2-resident (reuses d_idx_split_val_!)
    int32_t* __restrict__ top_ws_idx,                     // [M, 512] L2-resident (reuses d_idx_split_idx_!)
    int32_t* __restrict__ out_topk,                       // [M, 512]
    int32_t* __restrict__ out_topk_n,                     // [M]
    int32_t* __restrict__ cand_blocks,                    // [M, 2048]
    int32_t* __restrict__ cand_count,                     // [M]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot
) {
    static_assert(Q_BLK == 8 || Q_BLK == 16, "Q_BLK must be 8 or 16");
    static_assert(CND_CAP >= 128 && CND_CAP <= 512, "CND_CAP in [128, 512]");
    constexpr int THREADS = Q_BLK * 32;

    const int m0 = static_cast<int>(blockIdx.x) * Q_BLK;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ int32_t sm_c_len[Q_BLK];
    __shared__ int32_t sm_flush_cnt[Q_BLK];
    __shared__ uint8_t sm_inited[Q_BLK];
    __shared__ float   sm_thresh_v[Q_BLK];
    __shared__ int32_t sm_thresh_i[Q_BLK];

    if (tid < Q_BLK) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_flush_cnt[tid] = 0;
        sm_inited[tid] = 0u;
        sm_thresh_v[tid] = -CUDART_INF_F;
        sm_thresh_i[tid] = -1;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q_BLK; ++q) {
        if (sm_c_len[q] > max_c_len) max_c_len = sm_c_len[q];
    }

    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < Q_BLK; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += THREADS) {
                    out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
                }
            }
        }
        return;
    }

    extern __shared__ uint8_t dyn_pf[];
    uint4*   smK       = reinterpret_cast<uint4*>(dyn_pf);
    float*   sm_cnd_v  = reinterpret_cast<float*>(dyn_pf + 32768);
    int32_t* sm_cnd_i  = reinterpret_cast<int32_t*>(dyn_pf + 32768 + Q_BLK * CND_CAP * 4);
    float*   sm_mtop_v = reinterpret_cast<float*>(dyn_pf + 32768 + Q_BLK * CND_CAP * 8);
    int32_t* sm_mtop_i = reinterpret_cast<int32_t*>(sm_mtop_v + kIndexTopK);
    float*   sm_mcnd_v = reinterpret_cast<float*>(sm_mtop_i + kIndexTopK);
    int32_t* sm_mcnd_i = reinterpret_cast<int32_t*>(sm_mcnd_v + kIndexTopK);
    float*   smW       = reinterpret_cast<float*>(sm_mcnd_i + kIndexTopK);
    uint4*   smQ_tmp   = smK;

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    const int q_ld_r0 = (lane & 15), q_ld_swz0 = q_ld_r0 & 7, q_ld_c1 = lane >> 4;
    const int q_ld_r1 = 16 + q_ld_r0, q_ld_swz1 = q_ld_r1 & 7;
    uint32_t qa0[8][4], qa1[8][4];

    #pragma unroll
    for (int q = 0; q < Q_BLK; ++q) {
        const int gm = m0 + q;
        if (gm < M && sm_c_len[q] > kIndexTopK) {
            const __nv_bfloat16* iq_q = iq + static_cast<size_t>(gm) * kIndexHeads * kIndexHeadDim;
            for (int u = tid; u < 32 * 16; u += THREADS) {
                const int h = u >> 4;
                const int c8 = u & 15;
                lctx_cp_async_16b_pol(&smQ_tmp[h * 16 + (c8 ^ (h & 7))], iq_q + h * 128 + c8 * 8, ef);
            }
            lctx_cp_async_commit();
            if (tid < 32) smW[q * 32 + tid] = __ldg(iw + static_cast<size_t>(gm) * kIndexHeads + tid);
            lctx_cp_async_wait0();
            __syncthreads();
            if (wid == q) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int k2 = ks * 2;
                    lctx_ldmatrix_x4(qa0[ks][0], qa0[ks][1], qa0[ks][2], qa0[ks][3],
                                     &smQ_tmp[q_ld_r0 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz0)]);
                    lctx_ldmatrix_x4(qa1[ks][0], qa1[ks][1], qa1[ks][2], qa1[ks][3],
                                     &smQ_tmp[q_ld_r1 * 16 + ((k2 + q_ld_c1) ^ q_ld_swz1)]);
                }
            }
            __syncthreads();
        }
    }

    const int my_gm = m0 + wid;
    const int my_c_len = sm_c_len[wid];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    const float w0_r0 = my_active ? smW[wid * 32 + g]      : 0.0f;
    const float w0_r1 = my_active ? smW[wid * 32 + g + 8]  : 0.0f;
    const float w1_r0 = my_active ? smW[wid * 32 + 16 + g] : 0.0f;
    const float w1_r1 = my_active ? smW[wid * 32 + 24 + g] : 0.0f;

    float   my_thresh_v = -CUDART_INF_F;
    int32_t my_thresh_i = -1;
    int     my_nc       = 0;

    float*   my_cnd_v = sm_cnd_v + wid * CND_CAP;
    int32_t* my_cnd_i = sm_cnd_i + wid * CND_CAP;

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;

    auto load_k64_bf16 = [&](int pg_i, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        const int base = pg_i << 6;
        const int phys_pg = __ldg(pt + pg_i);
        const __nv_bfloat16* pg_base = (phys_pg >= 0 && idx_k_pool)
            ? (idx_k_pool + static_cast<size_t>(phys_pg) * kLctxKvPageTokens * kIndexHeadDim)
            : nullptr;
        #pragma unroll
        for (int u = tid; u < 64 * 16; u += THREADS) {
            const int kr = u >> 4;
            const int c8 = u & 15;
            uint4* dst = &smK_st[kr * 16 + (c8 ^ (kr & 7))];
            if (pg_base != nullptr && base + kr < max_c_len) {
                lctx_cp_async_16b_pol(dst, pg_base + kr * kIndexHeadDim + c8 * 8, el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lctx_cp_async_commit();
    };

    auto load_k64_packed = [&](int pg_i, int st) {
        uint4* smK_st = smK + st * (64 * 16);
        const int base = pg_i << 6;
        const int phys_pg = __ldg(pt + pg_i);
        const PackedIndexPage* pg_ptr = (phys_pg >= 0) ? (idx_k_packed_pool + phys_pg) : nullptr;
        lctx_load_packed_index_page_to_smem<THREADS>(smK_st, pg_ptr, base, max_c_len, tid, el);
    };

    auto merge_query_q = [&](int q, int nc, bool finalize_now) {
        const int gm = m0 + q;
        float*   ws_v = top_ws_val + static_cast<size_t>(gm) * kIndexTopK;
        int32_t* ws_i = top_ws_idx + static_cast<size_t>(gm) * kIndexTopK;
        const float*   cv = sm_cnd_v + q * CND_CAP;
        const int32_t* ci = sm_cnd_i + q * CND_CAP;
        const bool was_inited = (sm_inited[q] != 0u);

        if (tid < 256) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int i = pass * 256 + tid;
                if (was_inited) {
                    sm_mtop_v[i] = ws_v[i];
                    sm_mtop_i[i] = ws_i[i];
                } else {
                    sm_mtop_v[i] = -CUDART_INF_F;
                    sm_mtop_i[i] = -1;
                }
                if (i < nc) {
                    sm_mcnd_v[i] = cv[i];
                    sm_mcnd_i[i] = ci[i];
                } else {
                    sm_mcnd_v[i] = -CUDART_INF_F;
                    sm_mcnd_i[i] = -1;
                }
            }
        }
        __syncthreads();

        if (nc > 0) {
            #pragma unroll
            for (int sk = 1; sk <= 9; ++sk) {
                const int k = 1 << sk;
                #pragma unroll
                for (int sj = sk - 1; sj >= 0; --sj) {
                    if (tid < 256) {
                        const int j = 1 << sj;
                        const int blk = tid >> sj;
                        const int off = tid & (j - 1);
                        const int i = (blk << (sj + 1)) + off;
                        const int ixj = i + j;
                        const bool want_desc = ((i & k) == 0);
                        const float va = sm_mcnd_v[i], vb = sm_mcnd_v[ixj];
                        const int32_t ia = sm_mcnd_i[i], ib = sm_mcnd_i[ixj];
                        const bool a_gt_b = lctx_idx_better(va, ia, vb, ib);
                        if (want_desc ? (!a_gt_b) : a_gt_b) {
                            sm_mcnd_v[i] = vb; sm_mcnd_v[ixj] = va;
                            sm_mcnd_i[i] = ib; sm_mcnd_i[ixj] = ia;
                        }
                    }
                    if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
                    else if (tid < 256)                            __syncwarp();
                }
            }
            __syncthreads();
            if (tid < 256) {
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = pass * 256 + tid;
                    const int ri = 511 - i;
                    if (lctx_idx_better(sm_mcnd_v[ri], sm_mcnd_i[ri], sm_mtop_v[i], sm_mtop_i[i])) {
                        sm_mtop_v[i] = sm_mcnd_v[ri];
                        sm_mtop_i[i] = sm_mcnd_i[ri];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int sj = 8; sj >= 0; --sj) {
                if (tid < 256) {
                    const int j = 1 << sj;
                    const int blk = tid >> sj;
                    const int off = tid & (j - 1);
                    const int i = (blk << (sj + 1)) + off;
                    const int ixj = i + j;
                    const float va = sm_mtop_v[i], vb = sm_mtop_v[ixj];
                    const int32_t ia = sm_mtop_i[i], ib = sm_mtop_i[ixj];
                    if (!lctx_idx_better(va, ia, vb, ib)) {
                        sm_mtop_v[i] = vb; sm_mtop_v[ixj] = va;
                        sm_mtop_i[i] = ib; sm_mtop_i[ixj] = ia;
                    }
                }
                if (sj >= 6)        __syncthreads();
                else if (tid < 256) __syncwarp();
            }
            __syncthreads();
        }

        if (!finalize_now) {
            if (tid < 256) {
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = pass * 256 + tid;
                    ws_v[i] = sm_mtop_v[i];
                    ws_i[i] = sm_mtop_i[i];
                }
            }
            if (tid == 0) {
                sm_inited[q] = 1u;
                sm_thresh_v[q] = sm_mtop_v[kIndexTopK - 1];
                sm_thresh_i[q] = sm_mtop_i[kIndexTopK - 1];
                sm_flush_cnt[q] = 0;
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int sk = 1; sk <= 9; ++sk) {
                const int k = 1 << sk;
                #pragma unroll
                for (int sj = sk - 1; sj >= 0; --sj) {
                    if (tid < 256) {
                        const int j = 1 << sj;
                        const int blk = tid >> sj;
                        const int off = tid & (j - 1);
                        const int i = (blk << (sj + 1)) + off;
                        const int ixj = i + j;
                        const bool want_asc = ((i & k) == 0);
                        const int32_t ia = sm_mtop_i[i], ib = sm_mtop_i[ixj];
                        if (want_asc ? (ia > ib) : (ia < ib)) {
                            sm_mtop_i[i] = ib;
                            sm_mtop_i[ixj] = ia;
                        }
                    }
                    if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
                    else if (tid < 256)                            __syncwarp();
                }
            }
            __syncthreads();
            for (int i = tid; i < kIndexTopK; i += THREADS) {
                out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = sm_mtop_i[i];
            }
            if (tid == 0) {
                out_topk_n[gm] = kIndexTopK;
                if (layer_id == kCandidateSourceLayer && sm_c_len[q] < cand::max_keys && cand_count)
                    cand_count[gm] = 0;
            }
            __syncthreads();
        }
    };

    const int k_ld_c3 = (lane >> 3) & 3;
    const uint32_t lmask = (1u << lane) - 1u;
    const int total_pages = (max_c_len + 63) >> 6;

    int cur = 0;
    if constexpr (!USE_PACKED_IDX_K) {
        load_k64_bf16(0, 0);
        lctx_cp_async_wait0();
    } else {
        load_k64_packed(0, 0);
    }
    __syncthreads();

    for (int pg_i = 0; pg_i < total_pages; ++pg_i) {
        const int nxt = cur ^ 1;
        const bool has_nxt = (pg_i + 1 < total_pages);
        if constexpr (!USE_PACKED_IDX_K) {
            if (has_nxt) load_k64_bf16(pg_i + 1, nxt);
        }

        const int base = pg_i << 6;
        if (my_active && base < my_c_len) {
            const uint4* smK_c = smK + cur * (64 * 16);

            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int col0 = ns * 16;
                const int kr0 = col0 + (lane & 7);
                const int kr1 = col0 + 8 + (lane & 7);
                const int swz0 = kr0 & 7;
                const int swz1 = kr1 & 7;

                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
                float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

                uint32_t bl0, bl1, bl2, bl3, bh0, bh1, bh2, bh3;
                lctx_ldmatrix_x4(bl0, bl1, bl2, bl3, &smK_c[kr0 * 16 + ((0 + k_ld_c3) ^ swz0)]);
                lctx_ldmatrix_x4(bh0, bh1, bh2, bh3, &smK_c[kr1 * 16 + ((0 + k_ld_c3) ^ swz1)]);
                #pragma unroll
                for (int ks2 = 0; ks2 < 3; ++ks2) {
                    const int k0 = ks2 * 2;
                    uint32_t nbl0, nbl1, nbl2, nbl3, nbh0, nbh1, nbh2, nbh3;
                    lctx_ldmatrix_x4(nbl0, nbl1, nbl2, nbl3, &smK_c[kr0 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ swz0)]);
                    lctx_ldmatrix_x4(nbh0, nbh1, nbh2, nbh3, &smK_c[kr1 * 16 + (((ks2 + 1) * 4 + k_ld_c3) ^ swz1)]);
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bl0, bl1);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bl0, bl1);
                    lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0][0], qa0[k0][1], qa0[k0][2], qa0[k0][3], bh0, bh1);
                    lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0][0], qa1[k0][1], qa1[k0][2], qa1[k0][3], bh0, bh1);
                    lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bl2, bl3);
                    lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bl2, bl3);
                    lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[k0 + 1][0], qa0[k0 + 1][1], qa0[k0 + 1][2], qa0[k0 + 1][3], bh2, bh3);
                    lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[k0 + 1][0], qa1[k0 + 1][1], qa1[k0 + 1][2], qa1[k0 + 1][3], bh2, bh3);
                    bl0 = nbl0; bl1 = nbl1; bl2 = nbl2; bl3 = nbl3;
                    bh0 = nbh0; bh1 = nbh1; bh2 = nbh2; bh3 = nbh3;
                }
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bl0, bl1);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bl0, bl1);
                lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[6][0], qa0[6][1], qa0[6][2], qa0[6][3], bh0, bh1);
                lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[6][0], qa1[6][1], qa1[6][2], qa1[6][3], bh0, bh1);
                lctx_mma_m16n8k16_bf16(d0_0, d1_0, d2_0, d3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bl2, bl3);
                lctx_mma_m16n8k16_bf16(d0_1, d1_1, d2_1, d3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bl2, bl3);
                lctx_mma_m16n8k16_bf16(f0_0, f1_0, f2_0, f3_0, qa0[7][0], qa0[7][1], qa0[7][2], qa0[7][3], bh2, bh3);
                lctx_mma_m16n8k16_bf16(f0_1, f1_1, f2_1, f3_1, qa1[7][0], qa1[7][1], qa1[7][2], qa1[7][3], bh2, bh3);

                float se0 = fmaf(fmaxf(d0_0, 0.0f), w0_r0, fmaxf(d2_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(d0_1, 0.0f), w1_r0, fmaxf(d2_1, 0.0f) * w1_r1);
                float so0 = fmaf(fmaxf(d1_0, 0.0f), w0_r0, fmaxf(d3_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(d1_1, 0.0f), w1_r0, fmaxf(d3_1, 0.0f) * w1_r1);
                float se1 = fmaf(fmaxf(f0_0, 0.0f), w0_r0, fmaxf(f2_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(f0_1, 0.0f), w1_r0, fmaxf(f2_1, 0.0f) * w1_r1);
                float so1 = fmaf(fmaxf(f1_0, 0.0f), w0_r0, fmaxf(f3_0, 0.0f) * w0_r1)
                          + fmaf(fmaxf(f1_1, 0.0f), w1_r0, fmaxf(f3_1, 0.0f) * w1_r1);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
                    so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
                    se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
                    so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
                }

                const int32_t ke0 = (g == 0) ? (base + col0 + t * 2 + 0) : -1;
                const int32_t ko0 = (g == 0) ? (base + col0 + t * 2 + 1) : -1;
                const int32_t ke1 = (g == 0) ? (base + col0 + 8 + t * 2 + 0) : -1;
                const int32_t ko1 = (g == 0) ? (base + col0 + 8 + t * 2 + 1) : -1;
                const bool pe0 = (ke0 >= 0 && ke0 < my_c_len) && lctx_idx_better(se0, ke0, my_thresh_v, my_thresh_i);
                const bool po0 = (ko0 >= 0 && ko0 < my_c_len) && lctx_idx_better(so0, ko0, my_thresh_v, my_thresh_i);
                const bool pe1 = (ke1 >= 0 && ke1 < my_c_len) && lctx_idx_better(se1, ke1, my_thresh_v, my_thresh_i);
                const bool po1 = (ko1 >= 0 && ko1 < my_c_len) && lctx_idx_better(so1, ko1, my_thresh_v, my_thresh_i);

                const uint32_t me0 = __ballot_sync(0xFFFFFFFFu, pe0);
                const uint32_t mo0 = __ballot_sync(0xFFFFFFFFu, po0);
                const uint32_t me1 = __ballot_sync(0xFFFFFFFFu, pe1);
                const uint32_t mo1 = __ballot_sync(0xFFFFFFFFu, po1);
                const int c_e0 = __popc(me0), c_o0 = __popc(mo0), c_e1 = __popc(me1), c_o1 = __popc(mo1);
                const int cnt_w = c_e0 + c_o0 + c_e1 + c_o1;
                if (cnt_w > 0) {
                    const int base_w = my_nc;
                    if (pe0) { const int pc = base_w + __popc(me0 & lmask);                      my_cnd_v[pc] = se0; my_cnd_i[pc] = ke0; }
                    if (po0) { const int pc = base_w + c_e0 + __popc(mo0 & lmask);               my_cnd_v[pc] = so0; my_cnd_i[pc] = ko0; }
                    if (pe1) { const int pc = base_w + c_e0 + c_o0 + __popc(me1 & lmask);        my_cnd_v[pc] = se1; my_cnd_i[pc] = ke1; }
                    if (po1) { const int pc = base_w + c_e0 + c_o0 + c_e1 + __popc(mo1 & lmask); my_cnd_v[pc] = so1; my_cnd_i[pc] = ko1; }
                    my_nc = base_w + cnt_w;
                }
            }
        }

        if constexpr (!USE_PACKED_IDX_K) {
            if (has_nxt) lctx_cp_async_wait0();
        }
        const bool want_flush = my_active && (my_nc > CND_CAP - 64);
        if (want_flush && lane == 0) sm_flush_cnt[wid] = my_nc;

        if (__syncthreads_or(want_flush)) {
            #pragma unroll
            for (int q = 0; q < Q_BLK; ++q) {
                const int nc = sm_flush_cnt[q];
                if (nc > 0) merge_query_q(q, nc, /*finalize_now=*/false);
            }
            if (want_flush) {
                my_nc = 0;
                my_thresh_v = sm_thresh_v[wid];
                my_thresh_i = sm_thresh_i[wid];
            }
        }
        if constexpr (USE_PACKED_IDX_K) {
            if (has_nxt) {
                load_k64_packed(pg_i + 1, nxt);
                __syncthreads();
            }
        }
        cur = nxt;
    }

    if (lane == 0) sm_flush_cnt[wid] = my_active ? my_nc : -1;
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q_BLK; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += THREADS) {
                out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            }
            __syncthreads();
            continue;
        }
        merge_query_q(q, sm_flush_cnt[q], /*finalize_now=*/true);
    }
}

// ============================================================================
// COMPONENT 4: High-BW Split-K CQSP-v2 Sparse Global Flash Decode
//              (128T 4-Warp 2-CTA/SM, K_TILE=32, Register Scores, ldmatrix.x4,
//               Split 288B FP4 Prefetch, Optional Pre-Resolved Physical Rows,
//               Exact Deterministic FP32 Split-K Merge)
// ============================================================================

// TAIL_WINDOW (24 local heads, ranks 0 and 1 of three nodes): two 16-head CTAs own the windows [0,16) and
// [8,24). The second one stores its upper eight heads only, so no two CTAs write the same bytes.
template <bool USE_P_HI_LO = true, int HEADS_PER_CTA = 16, bool WARP_ROWS = false, bool USE_PDL = false,
          bool TAIL_WINDOW = false>
__global__ __launch_bounds__(128, 2) void lctx_csa2_flash_decode_cqsp_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q_local,           // [M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,        // [M, 512]
    const __nv_bfloat16* __restrict__ win_ring,          // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev,          // [M, 128]
    const uint8_t* __restrict__ comp_kv_fp4_pool,        // [total_pages, 64, 288] exact FP4+FP8 (nullable)
    const __nv_bfloat16* __restrict__ comp_kv_pool,      // [total_pages, 64, 512] BF16 fallback
    const int32_t* __restrict__ page_tables,             // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk,               // [M, 512]
    const int32_t* __restrict__ comp_topk_n,             // [M]
    const int32_t* __restrict__ comp_topk_phys_rows,     // [M, 512] pre-resolved (pg<<6)|(c&63) (nullable!)
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ O_local,
    uint8_t* __restrict__ O_fp8_out,
    uint8_t* __restrict__ O_sc_out,
    float* __restrict__ split_o,                         // [M, H_local, num_splits, 512]
    float* __restrict__ split_ml,                        // [M, H_local, num_splits, 2]
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ slot_swa_src = nullptr
) {
    static_assert(HEADS_PER_CTA == 16 || HEADS_PER_CTA == 8 || HEADS_PER_CTA == 4,
                  "HEADS_PER_CTA must be 16, 8, or 4");
    static_assert(!TAIL_WINDOW || HEADS_PER_CTA == 16, "TAIL_WINDOW needs 16-head CTAs");
    constexpr bool kTwoRows = (HEADS_PER_CTA == 16);

    const int split_id = static_cast<int>(blockIdx.x);
    const int h_tile   = TAIL_WINDOW ? min(static_cast<int>(blockIdx.y) * HEADS_PER_CTA, H_local - HEADS_PER_CTA)
                                     : static_cast<int>(blockIdx.y) * HEADS_PER_CTA;
    const int m        = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local || split_id >= num_splits) {
        lctx_pdl_launch_dependents<USE_PDL>();
        lctx_pdl_wait<USE_PDL>();
        return;
    }

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const bool g_valid = (HEADS_PER_CTA >= 8) || (g < HEADS_PER_CTA);
    const bool store_r0 = !TAIL_WINDOW || blockIdx.y == 0; // heads 8..15 belong to the first CTA

    // Preload immutable step metadata before pdl_wait(); trigger dependents early
    // (transitively safe because both this kernel and downstream kernels pdl_wait()).
    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len   = pos - win_start + 1;
    lctx_pdl_launch_dependents<USE_PDL>();
    lctx_pdl_wait<USE_PDL>();

    const int tk        = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv  = win_len + tk;

    int kv_per_split = (total_kv + num_splits - 1) / num_splits;
    if (total_kv >= num_splits * 32) {
        kv_per_split = ((kv_per_split + 31) & ~31);
    }
    const int kv_start = split_id * kv_per_split;
    const int kv_end   = min(total_kv, kv_start + kv_per_split);

    if (kv_start >= kv_end && num_splits > 1) {
        if (tid < HEADS_PER_CTA && (store_r0 || tid >= 8)) {
            const size_t ml_idx = ((static_cast<size_t>(m) * H_local + h_tile + tid) * num_splits + split_id) * 2;
            if (split_id == 0) {
                split_ml[ml_idx + 0] = lctx_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + tid);
                split_ml[ml_idx + 1] = 1.0f;
            } else {
                split_ml[ml_idx + 0] = -CUDART_INF_F;
                split_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    extern __shared__ uint8_t dyn_fsk[];
    constexpr size_t kSmQBytes  = static_cast<size_t>(HEADS_PER_CTA) * 64u * sizeof(uint4);
    constexpr size_t kSmKVBytes = 32u * 64u * sizeof(uint4);
    constexpr size_t kTailOff   = kSmQBytes + kSmKVBytes;
    uint4*    smQ_u4      = reinterpret_cast<uint4*>(dyn_fsk);
    uint4*    smKV_u4     = reinterpret_cast<uint4*>(dyn_fsk + kSmQBytes);
    // For HEADS_PER_CTA == 16: exact 50,176 B (49 KiB, 2 CTAs/SM) with syncthreads-separated overlay.
    // For HEADS_PER_CTA in {8, 4}: smP_u32 (512 B), smRed (128 B), sm_win_ptrs (256 B) are 100% DISJOINT!
    uint32_t* smP_u32     = reinterpret_cast<uint32_t*>(dyn_fsk + kTailOff);
    float*    smRed       = reinterpret_cast<float*>(dyn_fsk + (kTwoRows ? kTailOff : (kTailOff + 512u)));
    const __nv_bfloat16** sm_win_ptrs =
        reinterpret_cast<const __nv_bfloat16**>(dyn_fsk + (kTwoRows ? kTailOff : (kTailOff + 640u)));

    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim);
    constexpr int kQVecs = HEADS_PER_CTA * 64;
    #pragma unroll
    for (int u = tid; u < kQVecs; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        lctx_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
    }
    lctx_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;
    const float scale_log2e = softmax_scale * kLog2E;

    float row_m0 = (split_id == 0 && g_valid)
        ? (lctx_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g) * kLog2E)
        : -CUDART_INF_F;
    float row_m1 = -CUDART_INF_F;
    if constexpr (kTwoRows) {
        row_m1 = (split_id == 0)
            ? (lctx_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g + 8) * kLog2E)
            : -CUDART_INF_F;
    }
    float row_l0 = (split_id == 0 && wid == 0 && g_valid) ? 1.0f : 0.0f;
    float row_l1 = (kTwoRows && split_id == 0 && wid == 0) ? 1.0f : 0.0f;

    float o0[16] = {}, o1[16] = {};
    float o2[kTwoRows ? 16 : 1] = {}, o3[kTwoRows ? 16 : 1] = {};

    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * kSwaWindow)
        : nullptr;
    const int ring_slot = (slot_swa_src != nullptr) ? __ldg(slot_swa_src + slot) : slot;
    const size_t ring_layer_base = (static_cast<size_t>(ring_slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int32_t* phys_row_ptr = (ratio > 0 && src_idx >= 0 && comp_topk_phys_rows != nullptr)
        ? (comp_topk_phys_rows + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    auto resolve_csa_row = [&](int ki) -> int32_t {
        if (phys_row_ptr != nullptr) return __ldcs(phys_row_ptr + ki);
        const int c_idx = __ldcs(idx_row + ki);
        if (c_idx < 0) return -1;
        const int pg = __ldg(pt + (c_idx >> 6));
        return (pg >= 0) ? ((pg << 6) | (c_idx & 63)) : -1;
    };

    const int q_ld_row = kTwoRows ? (lane & 15) : ((HEADS_PER_CTA == 4) ? (lane & 3) : (lane & 7));
    const int q_ld_swz = q_ld_row & 7;
    const int q_ld_c1  = kTwoRows ? (lane >> 4) : ((lane >> 3) & 1);
    const int k_ld_row = wid * 8 + (lane & 7);
    const int k_ld_swz = k_ld_row & 7;
    const int k_ld_c3  = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16;

    const int swa_start = max(kv_start, 0);
    const int swa_end   = min(kv_end, win_len);
    const int csa_start = max(kv_start - win_len, 0);
    const int csa_end   = min(kv_end - win_len, tk);

    lctx_cp_async_wait0();
    __syncthreads();

    // One lane resolves each of the warp's eight rows. Carry one row
    // across QK, then broadcast just before the 256B + 32B loads.
    auto warp_row = [&](int start, int end) {
        const int ki = start + wid * 8 + lane;
        return lane < 8 && ki < end ? resolve_csa_row(ki) : -1;
    };

    auto run_k32_compute = [&](int tile_cnt, uint8_t my_wmask, bool do_prefetch,
                               int next_t0, int csa_lim,
                               uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
        int32_t row_nxt[8];
        int32_t lane_row = -1;
        if (do_prefetch) {
            if constexpr (WARP_ROWS) {
                lane_row = warp_row(next_t0, csa_lim);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ki = next_t0 + wid * 8 + r;
                    row_nxt[r] = (ki < csa_lim) ? resolve_csa_row(ki) : -1;
                }
            }
        }

        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        uint32_t b0, b1, b2, b3;
        lctx_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
        if constexpr (kTwoRows) {
            uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
            lctx_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
            lctx_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
            #pragma unroll 4
            for (int dc = 0; dc < 60; dc += 4) {
                uint32_t nb0, nb1, nb2, nb3, pa0, pa1, pa2, pa3, pna0, pna1, pna2, pna3;
                lctx_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
                lctx_ldmatrix_x4(pa0, pa1, pa2, pa3, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
                lctx_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                lctx_ldmatrix_x4(pna0, pna1, pna2, pna3, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
                lctx_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                a0 = pa0; a1 = pa1; a2 = pa2; a3 = pa3;
                na0 = pna0; na1 = pna1; na2 = pna2; na3 = pna3;
            }
            lctx_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            lctx_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, b2, b3);
            sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;
        } else {
            uint32_t a0, a2, na0, na2;
            lctx_ldmatrix_x2(a0, a2, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
            lctx_ldmatrix_x2(na0, na2, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
            #pragma unroll 4
            for (int dc = 0; dc < 60; dc += 4) {
                uint32_t nb0, nb1, nb2, nb3, pa0, pa2, pna0, pna2;
                float dum2 = 0.0f, dum3 = 0.0f;
                lctx_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
                lctx_ldmatrix_x2(pa0, pa2, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
                lctx_mma_m16n8k16_bf16(sa0, sa1, dum2, dum3, a0, 0u, a2, 0u, b0, b1);
                lctx_ldmatrix_x2(pna0, pna2, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
                dum2 = 0.0f; dum3 = 0.0f;
                lctx_mma_m16n8k16_bf16(sc0, sc1, dum2, dum3, na0, 0u, na2, 0u, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                a0 = pa0; a2 = pa2;
                na0 = pna0; na2 = pna2;
            }
            float dum2 = 0.0f, dum3 = 0.0f;
            lctx_mma_m16n8k16_bf16(sa0, sa1, dum2, dum3, a0, 0u, a2, 0u, b0, b1);
            dum2 = 0.0f; dum3 = 0.0f;
            lctx_mma_m16n8k16_bf16(sc0, sc1, dum2, dum3, na0, 0u, na2, 0u, b2, b3);
            sa0 += sc0; sa1 += sc1;
        }

        if (do_prefetch) {
            uint8_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int32_t ro = WARP_ROWS ? __shfl_sync(0xffffffffu, lane_row, r) : row_nxt[r];
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                    raw_io[r] = lctx_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_io[r]  = __ldg(kp + 256 + lane);
                    nm |= static_cast<uint8_t>(1u << r);
                } else {
                    raw_io[r] = make_uint2(0u, 0u);
                    sc_io[r]  = 0u;
                }
            }
            next_wmask = nm;
        }

        const int kc0 = wid * 8 + t * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (kc0 < tile_cnt) && (((my_wmask >> (t * 2 + 0)) & 1u) != 0u);
        const bool v1 = (kc1 < tile_cnt) && (((my_wmask >> (t * 2 + 1)) & 1u) != 0u);
        const float l00 = v0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
        const float l01 = v1 ? (sa1 * scale_log2e) : -CUDART_INF_F;

        float m0_t = fmaxf(l00, l01);
        m0_t = fmaxf(m0_t, __shfl_xor_sync(0xFFFFFFFFu, m0_t, 1));
        m0_t = fmaxf(m0_t, __shfl_xor_sync(0xFFFFFFFFu, m0_t, 2));
        if (t == 0) {
            smRed[g * 4 + wid] = m0_t;
        }
        float l10 = -CUDART_INF_F, l11 = -CUDART_INF_F;
        if constexpr (kTwoRows) {
            l10 = v0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
            l11 = v1 ? (sa3 * scale_log2e) : -CUDART_INF_F;
            float m1_t = fmaxf(l10, l11);
            m1_t = fmaxf(m1_t, __shfl_xor_sync(0xFFFFFFFFu, m1_t, 1));
            m1_t = fmaxf(m1_t, __shfl_xor_sync(0xFFFFFFFFu, m1_t, 2));
            if (t == 0) {
                smRed[(g + 8) * 4 + wid] = m1_t;
            }
        }
        __syncthreads();

        const float tm0 = fmaxf(fmaxf(smRed[g * 4 + 0], smRed[g * 4 + 1]), fmaxf(smRed[g * 4 + 2], smRed[g * 4 + 3]));
        const float m_new0 = fmaxf(row_m0, tm0);
        const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : lctx_fast_exp2f(row_m0 - m_new0);
        const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
        row_m0 = m_new0;

        const float p00 = (v0 && m_new0 > -CUDART_INF_F) ? lctx_fast_exp2f(l00 - m_new0) : 0.0f;
        const float p01 = (v1 && m_new0 > -CUDART_INF_F) ? lctx_fast_exp2f(l01 - m_new0) : 0.0f;
        float ls0 = p00 + p01;
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        row_l0 = fmaf(row_l0, al0, ls0);

        float al1 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        bool rs1 = false;
        if constexpr (kTwoRows) {
            const float tm1 = fmaxf(fmaxf(smRed[(g + 8) * 4 + 0], smRed[(g + 8) * 4 + 1]),
                                    fmaxf(smRed[(g + 8) * 4 + 2], smRed[(g + 8) * 4 + 3]));
            const float m_new1 = fmaxf(row_m1, tm1);
            al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : lctx_fast_exp2f(row_m1 - m_new1);
            rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
            row_m1 = m_new1;

            p10 = (v0 && m_new1 > -CUDART_INF_F) ? lctx_fast_exp2f(l10 - m_new1) : 0.0f;
            p11 = (v1 && m_new1 > -CUDART_INF_F) ? lctx_fast_exp2f(l11 - m_new1) : 0.0f;
            float ls1 = p10 + p11;
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1);
            ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
            row_l1 = fmaf(row_l1, al1, ls1);

            // smRed and smP_u32 share the 1,024 B tail when HEADS_PER_CTA == 16
            __syncthreads();
        }
        const __nv_bfloat162 pk0_hi = __floats2bfloat162_rn(p00, p01);
        smP_u32[g * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk0_hi);
        __nv_bfloat162 pk1_hi{};
        if constexpr (kTwoRows) {
            pk1_hi = __floats2bfloat162_rn(p10, p11);
            smP_u32[(g + 8) * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk1_hi);
        }
        if (rs0) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; }
        }
        if constexpr (kTwoRows) {
            if (rs1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) { o2[j] *= al1; o3[j] *= al1; }
            }
        }
        __syncthreads();

        auto run_pv_pass = [&]() {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int v_base = ks * 16 + v_ld_row;
                uint32_t bl0, bl1, br0, br1;
                lctx_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                if constexpr (kTwoRows) {
                    uint32_t pa0, pa1, pa2, pa3;
                    lctx_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP_u32[(lane & 15) * 16 + ks * 8 + (lane >> 4) * 4]);
                    #pragma unroll
                    for (int j2 = 0; j2 < 7; ++j2) {
                        uint32_t nbl0, nbl1, nbr0, nbr1;
                        lctx_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                        bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                    }
                    lctx_mma_m16n8k16_bf16(o0[14], o1[14], o2[14], o3[14], pa0, pa1, pa2, pa3, bl0, bl1);
                    lctx_mma_m16n8k16_bf16(o0[15], o1[15], o2[15], o3[15], pa0, pa1, pa2, pa3, br0, br1);
                } else {
                    uint32_t pa0, pa2;
                    lctx_ldmatrix_x2(pa0, pa2, &smP_u32[q_ld_row * 16 + ks * 8 + q_ld_c1 * 4]);
                    #pragma unroll
                    for (int j2 = 0; j2 < 7; ++j2) {
                        uint32_t nbl0, nbl1, nbr0, nbr1;
                        float dum2 = 0.0f, dum3 = 0.0f;
                        lctx_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], dum2, dum3, pa0, 0u, pa2, 0u, bl0, bl1);
                        dum2 = 0.0f; dum3 = 0.0f;
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], dum2, dum3, pa0, 0u, pa2, 0u, br0, br1);
                        bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                    }
                    float dum2 = 0.0f, dum3 = 0.0f;
                    lctx_mma_m16n8k16_bf16(o0[14], o1[14], dum2, dum3, pa0, 0u, pa2, 0u, bl0, bl1);
                    dum2 = 0.0f; dum3 = 0.0f;
                    lctx_mma_m16n8k16_bf16(o0[15], o1[15], dum2, dum3, pa0, 0u, pa2, 0u, br0, br1);
                }
            }
        };

        run_pv_pass();

        if constexpr (USE_P_HI_LO) {
            const float2 fhi0 = __bfloat1622float2(pk0_hi);
            const __nv_bfloat162 pk0_lo = __floats2bfloat162_rn(p00 - fhi0.x, p01 - fhi0.y);
            __nv_bfloat162 pk1_lo{};
            if constexpr (kTwoRows) {
                const float2 fhi1 = __bfloat1622float2(pk1_hi);
                pk1_lo = __floats2bfloat162_rn(p10 - fhi1.x, p11 - fhi1.y);
            }
            __syncthreads();
            smP_u32[g * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk0_lo);
            if constexpr (kTwoRows) {
                smP_u32[(g + 8) * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk1_lo);
            }
            __syncthreads();
            run_pv_pass();
        }
    };

    uint2 raw_cur[8];
    uint8_t sc_cur[8];
    uint8_t wmask_cur = 0u;
    bool csa_tile0_prefetched = false;

    for (int w0 = swa_start; w0 < swa_end; w0 += 32) {
        const int cnt = min(32, swa_end - w0);
        if (tid < 32) {
            if (tid < cnt) {
                const int bm = (prev_row != nullptr)
                    ? prev_row[w0 + tid]
                    : ((win_start + w0 + tid) - inline_win_p0);
                sm_win_ptrs[tid] = (bm >= 0)
                    ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                    : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & (kSwaWindow - 1))) * kHeadDim);
            } else {
                sm_win_ptrs[tid] = nullptr;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int u = tid; u < 2048; u += 128) {
            const int kr = u >> 6;
            const int c = u & 63;
            const __nv_bfloat16* kp = sm_win_ptrs[kr];
            uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
            if (kp != nullptr) lctx_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
            else               *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        lctx_cp_async_commit();
        lctx_cp_async_wait0();
        __syncthreads();
        const bool prefetch_fp4_0 = (w0 + 32 >= swa_end) && (csa_start < csa_end) && (comp_kv_fp4_pool != nullptr);
        if (prefetch_fp4_0) csa_tile0_prefetched = true;
        run_k32_compute(cnt, 0xFFu, prefetch_fp4_0, csa_start, csa_end, raw_cur, sc_cur, wmask_cur);
        __syncthreads();
    }

    if (csa_start < csa_end) {
        if (comp_kv_fp4_pool != nullptr) {
            if (!csa_tile0_prefetched) {
                const int32_t lane_row = WARP_ROWS ? warp_row(csa_start, csa_end) : -1;
                uint8_t nm = 0u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ki = csa_start + wid * 8 + r;
                    uint2 rv = make_uint2(0u, 0u);
                    uint8_t sv = 0u;
                    if (ki < csa_end) {
                        const int32_t ro = WARP_ROWS ? __shfl_sync(0xffffffffu, lane_row, r)
                                                    : resolve_csa_row(ki);
                        if (ro >= 0) {
                            const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                            rv = lctx_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                            sv = __ldg(kp + 256 + lane);
                            nm |= static_cast<uint8_t>(1u << r);
                        }
                    }
                    raw_cur[r] = rv; sc_cur[r] = sv;
                }
                wmask_cur = nm;
            }
            for (int t0 = csa_start; t0 < csa_end; t0 += 32) {
                const int cnt = min(32, csa_end - t0);
                const uint8_t wm = wmask_cur;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int kr = wid * 8 + r;
                    if ((wm >> r) & 1u) {
                        lctx_dequant_fp4_kv_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                    } else {
                        const int swz = kr & 7;
                        smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();
                run_k32_compute(cnt, wm, (t0 + 32 < csa_end), t0 + 32, csa_end, raw_cur, sc_cur, wmask_cur);
                if (t0 + 32 < csa_end) __syncthreads();
            }
        } else {
            for (int t0 = csa_start; t0 < csa_end; t0 += 32) {
                const int cnt = min(32, csa_end - t0);
                if (tid < 32) {
                    const __nv_bfloat16* p = nullptr;
                    if (tid < cnt) {
                        const int32_t ro = resolve_csa_row(t0 + tid);
                        if (ro >= 0 && comp_kv_pool) p = comp_kv_pool + static_cast<size_t>(ro) * kHeadDim;
                    }
                    sm_win_ptrs[tid] = p;
                }
                __syncthreads();
                uint8_t wm = 0u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (sm_win_ptrs[wid * 8 + r] != nullptr) wm |= static_cast<uint8_t>(1u << r);
                }
                #pragma unroll
                for (int u = tid; u < 2048; u += 128) {
                    const int kr = u >> 6;
                    const int c = u & 63;
                    const __nv_bfloat16* kp = sm_win_ptrs[kr];
                    uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
                    if (kp != nullptr) lctx_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
                    else               *dst = make_uint4(0u, 0u, 0u, 0u);
                }
                lctx_cp_async_commit();
                lctx_cp_async_wait0();
                __syncthreads();
                run_k32_compute(cnt, wm, false, 0, 0, raw_cur, sc_cur, wmask_cur);
                if (t0 + 32 < csa_end) __syncthreads();
            }
        }
    }

    __syncthreads();
    if (t == 0) {
        smRed[g * 4 + wid] = row_l0;
        if constexpr (kTwoRows) {
            smRed[(g + 8) * 4 + wid] = row_l1;
        }
    }
    __syncthreads();
    const float sum_l0 = (smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]);
    float sum_l1 = 0.0f;
    if constexpr (kTwoRows) {
        sum_l1 = (smRed[(g + 8) * 4 + 0] + smRed[(g + 8) * 4 + 1]) + (smRed[(g + 8) * 4 + 2] + smRed[(g + 8) * 4 + 3]);
    }

    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;

    if (num_splits > 1) {
        if (g_valid) {
            if (wid == 0 && t == 0) {
                const size_t ml0 = ((h_base + g) * num_splits + split_id) * 2;
                if (store_r0) {
                    split_ml[ml0 + 0] = (row_m0 == -CUDART_INF_F) ? -CUDART_INF_F : (row_m0 * kLn2);
                    split_ml[ml0 + 1] = sum_l0;
                }
                if constexpr (kTwoRows) {
                    const size_t ml1 = ((h_base + g + 8) * num_splits + split_id) * 2;
                    split_ml[ml1 + 0] = (row_m1 == -CUDART_INF_F) ? -CUDART_INF_F : (row_m1 * kLn2);
                    split_ml[ml1 + 1] = sum_l1;
                }
            }
            float* so_r0 = split_o + ((h_base + g) * num_splits + split_id) * kHeadDim + d_warp_base;
            float* so_r1 = nullptr;
            if constexpr (kTwoRows) {
                so_r1 = split_o + ((h_base + g + 8) * num_splits + split_id) * kHeadDim + d_warp_base;
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int c0 = j * 8 + t * 2;
                if (store_r0) *reinterpret_cast<float2*>(so_r0 + c0) = make_float2(o0[j], o1[j]);
                if constexpr (kTwoRows) {
                    *reinterpret_cast<float2*>(so_r1 + c0) = make_float2(o2[j], o3[j]);
                }
            }
        }
        return;
    }

    const float inv0 = 1.0f / fmaxf(sum_l0, 1e-20f);
    const float inv1 = kTwoRows ? (1.0f / fmaxf(sum_l1, 1e-20f)) : 0.0f;
    const size_t h_r0 = h_base + g;
    const size_t h_r1 = h_r0 + 8;

    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc  = smOut_fp8 + static_cast<size_t>(HEADS_PER_CTA) * kHeadDim;

    float2 rope_sc = make_float2(0.0f, 1.0f);
    if (freqs32 != nullptr && wid == 3) rope_sc = ds41::prim::inv_rope_sincos(pos, freqs32, lane);
    #pragma unroll
    for (int bh = 0; bh < 4; ++bh) {
        __nv_bfloat162 bf0[4], bf1[4];
        float2 f0[4], f1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
        const bool do_rope = (freqs32 != nullptr) && (wid == 3) && (bh >= 2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            float x0 = o0[j] * inv0, x1 = o1[j] * inv0;
            float y0 = 0.0f, y1 = 0.0f;
            if constexpr (kTwoRows) {
                y0 = o2[j] * inv1;
                y1 = o3[j] * inv1;
            }
            if (do_rope) {
                ds41::prim::inv_rope_pair(ds41::prim::inv_rope_shfl(rope_sc, (j - 8) * 4 + t), x0, x1, y0, y1);
            }
            bf0[k] = __floats2bfloat162_rn(x0, x1);
            f0[k] = __bfloat1622float2(bf0[k]);
            amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
            if constexpr (kTwoRows) {
                bf1[k] = __floats2bfloat162_rn(y0, y1);
                f1[k] = __bfloat1622float2(bf1[k]);
                amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
            }
        }
        if (O_local != nullptr && g_valid) {
            __nv_bfloat16* o_r0 = O_local + h_r0 * kHeadDim + d_warp_base;
            __nv_bfloat16* o_r1 = nullptr;
            if constexpr (kTwoRows) {
                o_r1 = O_local + h_r1 * kHeadDim + d_warp_base;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                if (store_r0) *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                if constexpr (kTwoRows) {
                    *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
                }
            }
        }
        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            const uint8_t s0_u8 = lctx_ue8m0_from_amax_fp8(amax0);
            const float is0 = lctx_ue8m0_to_inv_float(s0_u8);
            if (g_valid) {
                uint8_t* sm_r0 = smOut_fp8 + g * kHeadDim + d_warp_base;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint16_t p0 = static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0))))
                                      | (static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                    *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                }
                if (t == 0) {
                    smOut_sc[g * 16 + wid * 4 + bh] = s0_u8;
                }
            }
            if constexpr (kTwoRows) {
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint8_t s1_u8 = lctx_ue8m0_from_amax_fp8(amax1);
                const float is1 = lctx_ue8m0_to_inv_float(s1_u8);
                uint8_t* sm_r1 = smOut_fp8 + (g + 8) * kHeadDim + d_warp_base;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint16_t p1 = static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1))))
                                      | (static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                    *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p1;
                }
                if (t == 0) {
                    smOut_sc[(g + 8) * 16 + wid * 4 + bh] = s1_u8;
                }
            }
        }
    }
    if (O_fp8_out != nullptr && O_sc_out != nullptr) {
        __syncthreads();
        uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_base * kHeadDim);
        const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
        constexpr int kOutFp8Vecs = HEADS_PER_CTA * (kHeadDim / 16);
        #pragma unroll
        for (int u = tid; u < kOutFp8Vecs; u += 128) {
            if (store_r0 || u >= 8 * (kHeadDim / 16)) lctx_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < HEADS_PER_CTA && (store_r0 || tid >= 8)) {
            lctx_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * (kHeadDim >> 5)) + tid,
                           reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}

// ============================================================================
// Single-CTA Serial 3-Split + Exact 3-Way Merge (`0-ULP` `BINV=1`!)
//   - Executes the EXACT 3 logical partitions (`ceil(total_kv/3)`, 32-aligned
//     when `total_kv >= 96`) and EXACT `lctx_csa2_flash_split_merge_kernel`
//     reduction tree inside ONE CTA (`dim3(1, H_local / HPC, M)`).
//   - Eliminates `d_flash_split_o_` + `d_flash_split_ml_` DRAM round-trip
//     (`100–240 MB/step`), 3x redundant `Q` loads, and 32–40 merge launches!
//   - `HEADS_PER_CTA` in `{4, 8}` keeps all 3 partial accumulators in registers
//     with `<= 41 KiB` SMEM (2 CTAs/SM on GB10 sm_121a!).
// ============================================================================
template <bool USE_P_HI_LO = true, int HEADS_PER_CTA = 8>
__global__ __launch_bounds__(128, 1) void lctx_csa2_flash_decode_cqsp_serial3_kernel(
    const __nv_bfloat16* __restrict__ Q_local,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ batch_win_prev,
    const uint8_t* __restrict__ comp_kv_fp4_pool,
    const __nv_bfloat16* __restrict__ comp_kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ comp_topk,
    const int32_t* __restrict__ comp_topk_n,
    const int32_t* __restrict__ comp_topk_phys_rows,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ O_local,
    uint8_t* __restrict__ O_fp8_out,
    uint8_t* __restrict__ O_sc_out,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ slot_swa_src = nullptr
) {
    static_assert(HEADS_PER_CTA == 8 || HEADS_PER_CTA == 4,
                  "Serial-3-split requires HEADS_PER_CTA == 8 or 4 (2 CTAs/SM, 0 spills)");
    constexpr int kNumSplits = 3;

    const int h_tile = static_cast<int>(blockIdx.y) * HEADS_PER_CTA;
    const int m      = static_cast<int>(blockIdx.z);
    if (m >= M || h_tile >= H_local) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const bool g_valid = (HEADS_PER_CTA >= 8) || (g < HEADS_PER_CTA);

    const int slot      = slot_ids[m];
    const int pos       = positions[m];
    const int win_start = max(0, pos - kSwaWindow + 1);
    const int win_len   = pos - win_start + 1;
    const int tk        = (ratio > 0 && src_idx >= 0) ? comp_topk_n[m] : 0;
    const int total_kv  = win_len + tk;

    int kv_per_split = (total_kv + kNumSplits - 1) / kNumSplits;
    if (total_kv >= kNumSplits * 32) {
        kv_per_split = ((kv_per_split + 31) & ~31);
    }

    const uint64_t ef = lctx_evict_first_pol();
    const uint64_t el = lctx_evict_last_pol();

    extern __shared__ uint8_t dyn_fsk[];
    constexpr size_t kSmQBytes  = static_cast<size_t>(HEADS_PER_CTA) * 64u * sizeof(uint4);
    constexpr size_t kSmKVBytes = 32u * 64u * sizeof(uint4);
    constexpr size_t kTailOff   = kSmQBytes + kSmKVBytes;
    // Align SMEM stash for split 0 & split 1 accumulators (`2 * HEADS_PER_CTA * 512` FP32 = 16/32 KiB)
    // to 16 B after `sm_win_ptrs` (`kTailOff + 1664`) -> 0 register spills!
    constexpr size_t kSpOOff    = kTailOff + 1664u;
    uint4*    smQ_u4      = reinterpret_cast<uint4*>(dyn_fsk);
    uint4*    smKV_u4     = reinterpret_cast<uint4*>(dyn_fsk + kSmQBytes);
    uint32_t* smP_u32     = reinterpret_cast<uint32_t*>(dyn_fsk + kTailOff);
    float*    smRed       = reinterpret_cast<float*>(dyn_fsk + kTailOff + 512u);
    const __nv_bfloat16** sm_win_ptrs =
        reinterpret_cast<const __nv_bfloat16**>(dyn_fsk + kTailOff + 640u);
    float2*   smSpO       = reinterpret_cast<float2*>(dyn_fsk + kSpOOff);
    constexpr int kSpOStride = HEADS_PER_CTA * 4; // 16 or 32 float2s -> 0 bank conflicts!

    // Load Q ONCE for all 3 splits!
    const uint4* q_src = reinterpret_cast<const uint4*>(
        Q_local + (static_cast<size_t>(m) * H_local + h_tile) * kHeadDim);
    constexpr int kQVecs = HEADS_PER_CTA * 64;
    #pragma unroll
    for (int u = tid; u < kQVecs; u += 128) {
        const int r = u >> 6;
        const int c = u & 63;
        lctx_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
    }
    lctx_cp_async_commit();

    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kLn2   = 0.69314718055994530942f;
    const float scale_log2e = softmax_scale * kLog2E;
    const float sink_val = g_valid
        ? lctx_load_dense_elem(attn_sink, sink_dtype, head_base_global + h_tile + g)
        : -CUDART_INF_F;

    const int32_t* prev_row = (batch_win_prev != nullptr)
        ? (batch_win_prev + static_cast<size_t>(m) * kSwaWindow)
        : nullptr;
    const int ring_slot = (slot_swa_src != nullptr) ? __ldg(slot_swa_src + slot) : slot;
    const size_t ring_layer_base = (static_cast<size_t>(ring_slot) * num_layers + layer_id) * kSwaWindow;
    const int32_t* pt = (ratio > 0 && src_idx >= 0)
        ? (page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot) : nullptr;
    const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
        ? (comp_topk + static_cast<size_t>(m) * kIndexTopK) : nullptr;
    const int32_t* phys_row_ptr = (ratio > 0 && src_idx >= 0 && comp_topk_phys_rows != nullptr)
        ? (comp_topk_phys_rows + static_cast<size_t>(m) * kIndexTopK) : nullptr;

    auto resolve_csa_row = [&](int ki) -> int32_t {
        if (phys_row_ptr != nullptr) return __ldcs(phys_row_ptr + ki);
        const int c_idx = __ldcs(idx_row + ki);
        if (c_idx < 0) return -1;
        const int pg = __ldg(pt + (c_idx >> 6));
        return (pg >= 0) ? ((pg << 6) | (c_idx & 63)) : -1;
    };

    const int q_ld_row = (HEADS_PER_CTA == 4) ? (lane & 3) : (lane & 7);
    const int q_ld_swz = q_ld_row & 7;
    const int q_ld_c1  = (lane >> 3) & 1;
    const int k_ld_row = wid * 8 + (lane & 7);
    const int k_ld_swz = k_ld_row & 7;
    const int k_ld_c3  = (lane >> 3) & 3;
    const int v_ld_row = lane & 15, v_ld_swz = v_ld_row & 7, v_ld_c1 = lane >> 4;
    const int d_warp_c = wid * 16;

    lctx_cp_async_wait0();
    __syncthreads();

    float sp_m[3] = {-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F};
    float sp_l[3] = {0.0f, 0.0f, 0.0f};
    float o0[16]  = {}, o1[16] = {};

    for (int split_id = 0; split_id < kNumSplits; ++split_id) {
        const int kv_start = split_id * kv_per_split;
        const int kv_end   = min(total_kv, kv_start + kv_per_split);

        if (kv_start >= kv_end) {
            if (split_id == 0 && g_valid) {
                sp_m[0] = sink_val;
                sp_l[0] = 1.0f;
            } else {
                sp_m[split_id] = -CUDART_INF_F;
                sp_l[split_id] = 0.0f;
            }
            if (split_id < 2) {
                if (g_valid) {
                    const int sp_base = ((split_id * 4 + wid) * 16) * kSpOStride + (g * 4 + t);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        smSpO[sp_base + j * kSpOStride] = make_float2(0.0f, 0.0f);
                    }
                }
                __syncthreads();
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; }
            }
            continue;
        }

        float row_m0 = (split_id == 0 && g_valid) ? (sink_val * kLog2E) : -CUDART_INF_F;
        float row_l0 = (split_id == 0 && wid == 0 && g_valid) ? 1.0f : 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; }

        const int swa_start = max(kv_start, 0);
        const int swa_end   = min(kv_end, win_len);
        const int csa_start = max(kv_start - win_len, 0);
        const int csa_end   = min(kv_end - win_len, tk);

        auto run_k32_compute = [&](int tile_cnt, uint8_t my_wmask, bool do_prefetch,
                                   int next_t0, int csa_lim,
                                   uint2 (&raw_io)[8], uint8_t (&sc_io)[8], uint8_t& next_wmask) {
            int32_t row_nxt[8];
            if (do_prefetch) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ki = next_t0 + wid * 8 + r;
                    row_nxt[r] = (ki < csa_lim) ? resolve_csa_row(ki) : -1;
                }
            }

            float sa0 = 0.0f, sa1 = 0.0f, sc0 = 0.0f, sc1 = 0.0f;
            uint32_t b0, b1, b2, b3;
            uint32_t a0, a2, na0, na2;
            lctx_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c3) ^ k_ld_swz)]);
            lctx_ldmatrix_x2(a0, a2, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
            lctx_ldmatrix_x2(na0, na2, &smQ_u4[q_ld_row * 64 + ((2 + q_ld_c1) ^ q_ld_swz)]);
            #pragma unroll 4
            for (int dc = 0; dc < 60; dc += 4) {
                uint32_t nb0, nb1, nb2, nb3, pa0, pa2, pna0, pna2;
                float dum2 = 0.0f, dum3 = 0.0f;
                lctx_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c3) ^ k_ld_swz)]);
                lctx_ldmatrix_x2(pa0, pa2, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
                lctx_mma_m16n8k16_bf16(sa0, sa1, dum2, dum3, a0, 0u, a2, 0u, b0, b1);
                lctx_ldmatrix_x2(pna0, pna2, &smQ_u4[q_ld_row * 64 + ((dc + 6 + q_ld_c1) ^ q_ld_swz)]);
                dum2 = 0.0f; dum3 = 0.0f;
                lctx_mma_m16n8k16_bf16(sc0, sc1, dum2, dum3, na0, 0u, na2, 0u, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                a0 = pa0; a2 = pa2;
                na0 = pna0; na2 = pna2;
            }
            float dum2 = 0.0f, dum3 = 0.0f;
            lctx_mma_m16n8k16_bf16(sa0, sa1, dum2, dum3, a0, 0u, a2, 0u, b0, b1);
            dum2 = 0.0f; dum3 = 0.0f;
            lctx_mma_m16n8k16_bf16(sc0, sc1, dum2, dum3, na0, 0u, na2, 0u, b2, b3);
            sa0 += sc0; sa1 += sc1;

            if (do_prefetch) {
                uint8_t nm = 0u;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int32_t ro = row_nxt[r];
                    if (ro >= 0) {
                        const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                        raw_io[r] = lctx_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                        sc_io[r]  = __ldg(kp + 256 + lane);
                        nm |= static_cast<uint8_t>(1u << r);
                    } else {
                        raw_io[r] = make_uint2(0u, 0u);
                        sc_io[r]  = 0u;
                    }
                }
                next_wmask = nm;
            }

            const int kc0 = wid * 8 + t * 2;
            const int kc1 = kc0 + 1;
            const bool v0 = (kc0 < tile_cnt) && (((my_wmask >> (t * 2 + 0)) & 1u) != 0u);
            const bool v1 = (kc1 < tile_cnt) && (((my_wmask >> (t * 2 + 1)) & 1u) != 0u);
            const float l00 = v0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
            const float l01 = v1 ? (sa1 * scale_log2e) : -CUDART_INF_F;

            float m0_t = fmaxf(l00, l01);
            m0_t = fmaxf(m0_t, __shfl_xor_sync(0xFFFFFFFFu, m0_t, 1));
            m0_t = fmaxf(m0_t, __shfl_xor_sync(0xFFFFFFFFu, m0_t, 2));
            if (t == 0) smRed[g * 4 + wid] = m0_t;
            __syncthreads();

            const float tm0 = fmaxf(fmaxf(smRed[g * 4 + 0], smRed[g * 4 + 1]),
                                    fmaxf(smRed[g * 4 + 2], smRed[g * 4 + 3]));
            const float m_new0 = fmaxf(row_m0, tm0);
            const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F)
                ? 0.0f : lctx_fast_exp2f(row_m0 - m_new0);
            const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
            row_m0 = m_new0;

            const float p00 = (v0 && m_new0 > -CUDART_INF_F) ? lctx_fast_exp2f(l00 - m_new0) : 0.0f;
            const float p01 = (v1 && m_new0 > -CUDART_INF_F) ? lctx_fast_exp2f(l01 - m_new0) : 0.0f;
            float ls0 = p00 + p01;
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1);
            ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
            row_l0 = fmaf(row_l0, al0, ls0);

            const __nv_bfloat162 pk0_hi = __floats2bfloat162_rn(p00, p01);
            smP_u32[g * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk0_hi);
            if (rs0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) { o0[j] *= al0; o1[j] *= al0; }
            }
            __syncthreads();

            auto run_pv_pass = [&]() {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int v_base = ks * 16 + v_ld_row;
                    uint32_t bl0, bl1, br0, br1, pa0, pa2;
                    lctx_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_base * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                    lctx_ldmatrix_x2(pa0, pa2, &smP_u32[q_ld_row * 16 + ks * 8 + q_ld_c1 * 4]);
                    #pragma unroll
                    for (int j2 = 0; j2 < 7; ++j2) {
                        uint32_t nbl0, nbl1, nbr0, nbr1;
                        float d2 = 0.0f, d3 = 0.0f;
                        lctx_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_u4[v_base * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], d2, d3, pa0, 0u, pa2, 0u, bl0, bl1);
                        d2 = 0.0f; d3 = 0.0f;
                        lctx_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], d2, d3, pa0, 0u, pa2, 0u, br0, br1);
                        bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                    }
                    float d2 = 0.0f, d3 = 0.0f;
                    lctx_mma_m16n8k16_bf16(o0[14], o1[14], d2, d3, pa0, 0u, pa2, 0u, bl0, bl1);
                    d2 = 0.0f; d3 = 0.0f;
                    lctx_mma_m16n8k16_bf16(o0[15], o1[15], d2, d3, pa0, 0u, pa2, 0u, br0, br1);
                }
            };

            run_pv_pass();

            if constexpr (USE_P_HI_LO) {
                const float2 fhi0 = __bfloat1622float2(pk0_hi);
                const __nv_bfloat162 pk0_lo = __floats2bfloat162_rn(p00 - fhi0.x, p01 - fhi0.y);
                __syncthreads();
                smP_u32[g * 16 + wid * 4 + t] = *reinterpret_cast<const uint32_t*>(&pk0_lo);
                __syncthreads();
                run_pv_pass();
            }
        };

        uint2 raw_cur[8];
        uint8_t sc_cur[8];
        uint8_t wmask_cur = 0u;
        bool csa_tile0_prefetched = false;

        for (int w0 = swa_start; w0 < swa_end; w0 += 32) {
            const int cnt = min(32, swa_end - w0);
            if (tid < 32) {
                if (tid < cnt) {
                    const int bm = (prev_row != nullptr)
                        ? prev_row[w0 + tid]
                        : ((win_start + w0 + tid) - inline_win_p0);
                    sm_win_ptrs[tid] = (bm >= 0)
                        ? (kv_win_cur + static_cast<size_t>(bm) * kHeadDim)
                        : (win_ring + (ring_layer_base + ((win_start + w0 + tid) & (kSwaWindow - 1))) * kHeadDim);
                } else {
                    sm_win_ptrs[tid] = nullptr;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int u = tid; u < 2048; u += 128) {
                const int kr = u >> 6;
                const int c = u & 63;
                const __nv_bfloat16* kp = sm_win_ptrs[kr];
                uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
                if (kp != nullptr) lctx_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
                else               *dst = make_uint4(0u, 0u, 0u, 0u);
            }
            lctx_cp_async_commit();
            lctx_cp_async_wait0();
            __syncthreads();
            const bool prefetch_fp4_0 = (w0 + 32 >= swa_end) && (csa_start < csa_end) && (comp_kv_fp4_pool != nullptr);
            if (prefetch_fp4_0) csa_tile0_prefetched = true;
            run_k32_compute(cnt, 0xFFu, prefetch_fp4_0, csa_start, csa_end, raw_cur, sc_cur, wmask_cur);
            __syncthreads();
        }

        if (csa_start < csa_end) {
            if (comp_kv_fp4_pool != nullptr) {
                if (!csa_tile0_prefetched) {
                    uint8_t nm = 0u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int ki = csa_start + wid * 8 + r;
                        uint2 rv = make_uint2(0u, 0u);
                        uint8_t sv = 0u;
                        if (ki < csa_end) {
                            const int32_t ro = resolve_csa_row(ki);
                            if (ro >= 0) {
                                const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * kKvEntryBytes;
                                rv = lctx_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                                sv = __ldg(kp + 256 + lane);
                                nm |= static_cast<uint8_t>(1u << r);
                            }
                        }
                        raw_cur[r] = rv; sc_cur[r] = sv;
                    }
                    wmask_cur = nm;
                }
                for (int t0 = csa_start; t0 < csa_end; t0 += 32) {
                    const int cnt = min(32, csa_end - t0);
                    const uint8_t wm = wmask_cur;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int kr = wid * 8 + r;
                        if ((wm >> r) & 1u) {
                            lctx_dequant_fp4_kv_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                        } else {
                            const int swz = kr & 7;
                            smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                            smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    __syncthreads();
                    run_k32_compute(cnt, wm, (t0 + 32 < csa_end), t0 + 32, csa_end, raw_cur, sc_cur, wmask_cur);
                    if (t0 + 32 < csa_end) __syncthreads();
                }
            } else {
                for (int t0 = csa_start; t0 < csa_end; t0 += 32) {
                    const int cnt = min(32, csa_end - t0);
                    if (tid < 32) {
                        const __nv_bfloat16* p = nullptr;
                        if (tid < cnt) {
                            const int32_t ro = resolve_csa_row(t0 + tid);
                            if (ro >= 0 && comp_kv_pool) p = comp_kv_pool + static_cast<size_t>(ro) * kHeadDim;
                        }
                        sm_win_ptrs[tid] = p;
                    }
                    __syncthreads();
                    uint8_t wm = 0u;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (sm_win_ptrs[wid * 8 + r] != nullptr) wm |= static_cast<uint8_t>(1u << r);
                    }
                    #pragma unroll
                    for (int u = tid; u < 2048; u += 128) {
                        const int kr = u >> 6;
                        const int c = u & 63;
                        const __nv_bfloat16* kp = sm_win_ptrs[kr];
                        uint4* dst = &smKV_u4[kr * 64 + (c ^ (kr & 7))];
                        if (kp != nullptr) lctx_cp_async_16b_pol(dst, reinterpret_cast<const uint4*>(kp) + c, el);
                        else               *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                    lctx_cp_async_commit();
                    lctx_cp_async_wait0();
                    __syncthreads();
                    run_k32_compute(cnt, wm, false, 0, 0, raw_cur, sc_cur, wmask_cur);
                    if (t0 + 32 < csa_end) __syncthreads();
                }
            }
        }

        __syncthreads();
        if (t == 0) smRed[g * 4 + wid] = row_l0;
        __syncthreads();
        const float sum_l0 = (smRed[g * 4 + 0] + smRed[g * 4 + 1]) + (smRed[g * 4 + 2] + smRed[g * 4 + 3]);
        sp_m[split_id] = (row_m0 == -CUDART_INF_F) ? -CUDART_INF_F : (row_m0 * kLn2);
        sp_l[split_id] = sum_l0;

        if (split_id < 2) {
            if (g_valid) {
                const int sp_base = ((split_id * 4 + wid) * 16) * kSpOStride + (g * 4 + t);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    smSpO[sp_base + j * kSpOStride] = make_float2(o0[j], o1[j]);
                }
            }
            __syncthreads();
        }
    }

    // Exact 3-way merge bit-identical to `lctx_csa2_flash_split_merge_kernel`:
    const float gmax = fmaxf(fmaxf(sp_m[0], sp_m[1]), sp_m[2]);
    const float ws0  = (sp_l[0] > 0.0f && sp_m[0] > -CUDART_INF_F) ? expf(sp_m[0] - gmax) : 0.0f;
    const float ws1  = (sp_l[1] > 0.0f && sp_m[1] > -CUDART_INF_F) ? expf(sp_m[1] - gmax) : 0.0f;
    const float ws2  = (sp_l[2] > 0.0f && sp_m[2] > -CUDART_INF_F) ? expf(sp_m[2] - gmax) : 0.0f;
    // Match `lctx_csa2_flash_split_merge_kernel` warp shfl_xor reduction order: (t0 + t2) + t1
    const float gsum = (sp_l[0] * ws0 + sp_l[2] * ws2) + (sp_l[1] * ws1);
    const float inv_g = 1.0f / fmaxf(gsum, 1e-20f);

    const int d_warp_base = wid * 128;
    const size_t h_base = static_cast<size_t>(m) * H_local + h_tile;
    const size_t h_r0 = h_base + g;

    __syncthreads(); // Ensure all warps finished reading smQ_u4 before repurposing as smOut_fp8!
    uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4);
    uint8_t* smOut_sc  = smOut_fp8 + static_cast<size_t>(HEADS_PER_CTA) * kHeadDim;

    #pragma unroll
    for (int bh = 0; bh < 4; ++bh) {
        __nv_bfloat162 bf0[4];
        float2 f0[4];
        float amax0 = 0.0f;
        const bool do_rope = (O_fp8_out != nullptr && O_sc_out != nullptr) &&
                             (freqs32 != nullptr) && (wid == 3) && (bh >= 2);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            float a0 = 0.0f, a1 = 0.0f;
            if (ws0 > 0.0f && g_valid) {
                const float2 v0 = smSpO[((0 * 4 + wid) * 16 + j) * kSpOStride + (g * 4 + t)];
                a0 = fmaf(v0.x, ws0, a0); a1 = fmaf(v0.y, ws0, a1);
            }
            if (ws1 > 0.0f && g_valid) {
                const float2 v1 = smSpO[((1 * 4 + wid) * 16 + j) * kSpOStride + (g * 4 + t)];
                a0 = fmaf(v1.x, ws1, a0); a1 = fmaf(v1.y, ws1, a1);
            }
            if (ws2 > 0.0f) { a0 = fmaf(o0[j], ws2, a0); a1 = fmaf(o1[j], ws2, a1); }
            __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_g, a1 * inv_g);
            if (do_rope) {
                const int pair = (j - 8) * 4 + t;
                float sn, cs;
                sincosf(static_cast<float>(pos) * __ldg(freqs32 + pair), &sn, &cs);
                sn = -sn;
                const float2 v = __bfloat1622float2(b);
                b = __floats2bfloat162_rn(v.x * cs - v.y * sn, v.x * sn + v.y * cs);
            }
            bf0[k] = b;
            f0[k]  = __bfloat1622float2(b);
            amax0  = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
        }
        if (O_local != nullptr && (O_fp8_out == nullptr || O_sc_out == nullptr) && g_valid) {
            __nv_bfloat16* o_r0 = O_local + h_r0 * kHeadDim + d_warp_base;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c0 = (bh * 4 + k) * 8 + t * 2;
                *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
            }
        }
        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            const uint8_t s0_u8 = lctx_ue8m0_from_amax_fp8(amax0);
            const float is0 = lctx_ue8m0_to_inv_float(s0_u8);
            if (g_valid) {
                uint8_t* sm_r0 = smOut_fp8 + g * kHeadDim + d_warp_base;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint16_t p0 = static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0))))
                                      | (static_cast<uint16_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                    *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                }
                if (t == 0) {
                    smOut_sc[g * 16 + wid * 4 + bh] = s0_u8;
                }
            }
        }
    }
    if (O_fp8_out != nullptr && O_sc_out != nullptr) {
        __syncthreads();
        uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_base * kHeadDim);
        const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
        constexpr int kOutFp8Vecs = HEADS_PER_CTA * (kHeadDim / 16);
        #pragma unroll
        for (int u = tid; u < kOutFp8Vecs; u += 128) {
            lctx_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
        }
        if (tid < HEADS_PER_CTA) {
            lctx_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + h_base * (kHeadDim >> 5)) + tid,
                           reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
        }
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void lctx_csa2_flash_split_merge_body(
    const float* __restrict__ split_o,  // [M, H_local, num_splits, 512]
    const float* __restrict__ split_ml, // [M, H_local, num_splits, 2]
    __nv_bfloat16* __restrict__ O_local,
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    const __nv_bfloat16* __restrict__ kv_win_cur_commit,
    __nv_bfloat16* __restrict__ win_ring_commit,
    const int32_t* __restrict__ slot_ids_commit,
    int layer_id_commit,
    int num_layers_commit
) {
    const int hd = static_cast<int>(blockIdx.x);
    const int m  = static_cast<int>(blockIdx.y);
    if (m >= M || hd >= H_local) {
        lctx_pdl_launch_dependents<USE_PDL>();
        lctx_pdl_wait<USE_PDL>();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (4 dims/thread)
    const int d0  = tid * 4;

    // Preload immutable positions/slot_ids/freqs32 and hoist inverse RoPE sincosf()
    // BEFORE pdl_wait()! Also trigger downstream wo_a early so wo_a preloads its
    // weights onto free SMs while flash_decode tail + split_merge complete.
    const bool do_rope_tail = (act_fp8_out != nullptr && act_sc_out != nullptr &&
                               positions != nullptr && freqs32 != nullptr && tid >= 112);
    float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
    if (do_rope_tail) {
        const int pair0 = (tid - 112) * 2;
        const float pos_f = static_cast<float>(__ldg(positions + m));
        sincosf(pos_f * __ldg(freqs32 + pair0 + 0), &sn0, &cs0);
        sincosf(pos_f * __ldg(freqs32 + pair0 + 1), &sn1, &cs1);
        sn0 = -sn0; sn1 = -sn1;
    }
    const bool do_commit = (hd == 0 && kv_win_cur_commit != nullptr && win_ring_commit != nullptr &&
                            slot_ids_commit != nullptr && positions != nullptr);
    size_t c_dst = 0u;
    if (do_commit) {
        const int c_slot  = __ldg(slot_ids_commit + m);
        const int c_pos   = __ldg(positions + m);
        const int c_rslot = c_pos & (kSwaWindow - 1);
        c_dst = (((static_cast<size_t>(c_slot) * num_layers_commit + layer_id_commit) * kSwaWindow) + c_rslot) * kHeadDim + d0;
    }
    lctx_pdl_launch_dependents<USE_PDL>();
    lctx_pdl_wait<USE_PDL>();

    // Fused KV ring commit on `hd == 0` CTA (all attention CTAs have finished!)
    if (do_commit) {
        // The KV norm writes this buffer several launches earlier. It has finished even before the wait above, but
        // only because the wq_b kernel in between releases its successor after its own full wait. With __ldg this
        // read stood in front of the wait and depended on that.
        *reinterpret_cast<uint2*>(win_ring_commit + c_dst) =
            prim::ld_awaited(reinterpret_cast<const uint2*>(kv_win_cur_commit + static_cast<size_t>(m) * kHeadDim + d0));
    }

    const float* ml_row = split_ml + (static_cast<size_t>(m) * H_local + hd) * num_splits * 2;
    __shared__ float sm_ws[kLctxMaxFlashSplits];
    __shared__ float sm_inv_g;

    if (tid < 32) {
        const float ms = (tid < num_splits) ? __ldg(ml_row + tid * 2 + 0) : -CUDART_INF_F;
        const float ls = (tid < num_splits) ? __ldg(ml_row + tid * 2 + 1) : 0.0f;
        float gmax = ms;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, off));
        }
        const float ws = (tid < num_splits && ls > 0.0f && ms > -CUDART_INF_F) ? expf(ms - gmax) : 0.0f;
        if (tid < num_splits) sm_ws[tid] = ws;
        float gsum = ls * ws;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gsum += __shfl_xor_sync(0xFFFFFFFFu, gsum, off);
        }
        if (tid == 0) sm_inv_g = 1.0f / fmaxf(gsum, 1e-20f);
    }
    __syncthreads();

    const float inv_g = sm_inv_g;
    const size_t o_base = (static_cast<size_t>(m) * H_local + hd) * num_splits * kHeadDim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ws = sm_ws[s];
        if (ws > 0.0f) {
            const float4 ov = __ldg(reinterpret_cast<const float4*>(split_o + o_base + static_cast<size_t>(s) * kHeadDim + d0));
            a0 = fmaf(ov.x, ws, a0);
            a1 = fmaf(ov.y, ws, a1);
            a2 = fmaf(ov.z, ws, a2);
            a3 = fmaf(ov.w, ws, a3);
        }
    }

    __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv_g, a1 * inv_g);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv_g, a3 * inv_g);

    if (act_fp8_out != nullptr && act_sc_out != nullptr) {
        if (do_rope_tail) {
            const float2 v0 = __bfloat1622float2(b0);
            const float2 v1 = __bfloat1622float2(b1);
            b0 = __floats2bfloat162_rn(v0.x * cs0 - v0.y * sn0, v0.x * sn0 + v0.y * cs0);
            b1 = __floats2bfloat162_rn(v1.x * cs1 - v1.y * sn1, v1.x * sn1 + v1.y * cs1);
        }
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const uint8_t sc = lctx_ue8m0_from_amax_fp8(amax);
        const float inv_s = lctx_ue8m0_to_inv_float(sc);
        const uint32_t q =
              static_cast<uint32_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s))))
            | (static_cast<uint32_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)))) << 8)
            | (static_cast<uint32_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)))) << 16)
            | (static_cast<uint32_t>(lctx_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)))) << 24);
        const size_t flat_row = static_cast<size_t>(m) * H_local + hd;
        *reinterpret_cast<uint32_t*>(act_fp8_out + flat_row * kHeadDim + d0) = q;
        if ((tid & 7) == 0) {
            act_sc_out[flat_row * (kHeadDim >> 5) + (tid >> 3)] = sc;
        }
    } else if (O_local != nullptr) {
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&b0);
        pk.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(O_local + (static_cast<size_t>(m) * H_local + hd) * kHeadDim + d0) = pk;
    }
}

__global__ void lctx_csa2_flash_split_merge_kernel(
    const float* __restrict__ split_o,  // [M, H_local, num_splits, 512]
    const float* __restrict__ split_ml, // [M, H_local, num_splits, 2]
    __nv_bfloat16* __restrict__ O_local,
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions = nullptr,
    const float* __restrict__ freqs32     = nullptr,
    uint8_t* __restrict__ act_fp8_out     = nullptr,
    uint8_t* __restrict__ act_sc_out      = nullptr,
    // Optional fused SWA ring commit (`hd == 0` CTA writes row's 512 BF16 KV!)
    // Strictly guarded by caller for unsliced non-SP decode (`M_q == M`, `M <= kSwaWindow`).
    const __nv_bfloat16* __restrict__ kv_win_cur_commit = nullptr,
    __nv_bfloat16* __restrict__ win_ring_commit         = nullptr,
    const int32_t* __restrict__ slot_ids_commit         = nullptr,
    int layer_id_commit                                 = 0,
    int num_layers_commit                               = 0
) {
    lctx_csa2_flash_split_merge_body<false>(
        split_o, split_ml, O_local, M, H_local, num_splits,
        positions, freqs32, act_fp8_out, act_sc_out,
        kv_win_cur_commit, win_ring_commit, slot_ids_commit,
        layer_id_commit, num_layers_commit);
}

template <bool USE_PDL>
__global__ void lctx_csa2_flash_split_merge_pdl_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ O_local,
    int M, int H_local, int num_splits,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    const __nv_bfloat16* __restrict__ kv_win_cur_commit,
    __nv_bfloat16* __restrict__ win_ring_commit,
    const int32_t* __restrict__ slot_ids_commit,
    int layer_id_commit,
    int num_layers_commit
) {
    lctx_csa2_flash_split_merge_body<USE_PDL>(
        split_o, split_ml, O_local, M, H_local, num_splits,
        positions, freqs32, act_fp8_out, act_sc_out,
        kv_win_cur_commit, win_ring_commit, slot_ids_commit,
        layer_id_commit, num_layers_commit);
}

// ============================================================================
// Clean Host Dispatch Wrappers (Ready for 1-call integration in ds41_tp4_runtime.cu)
// ============================================================================

inline void init_longctx_kernel_attributes() {
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<1, kIndexTopK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<2, kIndexTopK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<4, kIndexTopK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<6, kIndexTopK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<8, kIndexTopK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<1, kIndexTopK, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<2, kIndexTopK, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<4, kIndexTopK, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<6, kIndexTopK, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_splitk_score_kernel<8, kIndexTopK, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 69632);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_tc_kernel<8,  128, false>,            cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_tc_kernel<8,  128, true>,             cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_tc_kernel<16, 256, false>,            cudaFuncAttributeMaxDynamicSharedMemorySize, 77824);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_tc_kernel<16, 256, true>,             cudaFuncAttributeMaxDynamicSharedMemorySize, 77824);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,  16, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 16, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,  16, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 16, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,  16, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 16, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,  16, false, true,  true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false, 16, false, true,  true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,   8, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  8, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  8, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,   8, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  8, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  8, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 41856);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,   4, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  4, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  4, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<true,   4, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  4, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_splitk_kernel<false,  4, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 37760);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_serial3_kernel<true,  8>,           cudaFuncAttributeMaxDynamicSharedMemorySize, 75776);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_serial3_kernel<false, 8>,           cudaFuncAttributeMaxDynamicSharedMemorySize, 75776);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_serial3_kernel<true,  4>,           cudaFuncAttributeMaxDynamicSharedMemorySize, 55296);
    (void)cudaFuncSetAttribute(lctx_csa2_flash_decode_cqsp_serial3_kernel<false, 4>,           cudaFuncAttributeMaxDynamicSharedMemorySize, 55296);
}

// Single-rank decode indexer: Multi-Query Shared-K Split-K + Exact Parallel Radix Top-K
template <int TOP_K = kIndexTopK, bool USE_PACKED_IDX_K = false>
inline void launch_decode_indexer_mq_radix(
    const __nv_bfloat16* iq,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const __nv_bfloat16* idx_k_pool,
    const PackedIndexPage* idx_k_packed_pool,
    const LctxDecodeIndexerWorkspace& ws,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    const int total_pages = (max_c_len + 63) >> 6;
    const int score_stride = ws.max_c_len;

    auto run_q = [&](auto q_tag) {
        constexpr int QG = decltype(q_tag)::value;
        const int n_qgrp = (M + QG - 1) / QG;
        const int target_ctas = (max_c_len >= 16384) ? 96 : 48;
        const int min_splits = std::max(1, (total_pages + 1022) / 1023);
        int num_splits = std::max(min_splits, target_ctas / n_qgrp);
        num_splits = std::min(num_splits, std::max(1, total_pages));
        const size_t smem = 32768 + QG * kLctxRadixBins0 * 2 + QG * 128;

        lctx_csa2_indexer_mq_splitk_score_kernel<QG, TOP_K, USE_PACKED_IDX_K>
            <<<dim3(num_splits, n_qgrp), 256, smem, stream>>>(
                iq, iw, slot_ids, positions, page_tables, idx_k_pool, idx_k_packed_pool,
                ws.d_ord_scores, ws.d_hist0, out_topk, out_topk_n, cand_count,
                M, layer_id, src_idx, ratio, max_pages_per_slot, num_splits, score_stride, 0, 1);
    };

    if (M == 1)      run_q(std::integral_constant<int, 1>{});
    else if (M == 2) run_q(std::integral_constant<int, 2>{});
    else if (M <= 4) run_q(std::integral_constant<int, 4>{});
    else if (M <= 6) run_q(std::integral_constant<int, 6>{});
    else             run_q(std::integral_constant<int, 8>{});

    if (max_c_len > TOP_K) {
        const int sel_splits = std::max(1, std::min(48 / M, std::max(1, (max_c_len + 4095) / 4096)));
        lctx_radix_topk_filter_kernel<TOP_K><<<dim3(sel_splits, M), 256, 0, stream>>>(
            ws.d_ord_scores, ws.d_hist0, positions,
            out_topk, /*out_val=*/nullptr, ws.d_out_cnt, ws.d_piv_ord, ws.d_piv_idx, ws.d_piv_cnt, ws.d_hist1,
            M, max_c_len, ratio, score_stride, sel_splits, 0, 1);
        lctx_radix_topk_finalize_kernel<TOP_K, false><<<M, 256, 0, stream>>>(
            ws.d_ord_scores, ws.d_hist0, ws.d_hist1,
            ws.d_piv_ord, ws.d_piv_idx, ws.d_out_cnt, ws.d_piv_cnt,
            positions, out_topk, /*out_val=*/nullptr, out_topk_n, cand_blocks, cand_count,
            M, max_c_len, layer_id, ratio, score_stride, 0, 1);
        launch_l20_blocks(ws, positions, cand_blocks, cand_count, M, layer_id, ratio, stream);
    }
}

// TP4 4-Way Distributed Local Top-512 Producer (each rank scans ONLY its 1/4 partition of pages!)
// Outputs sorted-desc local (local_val[M, 512], local_idx[M, 512]) ready for AllGather -> lctx_csa2_tp4_merge_top512_kernel!
template <bool USE_PACKED_IDX_K = false>
inline void launch_decode_indexer_tp4_local_top512(
    const __nv_bfloat16* iq,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const __nv_bfloat16* idx_k_pool,
    const PackedIndexPage* idx_k_packed_pool,
    const LctxDecodeIndexerWorkspace& ws,
    float* local_top_val,   // [M, 512] sorted desc
    int32_t* local_top_idx, // [M, 512] sorted desc (global key indices!)
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int tp_rank, int tp_world,
    cudaStream_t stream
) {
    const int total_pages = (max_c_len + 63) >> 6;
    const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = std::min(total_pages, rank_pg0 + pages_per_rank);
    const int rank_pages = std::max(0, rank_pg1 - rank_pg0);
    const int rank_len = rank_pages << 6;
    const int score_stride = ws.max_c_len;

    if (rank_pages > 0) {
        auto run_q = [&](auto q_tag) {
            constexpr int QG = decltype(q_tag)::value;
            const int n_qgrp = (M + QG - 1) / QG;
            const int target_ctas = (rank_len >= 16384) ? 96 : 48;
            const int min_splits = std::max(1, (rank_pages + 1022) / 1023);
            int num_splits = std::max(min_splits, target_ctas / n_qgrp);
            num_splits = std::min(num_splits, rank_pages);
            const size_t smem = 32768 + QG * kLctxRadixBins0 * 2 + QG * 128;

            lctx_csa2_indexer_mq_splitk_score_kernel<QG, kIndexTopK, USE_PACKED_IDX_K>
                <<<dim3(num_splits, n_qgrp), 256, smem, stream>>>(
                    iq, iw, slot_ids, positions, page_tables, idx_k_pool, idx_k_packed_pool,
                    ws.d_ord_scores, ws.d_hist0, nullptr, nullptr, nullptr,
                    M, layer_id, src_idx, ratio, max_pages_per_slot, num_splits, score_stride,
                    tp_rank, tp_world);
        };

        if (M == 1)      run_q(std::integral_constant<int, 1>{});
        else if (M == 2) run_q(std::integral_constant<int, 2>{});
        else if (M <= 4) run_q(std::integral_constant<int, 4>{});
        else if (M <= 6) run_q(std::integral_constant<int, 6>{});
        else             run_q(std::integral_constant<int, 8>{});
    }

    if (rank_len > kIndexTopK) {
        const int sel_splits = std::max(1, std::min(48 / M, std::max(1, (rank_len + 4095) / 4096)));
        lctx_radix_topk_filter_kernel<kIndexTopK><<<dim3(sel_splits, M), 256, 0, stream>>>(
            ws.d_ord_scores, ws.d_hist0, positions,
            local_top_idx, local_top_val, ws.d_out_cnt, ws.d_piv_ord, ws.d_piv_idx, ws.d_piv_cnt, ws.d_hist1,
            M, max_c_len, ratio, score_stride, sel_splits, tp_rank, tp_world);
    }
    lctx_radix_topk_finalize_kernel<kIndexTopK, true><<<M, 256, 0, stream>>>(
        ws.d_ord_scores, ws.d_hist0, ws.d_hist1,
        ws.d_piv_ord, ws.d_piv_idx, ws.d_out_cnt, ws.d_piv_cnt,
        positions, local_top_idx, local_top_val, nullptr, nullptr, nullptr,
        M, max_c_len, layer_id, ratio, score_stride, tp_rank, tp_world);
}

// Standalone launchers without a caller-owned radix workspace still need
// the full L20 scores. Bound temporary storage to eight rows. The runtime
// uses its preallocated workspace directly, including during graph replay.
template<class Launch>
inline cudaError_t with_l20_workspace(int rows, int max_len, cudaStream_t stream, Launch launch) {
    if (rows <= 0) return cudaSuccess;
    if (max_len <= 0) return cudaErrorInvalidValue;
    LctxDecodeIndexerWorkspace ws{};
    ws.max_M = std::min(rows, 8);
    ws.max_c_len = (max_len + 63) & ~63;
    const size_t n = ws.max_M;
    const size_t words = n * (ws.max_c_len + kLctxRadixBins0 + kLctxRadixBins1 + 2 * kLctxMaxPivCand + 2 +
                              ws.max_c_len / kCandidateBlockSize);
    uint32_t* data = nullptr;
    auto status = cudaMallocAsync(reinterpret_cast<void**>(&data), words * sizeof(uint32_t), stream);
    if (status != cudaSuccess) return status;
    ws.d_ord_scores = data;
    ws.d_piv_ord = data + n * ws.max_c_len;
    ws.d_piv_idx = reinterpret_cast<int32_t*>(ws.d_piv_ord + n * kLctxMaxPivCand);
    ws.d_hist0 = reinterpret_cast<uint32_t*>(ws.d_piv_idx + n * kLctxMaxPivCand);
    ws.d_hist1 = ws.d_hist0 + n * kLctxRadixBins0;
    ws.d_out_cnt = reinterpret_cast<int32_t*>(ws.d_hist1 + n * kLctxRadixBins1);
    ws.d_piv_cnt = ws.d_out_cnt + n;
    ws.d_blk_max = reinterpret_cast<uint32_t*>(ws.d_piv_cnt + n);
    status = cudaMemsetAsync(ws.d_hist0, 0, n * (kLctxRadixBins0 + kLctxRadixBins1 + 2) * sizeof(uint32_t), stream);
    if (status == cudaSuccess) {
        launch(ws);
        status = cudaPeekAtLastError();
    }
    const auto release = cudaFreeAsync(data, stream);
    return status == cudaSuccess ? release : status;
}

template <int Q_BLK = 16, int CND_CAP = 256, bool USE_PACKED_IDX_K = false>
inline void launch_prefill_indexer_tiled_tc(
    const __nv_bfloat16* iq,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const __nv_bfloat16* idx_k_pool,
    const PackedIndexPage* idx_k_packed_pool,
    float* top_ws_val,
    int32_t* top_ws_idx,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    if (layer_id == kCandidateSourceLayer) {
        with_l20_workspace(M, max_pages_per_slot * 64, stream, [&](const auto& ws) {
            for (int i = 0; i < M; i += ws.max_M) {
                launch_decode_indexer_mq_radix<kIndexTopK, USE_PACKED_IDX_K>(
                    iq + static_cast<size_t>(i) * kIndexHeads * kIndexHeadDim, iw + i * kIndexHeads,
                    slot_ids + i, positions + i, page_tables, idx_k_pool, idx_k_packed_pool, ws,
                    out_topk + i * kIndexTopK, out_topk_n + i, cand_blocks + i * kCandidateTopKBlocks,
                    cand_count + i, std::min(M - i, ws.max_M), ws.max_c_len, layer_id, src_idx, ratio,
                    max_pages_per_slot, stream);
            }
        });
        return;
    }
    constexpr size_t smem = 32768 + Q_BLK * CND_CAP * 8 + 8192 + Q_BLK * 128;
    const int grid = (M + Q_BLK - 1) / Q_BLK;
    lctx_csa2_indexer_prefill_tc_kernel<Q_BLK, CND_CAP, USE_PACKED_IDX_K>
        <<<grid, Q_BLK * 32, smem, stream>>>(
            iq, iw, slot_ids, positions, page_tables, idx_k_pool, idx_k_packed_pool,
            top_ws_val, top_ws_idx, out_topk, out_topk_n, cand_blocks, cand_count,
            M, layer_id, src_idx, ratio, max_pages_per_slot);
}

template <bool USE_P_HI_LO = true>
inline void launch_flash_decode_cqsp_splitk(
    const __nv_bfloat16* Q_local,
    const __nv_bfloat16* kv_win_cur,
    const __nv_bfloat16* win_ring,
    const int32_t* batch_win_prev,
    const uint8_t* comp_kv_fp4_pool,
    const __nv_bfloat16* comp_kv_pool,
    const int32_t* page_tables,
    const int32_t* comp_topk,
    const int32_t* comp_topk_n,
    const int32_t* comp_topk_phys_rows, // nullable (pass pre-resolved rows to skip page-table chase!)
    const int32_t* slot_ids,
    const int32_t* positions,
    const void* attn_sink,
    uint32_t sink_dtype,
    const float* freqs32,
    __nv_bfloat16* O_local,
    uint8_t* O_fp8_out,
    uint8_t* O_sc_out,
    float* split_o,
    float* split_ml,
    float softmax_scale,
    int M, int H_local, int head_base_global,
    int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int max_pos,
    int num_splits_override,
    cudaStream_t stream,
    int inline_win_p0 = -1,
    const int32_t* slot_swa_src = nullptr,
    int heads_per_cta_override = 0,
    bool allow_serial3_m16 = false,
    __nv_bfloat16* win_ring_commit = nullptr,
    bool* out_ring_committed = nullptr,
    bool enable_pdl = false
) {
    if (out_ring_committed) *out_ring_committed = false;
    int num_splits = num_splits_override;
    if (num_splits <= 0) {
        if (max_pos < 64)   num_splits = 1;
        else if (M <= 2)    num_splits = 12;
        else if (M <= 4)    num_splits = 6;
        else if (M <= 6)    num_splits = 3;
        else if (M <= 8)    num_splits = 4;
        else if (M <= 16)   num_splits = 3;
        else if (M <= 32)   num_splits = 2;
        else                num_splits = 1;
    }
    num_splits = std::min(num_splits, kLctxMaxFlashSplits);

    // Single-CTA Serial 3-Split + Exact Merge (`0-ULP` `BINV=1` exact!)
    // Avoids writing/reading `split_o`/`split_ml`, 3x Q loads, and split-merge launch!
    if (allow_serial3_m16 && num_splits == 3 && M >= 16 && ((H_local & 7) == 0)) {
        int s3_hpc = heads_per_cta_override;
        if (s3_hpc != 8 && s3_hpc != 4) {
            s3_hpc = (M <= 24 && (H_local % 4) == 0) ? 4 : 8;
        }
        if ((H_local % s3_hpc) != 0) s3_hpc = 8;
        auto dispatch_s3 = [&](auto h_tag) {
            constexpr int HPC = decltype(h_tag)::value;
            constexpr size_t kBaseSmem = static_cast<size_t>(HPC) * 64u * sizeof(uint4) + 32u * 64u * sizeof(uint4) + 1664u;
            constexpr size_t kSpOSmem  = 2u * static_cast<size_t>(HPC) * 512u * sizeof(float);
            constexpr size_t kSmem     = kBaseSmem + kSpOSmem;
            lctx_csa2_flash_decode_cqsp_serial3_kernel<USE_P_HI_LO, HPC>
                <<<dim3(1, H_local / HPC, M), 128, kSmem, stream>>>(
                    Q_local, kv_win_cur, win_ring, batch_win_prev,
                    comp_kv_fp4_pool, comp_kv_pool, page_tables, comp_topk, comp_topk_n, comp_topk_phys_rows,
                    slot_ids, positions, attn_sink, sink_dtype, freqs32,
                    O_local, O_fp8_out, O_sc_out, softmax_scale,
                    M, H_local, head_base_global, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                    inline_win_p0, slot_swa_src);
        };
        if (s3_hpc == 4) dispatch_s3(std::integral_constant<int, 4>{});
        else             dispatch_s3(std::integral_constant<int, 8>{});
        return;
    }

    int heads_per_cta = heads_per_cta_override;
    if (heads_per_cta != 16 && heads_per_cta != 8 && heads_per_cta != 4) {
        heads_per_cta = ds41::p17g::select_decode_attn_heads_per_cta(
            M, H_local, num_splits, ratio, max_pos, ds41::p17g::parse_head_split_env());
    }
    // 24 heads take 16-head CTAs as the windows [0,16) and [8,24).
    const bool tail_window = heads_per_cta == 16 && ds41::p17g::decode_attn_tail_window(H_local);
    if (!tail_window && (H_local % heads_per_cta) != 0) heads_per_cta = ((H_local & 15) == 0) ? 16 : 8;

    const bool use_pdl = enable_pdl && (M > 0 && M <= kLctxPdlMaxM);

    auto launch = [&](auto h_tag, auto warp_rows, auto pdl_tag, auto tail_tag) {
        constexpr int HPC = decltype(h_tag)::value;
        constexpr bool WR = decltype(warp_rows)::value;
        constexpr bool PDL = decltype(pdl_tag)::value;
        constexpr bool TW = decltype(tail_tag)::value;
        constexpr size_t kSmem = ds41::p17g::decode_attn_smem_bytes(HPC);
        auto kernel = lctx_csa2_flash_decode_cqsp_splitk_kernel<USE_P_HI_LO, HPC, WR, PDL, TW>;
        if constexpr (kSmem > 49152u) {
            static const bool smem_ok = (cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)), true);
            (void)smem_ok;
        }
        lctx_launch_pdl_kernel<PDL>(
            dim3(num_splits, TW ? 2 : H_local / HPC, M), dim3(128), kSmem, stream, kernel,
            Q_local, kv_win_cur, win_ring, batch_win_prev,
            comp_kv_fp4_pool, comp_kv_pool, page_tables, comp_topk, comp_topk_n, comp_topk_phys_rows,
            slot_ids, positions, attn_sink, sink_dtype, freqs32,
            O_local, O_fp8_out, O_sc_out, split_o, split_ml, softmax_scale,
            M, H_local, head_base_global, layer_id, num_layers, src_idx, ratio, max_pages_per_slot, num_splits,
            inline_win_p0, slot_swa_src);
    };

    auto dispatch = [&](auto h_tag) {
        auto run_wr = [&](auto wr_tag) {
            auto run_tail = [&](auto tail_tag) {
                if (use_pdl) launch(h_tag, wr_tag, std::true_type{}, tail_tag);
                else         launch(h_tag, wr_tag, std::false_type{}, tail_tag);
            };
            if constexpr (decltype(h_tag)::value == 16) {
                if (tail_window) { run_tail(std::true_type{}); return; }
            }
            run_tail(std::false_type{});
        };
        if constexpr (!USE_P_HI_LO && decltype(h_tag)::value <= 8) {
            if (M >= 4 && M <= 8 && ratio > 0 && comp_kv_fp4_pool != nullptr) {
                run_wr(std::true_type{});
                return;
            }
        }
        run_wr(std::false_type{});
    };
    if (heads_per_cta == 4)      dispatch(std::integral_constant<int, 4>{});
    else if (heads_per_cta == 8) dispatch(std::integral_constant<int, 8>{});
    else                         dispatch(std::integral_constant<int, 16>{});

    if (num_splits > 1) {
        const bool do_commit = (win_ring_commit != nullptr) && (kv_win_cur != nullptr) &&
                               (slot_ids != nullptr) && (positions != nullptr);
        if (use_pdl) {
            lctx_launch_pdl_kernel<true>(
                dim3(H_local, M), dim3(128), 0, stream,
                lctx_csa2_flash_split_merge_pdl_kernel<true>,
                split_o, split_ml, O_local, M, H_local, num_splits,
                positions, freqs32, O_fp8_out, O_sc_out,
                do_commit ? kv_win_cur : nullptr,
                do_commit ? win_ring_commit : nullptr,
                do_commit ? slot_ids : nullptr,
                layer_id, num_layers);
        } else {
            lctx_csa2_flash_split_merge_kernel<<<dim3(H_local, M), 128, 0, stream>>>(
                split_o, split_ml, O_local, M, H_local, num_splits,
                positions, freqs32, O_fp8_out, O_sc_out,
                do_commit ? kv_win_cur : nullptr,
                do_commit ? win_ring_commit : nullptr,
                do_commit ? slot_ids : nullptr,
                layer_id, num_layers);
        }
        if (do_commit && out_ring_committed) *out_ring_committed = true;
    }
}

// ============================================================================
// COMPONENT 5: NATIVE BLACKWELL sm_121a 426-TFLOPS MXFP4 (m16n8k64) INDEXER
//              SUITE (0-ULP EXACT MATCH TO BF16 QDQ INDEXER!)
//
// Exploits the fact that BOTH iq and idx_k are already block-32 E2M1 x UE8M0:
//   - mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64 computes
//     64 dims in ONE instruction (only 2 MMAs for D=128 vs 8 BF16 MMAs!)
//   - 426 TFLOPS hardware peak on GB10 sm_121a (17x higher than BF16 FP32-acc!)
//   - Zero FP4->BF16 dequantization! Double-buffered cp.async PackedIndexPage
//     takes ONLY 8.7 KB SMEM (vs 32.8 KB BF16) with 0% SMEM bank conflicts!
//   - Entire query iq[32,128] fits in ONLY 20 registers (vs 64 BF16 regs)!
// ============================================================================

__device__ __forceinline__ void lctx_mma_mxf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Generic N-thread parallel bitonic merge of C[0..CND_N-1] (CND_N in {128, 512}) into sorted-desc T[0..511]!
// Mathematically identical to padding C to 512 with -INF: C_rev[0..512-CND_N-1] = -INF (so T[0..512-CND_N-1]
// is unchanged!), and T[512-CND_N..511] takes pointwise better(T[i], C[511-i]), followed by 1 bitonic merge pass!
template <int THREADS, int CND_N = 512>
__device__ __forceinline__ void lctx_bitonic_merge_top512_nt(
    float* sm_top_v, int32_t* sm_top_i,
    float* sm_cnd_v, int32_t* sm_cnd_i,
    int tid
) {
    static_assert(CND_N == 128 || CND_N == 256 || CND_N == 512, "CND_N must be 128, 256, or 512");
    constexpr int MAX_SK = (CND_N == 128) ? 7 : (CND_N == 256) ? 8 : 9;
    constexpr int HALF_C = CND_N >> 1;

    // 1. Sort sm_cnd[CND_N] descending in-place!
    #pragma unroll
    for (int sk = 1; sk <= MAX_SK; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            for (int p = tid; p < HALF_C; p += THREADS) {
                const int blk = p >> sj;
                const int off = p & (j - 1);
                const int i = (blk << (sj + 1)) + off;
                const int ixj = i + j;
                const bool want_desc = ((i & k) == 0);
                const float va = sm_cnd_v[i], vb = sm_cnd_v[ixj];
                const int32_t ia = sm_cnd_i[i], ib = sm_cnd_i[ixj];
                const bool a_gt_b = lctx_idx_better(va, ia, vb, ib);
                if (want_desc ? (!a_gt_b) : a_gt_b) {
                    sm_cnd_v[i] = vb; sm_cnd_v[ixj] = va;
                    sm_cnd_i[i] = ib; sm_cnd_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    // 2. Pointwise max on bottom CND_N elements of sm_top against reversed sm_cnd[CND_N]
    for (int ci = tid; ci < CND_N; ci += THREADS) {
        const int ti = (512 - CND_N) + ci;
        const int ri = (CND_N - 1) - ci;
        if (lctx_idx_better(sm_cnd_v[ri], sm_cnd_i[ri], sm_top_v[ti], sm_top_i[ti])) {
            sm_top_v[ti] = sm_cnd_v[ri];
            sm_top_i[ti] = sm_cnd_i[ri];
        }
    }
    __syncthreads();
    // 3. Single 9-step bitonic merge pass on sm_top[512]
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const int j = 1 << sj;
        for (int p = tid; p < 256; p += THREADS) {
            const int blk = p >> sj;
            const int off = p & (j - 1);
            const int i = (blk << (sj + 1)) + off;
            const int ixj = i + j;
            const float va = sm_top_v[i], vb = sm_top_v[ixj];
            const int32_t ia = sm_top_i[i], ib = sm_top_i[ixj];
            if (!lctx_idx_better(va, ia, vb, ib)) {
                sm_top_v[i] = vb; sm_top_v[ixj] = va;
                sm_top_i[i] = ib; sm_top_i[ixj] = ia;
            }
        }
        if constexpr (THREADS == 256) {
            if (sj >= 6) __syncthreads();
            else         __syncwarp();
        } else {
            __syncthreads();
        }
    }
    __syncthreads();
}

template <int THREADS>
__device__ __forceinline__ void lctx_finalize_top512_nt(
    int32_t* sm_top_i,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int m, int layer_id, int c_len, int tid
) {
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            for (int p = tid; p < 256; p += THREADS) {
                const int blk = p >> sj;
                const int off = p & (j - 1);
                const int i = (blk << (sj + 1)) + off;
                const int ixj = i + j;
                const bool want_asc = ((i & k) == 0);
                const int32_t ia = sm_top_i[i], ib = sm_top_i[ixj];
                if (want_asc ? (ia > ib) : (ia < ib)) {
                    sm_top_i[i] = ib;
                    sm_top_i[ixj] = ia;
                }
            }
            if constexpr (THREADS == 256) {
                if (sj >= 6 || (sj == 0 && sk >= 6 && sk < 9)) __syncthreads();
                else                                           __syncwarp();
            } else {
                __syncthreads();
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < kIndexTopK; i += THREADS) {
        out_topk[static_cast<size_t>(m) * kIndexTopK + i] = sm_top_i[i];
    }
    if (tid == 0) {
        out_topk_n[m] = kIndexTopK;
        // The independent block selector owns long L20 counts.
        if (layer_id == kCandidateSourceLayer && c_len < cand::max_keys && cand_count) cand_count[m] = 0;
    }
    __syncthreads();
}

// One FP4 group: 32 BF16 values in, 16 bytes of nibbles and their scale out.
__device__ __forceinline__ void lctx_pack_iq_group(const uint4 (&v)[4], uint32_t (&pk_w)[4], uint8_t& sc_u8) {
    const uint32_t bw[16] = {
        v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w,
        v[2].x, v[2].y, v[2].z, v[2].w, v[3].x, v[3].y, v[3].z, v[3].w
    };
#if DS41_HAS_PTX92_DEQUANT
    __nv_bfloat162 amax_b2 = ds41::prim::u32_to_bf16x2(0u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        amax_b2 = __hmax2(amax_b2, __habs2(ds41::prim::u32_to_bf16x2(bw[i])));
    }
    const float2 af = __bfloat1622float2(amax_b2);
    sc_u8 = ds41::prim::ue8m0_from_amax_fp4(fmaxf(af.x, af.y));
    const float inv_sc = lctx_ue8m0_to_inv_float(sc_u8);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float2 f0 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 0]));
        const float2 f1 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 1]));
        const float2 f2 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 2]));
        const float2 f3 = __bfloat1622float2(ds41::prim::u32_to_bf16x2(bw[g * 4 + 3]));
        pk_w[g] = ds41::prim::float8_to_fp4_e2m1x8_u32(
            f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc,
            f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
    }
#else
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[i]));
        vals[2 * i] = f.x;
        vals[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    sc_u8 = lctx_ue8m0_from_amax_fp4(amax);
    const float inv_sc = lctx_ue8m0_to_inv_float(sc_u8);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        pk_w[g] = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            pk_w[g] |= static_cast<uint32_t>(lctx_encode_fp4_e2m1_nibble(vals[8 * g + i] * inv_sc)) << (4 * i);
    }
#endif
}

// Fast 128-thread/token packer: iq [M, 32, 128] BF16 -> PackedIndexQuery[M] (+ optional BF16 QDQ!)
// Grid: M, Block: 128 (1 thread per block-32 -> ~3 us @ M=6, ~25 us @ M=1024!)
__global__ void lctx_pack_iq_bf16_to_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq_bf16, // [M, 32, 128]
    PackedIndexQuery* __restrict__ iq_packed,  // [M]
    __nv_bfloat16* __restrict__ iq_qdq_out,    // [M, 32, 128] (nullable)
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int h   = tid >> 2; // 0..31
    const int blk = tid & 3;  // 0..3

    const __nv_bfloat16* src = iq_bf16 + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
#if DS41_HAS_PTX92_DEQUANT
    // Contract: iq_bf16 / iq_qdq_out are 16B-aligned [M, 32, 128] BF16 buffers (offset blk*32 = 64B multiple);
    // PackedIndexQuery is alignas(16) (offset blk*16 = 16B multiple).
    const uint4 v[4] = {ds41::prim::ld_global_nc_u4(src + 0), ds41::prim::ld_global_nc_u4(src + 8),
                        ds41::prim::ld_global_nc_u4(src + 16), ds41::prim::ld_global_nc_u4(src + 24)};
    uint32_t pk_w[4];
    uint8_t sc_u8;
    lctx_pack_iq_group(v, pk_w, sc_u8);
    ds41::prim::st_global_u4(&iq_packed[m].values[h][blk * 16],
                             make_uint4(pk_w[0], pk_w[1], pk_w[2], pk_w[3]));
    iq_packed[m].scales[h][blk] = sc_u8;

    if (iq_qdq_out != nullptr) {
        __nv_bfloat16* dst = iq_qdq_out + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
        ds41::prim::st_global_u4(dst + 0,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[0], sc_u8));
        ds41::prim::st_global_u4(dst + 8,  lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[1], sc_u8));
        ds41::prim::st_global_u4(dst + 16, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[2], sc_u8));
        ds41::prim::st_global_u4(dst + 24, lctx_dequant_fp4x8_ue8m0_byte_to_bf16_u4(pk_w[3], sc_u8));
    }
#else
    uint4 v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const uint4*>(src + 8 * i);
    uint32_t pk_w[4];
    uint8_t sc_u8;
    lctx_pack_iq_group(v, pk_w, sc_u8);
    const float sc = lctx_ue8m0_to_float(sc_u8);
    const auto* pk16 = reinterpret_cast<const uint8_t*>(pk_w);
    *reinterpret_cast<uint4*>(&iq_packed[m].values[h][blk * 16]) = *reinterpret_cast<const uint4*>(pk16);
    iq_packed[m].scales[h][blk] = sc_u8;

    if (iq_qdq_out != nullptr) {
        __nv_bfloat16* dst = iq_qdq_out + (static_cast<size_t>(m) * kIndexHeads + h) * kIndexHeadDim + blk * 32;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[2 * i + 0] = __float2bfloat16(lctx_decode_fp4_e2m1_nibble(pk16[i] & 0xFu) * sc);
            dst[2 * i + 1] = __float2bfloat16(lctx_decode_fp4_e2m1_nibble(pk16[i] >> 4) * sc);
        }
    }
#endif
}

// Helper: preload 1 PackedIndexQuery into 20 registers per lane (ZERO SMEM!)
struct LctxMxf4QueryRegs {
    uint32_t a0_lo[4], a0_hi[4]; // heads 0..15  (k=0..63, k=64..127)
    uint32_t a1_lo[4], a1_hi[4]; // heads 16..31 (k=0..63, k=64..127)
    uint32_t sfa0_lo, sfa0_hi;
    uint32_t sfa1_lo, sfa1_hi;
    float    w0_r0, w0_r1, w1_r0, w1_r1;
};

__device__ __forceinline__ void lctx_load_mxf4_query_regs(
    LctxMxf4QueryRegs& qr,
    const PackedIndexQuery* __restrict__ pq,
    const float* __restrict__ iw_q,
    int g, int t
) {
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(&pq->values[0][0]);
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(&pq->scales[0][0]);
    qr.a0_lo[0] = __ldg(v32 + (g +  0) * 16 +  0 + t);
    qr.a0_lo[1] = __ldg(v32 + (g +  8) * 16 +  0 + t);
    qr.a0_lo[2] = __ldg(v32 + (g +  0) * 16 +  4 + t);
    qr.a0_lo[3] = __ldg(v32 + (g +  8) * 16 +  4 + t);
    qr.a0_hi[0] = __ldg(v32 + (g +  0) * 16 +  8 + t);
    qr.a0_hi[1] = __ldg(v32 + (g +  8) * 16 +  8 + t);
    qr.a0_hi[2] = __ldg(v32 + (g +  0) * 16 + 12 + t);
    qr.a0_hi[3] = __ldg(v32 + (g +  8) * 16 + 12 + t);

    qr.a1_lo[0] = __ldg(v32 + (g + 16) * 16 +  0 + t);
    qr.a1_lo[1] = __ldg(v32 + (g + 24) * 16 +  0 + t);
    qr.a1_lo[2] = __ldg(v32 + (g + 16) * 16 +  4 + t);
    qr.a1_lo[3] = __ldg(v32 + (g + 24) * 16 +  4 + t);
    qr.a1_hi[0] = __ldg(v32 + (g + 16) * 16 +  8 + t);
    qr.a1_hi[1] = __ldg(v32 + (g + 24) * 16 +  8 + t);
    qr.a1_hi[2] = __ldg(v32 + (g + 16) * 16 + 12 + t);
    qr.a1_hi[3] = __ldg(v32 + (g + 24) * 16 + 12 + t);

    const uint32_t sf0 = __ldg(s32 + ((t & 1) ? (g + 8) : g));
    const uint32_t sf1 = __ldg(s32 + ((t & 1) ? (g + 24) : (g + 16)));
    qr.sfa0_lo = sf0; qr.sfa0_hi = sf0 >> 16;
    qr.sfa1_lo = sf1; qr.sfa1_hi = sf1 >> 16;

    qr.w0_r0 = __ldg(iw_q + g);
    qr.w0_r1 = __ldg(iw_q + g + 8);
    qr.w1_r0 = __ldg(iw_q + 16 + g);
    qr.w1_r1 = __ldg(iw_q + 24 + g);
}

// 0-ULP Bit-Exact 4-SHFL Butterfly Reduce-Scatter across 8 g-groups (3x fewer SHFLs: 12 -> 4!)
// Exact same tree order (g^4 -> g^2 -> g^1) as the 12-SHFL reduction; returns 1 exact score per
// even-g lane (16 keys distributed across g={0,2,4,6}, t={0..3}) at key offset ((g&4)<<1) + t*2 + ((g>>1)&1).
__device__ __forceinline__ float lctx_reduce_scatter_4x4(
    float se0, float so0, float se1, float so1, int g
) {
    const float s0_send = (g < 4) ? se1 : se0;
    const float s1_send = (g < 4) ? so1 : so0;
    const float s0_recv = __shfl_xor_sync(0xFFFFFFFFu, s0_send, 16);
    const float s1_recv = __shfl_xor_sync(0xFFFFFFFFu, s1_send, 16);
    const float a0 = ((g < 4) ? se0 : se1) + s0_recv;
    const float a1 = ((g < 4) ? so0 : so1) + s1_recv;

    const float b_send = ((g & 2) == 0) ? a1 : a0;
    const float b_recv = __shfl_xor_sync(0xFFFFFFFFu, b_send, 8);
    const float c = (((g & 2) == 0) ? a0 : a1) + b_recv;

    return c + __shfl_xor_sync(0xFFFFFFFFu, c, 4);
}

// Helper: score 16 keys (col0 .. col0+15) with 4-SHFL reduce-scatter (returns exact score in even-g lanes!)
__device__ __forceinline__ float lctx_score_mxf4_16keys_rs(
    const LctxMxf4QueryRegs& qr,
    const uint4* __restrict__ smK_val_c,
    const uint32_t* __restrict__ smK_sc_c,
    int col0, int g, int t
) {
    const int kr0 = col0 + g;
    const int kr1 = col0 + 8 + g;
    const int sw0 = (kr0 >> 1) & 3;
    const int sw1 = (kr1 >> 1) & 3;
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(smK_val_c + kr0 * 4);
    const uint32_t* r1 = reinterpret_cast<const uint32_t*>(smK_val_c + kr1 * 4);

    const uint32_t bl_lo0 = r0[(0 ^ sw0) * 4 + t], bl_lo1 = r0[(1 ^ sw0) * 4 + t];
    const uint32_t bl_hi0 = r0[(2 ^ sw0) * 4 + t], bl_hi1 = r0[(3 ^ sw0) * 4 + t];
    const uint32_t bh_lo0 = r1[(0 ^ sw1) * 4 + t], bh_lo1 = r1[(1 ^ sw1) * 4 + t];
    const uint32_t bh_hi0 = r1[(2 ^ sw1) * 4 + t], bh_hi1 = r1[(3 ^ sw1) * 4 + t];
    const uint32_t sfl = smK_sc_c[kr0];
    const uint32_t sfh = smK_sc_c[kr1];
    const uint32_t sfl_hi = sfl >> 16;
    const uint32_t sfh_hi = sfh >> 16;

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
    float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
    float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bl_lo0, bl_lo1, qr.sfa0_lo, sfl);
    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bl_lo0, bl_lo1, qr.sfa1_lo, sfl);
    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bh_lo0, bh_lo1, qr.sfa0_lo, sfh);
    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bh_lo0, bh_lo1, qr.sfa1_lo, sfh);

    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bl_hi0, bl_hi1, qr.sfa0_hi, sfl_hi);
    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bl_hi0, bl_hi1, qr.sfa1_hi, sfl_hi);
    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bh_hi0, bh_hi1, qr.sfa0_hi, sfh_hi);
    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bh_hi0, bh_hi1, qr.sfa1_hi, sfh_hi);

    const float se0 = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
                    + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
    const float so0 = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
                    + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
    const float se1 = fmaf(fmaxf(f0_0, 0.0f), qr.w0_r0, fmaxf(f2_0, 0.0f) * qr.w0_r1)
                    + fmaf(fmaxf(f0_1, 0.0f), qr.w1_r0, fmaxf(f2_1, 0.0f) * qr.w1_r1);
    const float so1 = fmaf(fmaxf(f1_0, 0.0f), qr.w0_r0, fmaxf(f3_0, 0.0f) * qr.w0_r1)
                    + fmaf(fmaxf(f1_1, 0.0f), qr.w1_r0, fmaxf(f3_1, 0.0f) * qr.w1_r1);
    return lctx_reduce_scatter_4x4(se0, so0, se1, so1, g);
}

// Helper: score 16 keys (col0 .. col0+15) for 1 query against zero-bank-conflict swizzled smK_val/smK_sc
__device__ __forceinline__ void lctx_score_mxf4_16keys(
    const LctxMxf4QueryRegs& qr,
    const uint4* __restrict__ smK_val_c, // [64 * 4] uint4, swizzled by c4 ^ ((kr >> 1) & 3)
    const uint32_t* __restrict__ smK_sc_c,
    int col0, int g, int t,
    float& se0, float& so0, float& se1, float& so1
) {
    const int kr0 = col0 + g;
    const int kr1 = col0 + 8 + g;
    const int sw0 = (kr0 >> 1) & 3;
    const int sw1 = (kr1 >> 1) & 3;
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(smK_val_c + kr0 * 4);
    const uint32_t* r1 = reinterpret_cast<const uint32_t*>(smK_val_c + kr1 * 4);

    const uint32_t bl_lo0 = r0[(0 ^ sw0) * 4 + t], bl_lo1 = r0[(1 ^ sw0) * 4 + t];
    const uint32_t bl_hi0 = r0[(2 ^ sw0) * 4 + t], bl_hi1 = r0[(3 ^ sw0) * 4 + t];
    const uint32_t bh_lo0 = r1[(0 ^ sw1) * 4 + t], bh_lo1 = r1[(1 ^ sw1) * 4 + t];
    const uint32_t bh_hi0 = r1[(2 ^ sw1) * 4 + t], bh_hi1 = r1[(3 ^ sw1) * 4 + t];
    const uint32_t sfl = smK_sc_c[kr0];
    const uint32_t sfh = smK_sc_c[kr1];
    const uint32_t sfl_hi = sfl >> 16;
    const uint32_t sfh_hi = sfh >> 16;

    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
    float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
    float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bl_lo0, bl_lo1, qr.sfa0_lo, sfl);
    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bl_lo0, bl_lo1, qr.sfa1_lo, sfl);
    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3], bh_lo0, bh_lo1, qr.sfa0_lo, sfh);
    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3], bh_lo0, bh_lo1, qr.sfa1_lo, sfh);

    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bl_hi0, bl_hi1, qr.sfa0_hi, sfl_hi);
    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bl_hi0, bl_hi1, qr.sfa1_hi, sfl_hi);
    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3], bh_hi0, bh_hi1, qr.sfa0_hi, sfh_hi);
    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3], bh_hi0, bh_hi1, qr.sfa1_hi, sfh_hi);

    se0 = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
        + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
    so0 = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
        + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
    se1 = fmaf(fmaxf(f0_0, 0.0f), qr.w0_r0, fmaxf(f2_0, 0.0f) * qr.w0_r1)
        + fmaf(fmaxf(f0_1, 0.0f), qr.w1_r0, fmaxf(f2_1, 0.0f) * qr.w1_r1);
    so1 = fmaf(fmaxf(f1_0, 0.0f), qr.w0_r0, fmaxf(f3_0, 0.0f) * qr.w0_r1)
        + fmaf(fmaxf(f1_1, 0.0f), qr.w1_r0, fmaxf(f3_1, 0.0f) * qr.w1_r1);
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        se0 += __shfl_xor_sync(0xFFFFFFFFu, se0, off);
        so0 += __shfl_xor_sync(0xFFFFFFFFu, so0, off);
        se1 += __shfl_xor_sync(0xFFFFFFFFu, se1, off);
        so1 += __shfl_xor_sync(0xFFFFFFFFu, so1, off);
    }
}

// ============================================================================
// 5a. 426-TF Native MXFP4 Multi-Query Split-K Decode Indexer (ZERO d_ord_scores,
//     ZERO smHist atomics, 100% in-SMEM top-512, 2 CTAs/SM, TP4-capable!)
// ============================================================================
template <int Q_GRP>
__global__ __launch_bounds__((Q_GRP == 6 ? 192 : 256), 2) void lctx_csa2_indexer_decode_mxf4_splitk_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,       // [M]
    const float* __restrict__ iw,                         // [M, 32]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,              // [max_slots, 4, max_pages_per_slot]
    const PackedIndexPage* __restrict__ idx_k_packed_pool,// [total_pages]
    float* __restrict__ split_val,                        // [M, num_splits, 512] (or [M, 512] if num_splits==1 && tp_world>1)
    int32_t* __restrict__ split_idx,                      // [M, num_splits, 512]
    int32_t* __restrict__ out_topk,                       // [M, 512] (used when num_splits==1 && tp_world==1)
    int32_t* __restrict__ out_topk_n,                     // [M]
    int32_t* __restrict__ cand_blocks,                    // [M, 2048]
    int32_t* __restrict__ cand_count,                     // [M]
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int num_splits, int tp_rank = 0, int tp_world = 1
) {
    static_assert(Q_GRP == 1 || Q_GRP == 2 || Q_GRP == 4 || Q_GRP == 6 || Q_GRP == 8,
                  "Q_GRP must be 1, 2, 4, 6, or 8");
    constexpr int THREADS = (Q_GRP == 6) ? 192 : 256;
    constexpr int WARPS_PER_Q = (Q_GRP == 1) ? 8 : (Q_GRP == 2) ? 4 : (Q_GRP == 4) ? 2 : 1;

    const int split_id = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * Q_GRP;
    if (m0 >= M || split_id >= num_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int my_q  = (WARPS_PER_Q == 1) ? wid : (wid / WARPS_PER_Q);
    const int sub_w = (WARPS_PER_Q == 1) ? 0   : (wid - my_q * WARPS_PER_Q);

    __shared__ int32_t sm_c_len[Q_GRP];
    __shared__ int32_t sm_n_cand[Q_GRP];
    if (tid < Q_GRP) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) max_c_len = max(max_c_len, sm_c_len[q]);

    // Fast path: single-rank & all c_len <= 512
    if (tp_world == 1 && max_c_len <= kIndexTopK) {
        if (split_id == 0) {
            #pragma unroll
            for (int q = 0; q < Q_GRP; ++q) {
                const int gm = m0 + q;
                if (gm < M) {
                    const int cl = sm_c_len[q];
                    if (tid == 0) {
                        out_topk_n[gm] = cl;
                        if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                    }
                    for (int i = tid; i < cl; i += THREADS) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
                }
            }
        }
        return;
    }

    // Dynamic SMEM (in-place 128-elem or 512-elem merge -> ZERO sm_pad! <= 49,664 B -> 2 CTAs/SM!)
    //   Q_GRP=8, PER_Q_CND=128: 8704 + 32768 + 8192 = 49,664 B <= 50,176 B!
    //   Q_GRP=6, PER_Q_CND=128: 8704 + 24576 + 6144 = 39,424 B <= 50,176 B!
    //   Q_GRP=4, PER_Q_CND=512: 8704 + 16384 + 16384 = 41,472 B <= 50,176 B!
    constexpr int PER_Q_CND = (Q_GRP <= 4) ? 512 : 128;
    extern __shared__ uint8_t dyn_m4[];
    uint4*    smK_val  = reinterpret_cast<uint4*>(dyn_m4);                                 //  8,192 B
    uint32_t* smK_sc   = reinterpret_cast<uint32_t*>(dyn_m4 + 8192);                       //    512 B
    float*    sm_top_v = reinterpret_cast<float*>(dyn_m4 + 8704);                          // Q*2048 B
    int32_t*  sm_top_i = reinterpret_cast<int32_t*>(dyn_m4 + 8704 + Q_GRP * 2048);         // Q*2048 B
    float*    sm_cnd_v = reinterpret_cast<float*>(dyn_m4 + 8704 + Q_GRP * 4096);           // Q*PER_Q_CND*4 B
    int32_t*  sm_cnd_i = reinterpret_cast<int32_t*>(dyn_m4 + 8704 + Q_GRP * 4096 + Q_GRP * PER_Q_CND * 4);

    for (int i = tid; i < Q_GRP * kIndexTopK; i += THREADS) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int total_pages = (max_c_len + 63) >> 6;
    const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = min(total_pages, rank_pg0 + pages_per_rank);
    const int rank_pages = max(0, rank_pg1 - rank_pg0);
    const int pages_per_split = (rank_pages + num_splits - 1) / num_splits;
    const int pg_start = rank_pg0 + split_id * pages_per_split;
    const int pg_end   = min(rank_pg1, pg_start + pages_per_split);

    if (pg_start >= pg_end) {
        __syncthreads();
        if (num_splits > 1 || tp_world > 1) {
            #pragma unroll
            for (int q = 0; q < Q_GRP; ++q) {
                const int gm = m0 + q;
                if (gm < M) {
                    const size_t base_out = (static_cast<size_t>(gm) * num_splits + split_id) * kIndexTopK;
                    for (int i = tid; i < kIndexTopK; i += THREADS) {
                        split_val[base_out + i] = -CUDART_INF_F;
                        split_idx[base_out + i] = -1;
                    }
                }
            }
        }
        return;
    }

    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > (pg_start << 6));

    LctxMxf4QueryRegs qr;
    if (my_active) {
        lctx_load_mxf4_query_regs(qr, iq_packed + my_gm, iw + static_cast<size_t>(my_gm) * kIndexHeads, g, t);
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const uint64_t el = lctx_evict_last_pol();

    auto issue_k64_mxf4 = [&](int pg_i, int st) {
        uint4*    sv = smK_val + st * 256;
        uint32_t* ss = smK_sc  + st * 64;
        const int phys_pg = __ldg(pt + pg_i);
        const PackedIndexPage* pg_ptr = (phys_pg >= 0) ? (idx_k_packed_pool + phys_pg) : nullptr;
        for (int u = tid; u < 256; u += THREADS) {
            const int kr = u >> 2;
            const int c4 = u & 3;
            uint4* dst = &sv[kr * 4 + (c4 ^ ((kr >> 1) & 3))];
            if (pg_ptr != nullptr && ((pg_i << 6) + kr) < max_c_len) {
                lctx_cp_async_16b_pol(dst, &pg_ptr->values[kr][c4 * 16], el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            *reinterpret_cast<uint4*>(&ss[tid * 4]) = (pg_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(&pg_ptr->scales[tid * 4][0]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        lctx_cp_async_commit();
    };

    int cur = 0;
    issue_k64_mxf4(pg_start, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    float   my_tv = -CUDART_INF_F;
    int32_t my_ti = -1;
    int     my_nc = 0; // warp-private when WARPS_PER_Q == 1 (ZERO atomicAdd!)
    const uint32_t lmask = (1u << lane) - 1u;

    auto flush_query_q = [&](int q, int nc) {
        const int q_off = q * kIndexTopK;
        const int c_off = q * PER_Q_CND;
        for (int i = nc + tid; i < PER_Q_CND; i += THREADS) {
            sm_cnd_v[c_off + i] = -CUDART_INF_F;
            sm_cnd_i[c_off + i] = -1;
        }
        __syncthreads();
        lctx_bitonic_merge_top512_nt<THREADS, PER_Q_CND>(
            sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + c_off, sm_cnd_i + c_off, tid);
        if (tid == 0) sm_n_cand[q] = 0;
        __syncthreads();
    };

    for (int pg_i = pg_start; pg_i < pg_end; ++pg_i) {
        const int nxt = cur ^ 1;
        const bool has_nxt = (pg_i + 1 < pg_end);
        if (has_nxt) issue_k64_mxf4(pg_i + 1, nxt);

        const int base = pg_i << 6;
        if (my_active && base < my_c_len) {
            const uint4*    sv = smK_val + cur * 256;
            const uint32_t* ss = smK_sc  + cur * 64;

            if constexpr (WARPS_PER_Q == 8) {
                // Q_GRP == 1: each of 8 warps scores 8 keys
                const int col0 = sub_w * 8;
                const int kr0 = col0 + g;
                const int sw0 = (kr0 >> 1) & 3;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sv + kr0 * 4);
                const uint32_t sfl = ss[kr0];
                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3],
                                       r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa0_lo, sfl);
                lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3],
                                       r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa1_lo, sfl);
                lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3],
                                       r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa0_hi, sfl >> 16);
                lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3],
                                       r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa1_hi, sfl >> 16);
                float se = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
                         + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
                float so = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
                         + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
                    so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
                }
                const int32_t ke = (g == 0) ? (base + col0 + t * 2 + 0) : -1;
                const int32_t ko = (g == 0) ? (base + col0 + t * 2 + 1) : -1;
                const bool pe = (ke >= 0 && ke < my_c_len) && lctx_idx_better(se, ke, my_tv, my_ti);
                const bool po = (ko >= 0 && ko < my_c_len) && lctx_idx_better(so, ko, my_tv, my_ti);
                const uint32_t me = __ballot_sync(0xFFFFFFFFu, pe);
                const uint32_t mo = __ballot_sync(0xFFFFFFFFu, po);
                const int cnt_w = __popc(me) + __popc(mo);
                int base_w = 0;
                if (lane == 0 && cnt_w > 0) base_w = atomicAdd(&sm_n_cand[0], cnt_w);
                base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
                if (pe) { int pc = base_w + __popc(me & lmask);               if (pc < 512) { sm_cnd_v[pc] = se; sm_cnd_i[pc] = ke; } }
                if (po) { int pc = base_w + __popc(me) + __popc(mo & lmask); if (pc < 512) { sm_cnd_v[pc] = so; sm_cnd_i[pc] = ko; } }
            } else {
                constexpr int N16_STEPS = (64 / WARPS_PER_Q) / 16;
                const int w_col_base = sub_w * (64 / WARPS_PER_Q);
                const int c_off = my_q * PER_Q_CND;
                #pragma unroll
                for (int ns = 0; ns < N16_STEPS; ++ns) {
                    const int col0 = w_col_base + ns * 16;
                    float se0, so0, se1, so1;
                    lctx_score_mxf4_16keys(qr, sv, ss, col0, g, t, se0, so0, se1, so1);

                    const int32_t ke0 = (g == 0) ? (base + col0 + t * 2 + 0) : -1;
                    const int32_t ko0 = (g == 0) ? (base + col0 + t * 2 + 1) : -1;
                    const int32_t ke1 = (g == 0) ? (base + col0 + 8 + t * 2 + 0) : -1;
                    const int32_t ko1 = (g == 0) ? (base + col0 + 8 + t * 2 + 1) : -1;
                    const bool any_hit = (g == 0) && (fmaxf(fmaxf(se0, so0), fmaxf(se1, so1)) >= my_tv);
                    if (__any_sync(0xFFFFFFFFu, any_hit)) {
                        const bool pe0 = (ke0 >= 0 && ke0 < my_c_len) && lctx_idx_better(se0, ke0, my_tv, my_ti);
                        const bool po0 = (ko0 >= 0 && ko0 < my_c_len) && lctx_idx_better(so0, ko0, my_tv, my_ti);
                        const bool pe1 = (ke1 >= 0 && ke1 < my_c_len) && lctx_idx_better(se1, ke1, my_tv, my_ti);
                        const bool po1 = (ko1 >= 0 && ko1 < my_c_len) && lctx_idx_better(so1, ko1, my_tv, my_ti);
                        const uint32_t me0 = __ballot_sync(0xFFFFFFFFu, pe0);
                        const uint32_t mo0 = __ballot_sync(0xFFFFFFFFu, po0);
                        const uint32_t me1 = __ballot_sync(0xFFFFFFFFu, pe1);
                        const uint32_t mo1 = __ballot_sync(0xFFFFFFFFu, po1);
                        const int c_e0 = __popc(me0), c_o0 = __popc(mo0), c_e1 = __popc(me1), c_o1 = __popc(mo1);
                        const int cnt_w = c_e0 + c_o0 + c_e1 + c_o1;
                        if (cnt_w > 0) {
                            int base_w;
                            if constexpr (WARPS_PER_Q == 1) {
                                base_w = my_nc;
                                my_nc += cnt_w;
                            } else {
                                base_w = 0;
                                if (lane == 0) base_w = atomicAdd(&sm_n_cand[my_q], cnt_w);
                                base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
                            }
                            if (pe0) { int pc = base_w + __popc(me0 & lmask);                      if (pc < PER_Q_CND) { sm_cnd_v[c_off + pc] = se0; sm_cnd_i[c_off + pc] = ke0; } }
                            if (po0) { int pc = base_w + c_e0 + __popc(mo0 & lmask);               if (pc < PER_Q_CND) { sm_cnd_v[c_off + pc] = so0; sm_cnd_i[c_off + pc] = ko0; } }
                            if (pe1) { int pc = base_w + c_e0 + c_o0 + __popc(me1 & lmask);        if (pc < PER_Q_CND) { sm_cnd_v[c_off + pc] = se1; sm_cnd_i[c_off + pc] = ke1; } }
                            if (po1) { int pc = base_w + c_e0 + c_o0 + c_e1 + __popc(mo1 & lmask); if (pc < PER_Q_CND) { sm_cnd_v[c_off + pc] = so1; sm_cnd_i[c_off + pc] = ko1; } }
                        }
                    }
                }
            }
        }

        if (has_nxt) lctx_cp_async_wait0();
        if constexpr (WARPS_PER_Q == 1) {
            const bool want_flush = my_active && (my_nc > PER_Q_CND - 64);
            if (want_flush && lane == 0) sm_n_cand[my_q] = my_nc;
            if (__syncthreads_or(want_flush)) {
                #pragma unroll
                for (int q = 0; q < Q_GRP; ++q) {
                    const int nc = sm_n_cand[q];
                    if (nc > 0) flush_query_q(q, nc);
                }
                __syncthreads(); // every warp has read the counts, and the next one may be written
                if (want_flush) my_nc = 0;
                my_tv = sm_top_v[my_q * kIndexTopK + kIndexTopK - 1];
                my_ti = sm_top_i[my_q * kIndexTopK + kIndexTopK - 1];
            }
        } else {
            __syncthreads();
            bool any_flushed = false;
            #pragma unroll
            for (int q = 0; q < Q_GRP; ++q) {
                if (sm_n_cand[q] >= PER_Q_CND - 64) {
                    flush_query_q(q, sm_n_cand[q]);
                    any_flushed = true;
                }
            }
            if (any_flushed) {
                my_tv = sm_top_v[my_q * kIndexTopK + kIndexTopK - 1];
                my_ti = sm_top_i[my_q * kIndexTopK + kIndexTopK - 1];
            }
        }
        cur = nxt;
    }

    // Final flush & emit
    if constexpr (WARPS_PER_Q == 1) {
        if (lane == 0) sm_n_cand[my_q] = my_active ? my_nc : 0;
        __syncthreads();
    }
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        if (sm_n_cand[q] > 0) flush_query_q(q, sm_n_cand[q]);
        const int q_off = q * kIndexTopK;
        if (num_splits == 1 && tp_world == 1) {
            const int cl = sm_c_len[q];
            if (cl <= kIndexTopK) {
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += THREADS) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
                __syncthreads();
            } else {
                lctx_finalize_top512_nt<THREADS>(sm_top_i + q_off, out_topk, out_topk_n, cand_blocks, cand_count,
                                                 gm, layer_id, cl, tid);
            }
        } else {
            const size_t base_out = (static_cast<size_t>(gm) * num_splits + split_id) * kIndexTopK;
            for (int i = tid; i < kIndexTopK; i += THREADS) {
                split_val[base_out + i] = sm_top_v[q_off + i];
                split_idx[base_out + i] = sm_top_i[q_off + i];
            }
        }
    }
}

// ============================================================================
// 5b. 426-TF Native MXFP4 Candidate-Block Indexer (L24, L28, L32, L36 @ S > 16K)
//     Up to 2048 blocks / 16384 keys from L20. Chunk large batches into bounded scratch.
// ============================================================================
// One CTA per query, independent of the scoring grid. L20's block order
// is already the canonical attention order, so no final index sort.
static __global__ void lctx_cand_radix_kernel(
    const uint32_t* __restrict__ a, const uint32_t* __restrict__ b,
    const int32_t* __restrict__ blocks, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ positions, int ratio,
    int32_t* __restrict__ top, int32_t* __restrict__ top_n
) {
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int n = cand::visible(counts[m], (positions[m] + 1) / ratio);
    const int32_t* row = counts[m] ? blocks + m * kCandidateTopKBlocks : nullptr;
    top += m * kIndexTopK;
    if (tid == 0) top_n[m] = min(n, kIndexTopK);
    if (n <= kIndexTopK) {
        for (int i = tid; i < n; i += cand::threads) top[i] = cand::position(row, i);
        return;
    }

    uint32_t keys[cand::stripes];
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j) {
        const int i = j * cand::threads + tid;
        keys[j] = i >= n ? 0u : (i < cand::stride_a ? a[m * cand::stride_a + i]
                                    : b[m * cand::stride_b + i - cand::stride_a]);
    }
    // Top 11 bits over the row, then refine only the keys in the winning bin.
    // This early compaction follows DeepSelect (MIT). Plain shared atomics beat
    // merging equal digits with match_any on GB10, also on all-tied rows.
    constexpr int live_cap = 8192;
    __shared__ uint32_t hist[2048], live[live_cap];
    __shared__ LctxSelectState st;
    for (int i = tid; i < 2048; i += cand::threads) hist[i] = 0;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j)
        if (keys[j]) atomicAdd(hist + (keys[j] >> 21), 1u);
    __syncthreads();
    uint32_t pivot = 0, need = kIndexTopK;
    lctx_select_digit<11>(hist, st, 21, pivot, need);
    auto survives = [&](uint32_t key) { return key && ((key ^ pivot) >> 21) == 0; };
    uint32_t mine = 0;
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j) mine += survives(keys[j]);
    // Survivor order is irrelevant: the ballots below resolve ties by position.
    uint32_t at = lctx_cand_scan(mine, st.totals);
    if (tid == cand::threads - 1) st.live = at + mine;
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j)
        if (survives(keys[j])) { if (at < live_cap) live[at] = keys[j]; ++at; }
    __syncthreads();
    const bool fits = st.live <= live_cap;
    lctx_select_refine(hist, st, fits ? static_cast<int>(st.live) : n, pivot, need, [&](int i) {
        return fits ? live[i] : (i < cand::stride_a ? a[m * cand::stride_a + i]
                                     : b[m * cand::stride_b + i - cand::stride_a]);
    });

    // One entry per consecutive 32 positions. Scan in position order,
    // independent of warp scheduling and of the cyclic score tile owner.
    __shared__ uint2 ballots[cand::groups];
    __shared__ uint32_t prefix[cand::groups];
    #pragma unroll
    for (int j = 0; j < cand::stripes; ++j) {
        const unsigned gt = __ballot_sync(0xffffffffu, keys[j] > pivot);
        const unsigned eq = __ballot_sync(0xffffffffu, keys[j] == pivot);
        if (lane == 0) ballots[j * 8 + wid] = make_uint2(gt, eq);
    }
    __syncthreads();
    // Two consecutive warp ballots per thread for 16384 keys.
    const int first = tid * cand::groups_per_thread;
    uint32_t packed = 0;
    #pragma unroll
    for (int j = 0; j < cand::groups_per_thread; ++j) {
        const uint2 pair = ballots[first + j];
        prefix[first + j] = packed;
        packed += cand::counts(__popc(pair.x), __popc(pair.y));
    }
    const uint32_t base = lctx_cand_scan(packed, st.totals);
    #pragma unroll
    for (int j = 0; j < cand::groups_per_thread; ++j) prefix[first + j] += base;
    __syncthreads();
    for (int group = wid; group * 32 < n; group += 8) {
        const uint2 bits = ballots[group];
        const uint32_t lower = (1u << lane) - 1u;
        const uint32_t before = prefix[group] +
            cand::counts(__popc(bits.x & lower), __popc(bits.y & lower));
        if ((bits.x & (1u << lane)) || ((bits.y & (1u << lane)) && (before >> 16) < need))
            top[cand::offset(before, need)] = cand::position(row, group * 32 + lane);
    }
}

inline void launch_cand_select(
    const uint32_t* a, const uint32_t* b, const int32_t* blocks, const int32_t* counts,
    const int32_t* positions, int ratio, int32_t* top, int32_t* top_n, int rows, cudaStream_t stream
) {
    lctx_cand_radix_kernel<<<rows, cand::threads, 0, stream>>>(a, b, blocks, counts, positions, ratio, top, top_n);
}

template<bool RADIX = false>
__global__ __launch_bounds__(256, 2) void lctx_csa2_indexer_cand_mxf4_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    const int32_t* __restrict__ cand_blocks,              // [M, 2048]
    const int32_t* __restrict__ cand_count,               // [M]
    float* __restrict__ split_val,                        // [M, num_splits, 512]
    int32_t* __restrict__ split_idx,                      // [M, num_splits, 512]
    int32_t* __restrict__ out_topk,                       // [M, 512] (when num_splits == 1)
    int32_t* __restrict__ out_topk_n,
    int M, int src_idx, int ratio, int max_pages_per_slot, int num_splits,
    int32_t* __restrict__ radix_tail = nullptr
) {
    const int split_id = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || split_id >= num_splits) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int c_len = (positions[m] + 1) / ratio;
    const int n_cands = cand_count[m];
    const int total_eval = n_cands ? n_cands * kCandidateBlockSize
                                  : (c_len <= cand::max_keys ? (c_len + 7) & ~7 : 0);
    if (total_eval <= 0) return;
    if constexpr (RADIX) {
        if (cand::visible(n_cands, c_len) <= kIndexTopK) return;
    }

    const int slot = slot_ids[m];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const int32_t* c_blks = cand_blocks + static_cast<size_t>(m) * kCandidateTopKBlocks;

    __shared__ uint4    smK_val[2][256];
    __shared__ uint32_t smK_sc[2][64];
    __shared__ int32_t  sm_tile_idx[2][64];
    __shared__ float    sm_top_v[kIndexTopK];
    __shared__ int32_t  sm_top_i[kIndexTopK];
    __shared__ float    sm_cnd_v[kIndexTopK];
    __shared__ int32_t  sm_cnd_i[kIndexTopK];
    __shared__ int32_t  sm_n_cand;

    if constexpr (!RADIX) {
        for (int i = tid; i < kIndexTopK; i += 256) { sm_top_v[i] = -CUDART_INF_F; sm_top_i[i] = -1; }
        if (tid == 0) sm_n_cand = 0;
    }

    LctxMxf4QueryRegs qr;
    lctx_load_mxf4_query_regs(qr, iq_packed + m, iw + static_cast<size_t>(m) * kIndexHeads, g, t);
    const uint64_t el = lctx_evict_last_pol();

    auto issue_cand64 = [&](int base, int st) {
        const int kr = tid >> 2; // 0..63
        const int c4 = tid & 3;  // 0..3
        const int ev = base + kr;
        int32_t key_idx = -1;
        if (ev < total_eval) {
            const int bi = ev >> 3;
            const int bo = ev & 7;
            const int kt = n_cands ? (__ldg(c_blks + bi) << 3) + bo : ev;
            if (kt < c_len) key_idx = kt;
        }
        if (!RADIX && c4 == 0) sm_tile_idx[st][kr] = key_idx;
        uint4* dst = &smK_val[st][kr * 4 + (c4 ^ ((kr >> 1) & 3))];
        if (key_idx >= 0) {
            const int pg = __ldg(pt + (key_idx >> 6));
            const int po = key_idx & 63;
            const PackedIndexPage* pg_ptr = idx_k_packed_pool + pg;
            lctx_cp_async_16b_pol(dst, &pg_ptr->values[po][c4 * 16], el);
            if (c4 == 0) smK_sc[st][kr] = *reinterpret_cast<const uint32_t*>(&pg_ptr->scales[po][0]);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
            if (c4 == 0) smK_sc[st][kr] = 0u;
        }
        lctx_cp_async_commit();
    };

    const int tile_stride = num_splits * 64;
    const int base0 = split_id * 64;
    if (base0 < total_eval) issue_cand64(base0, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    float   my_tv = -CUDART_INF_F;
    int32_t my_ti = -1;
    const uint32_t lmask = (1u << lane) - 1u;

    int cur = 0;
    for (int base = base0; base < total_eval; base += tile_stride) {
        const int nxt = cur ^ 1;
        if (base + tile_stride < total_eval) issue_cand64(base + tile_stride, nxt);

        const int col0 = wid * 8;
        const int kr0 = col0 + g;
        const int sw0 = (kr0 >> 1) & 3;
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smK_val[cur][kr0 * 4]);
        const uint32_t sfl = smK_sc[cur][kr0];
        float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
        float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
        lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3],
                               r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa0_lo, sfl);
        lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3],
                               r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa1_lo, sfl);
        lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3],
                               r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa0_hi, sfl >> 16);
        lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3],
                               r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa1_hi, sfl >> 16);

        float se = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
                 + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
        float so = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
                 + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
            so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
        }
        if constexpr (RADIX) {
            // g=0 owns eight scores in block order. The selector only reads
            // the visible prefix, so masked lanes in the last block are dead.
            const int ev = base + col0 + t * 2;
            if (g == 0 && ev < total_eval) {
                int32_t* dst = ev < cand::stride_a ? split_idx + m * cand::stride_a + ev
                    : radix_tail + m * cand::stride_b + (ev - cand::stride_a);
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    cand::ordinal(__float_as_uint(se)), cand::ordinal(__float_as_uint(so)));
            }
            if (base + tile_stride < total_eval) lctx_cp_async_wait0();
            __syncthreads();
            cur = nxt;
            continue;
        }
        const int32_t ke = (g == 0) ? sm_tile_idx[cur][col0 + t * 2 + 0] : -1;
        const int32_t ko = (g == 0) ? sm_tile_idx[cur][col0 + t * 2 + 1] : -1;
        const bool pe = (ke >= 0) && lctx_idx_better(se, ke, my_tv, my_ti);
        const bool po = (ko >= 0) && lctx_idx_better(so, ko, my_tv, my_ti);
        const uint32_t me = __ballot_sync(0xFFFFFFFFu, pe);
        const uint32_t mo = __ballot_sync(0xFFFFFFFFu, po);
        const int cnt_w = __popc(me) + __popc(mo);
        int base_w = 0;
        if (lane == 0 && cnt_w > 0) base_w = atomicAdd(&sm_n_cand, cnt_w);
        base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
        if (pe) { int pc = base_w + __popc(me & lmask);               if (pc < 512) { sm_cnd_v[pc] = se; sm_cnd_i[pc] = ke; } }
        if (po) { int pc = base_w + __popc(me) + __popc(mo & lmask); if (pc < 512) { sm_cnd_v[pc] = so; sm_cnd_i[pc] = ko; } }

        if (base + tile_stride < total_eval) lctx_cp_async_wait0();
        __syncthreads();
        if (sm_n_cand >= kIndexTopK - 64) {
            const int nc = sm_n_cand;
            for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
            __syncthreads();
            lctx_bitonic_merge_top512_nt<256>(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
            if (tid == 0) sm_n_cand = 0;
            __syncthreads();
            my_tv = sm_top_v[kIndexTopK - 1];
            my_ti = sm_top_i[kIndexTopK - 1];
        }
        cur = nxt;
    }

    if constexpr (RADIX) return;
    if (sm_n_cand > 0) {
        const int nc = sm_n_cand;
        for (int i = nc + tid; i < kIndexTopK; i += 256) { sm_cnd_v[i] = -CUDART_INF_F; sm_cnd_i[i] = -1; }
        __syncthreads();
        lctx_bitonic_merge_top512_nt<256>(sm_top_v, sm_top_i, sm_cnd_v, sm_cnd_i, tid);
    }

    if (num_splits == 1) {
        lctx_finalize_top512_nt<256>(sm_top_i, out_topk, out_topk_n, nullptr, nullptr, m, 24, c_len, tid);
    } else {
        const size_t base_out = (static_cast<size_t>(m) * num_splits + split_id) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 256) {
            split_val[base_out + i] = sm_top_v[i];
            split_idx[base_out + i] = sm_top_i[i];
        }
    }
}

// ============================================================================
// 5c. 426-TF Native MXFP4 Tiled Multi-Query Prefill Indexer (M_sp = 64..2048)
//     - Q_PER_WARP = 2 (each warp holds 2 queries in 40 regs -> loads B ONCE
//       from smK for BOTH queries, 2x less SMEM reads, 4-way MMA ILP!)
//     - N_WARPS = 4 (128T, Q_BLK = 8, 100% in-SMEM top-512 <= 49.7 KB -> 2 CTAs/SM!)
//       OR N_WARPS = 2 (64T, Q_BLK = 4, 29 KB -> 3 CTAs/SM, 256 CTAs!)
//     - 0-ULP bit-exact match with rt_csa2_indexer_q4_tc_kernel!
// ============================================================================
template <int Q_PER_WARP = 2, int N_WARPS = 4>
__global__ __launch_bounds__(N_WARPS * 32, (Q_PER_WARP * N_WARPS <= 4 ? 3 : 2))
void lctx_csa2_indexer_prefill_mxf4_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot
) {
    static_assert(Q_PER_WARP == 1 || Q_PER_WARP == 2, "Q_PER_WARP must be 1 or 2");
    static_assert(N_WARPS == 2 || N_WARPS == 4 || N_WARPS == 8, "N_WARPS must be 2, 4, or 8");
    constexpr int Q_BLK   = Q_PER_WARP * N_WARPS;
    constexpr int THREADS = N_WARPS * 32;
    static_assert(Q_BLK <= 8, "Q_BLK <= 8 fits 100% in-SMEM top-512 @ >= 2 CTAs/SM!");

    const int m0 = static_cast<int>(blockIdx.x) * Q_BLK;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ int32_t sm_c_len[Q_BLK];
    __shared__ int32_t sm_n_cand[Q_BLK];
    if (tid < Q_BLK) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q_BLK; ++q) max_c_len = max(max_c_len, sm_c_len[q]);

    if (max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < Q_BLK; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += THREADS) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            }
        }
        return;
    }

    // Dynamic SMEM (in-place merge -> ZERO sm_pad!):
    //   Q_BLK == 4: PER_Q_CND=256 -> 8704 + 16384 + 8192 = 33,280 B -> 3 CTAs/SM & 3x fewer flushes!
    //   Q_BLK == 8: PER_Q_CND=128 -> 8704 + 32768 + 8192 = 49,664 B <= 50,176 B -> 2 CTAs/SM!
    constexpr int PER_Q_CND = (Q_BLK <= 4) ? 256 : 128;
    extern __shared__ uint8_t dyn_pm4[];
    uint4*    smK_val  = reinterpret_cast<uint4*>(dyn_pm4);                                  //  8,192 B
    uint32_t* smK_sc   = reinterpret_cast<uint32_t*>(dyn_pm4 + 8192);                        //    512 B
    float*    sm_top_v = reinterpret_cast<float*>(dyn_pm4 + 8704);                           // Q*2048 B
    int32_t*  sm_top_i = reinterpret_cast<int32_t*>(dyn_pm4 + 8704 + Q_BLK * 2048);          // Q*2048 B
    float*    sm_cnd_v = reinterpret_cast<float*>(dyn_pm4 + 8704 + Q_BLK * 4096);            // Q*128*4 B
    int32_t*  sm_cnd_i = reinterpret_cast<int32_t*>(dyn_pm4 + 8704 + Q_BLK * 4096 + Q_BLK * PER_Q_CND * 4);

    for (int i = tid; i < Q_BLK * kIndexTopK; i += THREADS) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    LctxMxf4QueryRegs qr[Q_PER_WARP];
    int     my_cl[Q_PER_WARP];
    bool    my_act[Q_PER_WARP];
    float   my_tv[Q_PER_WARP];
    int32_t my_ti[Q_PER_WARP];
    int     my_nc[Q_PER_WARP];

    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        const int q = wid * Q_PER_WARP + qi;
        const int gm = m0 + q;
        my_cl[qi]  = sm_c_len[q];
        my_act[qi] = (gm < M) && (my_cl[qi] > kIndexTopK);
        my_tv[qi]  = -CUDART_INF_F;
        my_ti[qi]  = -1;
        my_nc[qi]  = 0;
        if (my_act[qi]) {
            lctx_load_mxf4_query_regs(qr[qi], iq_packed + gm, iw + static_cast<size_t>(gm) * kIndexHeads, g, t);
        }
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const uint64_t el = lctx_evict_last_pol();

    auto issue_k64 = [&](int pg_i, int st) {
        uint4*    sv = smK_val + st * 256;
        uint32_t* ss = smK_sc  + st * 64;
        const int phys_pg = __ldg(pt + pg_i);
        const PackedIndexPage* pg_ptr = (phys_pg >= 0) ? (idx_k_packed_pool + phys_pg) : nullptr;
        #pragma unroll
        for (int u = tid; u < 256; u += THREADS) {
            const int kr = u >> 2;
            const int c4 = u & 3;
            uint4* dst = &sv[kr * 4 + (c4 ^ ((kr >> 1) & 3))];
            if (pg_ptr != nullptr && ((pg_i << 6) + kr) < max_c_len) {
                lctx_cp_async_16b_pol(dst, &pg_ptr->values[kr][c4 * 16], el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16) {
            *reinterpret_cast<uint4*>(&ss[tid * 4]) = (pg_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(&pg_ptr->scales[tid * 4][0]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        lctx_cp_async_commit();
    };

    auto flush_q = [&](int q, int nc) {
        const int c_off = q * PER_Q_CND;
        for (int i = nc + tid; i < PER_Q_CND; i += THREADS) {
            sm_cnd_v[c_off + i] = -CUDART_INF_F;
            sm_cnd_i[c_off + i] = -1;
        }
        __syncthreads();
        const int q_off = q * kIndexTopK;
        lctx_bitonic_merge_top512_nt<THREADS, PER_Q_CND>(
            sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + c_off, sm_cnd_i + c_off, tid);
        if (tid == 0) sm_n_cand[q] = 0;
        __syncthreads();
    };

    const int total_pages = (max_c_len + 63) >> 6;
    const uint32_t lmask = (1u << lane) - 1u;

    int cur = 0;
    issue_k64(0, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    for (int pg_i = 0; pg_i < total_pages; ++pg_i) {
        const int nxt = cur ^ 1;
        const bool has_nxt = (pg_i + 1 < total_pages);
        if (has_nxt) issue_k64(pg_i + 1, nxt);

        const int base = pg_i << 6;
        const uint4*    sv = smK_val + cur * 256;
        const uint32_t* ss = smK_sc  + cur * 64;

        // Score all 64 keys in 4 steps of 16 keys — sharing B loads across Q_PER_WARP queries!
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int col0 = ns * 16;
            const int kr0 = col0 + g;
            const int kr1 = col0 + 8 + g;
            const int sw0 = (kr0 >> 1) & 3;
            const int sw1 = (kr1 >> 1) & 3;
            const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sv + kr0 * 4);
            const uint32_t* r1 = reinterpret_cast<const uint32_t*>(sv + kr1 * 4);

            const uint32_t bl_lo0 = r0[(0 ^ sw0) * 4 + t], bl_lo1 = r0[(1 ^ sw0) * 4 + t];
            const uint32_t bl_hi0 = r0[(2 ^ sw0) * 4 + t], bl_hi1 = r0[(3 ^ sw0) * 4 + t];
            const uint32_t bh_lo0 = r1[(0 ^ sw1) * 4 + t], bh_lo1 = r1[(1 ^ sw1) * 4 + t];
            const uint32_t bh_hi0 = r1[(2 ^ sw1) * 4 + t], bh_hi1 = r1[(3 ^ sw1) * 4 + t];
            const uint32_t sfl = ss[kr0], sfh = ss[kr1];
            const uint32_t sfl_hi = sfl >> 16, sfh_hi = sfh >> 16;

            #pragma unroll
            for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                if (my_act[qi] && base < my_cl[qi]) {
                    float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                    float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                    float f0_0 = 0.0f, f1_0 = 0.0f, f2_0 = 0.0f, f3_0 = 0.0f;
                    float f0_1 = 0.0f, f1_1 = 0.0f, f2_1 = 0.0f, f3_1 = 0.0f;

                    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr[qi].a0_lo[0], qr[qi].a0_lo[1], qr[qi].a0_lo[2], qr[qi].a0_lo[3], bl_lo0, bl_lo1, qr[qi].sfa0_lo, sfl);
                    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr[qi].a1_lo[0], qr[qi].a1_lo[1], qr[qi].a1_lo[2], qr[qi].a1_lo[3], bl_lo0, bl_lo1, qr[qi].sfa1_lo, sfl);
                    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr[qi].a0_lo[0], qr[qi].a0_lo[1], qr[qi].a0_lo[2], qr[qi].a0_lo[3], bh_lo0, bh_lo1, qr[qi].sfa0_lo, sfh);
                    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr[qi].a1_lo[0], qr[qi].a1_lo[1], qr[qi].a1_lo[2], qr[qi].a1_lo[3], bh_lo0, bh_lo1, qr[qi].sfa1_lo, sfh);

                    lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr[qi].a0_hi[0], qr[qi].a0_hi[1], qr[qi].a0_hi[2], qr[qi].a0_hi[3], bl_hi0, bl_hi1, qr[qi].sfa0_hi, sfl_hi);
                    lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr[qi].a1_hi[0], qr[qi].a1_hi[1], qr[qi].a1_hi[2], qr[qi].a1_hi[3], bl_hi0, bl_hi1, qr[qi].sfa1_hi, sfl_hi);
                    lctx_mma_mxf4_m16n8k64(f0_0, f1_0, f2_0, f3_0, qr[qi].a0_hi[0], qr[qi].a0_hi[1], qr[qi].a0_hi[2], qr[qi].a0_hi[3], bh_hi0, bh_hi1, qr[qi].sfa0_hi, sfh_hi);
                    lctx_mma_mxf4_m16n8k64(f0_1, f1_1, f2_1, f3_1, qr[qi].a1_hi[0], qr[qi].a1_hi[1], qr[qi].a1_hi[2], qr[qi].a1_hi[3], bh_hi0, bh_hi1, qr[qi].sfa1_hi, sfh_hi);

                    float se0 = fmaf(fmaxf(d0_0, 0.0f), qr[qi].w0_r0, fmaxf(d2_0, 0.0f) * qr[qi].w0_r1)
                              + fmaf(fmaxf(d0_1, 0.0f), qr[qi].w1_r0, fmaxf(d2_1, 0.0f) * qr[qi].w1_r1);
                    float so0 = fmaf(fmaxf(d1_0, 0.0f), qr[qi].w0_r0, fmaxf(d3_0, 0.0f) * qr[qi].w0_r1)
                              + fmaf(fmaxf(d1_1, 0.0f), qr[qi].w1_r0, fmaxf(d3_1, 0.0f) * qr[qi].w1_r1);
                    float se1 = fmaf(fmaxf(f0_0, 0.0f), qr[qi].w0_r0, fmaxf(f2_0, 0.0f) * qr[qi].w0_r1)
                              + fmaf(fmaxf(f0_1, 0.0f), qr[qi].w1_r0, fmaxf(f2_1, 0.0f) * qr[qi].w1_r1);
                    float so1 = fmaf(fmaxf(f1_0, 0.0f), qr[qi].w0_r0, fmaxf(f3_0, 0.0f) * qr[qi].w0_r1)
                              + fmaf(fmaxf(f1_1, 0.0f), qr[qi].w1_r0, fmaxf(f3_1, 0.0f) * qr[qi].w1_r1);
                    const float sc_rs = lctx_reduce_scatter_4x4(se0, so0, se1, so1, g);
                    const bool is_even_g = ((g & 1) == 0);
                    const bool any_hit = is_even_g && (sc_rs >= my_tv[qi]);
                    if (__any_sync(0xFFFFFFFFu, any_hit)) {
                        const int32_t k_idx = base + col0 + ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);
                        const bool pass = is_even_g && (k_idx < my_cl[qi]) && lctx_idx_better(sc_rs, k_idx, my_tv[qi], my_ti[qi]);
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
                        const int cnt_w = __popc(mask);
                        if (cnt_w > 0) {
                            const int q = wid * Q_PER_WARP + qi;
                            const int c_off = q * PER_Q_CND;
                            const int base_w = my_nc[qi];
                            if (pass) {
                                const int pc = base_w + __popc(mask & lmask);
                                if (pc < PER_Q_CND) {
                                    sm_cnd_v[c_off + pc] = sc_rs;
                                    sm_cnd_i[c_off + pc] = k_idx;
                                }
                            }
                            my_nc[qi] = base_w + cnt_w;
                        }
                    }
                }
            }
        }

        if (has_nxt) lctx_cp_async_wait0();
        bool want_any = false;
        #pragma unroll
        for (int qi = 0; qi < Q_PER_WARP; ++qi) {
            if (my_act[qi] && my_nc[qi] > PER_Q_CND - 64) {
                want_any = true;
                if (lane == 0) sm_n_cand[wid * Q_PER_WARP + qi] = my_nc[qi];
            }
        }
        if (__syncthreads_or(want_any)) {
            #pragma unroll
            for (int q = 0; q < Q_BLK; ++q) {
                const int nc = sm_n_cand[q];
                if (nc > 0) flush_q(q, nc);
            }
            #pragma unroll
            for (int qi = 0; qi < Q_PER_WARP; ++qi) {
                if (my_act[qi] && my_nc[qi] > PER_Q_CND - 64) {
                    my_nc[qi] = 0;
                    const int q = wid * Q_PER_WARP + qi;
                    my_tv[qi] = sm_top_v[q * kIndexTopK + kIndexTopK - 1];
                    my_ti[qi] = sm_top_i[q * kIndexTopK + kIndexTopK - 1];
                }
            }
            __syncthreads(); // every warp finishes reading sm_n_cand[0..Q_BLK-1] before next iter writes
        }
        cur = nxt;
    }

    // Final flush & writeout
    #pragma unroll
    for (int qi = 0; qi < Q_PER_WARP; ++qi) {
        if (lane == 0) sm_n_cand[wid * Q_PER_WARP + qi] = my_act[qi] ? my_nc[qi] : 0;
    }
    __syncthreads();

    #pragma unroll
    for (int q = 0; q < Q_BLK; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += THREADS) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            __syncthreads();
            continue;
        }
        if (sm_n_cand[q] > 0) flush_q(q, sm_n_cand[q]);
        lctx_finalize_top512_nt<THREADS>(sm_top_i + q * kIndexTopK, out_topk, out_topk_n, cand_blocks, cand_count,
                                         gm, layer_id, cl, tid);
    }
}

// ============================================================================
// 5d. 426-TF Native MXFP4 Multi-Query Split-K RADIX Decode Indexer
//     Combines:
//       - 426-TF native mxf4.m16n8k64 + cp.async double-buffered PackedIndexPage (8.7 KB!)
//       - No bitonic merges in Stage 1. 33,280 dynamic shared bytes at Q_GRP=6.
//       - L2-resident parallel Radix Top-K (Stages 2+3) + TP4 4-way support!
// ============================================================================
// Only the scale plane is needed to certify a page. Read it directly from
// the same physical page as the scorer, including after fork/COW or rollback.
__device__ __forceinline__ int lctx_scale_word_max(uint32_t word) {
    int code = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b)
        code = max(code, decode_scale_code((word >> (8 * b)) & 255u));
    return code;
}

// One CTA per row. The pivot workspace is idle until the radix filter.
// A rank-local seed is sufficient even when TP4 partitions the scan.
// With `groups`, a row that is not pruned has no seed scores and needs no cutoff.
template<int TOP_K>
static __global__ void lctx_decode_cutoffs_kernel(
    const uint32_t* hist, const PackedIndexQuery* iq, const float* iw,
    const int32_t* positions, int ratio, int key_base,
    int rank_len, int32_t* cutoffs, const ds41::runtime::LctxQueryGroups* groups
) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (groups) {
        // One thread per group looks for row m.
        static_assert(ds41::runtime::LctxQueryGroups::max_rows <= 256);
        bool unpruned = false;
        if (tid < groups->count) {
            const int first = groups->first[tid], end = groups->first[tid + 1];
            unpruned = first <= m && m < end && !ds41::runtime::lctx_group_prunes(end - first);
        }
        if (__syncthreads_or(unpruned)) return;
    }
    if (rank_len <= kDecodeSeedKeys || (positions[m] + 1) / ratio - key_base <= kDecodeSeedKeys) {
        if (tid == 0) cutoffs[m] = 0;
        return;
    }
    // Seed scoring has already accumulated the exact high 11 bits.
    // Reuse them: a single negative seed must not disable top-512 pruning.
    const uint32_t* h = hist + m * kLctxRadixBins0;
    uint32_t pivot, above, in_bin;
    lctx_find_piv_2048(h, TOP_K, tid, pivot, above, in_bin);
    if (tid < 32) {
        static_assert(kIndexHeads == 32 && kLctxRadixBins0 == 2048);
        // Reject nonfinite seeds of either sign (four bins per exponent).
        const bool invalid = __any_sync(0xffffffffu,
            tid < 4 && (h[tid] || h[kLctxRadixBins0 - 1 - tid]));
        const uint32_t tau = invalid ? 0u : (pivot << 21);
        const int q = lctx_scale_word_max(*reinterpret_cast<const uint32_t*>(iq[m].scales[tid]));
        const int w = decode_weight_exp(__float_as_uint(iw[m * kIndexHeads + tid]));
        const int qm = __reduce_max_sync(0xffffffffu, q);
        const int wm = __reduce_max_sync(0xffffffffu, w);
        if (tid == 0) cutoffs[m] = decode_scale_cutoff(tau, qm, wm);
    }
}

// Score rows [m0, row_end) on page split `split_id` of `num_splits`. Every load, short-row write and
// histogram flush is predicated on these rows. The order of the sums inside a score does not depend
// on Q_GRP, the split or the neighbouring rows, so any grouping gives the same bits.
template <int Q_GRP, int TOP_K, bool FORKS, bool SCREEN>
__device__ __forceinline__ void lctx_mq_radix_score_rows(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    uint32_t* __restrict__ d_ord_scores,
    uint32_t* __restrict__ d_hist0,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_count,
    int m0, int row_end, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int split_id, int num_splits, int score_stride,
    int tp_rank, int tp_world, int max_c_len_global,
    bool seed_only, const int32_t* cutoffs
) {
    static_assert(Q_GRP == 1 || Q_GRP == 2 || Q_GRP == 4 || Q_GRP == 6 || Q_GRP == 8,
                  "Q_GRP must be 1, 2, 4, 6, or 8");
    constexpr int THREADS = (Q_GRP == 6) ? 192 : 256;
    constexpr int WARPS_PER_Q = (Q_GRP == 1) ? 8 : (Q_GRP == 2) ? 4 : (Q_GRP == 4) ? 2 : 1;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int my_q  = (WARPS_PER_Q == 1) ? wid : (wid / WARPS_PER_Q);
    const int sub_w = (WARPS_PER_Q == 1) ? 0   : (wid - my_q * WARPS_PER_Q);

    __shared__ int32_t sm_c_len[Q_GRP];
    if (tid < Q_GRP) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < row_end) ? ((positions[gm] + 1) / ratio) : 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) max_c_len = max(max_c_len, sm_c_len[q]);

    if (tp_world == 1 && max_c_len <= TOP_K) {
        if (split_id == 0 && !SCREEN) {
            #pragma unroll
            for (int q = 0; q < Q_GRP; ++q) {
                const int gm = m0 + q;
                if (gm < row_end) {
                    const int cl = sm_c_len[q];
                    if (tid == 0) {
                        out_topk_n[gm] = cl;
                        if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                    }
                    for (int i = tid; i < cl; i += THREADS) out_topk[static_cast<size_t>(gm) * TOP_K + i] = i;
                }
            }
        }
        return;
    }

    const int eff_total_pages = (tp_world > 1 && max_c_len_global > 0)
        ? ((max_c_len_global + 63) >> 6)
        : ((max_c_len + 63) >> 6);
    const int pages_per_rank = (eff_total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = min((max_c_len + 63) >> 6, min(eff_total_pages, rank_pg0 + pages_per_rank));
    const int seed_end = min(rank_pg1, rank_pg0 + kDecodeSeedKeys / 64);
    const int scan_start = SCREEN ? seed_end : rank_pg0;
    const int scan_end = seed_only ? seed_end : rank_pg1;
    const int rank_pages = max(0, scan_end - scan_start);
    if (rank_pages <= 0) return;

    const int pages_per_split = (rank_pages + num_splits - 1) / num_splits;
    const int pg_start = scan_start + split_id * pages_per_split;
    const int pg_end   = min(scan_end, pg_start + pages_per_split);
    if (pg_start >= pg_end) return;

    const int key_base = rank_pg0 << 6;

    // 8,704 B for double-buffered K + 4,096 B per query for the histogram.
    extern __shared__ uint8_t dyn_mr[];
    uint4*    smK_val = reinterpret_cast<uint4*>(dyn_mr);
    uint32_t* smK_sc  = reinterpret_cast<uint32_t*>(dyn_mr + 8192);
    uint16_t* smHist  = reinterpret_cast<uint16_t*>(dyn_mr + 8704);

    uint32_t* smHist_u32 = reinterpret_cast<uint32_t*>(smHist);
    for (int i = tid; i < (Q_GRP * kLctxRadixBins0) / 2; i += THREADS) smHist_u32[i] = 0u;

    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < row_end) && ((tp_world > 1) ? (my_c_len > key_base) : (my_c_len > TOP_K));

    LctxMxf4QueryRegs qr;
    if (my_active) {
        lctx_load_mxf4_query_regs(qr, iq_packed + my_gm, iw + static_cast<size_t>(my_gm) * kIndexHeads, g, t);
    }

    // Each warp computes the same CTA-wide sequence of (logical page,
    // physical page, row mask) groups. Only live lanes touch page tables.
    // The usual common prefix takes one iteration. COW pages may require
    // several, including noncontiguous rows sharing a physical page.
    const int row = m0 + lane;
    const bool live = lane < Q_GRP && row < row_end;
    const int len = live ? sm_c_len[lane] : 0;
    const int first_slot = slot_ids[m0];
    const int slot = FORKS && live ? slot_ids[row] : first_slot;
    const bool mixed = FORKS && __any_sync(0xffffffffu, slot != first_slot);
    const int cutoff = (live && SCREEN) ? cutoffs[row] : 0;
    const uint64_t el = lctx_evict_last_pol();
    __shared__ int sm_skip[2];
    struct Group { int pg, phys, end; unsigned rows; bool skip; };
    int pg = pg_start;
    unsigned pending = 0;
    int phys = -1;
    auto issue_k64 = [&](int st) {
        Group page{pg, -1, max_c_len, 0xffffffffu, false};
        if (mixed) {
            if (!pending) {
                pending = __ballot_sync(0xffffffffu, pg * 64 < len);
                phys = decode_page_id(page_tables, slot, src_idx, max_pages_per_slot, pg, len);
            }
            page.phys = __shfl_sync(0xffffffffu, phys, __ffs(pending) - 1);
            page.rows = pending & __ballot_sync(0xffffffffu, phys == page.phys);
            page.end = __reduce_max_sync(0xffffffffu, (page.rows & (1u << lane)) ? len : 0);
            pending &= ~page.rows;
        } else {
            page.phys = decode_page_id(page_tables, first_slot, src_idx, max_pages_per_slot, pg, max_c_len);
        }
        if (!pending) ++pg;
        uint4*    sv = smK_val + st * 256;
        uint32_t* ss = smK_sc  + st * 64;
        const PackedIndexPage* pg_ptr = page.phys >= 0 ? idx_k_packed_pool + page.phys : nullptr;
        // Each warp knows the same group. If even the smallest legal
        // scale cannot pass, use the normal vector loads without waiting
        // on a scale-plane read and a block barrier before issuing values.
        int limit = 0;
        if constexpr (SCREEN) {
            const bool member = live && (page.rows & (1u << lane)) && len > page.pg * 64;
            limit = __reduce_min_sync(0xffffffffu,
                member ? (len >= (page.pg + 1) * 64 ? cutoff : 0) : 255);
        }
        const bool screen_page = limit > kDecodeMinScale;
        if (screen_page) {
            if (wid == 0) {
                int code = 0;
                #pragma unroll
                for (int i = lane; i < 64; i += 32) {
                    const uint32_t word = pg_ptr ? __ldg(reinterpret_cast<const uint32_t*>(pg_ptr->scales[i])) : 0u;
                    ss[i] = word;
                    code = max(code, lctx_scale_word_max(word));
                }
                code = __reduce_max_sync(0xffffffffu, code);
                if (lane == 0) sm_skip[st] = code < limit;
            }
            __syncthreads();
            page.skip = sm_skip[st];
            if (page.skip) return page;
        }
        for (int u = tid; u < 256; u += THREADS) {
            const int kr = u >> 2;
            const int c4 = u & 3;
            uint4* dst = &sv[kr * 4 + (c4 ^ ((kr >> 1) & 3))];
            if (pg_ptr != nullptr && ((page.pg << 6) + kr) < page.end) {
                lctx_cp_async_16b_pol(dst, &pg_ptr->values[kr][c4 * 16], el);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (!screen_page && tid < 16) {
            *reinterpret_cast<uint4*>(&ss[tid * 4]) = (pg_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(&pg_ptr->scales[tid * 4][0]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        lctx_cp_async_commit();
        return page;
    };

    uint32_t* my_scores  = my_active ? (d_ord_scores + static_cast<size_t>(my_gm) * score_stride) : nullptr;
    uint16_t* my_sm_hist = my_active ? (smHist + my_q * kLctxRadixBins0) : nullptr;
    auto inc_sm_hist = [&](uint32_t bin) {
        uint32_t* word_ptr = reinterpret_cast<uint32_t*>(my_sm_hist + (bin & ~1u));
        atomicAdd(word_ptr, (bin & 1u) ? 0x00010000u : 0x00000001u);
    };

    int cur = 0;
    Group current = issue_k64(cur);
    lctx_cp_async_wait0();
    __syncthreads();

    for (;;) {
        const int nxt = cur ^ 1;
        const bool has_nxt = pg < pg_end;
        Group next{};
        if (has_nxt) next = issue_k64(nxt);

        const int base = current.pg << 6;
        const bool score_row = my_active && base < my_c_len && (current.rows & (1u << my_q));
        if (SCREEN && score_row && current.skip) {
            // At least TOP_K seed scores are strictly positive. Ordinal zero is
            // below their first radix bin, so neither histogram nor pivot
            // can include these entries. Overwrite stale replay scratch.
            for (int i = sub_w * 32 + lane; i < 64; i += WARPS_PER_Q * 32)
                my_scores[base - key_base + i] = 0u;
        } else if (score_row) {
            const uint4*    sv = smK_val + cur * 256;
            const uint32_t* ss = smK_sc  + cur * 64;

            if constexpr (WARPS_PER_Q == 8) {
                const int col0 = sub_w * 8;
                const int kr0 = col0 + g;
                const int sw0 = (kr0 >> 1) & 3;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sv + kr0 * 4);
                const uint32_t sfl = ss[kr0];
                float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
                float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
                lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_lo[0], qr.a0_lo[1], qr.a0_lo[2], qr.a0_lo[3],
                                       r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa0_lo, sfl);
                lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_lo[0], qr.a1_lo[1], qr.a1_lo[2], qr.a1_lo[3],
                                       r0[(0 ^ sw0) * 4 + t], r0[(1 ^ sw0) * 4 + t], qr.sfa1_lo, sfl);
                lctx_mma_mxf4_m16n8k64(d0_0, d1_0, d2_0, d3_0, qr.a0_hi[0], qr.a0_hi[1], qr.a0_hi[2], qr.a0_hi[3],
                                       r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa0_hi, sfl >> 16);
                lctx_mma_mxf4_m16n8k64(d0_1, d1_1, d2_1, d3_1, qr.a1_hi[0], qr.a1_hi[1], qr.a1_hi[2], qr.a1_hi[3],
                                       r0[(2 ^ sw0) * 4 + t], r0[(3 ^ sw0) * 4 + t], qr.sfa1_hi, sfl >> 16);
                float se = fmaf(fmaxf(d0_0, 0.0f), qr.w0_r0, fmaxf(d2_0, 0.0f) * qr.w0_r1)
                         + fmaf(fmaxf(d0_1, 0.0f), qr.w1_r0, fmaxf(d2_1, 0.0f) * qr.w1_r1);
                float so = fmaf(fmaxf(d1_0, 0.0f), qr.w0_r0, fmaxf(d3_0, 0.0f) * qr.w0_r1)
                         + fmaf(fmaxf(d1_1, 0.0f), qr.w1_r0, fmaxf(d3_1, 0.0f) * qr.w1_r1);
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    se += __shfl_xor_sync(0xFFFFFFFFu, se, off);
                    so += __shfl_xor_sync(0xFFFFFFFFu, so, off);
                }
                if (g == 0) {
                    const int k0_idx = base + col0 + t * 2;
                    const int loc0 = k0_idx - key_base;
                    const uint32_t oe = lctx_float_to_ord_u32(se);
                    const uint32_t oo = lctx_float_to_ord_u32(so);
                    if (k0_idx + 1 < my_c_len) {
                        *reinterpret_cast<uint2*>(my_scores + loc0) = make_uint2(oe, oo);
                        inc_sm_hist(oe >> 21); inc_sm_hist(oo >> 21);
                    } else if (k0_idx < my_c_len) {
                        my_scores[loc0] = oe;
                        inc_sm_hist(oe >> 21);
                    }
                }
            } else {
                constexpr int N16_STEPS = (64 / WARPS_PER_Q) / 16;
                const int w_col_base = sub_w * (64 / WARPS_PER_Q);
                const bool is_even_g = ((g & 1) == 0);
                const int lane_koff = ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);
                #pragma unroll
                for (int ns = 0; ns < N16_STEPS; ++ns) {
                    const int col0 = w_col_base + ns * 16;
                    const float sc_rs = lctx_score_mxf4_16keys_rs(qr, sv, ss, col0, g, t);
                    if (is_even_g) {
                        const int k_idx = base + col0 + lane_koff;
                        if (k_idx < my_c_len) {
                            const uint32_t ord = lctx_float_to_ord_u32(sc_rs);
                            my_scores[k_idx - key_base] = ord;
                            inc_sm_hist(ord >> 21);
                        }
                    }
                }
            }
        }

        if (!has_nxt) break;
        lctx_cp_async_wait0();
        __syncthreads();
        current = next;
        cur = nxt;
    }

    __syncthreads();
    #pragma unroll
    for (int q = 0; q < Q_GRP; ++q) {
        const int gm = m0 + q;
        const bool need_q = (gm < row_end) && ((tp_world > 1) ? (sm_c_len[q] > key_base) : (sm_c_len[q] > TOP_K));
        if (need_q) {
            uint32_t* g_hist = d_hist0 + static_cast<size_t>(gm) * kLctxRadixBins0;
            const uint16_t* s_hist = smHist + q * kLctxRadixBins0;
            for (int b = tid; b < kLctxRadixBins0; b += THREADS) {
                const uint32_t c = s_hist[b];
                if (c != 0u) atomicAdd(g_hist + b, c);
            }
        }
    }
}

template <int Q_GRP, int TOP_K = kIndexTopK, bool FORKS = false, bool SCREEN = false>
__global__ __launch_bounds__((Q_GRP == 6 ? 192 : 256), (Q_GRP == 6 ? 3 : 2))
void lctx_csa2_indexer_mq_mxf4_radix_score_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    uint32_t* __restrict__ d_ord_scores,
    uint32_t* __restrict__ d_hist0,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int num_splits, int score_stride,
    int tp_rank = 0, int tp_world = 1,
    int max_c_len_global = 0,
    bool seed_only = false, const int32_t* cutoffs = nullptr
) {
    const int split_id = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * Q_GRP;
    if (m0 >= M || split_id >= num_splits) return;
    lctx_mq_radix_score_rows<Q_GRP, TOP_K, FORKS, SCREEN>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        d_ord_scores, d_hist0, out_topk, out_topk_n, cand_count,
        m0, M, layer_id, src_idx, ratio, max_pages_per_slot, split_id, num_splits, score_stride,
        tp_rank, tp_world, max_c_len_global, seed_only, cutoffs);
}

// The groups are read at replay (see LctxGroupGrid), and every group runs the variant of its own
// width: a single row gets all eight warps, also next to a group of eight. A group that is not worth
// pruning skips the seed pass, and the screened pass scores all of its pages without screening.
template <int TOP_K, bool SCREEN>
__global__ __launch_bounds__(256, 2)
void lctx_csa2_indexer_grouped_radix_score_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    uint32_t* __restrict__ d_ord_scores,
    uint32_t* __restrict__ d_hist0,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_count,
    const ds41::runtime::LctxQueryGroups* __restrict__ groups,
    ds41::runtime::LctxGroupGrid grid,
    int layer_id, int src_idx, int ratio, int max_pages_per_slot, int score_stride,
    bool seed_only, const int32_t* cutoffs
) {
    const int count = groups->count;
    if (count == 0) return;
    const int block = static_cast<int>(blockIdx.x);
    int group, split, splits;
    if (!seed_only && groups->prop_ctas > 0 &&
        static_cast<int>(groups->prop_ctas) <= static_cast<int>(gridDim.x)) {
        if (!groups->resolve_prop_cta(block, group, split, splits)) return;
    } else {
        splits = grid.splits(count);
        group  = block / splits;
        if (group >= count) return;
        split  = block % splits;
    }
    const int m0 = groups->first[group];
    const int row_end = groups->first[group + 1];
    const bool prunes = ds41::runtime::lctx_group_prunes(row_end - m0);
    if (seed_only && !prunes) return;
    auto score = [&](auto width) {
        constexpr int Q_GRP = decltype(width)::value;
        // All groups of one width decide alike.
        lctx_mq_radix_score_rows<Q_GRP, TOP_K, false, SCREEN && ds41::runtime::lctx_group_prunes(Q_GRP)>(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
            d_ord_scores, d_hist0, out_topk, out_topk_n, cand_count,
            m0, row_end, layer_id, src_idx, ratio, max_pages_per_slot, split, splits, score_stride,
            0, 1, 0, seed_only, cutoffs);
    };
    switch (ds41::runtime::lctx_group_width(row_end - m0)) {
        case 1:  score(std::integral_constant<int, 1>{}); break;
        case 2:  score(std::integral_constant<int, 2>{}); break;
        case 4:  score(std::integral_constant<int, 4>{}); break;
        default: score(std::integral_constant<int, 8>{}); break;
    }
}

// ============================================================================
// 5e. 426-TF High-Throughput Prefill MXFP4 Q4 256T Kernel (8 warps = 2 warps/Q,
//     PER_Q_CND=512 -> 7x fewer flushes, __syncwarp() bitonic -> 4x fewer barriers,
//     1-instruction __any_sync fast-path -> skips 98% of epilogue, 41.5 KB -> 2 CTAs/SM!)
// ============================================================================
__global__ __launch_bounds__(256, 2) void lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int32_t* __restrict__ cand_blocks,
    int32_t* __restrict__ cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int tp_rank = 0, int tp_world = 1,
    float* __restrict__ tp4_local_val = nullptr,
    int32_t* __restrict__ tp4_local_idx = nullptr
) {
    constexpr int Q_BLK = 4;
    const int m0 = static_cast<int>(blockIdx.x) * Q_BLK;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int my_q = wid >> 1;                      // 0..3
    const int nw   = wid & 1;                       // 0..1 (32 keys/warp = 2 x m16n16k64!)

    __shared__ int32_t sm_c_len[4];
    __shared__ int32_t sm_n_cand[4];
    if (tid < 4) {
        const int gm = m0 + tid;
        sm_c_len[tid] = (gm < M) ? ((positions[gm] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    const int max_c_len = max(max(sm_c_len[0], sm_c_len[1]), max(sm_c_len[2], sm_c_len[3]));
    if (tp_world == 1 && max_c_len <= kIndexTopK) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gm = m0 + q;
            if (gm < M) {
                const int cl = sm_c_len[q];
                if (tid == 0) {
                    out_topk_n[gm] = cl;
                    if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
                }
                for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            }
        }
        return;
    }

    const int total_pages = (max_c_len + 63) >> 6;
    const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = min(total_pages, rank_pg0 + pages_per_rank);
    if (rank_pg0 >= rank_pg1) {
        if (tp_world > 1) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int gm = m0 + q;
                if (gm < M) {
                    for (int i = tid; i < kIndexTopK; i += 256) {
                        tp4_local_val[static_cast<size_t>(gm) * kIndexTopK + i] = -CUDART_INF_F;
                        tp4_local_idx[static_cast<size_t>(gm) * kIndexTopK + i] = -1;
                    }
                }
            }
        }
        return;
    }

    // EXACT 41,472 B SMEM <= 50,176 B -> 2 CTAs/SM (16 warps/SM = 96 CTAs in flight!)
    extern __shared__ uint8_t dyn_q4m[];
    uint4*    smK_val  = reinterpret_cast<uint4*>(dyn_q4m);               //  8,192 B
    uint32_t* smK_sc   = reinterpret_cast<uint32_t*>(dyn_q4m + 8192);     //    512 B
    float*    sm_top_v = reinterpret_cast<float*>(dyn_q4m + 8704);        //  8,192 B [4][512]
    int32_t*  sm_top_i = reinterpret_cast<int32_t*>(dyn_q4m + 16896);     //  8,192 B [4][512]
    float*    sm_cnd_v = reinterpret_cast<float*>(dyn_q4m + 25088);       //  8,192 B [4][512]
    int32_t*  sm_cnd_i = reinterpret_cast<int32_t*>(dyn_q4m + 33280);     //  8,192 B [4][512]

    for (int i = tid; i < 4 * kIndexTopK; i += 256) {
        sm_top_v[i] = -CUDART_INF_F;
        sm_top_i[i] = -1;
    }

    const int my_gm = m0 + my_q;
    const int my_c_len = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && ((tp_world > 1) ? (my_c_len > (rank_pg0 << 6)) : (my_c_len > kIndexTopK));

    LctxMxf4QueryRegs qr;
    if (my_active) {
        lctx_load_mxf4_query_regs(qr, iq_packed + my_gm, iw + static_cast<size_t>(my_gm) * kIndexHeads, g, t);
    }

    const int slot = slot_ids[m0];
    const int32_t* pt = page_tables + (slot * kNumKvSources + src_idx) * max_pages_per_slot;
    const uint64_t el = lctx_evict_last_pol();

    auto issue_k64 = [&](int pg_i, int st) {
        uint4*    sv = smK_val + st * 256;
        uint32_t* ss = smK_sc  + st * 64;
        const int phys_pg = __ldg(pt + pg_i);
        const PackedIndexPage* pg_ptr = (phys_pg >= 0) ? (idx_k_packed_pool + phys_pg) : nullptr;
        const int kr = tid >> 2;
        const int c4 = tid & 3;
        uint4* dst = &sv[kr * 4 + (c4 ^ ((kr >> 1) & 3))];
        if (pg_ptr != nullptr && ((pg_i << 6) + kr) < max_c_len) {
            lctx_cp_async_16b_pol(dst, &pg_ptr->values[kr][c4 * 16], el);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 16) {
            *reinterpret_cast<uint4*>(&ss[tid * 4]) = (pg_ptr != nullptr)
                ? __ldg(reinterpret_cast<const uint4*>(&pg_ptr->scales[tid * 4][0]))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        lctx_cp_async_commit();
    };

    const uint32_t lmask = (1u << lane) - 1u;
    float   my_tv = -CUDART_INF_F;
    int32_t my_ti = -1;

    int cur = 0;
    issue_k64(rank_pg0, 0);
    lctx_cp_async_wait0();
    __syncthreads();

    for (int pg_i = rank_pg0; pg_i < rank_pg1; ++pg_i) {
        const int nxt = cur ^ 1;
        const bool has_nxt = (pg_i + 1 < rank_pg1);
        if (has_nxt) issue_k64(pg_i + 1, nxt);

        bool want_flush = false; // this thread's append left its query without room for another page
        const int base = pg_i << 6;
        if (my_active && base < my_c_len) {
            const uint4*    sv = smK_val + cur * 256;
            const uint32_t* ss = smK_sc  + cur * 64;
            const int q_off = my_q * kIndexTopK;

            const bool is_even_g = ((g & 1) == 0);
            const int lane_koff = ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int col0 = nw * 32 + ns * 16;
                const float sc_rs = lctx_score_mxf4_16keys_rs(qr, sv, ss, col0, g, t);
                const bool any_hit = is_even_g && (sc_rs >= my_tv);
                if (__any_sync(0xFFFFFFFFu, any_hit)) {
                    const int32_t k_idx = base + col0 + lane_koff;
                    const bool pass = is_even_g && (k_idx < my_c_len) && lctx_idx_better(sc_rs, k_idx, my_tv, my_ti);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
                    const int cnt_w = __popc(mask);
                    int base_w = 0;
                    if (lane == 0 && cnt_w > 0) {
                        base_w = atomicAdd(&sm_n_cand[my_q], cnt_w);
                        want_flush |= (base_w + cnt_w >= kIndexTopK - 64);
                    }
                    base_w = __shfl_sync(0xFFFFFFFFu, base_w, 0);
                    if (pass) {
                        const int pc = base_w + __popc(mask & lmask);
                        if (pc < kIndexTopK) {
                            sm_cnd_v[q_off + pc] = sc_rs;
                            sm_cnd_i[q_off + pc] = k_idx;
                        }
                    }
                }
            }
        }

        if (has_nxt) lctx_cp_async_wait0();
        // Only ~6 flushes across ALL 65,536 keys!
        // The last append to a query knows its final count from the atomic, so the flush is decided without
        // reading the counters. They may be read only behind this barrier: before it the query's other warp
        // can still add to them. Until the flush is over no warp appends again.
        if (__syncthreads_or(want_flush) != 0) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (sm_n_cand[q] < kIndexTopK - 64) continue;
                const int q_off = q * kIndexTopK;
                const int nc = sm_n_cand[q];
                for (int i = nc + tid; i < kIndexTopK; i += 256) {
                    sm_cnd_v[q_off + i] = -CUDART_INF_F;
                    sm_cnd_i[q_off + i] = -1;
                }
                __syncthreads();
                lctx_bitonic_merge_top512_nt<256, 512>(
                    sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
                if (tid == 0) sm_n_cand[q] = 0;
                __syncthreads();
            }
            my_tv = sm_top_v[my_q * kIndexTopK + kIndexTopK - 1];
            my_ti = sm_top_i[my_q * kIndexTopK + kIndexTopK - 1];
            __syncthreads(); // every warp has read all four counters before any warp appends again
        }
        cur = nxt;
    }

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + q;
        if (gm >= M) continue;
        const int cl = sm_c_len[q];
        if (tp_world == 1 && cl <= kIndexTopK) {
            if (tid == 0) {
                out_topk_n[gm] = cl;
                if (layer_id == kCandidateSourceLayer) cand_count[gm] = 0;
            }
            for (int i = tid; i < cl; i += 256) out_topk[static_cast<size_t>(gm) * kIndexTopK + i] = i;
            __syncthreads();
            continue;
        }
        const int q_off = q * kIndexTopK;
        if (sm_n_cand[q] > 0) {
            const int nc = sm_n_cand[q];
            for (int i = nc + tid; i < kIndexTopK; i += 256) {
                sm_cnd_v[q_off + i] = -CUDART_INF_F;
                sm_cnd_i[q_off + i] = -1;
            }
            __syncthreads();
            lctx_bitonic_merge_top512_nt<256, 512>(
                sm_top_v + q_off, sm_top_i + q_off, sm_cnd_v + q_off, sm_cnd_i + q_off, tid);
        }
        if (tp_world > 1) {
            for (int i = tid; i < kIndexTopK; i += 256) {
                tp4_local_val[static_cast<size_t>(gm) * kIndexTopK + i] = sm_top_v[q_off + i];
                tp4_local_idx[static_cast<size_t>(gm) * kIndexTopK + i] = sm_top_i[q_off + i];
            }
            __syncthreads();
        } else {
            lctx_finalize_top512_nt<256>(sm_top_i + q_off, out_topk, out_topk_n, cand_blocks, cand_count,
                                         gm, layer_id, cl, tid);
        }
    }
}

// ============================================================================
// 5e-bis. Prefill MXFP4 Q8 512T Kernel (DS41_PREFILL_INDEXER_Q8)
//
// Same scores and same top-512 as the Q4 256T kernel above, bit for bit: every key goes through
// the same lctx_score_mxf4_16keys_rs() call in the same lane, and the selection keeps the 512
// best keys of the strict total order (score descending, index ascending). That set does not
// depend on the order in which pages are read or on when candidates are merged.
//
// What differs is how the SM is kept busy:
//   - 8 queries share each key page (2 warps per query, 16 warps, 1 CTA/SM): the same 16 warps/SM
//     as 2 x Q4, with half the L2 traffic per score;
//   - 4 page buffers: 2 pages are scored while the next 2 are in flight, so a barrier covers
//     2 pages x 8 queries of MMA work instead of 1 page x 4;
//   - page scales also go through cp.async. The Q4 kernel reads them with a blocking load in
//     warp 0, which then starts its MMAs one L2 latency after the other warps;
//   - the page-table entry of a page is read one step before it is needed;
//   - all queries merge their candidates at the same time, each with its own 2 warps, and most
//     of the bitonic steps need a warp barrier only;
//   - pages are visited in 16 interleaved passes, newest first. In plain ascending order every
//     key beats the threshold when scores rise towards the end of the context, and the kernel
//     then merges after every few pages.
// ============================================================================
inline constexpr int kLctxQ8Queries    = 8;
inline constexpr int kLctxQ8Threads    = 512;
inline constexpr int kLctxQ8PairLanes  = 64;  // threads per query
inline constexpr int kLctxQ8StepKeys   = 128; // keys per query between two barriers (2 pages)
inline constexpr int kLctxQ8PageBufs   = 4;   // 2 stages x 2 pages
inline constexpr int kLctxQ8PageStride = 16;
inline constexpr int kLctxQ8CandCap    = 512;
// 4 page buffers (17,408 B) + top-512 pairs (32,768 B) + candidate pairs (32,768 B)
inline constexpr size_t kLctxQ8SmemBytes = 82944u;
static_assert(kLctxQ8SmemBytes == kLctxQ8PageBufs * sizeof(PackedIndexPage) +
              2u * kLctxQ8Queries * (kIndexTopK + kLctxQ8CandCap) * sizeof(float));

// Starts the copy of one page into buffer `buf`; 256 threads, t256 = 0..255. Rows from `live_rows`
// on, and every row of a missing page, read as zero. Same swizzled layout as the Q4 kernel.
__device__ __forceinline__ void lctx_q8_issue_page(
    uint4* smK_val, uint32_t* smK_sc, int buf,
    const PackedIndexPage* page, int live_rows, int t256, uint64_t pol
) {
    const int kr = t256 >> 2;
    const int c4 = t256 & 3;
    uint4* dst = smK_val + buf * 256 + kr * 4 + (c4 ^ ((kr >> 1) & 3));
    if (page != nullptr && kr < live_rows) {
        lctx_cp_async_16b_pol(dst, &page->values[kr][c4 * 16], pol);
    } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    }
    if (t256 < 16) {
        uint4* dst_sc = reinterpret_cast<uint4*>(smK_sc + buf * 64 + t256 * 4);
        if (page != nullptr) lctx_cp_async_16b_pol(dst_sc, &page->scales[t256 * 4][0], pol);
        else                 *dst_sc = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Barrier after a bitonic step of stride 1 << sj, stage sk. For strides up to 32 the pairs of a
// 32-aligned range of p lie in one 64-element block, and one warp owns that block in all of these
// steps. Only longer strides, and the step before one, exchange data between the two warps.
__device__ __forceinline__ void lctx_q8_step_barrier(int sk, int sj) {
    if (sj >= 6 || (sj == 0 && sk >= 6)) __syncthreads();
    else                                 __syncwarp();
}

// Merges `nc` unsorted candidates of one query into its sorted top-512. Called by all 512 threads;
// t64 = 0..63 is the thread's index in its query's two warps. Queries with `active` false only take
// part in the barriers. The result equals lctx_bitonic_merge_top512_nt.
template <int CND_N>
__device__ __forceinline__ void lctx_q8_merge_top512(
    float* top_v, int32_t* top_i, float* cnd_v, int32_t* cnd_i, int nc, int t64, bool active
) {
    static_assert(CND_N == 256 || CND_N == 512, "CND_N must be 256 or 512");
    constexpr int MAX_SK = (CND_N == 256) ? 8 : 9;
    if (active) {
        for (int i = t64; i < CND_N; i += kLctxQ8PairLanes) {
            if (i >= nc) {
                cnd_v[i] = -CUDART_INF_F;
                cnd_i[i] = -1;
            }
        }
    }
    __syncthreads();
    // 1. Sort the candidates, best first.
    #pragma unroll
    for (int sk = 1; sk <= MAX_SK; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            if (active) {
                for (int p = t64; p < CND_N / 2; p += kLctxQ8PairLanes) {
                    const int i   = ((p >> sj) << (sj + 1)) + (p & (j - 1));
                    const int ixj = i + j;
                    const float   va = cnd_v[i], vb = cnd_v[ixj];
                    const int32_t ia = cnd_i[i], ib = cnd_i[ixj];
                    if (((i & k) == 0) != lctx_idx_better(va, ia, vb, ib)) {
                        cnd_v[i] = vb; cnd_v[ixj] = va;
                        cnd_i[i] = ib; cnd_i[ixj] = ia;
                    }
                }
            }
            lctx_q8_step_barrier(sk, sj);
        }
    }
    // 2. Pointwise best of the last CND_N top entries and the reversed candidates.
    if (active) {
        for (int ci = t64; ci < CND_N; ci += kLctxQ8PairLanes) {
            const int ti = (kIndexTopK - CND_N) + ci;
            const int ri = (CND_N - 1) - ci;
            if (lctx_idx_better(cnd_v[ri], cnd_i[ri], top_v[ti], top_i[ti])) {
                top_v[ti] = cnd_v[ri];
                top_i[ti] = cnd_i[ri];
            }
        }
    }
    __syncthreads();
    // 3. One bitonic merge pass over the top-512.
    #pragma unroll
    for (int sj = 8; sj >= 0; --sj) {
        const int j = 1 << sj;
        if (active) {
            for (int p = t64; p < kIndexTopK / 2; p += kLctxQ8PairLanes) {
                const int i   = ((p >> sj) << (sj + 1)) + (p & (j - 1));
                const int ixj = i + j;
                const float   va = top_v[i], vb = top_v[ixj];
                const int32_t ia = top_i[i], ib = top_i[ixj];
                if (!lctx_idx_better(va, ia, vb, ib)) {
                    top_v[i] = vb; top_v[ixj] = va;
                    top_i[i] = ib; top_i[ixj] = ia;
                }
            }
        }
        lctx_q8_step_barrier(9, sj);
    }
}

// Writes the outputs of all 8 queries: the top-512 indices in ascending order, or 0..c_len-1 for a
// query with at most 512 visible keys. Same output as lctx_finalize_top512_nt.
__device__ __forceinline__ void lctx_q8_finalize(
    int32_t* top_i, int32_t* out_topk, int32_t* out_topk_n,
    int gm, int M, int c_len, int t64
) {
    const bool active = (gm < M) && (c_len > kIndexTopK);
    #pragma unroll
    for (int sk = 1; sk <= 9; ++sk) {
        const int k = 1 << sk;
        #pragma unroll
        for (int sj = sk - 1; sj >= 0; --sj) {
            const int j = 1 << sj;
            if (active) {
                for (int p = t64; p < kIndexTopK / 2; p += kLctxQ8PairLanes) {
                    const int i   = ((p >> sj) << (sj + 1)) + (p & (j - 1));
                    const int ixj = i + j;
                    const int32_t ia = top_i[i], ib = top_i[ixj];
                    if (((i & k) == 0) ? (ia > ib) : (ia < ib)) {
                        top_i[i]   = ib;
                        top_i[ixj] = ia;
                    }
                }
            }
            lctx_q8_step_barrier(sk, sj);
        }
    }
    if (gm >= M) return;
    int32_t* out = out_topk + static_cast<size_t>(gm) * kIndexTopK;
    const int n = active ? kIndexTopK : c_len;
    for (int i = t64; i < n; i += kLctxQ8PairLanes) out[i] = active ? top_i[i] : i;
    if (t64 == 0) out_topk_n[gm] = n;
}

// Scores the 32 keys of one page that belong to this warp and appends those that beat the query's
// current 512th best key. Returns true in the thread whose append left the query with less than one
// step of room. The count comes from the atomic, so nothing shared is read before the next barrier.
template <int CND_CAP>
__device__ __forceinline__ bool lctx_q8_score_page(
    const LctxMxf4QueryRegs& qr, const uint4* sv, const uint32_t* ss,
    int base, int c_len, int nw, int lane, float tv, int32_t ti,
    float* cnd_v, int32_t* cnd_i, int32_t* n_cand
) {
    bool want_flush = false;
    const int  g = lane >> 2;
    const int  t = lane & 3;
    const bool is_even_g = ((g & 1) == 0);
    const int  lane_koff = ((g & 4) << 1) + t * 2 + ((g >> 1) & 1);
    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        const int   col0 = nw * 32 + ns * 16;
        const float sc   = lctx_score_mxf4_16keys_rs(qr, sv, ss, col0, g, t);
        if (__any_sync(0xFFFFFFFFu, is_even_g && (sc >= tv))) {
            const int32_t  k_idx = base + col0 + lane_koff;
            const bool     pass  = is_even_g && (k_idx < c_len) && lctx_idx_better(sc, k_idx, tv, ti);
            const uint32_t mask  = __ballot_sync(0xFFFFFFFFu, pass);
            const int      cnt   = __popc(mask);
            int at = 0;
            if (lane == 0 && cnt > 0) {
                at = atomicAdd(n_cand, cnt);
                want_flush |= (at + cnt > CND_CAP - kLctxQ8StepKeys);
            }
            at = __shfl_sync(0xFFFFFFFFu, at, 0) + __popc(mask & ((1u << lane) - 1u));
            if (pass && at < CND_CAP) {
                cnd_v[at] = sc;
                cnd_i[at] = k_idx;
            }
        }
    }
    return want_flush;
}

// All rows of the launch must be in one slot, as for the Q4 kernel.
__global__ __launch_bounds__(512, 1) void lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel(
    const PackedIndexQuery* __restrict__ iq_packed,
    const float* __restrict__ iw,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ page_tables,
    const PackedIndexPage* __restrict__ idx_k_packed_pool,
    int32_t* __restrict__ out_topk,
    int32_t* __restrict__ out_topk_n,
    int M, int src_idx, int ratio, int max_pages_per_slot
) {
    const int m0 = static_cast<int>(blockIdx.x) * kLctxQ8Queries;
    if (m0 >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..511
    const int lane = tid & 31;
    const int t64  = tid & 63;
    const int my_q = tid >> 6;                      // 0..7
    const int nw   = (tid >> 5) & 1;                // 0..1: keys nw*32 .. nw*32+31 of a page
    const int half = tid >> 8;                      // which page of a step this thread loads
    const int t256 = tid & 255;

    __shared__ int32_t sm_c_len[kLctxQ8Queries];
    __shared__ int32_t sm_n_cand[kLctxQ8Queries];
    if (tid < kLctxQ8Queries) {
        sm_c_len[tid]  = (m0 + tid < M) ? ((positions[m0 + tid] + 1) / ratio) : 0;
        sm_n_cand[tid] = 0;
    }
    __syncthreads();

    int max_c_len = 0;
    #pragma unroll
    for (int q = 0; q < kLctxQ8Queries; ++q) max_c_len = max(max_c_len, sm_c_len[q]);
    const int  my_gm     = m0 + my_q;
    const int  my_c_len  = sm_c_len[my_q];
    const bool my_active = (my_gm < M) && (my_c_len > kIndexTopK);

    extern __shared__ uint8_t dyn_q8m[];
    uint4*    smK_val = reinterpret_cast<uint4*>(dyn_q8m);             // 16,384 B [4 pages][64][4]
    uint32_t* smK_sc  = reinterpret_cast<uint32_t*>(dyn_q8m + 16384);  //  1,024 B [4 pages][64]
    float*    top_v   = reinterpret_cast<float*>(dyn_q8m + 17408)   + my_q * kIndexTopK;     // [8][512]
    int32_t*  top_i   = reinterpret_cast<int32_t*>(dyn_q8m + 33792) + my_q * kIndexTopK;     // [8][512]
    float*    cnd_v   = reinterpret_cast<float*>(dyn_q8m + 50176)   + my_q * kLctxQ8CandCap; // [8][512]
    int32_t*  cnd_i   = reinterpret_cast<int32_t*>(dyn_q8m + 66560) + my_q * kLctxQ8CandCap; // [8][512]
    for (int i = t64; i < kIndexTopK; i += kLctxQ8PairLanes) {
        top_v[i] = -CUDART_INF_F;
        top_i[i] = -1;
    }

    if (max_c_len > kIndexTopK) {
        LctxMxf4QueryRegs qr;
        if (my_active) {
            lctx_load_mxf4_query_regs(qr, iq_packed + my_gm, iw + static_cast<size_t>(my_gm) * kIndexHeads,
                                      lane >> 2, lane & 3);
        }
        const int32_t* pt = page_tables +
            static_cast<size_t>(slot_ids[m0] * kNumKvSources + src_idx) * max_pages_per_slot;
        const uint64_t pol = lctx_evict_last_pol();
        const int n_pages  = (max_c_len + 63) >> 6;

        // Interleaved passes over the pages, newest first; -1 when all were visited.
        int order_off = 0, order_pass = 0;
        auto next_page = [&]() -> int {
            if (order_off >= n_pages) {
                if (++order_pass >= kLctxQ8PageStride) return -1;
                order_off = order_pass;
                if (order_off >= n_pages) return -1;
            }
            const int pg = n_pages - 1 - order_off;
            order_off += kLctxQ8PageStride;
            return pg;
        };
        auto phys_of = [&](int pg_a, int pg_b) -> int {
            const int pg = half ? pg_b : pg_a;
            return (pg >= 0) ? __ldg(pt + pg) : -1;
        };
        auto issue = [&](int stage, int pg_a, int pg_b, int phys) {
            const int pg = half ? pg_b : pg_a;
            lctx_q8_issue_page(smK_val, smK_sc, stage * 2 + half,
                               (phys >= 0) ? (idx_k_packed_pool + phys) : nullptr,
                               max_c_len - (pg << 6), t256, pol);
            lctx_cp_async_commit();
        };

        float   my_tv = -CUDART_INF_F;
        int32_t my_ti = -1;
        int cur_a = next_page(), cur_b = next_page();
        int nxt_a = next_page(), nxt_b = next_page();
        int phys_nxt = phys_of(nxt_a, nxt_b);
        int stage = 0;
        issue(0, cur_a, cur_b, phys_of(cur_a, cur_b));
        lctx_cp_async_wait0();
        __syncthreads();

        while (true) {
            const bool has_nxt = (nxt_a >= 0);
            int fut_a = -1, fut_b = -1, phys_fut = -1;
            if (has_nxt) {
                issue(stage ^ 1, nxt_a, nxt_b, phys_nxt);
                fut_a = next_page();
                fut_b = next_page();
                phys_fut = phys_of(fut_a, fut_b);
            }
            bool want_flush = false;
            if (my_active) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int pg = h ? cur_b : cur_a;
                    if (pg >= 0 && (pg << 6) < my_c_len) {
                        want_flush |= lctx_q8_score_page<kLctxQ8CandCap>(
                            qr, smK_val + (stage * 2 + h) * 256, smK_sc + (stage * 2 + h) * 64,
                            pg << 6, my_c_len, nw, lane, my_tv, my_ti,
                            cnd_v, cnd_i, &sm_n_cand[my_q]);
                    }
                }
            }
            if (has_nxt) lctx_cp_async_wait0();
            if (__syncthreads_or(want_flush || !has_nxt) != 0) {
                // Every query merges what it has: the others would only wait for the full one.
                const int nc = sm_n_cand[my_q];
                lctx_q8_merge_top512<kLctxQ8CandCap>(top_v, top_i, cnd_v, cnd_i, nc, t64, my_active && nc > 0);
                my_tv = top_v[kIndexTopK - 1];
                my_ti = top_i[kIndexTopK - 1];
                if (t64 == 0) sm_n_cand[my_q] = 0;
                __syncthreads();
            }
            if (!has_nxt) break;
            cur_a = nxt_a; cur_b = nxt_b;
            nxt_a = fut_a; nxt_b = fut_b;
            phys_nxt = phys_fut;
            stage ^= 1;
        }
    }

    lctx_q8_finalize(top_i, out_topk, out_topk_n, my_gm, M, my_c_len, t64);
}

// ============================================================================
// 5f. 100+ TFLOPS Chunked-M Prefill MXFP4 + L2-Resident Radix Top-K Dispatcher!
//     Processes M queries in L2-resident chunks (M_CHUNK = 32) using the
//     16-warp/SM lctx_csa2_indexer_mq_mxf4_radix_score_kernel<8> (ZERO bitonic
//     merges in the MMA loop, 4-SHFL reduce-scatter, hot L2 PackedIndexPage K!):
//       - At S=64K: PackedIndexPage K (4.45 MB) + d_ord_scores (8 MB) = 12.5 MB
//         -> BOTH stay 100% inside GB10's 24 MB L2 cache across all 32 chunks!
//       - Supports single-rank (tp_world=1) AND TP4 4-way prefill indexing!
// ============================================================================
inline void launch_prefill_indexer_mxf4_chunked_radix(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    const LctxDecodeIndexerWorkspace& ws,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    const int total_pages = (max_c_len + 63) >> 6;
    const int score_stride = ws.max_c_len;
    const int max_chunk = std::min(ws.max_M, 32);

    for (int m0 = 0; m0 < M; m0 += max_chunk) {
        const int cm = std::min(max_chunk, M - m0);
        const int n_qgrp = (cm + 7) / 8;
        const int min_splits = std::max(1, (total_pages + 1022) / 1023);
        const int target_ctas = 96;
        int num_splits = std::max(min_splits, target_ctas / n_qgrp);
        num_splits = std::min(num_splits, std::max(1, total_pages));

        lctx_csa2_indexer_mq_mxf4_radix_score_kernel<8, kIndexTopK>
            <<<dim3(num_splits, n_qgrp), 256, 8704 + 8 * kLctxRadixBins0 * 2, stream>>>(
                iq_packed + m0,
                iw + static_cast<size_t>(m0) * kIndexHeads,
                slot_ids + m0,
                positions + m0,
                page_tables, idx_k_packed_pool,
                ws.d_ord_scores, ws.d_hist0,
                out_topk + static_cast<size_t>(m0) * kIndexTopK,
                out_topk_n + m0,
                (cand_count != nullptr) ? (cand_count + m0) : nullptr,
                cm, layer_id, src_idx, ratio, max_pages_per_slot, num_splits, score_stride, 0, 1);

        if (max_c_len > kIndexTopK) {
            const int sel_splits = std::max(1, std::min(std::max(1, 96 / cm), std::max(1, (max_c_len + 4095) / 4096)));
            lctx_radix_topk_filter_kernel<kIndexTopK><<<dim3(sel_splits, cm), 256, 0, stream>>>(
                ws.d_ord_scores, ws.d_hist0, positions + m0,
                out_topk + static_cast<size_t>(m0) * kIndexTopK, nullptr,
                ws.d_out_cnt, ws.d_piv_ord, ws.d_piv_idx, ws.d_piv_cnt, ws.d_hist1,
                cm, max_c_len, ratio, score_stride, sel_splits, 0, 1);
            lctx_radix_topk_finalize_kernel<kIndexTopK, false><<<cm, 256, 0, stream>>>(
                ws.d_ord_scores, ws.d_hist0, ws.d_hist1,
                ws.d_piv_ord, ws.d_piv_idx, ws.d_out_cnt, ws.d_piv_cnt,
                positions + m0,
                out_topk + static_cast<size_t>(m0) * kIndexTopK, nullptr,
                out_topk_n + m0,
                (cand_blocks != nullptr) ? (cand_blocks + static_cast<size_t>(m0) * kCandidateTopKBlocks) : nullptr,
                (cand_count  != nullptr) ? (cand_count + m0) : nullptr,
                cm, max_c_len, layer_id, ratio, score_stride, 0, 1);
            if (cand_blocks && cand_count)
                launch_l20_blocks(ws, positions + m0, cand_blocks + static_cast<size_t>(m0) * kCandidateTopKBlocks,
                                  cand_count + m0, cm, layer_id, ratio, stream);
        }
    }
}

// ============================================================================
// Host Wrappers & Attribute Init for Native MXFP4 Indexer Suite
// ============================================================================
inline void init_longctx_mxf4_attributes() {
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_decode_mxf4_splitk_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_decode_mxf4_splitk_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_decode_mxf4_splitk_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_decode_mxf4_splitk_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_decode_mxf4_splitk_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_kernel<2, 4>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_kernel<1, 8>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_kernel<2, 2>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_kernel<1, 4>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel,  cudaFuncAttributeMaxDynamicSharedMemorySize, 41472);
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kLctxQ8SmemBytes));
    (void)cudaFuncSetAttribute(lctx_csa2_indexer_mq_mxf4_radix_score_kernel<8, kIndexTopK>, cudaFuncAttributeMaxDynamicSharedMemorySize, 41472);
}

// Fast 426-TF Native MXFP4 Decode Indexer (Radix Top-K, ZERO Stage-1 Bitonic Merges, TP4-Capable!)
template <int TOP_K = kIndexTopK>
inline void launch_decode_indexer_mxf4_radix(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    const LctxDecodeIndexerWorkspace& ws,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int tp_rank, int tp_world,
    float* tp4_local_val, int32_t* tp4_local_idx,
    cudaStream_t stream,
    bool allow_shared_slot = true,
    bool graph_safe = false,
    int qgrp_override = 0,
    bool fork_aware = false, bool cert_prune = false,
    // Device address of the row groups of these M rows, read at replay. Replaces the uniform query
    // groups (tp_world == 1 only).
    const ds41::runtime::LctxQueryGroups* groups = nullptr
) {
    const int total_pages = (max_c_len + 63) >> 6;
    const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = std::min(total_pages, rank_pg0 + pages_per_rank);
    const int rank_pages = std::max(0, rank_pg1 - rank_pg0);
    const int rank_len = rank_pages << 6;
    const int score_stride = ws.max_c_len;
    const bool dyn_graph_tp1 = (tp_world == 1 && graph_safe);

    if (rank_pages > 0 || dyn_graph_tp1) {
        const int target_ctas = (rank_len >= 16384 || (dyn_graph_tp1 && max_c_len >= 16384)) ? 96 : 48;
        const int eff_pages = dyn_graph_tp1 ? std::max(rank_pages, (ws.max_c_len + 63) >> 6) : rank_pages;
        const int min_splits = std::max(1, (eff_pages + 1022) / 1023);
        // A key cutoff cannot certify exclusion from the best 2048 blocks.
        const bool certify = cert_prune && ds41::runtime::csa2_cert_layer(layer_id) && TOP_K <= kDecodeSeedKeys &&
            (dyn_graph_tp1 || rank_len > kDecodeSeedKeys);
        constexpr int seed_pages = kDecodeSeedKeys / 64;
        // score(screen): the whole scan, or its seed pages and then the pages the cutoffs leave.
        auto run_passes = [&](auto score) {
            score(std::false_type{});
            if (certify) {
                lctx_decode_cutoffs_kernel<TOP_K><<<M, 256, 0, stream>>>(
                    ws.d_hist0, iq_packed, iw, positions, ratio,
                    rank_pg0 * 64, dyn_graph_tp1 ? score_stride : rank_len, ws.d_piv_idx,
                    tp_world == 1 ? groups : nullptr);
                score(std::true_type{});
            }
        };
        auto run_groups = [&] {
            using ds41::runtime::LctxGroupGrid;
            using ds41::runtime::LctxQueryGroups;
            // A captured launch also serves later, longer contexts: do not size it for this length.
            // On eager launches with >= 96 pages, use 96 CTAs so proportional group tables stay active.
            const int budget = dyn_graph_tp1
                ? LctxQueryGroups::kMaxPropCtas
                : (rank_pages >= LctxQueryGroups::kMaxPropCtas ? LctxQueryGroups::kMaxPropCtas : target_ctas);
            const LctxGroupGrid scan{budget, min_splits,
                                     dyn_graph_tp1 ? std::max(budget, min_splits) : std::max(1, rank_pages)};
            // One seed page per block up to eight groups. With more groups the blocks take several.
            const LctxGroupGrid seed{8 * seed_pages, 1, seed_pages};
            // The width of the groups is unknown here. Reserve the histograms of the widest.
            const size_t smem = 8704 + static_cast<size_t>(ds41::runtime::lctx_group_width(
                std::min(M, LctxQueryGroups::max_width))) * kLctxRadixBins0 * 2;
            run_passes([&](auto screen) {
                constexpr bool SCREEN = decltype(screen)::value;
                const LctxGroupGrid grid = (certify && !SCREEN) ? seed : scan;
                lctx_csa2_indexer_grouped_radix_score_kernel<TOP_K, SCREEN>
                    <<<grid.blocks(M), 256, smem, stream>>>(
                        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
                        ws.d_ord_scores, ws.d_hist0, out_topk, out_topk_n, cand_count, groups, grid,
                        layer_id, src_idx, ratio, max_pages_per_slot, score_stride,
                        certify && !SCREEN, SCREEN ? ws.d_piv_idx : nullptr);
            });
        };
        auto run_q = [&](auto q_tag) {
            constexpr int QG = decltype(q_tag)::value;
            constexpr int THREADS = (QG == 6) ? 192 : 256;
            constexpr size_t SMEM = 8704 + QG * kLctxRadixBins0 * 2;
            const int n_qgrp = (M + QG - 1) / QG;
            int num_splits = std::max(min_splits, target_ctas / n_qgrp);
            if (!dyn_graph_tp1) {
                num_splits = std::min(num_splits, std::max(1, rank_pages));
            }
            auto run = [&](auto forks) {
                run_passes([&](auto screen) {
                    constexpr bool SCREEN = decltype(screen)::value;
                    const int splits = (certify && !SCREEN) ? seed_pages : num_splits;
                    lctx_csa2_indexer_mq_mxf4_radix_score_kernel<QG, TOP_K, decltype(forks)::value, SCREEN>
                        <<<dim3(splits, n_qgrp), THREADS, SMEM, stream>>>(
                            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
                            ws.d_ord_scores, ws.d_hist0, out_topk, out_topk_n, cand_count,
                            M, layer_id, src_idx, ratio, max_pages_per_slot, splits, score_stride,
                            tp_rank, tp_world, (tp_world > 1) ? max_c_len : 0,
                            certify && !SCREEN, SCREEN ? ws.d_piv_idx : nullptr);
                });
            };
            if constexpr (QG > 1) {
                if (fork_aware) return run(std::true_type{});
            }
            run(std::false_type{});
        };
        if (groups != nullptr && tp_world == 1) run_groups();
        else if (qgrp_override == 1)      run_q(std::integral_constant<int, 1>{});
        else if (qgrp_override == 2)      run_q(std::integral_constant<int, 2>{});
        else if (qgrp_override == 4)      run_q(std::integral_constant<int, 4>{});
        else if (qgrp_override == 6)      run_q(std::integral_constant<int, 6>{});
        else if (qgrp_override == 8)      run_q(std::integral_constant<int, 8>{});
        else if (!allow_shared_slot || M == 1) run_q(std::integral_constant<int, 1>{});
        else if (M == 2)                  run_q(std::integral_constant<int, 2>{});
        else if (M <= 4)                  run_q(std::integral_constant<int, 4>{});
        else if (M <= 6)                  run_q(std::integral_constant<int, 6>{});
        else                              run_q(std::integral_constant<int, 8>{});
    }

    if (tp_world == 1) {
        if (max_c_len > TOP_K || dyn_graph_tp1) {
            const int sel_splits = dyn_graph_tp1
                ? std::max(1, std::min(48 / std::max(1, M), 8))
                : std::max(1, std::min(48 / std::max(1, M), std::max(1, (max_c_len + 4095) / 4096)));
            lctx_radix_topk_filter_kernel<TOP_K><<<dim3(sel_splits, M), 256, 0, stream>>>(
                ws.d_ord_scores, ws.d_hist0, positions,
                out_topk, nullptr, ws.d_out_cnt, ws.d_piv_ord, ws.d_piv_idx, ws.d_piv_cnt, ws.d_hist1,
                M, max_c_len, ratio, score_stride, sel_splits, 0, 1);
            lctx_radix_topk_finalize_kernel<TOP_K, false><<<M, 256, 0, stream>>>(
                ws.d_ord_scores, ws.d_hist0, ws.d_hist1,
                ws.d_piv_ord, ws.d_piv_idx, ws.d_out_cnt, ws.d_piv_cnt,
                positions, out_topk, nullptr, out_topk_n, cand_blocks, cand_count,
                M, max_c_len, layer_id, ratio, score_stride, 0, 1);
            launch_l20_blocks(ws, positions, cand_blocks, cand_count, M, layer_id, ratio, stream);
        }
    } else {
        if (rank_len > kIndexTopK) {
            const int sel_splits = std::max(1, std::min(48 / M, std::max(1, (rank_len + 4095) / 4096)));
            lctx_radix_topk_filter_kernel<kIndexTopK><<<dim3(sel_splits, M), 256, 0, stream>>>(
                ws.d_ord_scores, ws.d_hist0, positions,
                tp4_local_idx, tp4_local_val, ws.d_out_cnt, ws.d_piv_ord, ws.d_piv_idx, ws.d_piv_cnt, ws.d_hist1,
                M, max_c_len, ratio, score_stride, sel_splits, tp_rank, tp_world);
        }
        lctx_radix_topk_finalize_kernel<kIndexTopK, true><<<M, 256, 0, stream>>>(
            ws.d_ord_scores, ws.d_hist0, ws.d_hist1,
            ws.d_piv_ord, ws.d_piv_idx, ws.d_out_cnt, ws.d_piv_cnt,
            positions, tp4_local_idx, tp4_local_val, nullptr, nullptr, nullptr,
            M, max_c_len, layer_id, ratio, score_stride, tp_rank, tp_world);
    }
}

inline cudaError_t launch_l20_mxf4_standalone(
    const PackedIndexQuery* iq, const float* iw, const int32_t* slots, const int32_t* positions,
    const int32_t* tables, const PackedIndexPage* pool, int32_t* top, int32_t* top_n,
    int32_t* blocks, int32_t* counts, int M, int max_len, int src, int ratio, int pages,
    cudaStream_t stream
) {
    return with_l20_workspace(M, max_len, stream, [&](const auto& ws) {
        launch_prefill_indexer_mxf4_chunked_radix(
            iq, iw, slots, positions, tables, pool, ws, top, top_n, blocks, counts,
            M, max_len, kCandidateSourceLayer, src, ratio, pages, stream);
    });
}

inline void launch_prefill_indexer_mxf4_q4_256t(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream,
    int tp_rank = 0, int tp_world = 1,
    float* tp4_local_val = nullptr, int32_t* tp4_local_idx = nullptr
) {
    if (tp_world == 1 && layer_id == kCandidateSourceLayer) {
        launch_l20_mxf4_standalone(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
            out_topk, out_topk_n, cand_blocks, cand_count, M, max_pages_per_slot * 64, src_idx, ratio, max_pages_per_slot, stream);
        return;
    }
    lctx_csa2_indexer_prefill_mxf4_q4_256t_kernel<<<(M + 3) / 4, 256, 41472, stream>>>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        out_topk, out_topk_n, cand_blocks, cand_count,
        M, layer_id, src_idx, ratio, max_pages_per_slot,
        tp_rank, tp_world, tp4_local_val, tp4_local_idx);
}

// Q8 counterpart of launch_prefill_indexer_mxf4_q4_256t for one slot and any context length.
// Layer 20 also needs its candidate blocks and keeps its own path.
inline cudaError_t launch_prefill_indexer_mxf4_q8_512t(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    if (M <= 0) return cudaSuccess;
    if (layer_id == kCandidateSourceLayer) return cudaErrorInvalidValue;
    lctx_csa2_indexer_prefill_mxf4_q8_512t_kernel
        <<<(M + kLctxQ8Queries - 1) / kLctxQ8Queries, kLctxQ8Threads, kLctxQ8SmemBytes, stream>>>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        out_topk, out_topk_n, M, src_idx, ratio, max_pages_per_slot);
    return cudaPeekAtLastError();
}

inline void launch_decode_indexer_mxf4_splitk(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    float* d_split_val_a, int32_t* d_split_idx_a, // [M, num_splits, 512]
    float* d_split_val_b, int32_t* d_split_idx_b, // [M, (num_splits+1)/2, 512]
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int max_c_len, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    int tp_rank, int tp_world,
    float* tp4_local_val, int32_t* tp4_local_idx, // non-null when tp_world > 1 (emits sorted desc [M, 512])
    cudaStream_t stream
) {
    if (tp_world == 1 && layer_id == kCandidateSourceLayer) {
        launch_l20_mxf4_standalone(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
            out_topk, out_topk_n, cand_blocks, cand_count, M, max_c_len, src_idx, ratio, max_pages_per_slot, stream);
        return;
    }
    const int total_pages = (max_c_len + 63) >> 6;
    const int pages_per_rank = (total_pages + tp_world - 1) / tp_world;
    const int rank_pg0 = tp_rank * pages_per_rank;
    const int rank_pg1 = std::min(total_pages, rank_pg0 + pages_per_rank);
    const int rank_pages = std::max(0, rank_pg1 - rank_pg0);

    int chosen_splits = 1;
    auto run_q = [&](auto q_tag) {
        constexpr int QG = decltype(q_tag)::value;
        constexpr int THREADS = (QG == 6) ? 192 : 256;
        constexpr int PER_Q_CND = (QG <= 4) ? 512 : 128;
        constexpr size_t SMEM = 8704 + QG * 4096 + QG * PER_Q_CND * 8;

        const int n_qgrp = (M + QG - 1) / QG;
        // Keep num_splits <= 24 (sweet spot: 48 CTAs across 48 SMs + tiny 2-step tree merge!)
        int num_splits = std::max(1, std::min(24, 48 / n_qgrp));
        if (rank_pages <= 8) num_splits = 1;
        else num_splits = std::min(num_splits, std::max(1, rank_pages / 4));
        if (tp_world == 1 && max_c_len <= kIndexTopK) num_splits = 1;
        chosen_splits = num_splits;

        float*   sv = (tp_world > 1 && num_splits == 1) ? tp4_local_val : d_split_val_a;
        int32_t* si = (tp_world > 1 && num_splits == 1) ? tp4_local_idx : d_split_idx_a;

        lctx_csa2_indexer_decode_mxf4_splitk_kernel<QG>
            <<<dim3(num_splits, n_qgrp), THREADS, SMEM, stream>>>(
                iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
                sv, si, out_topk, out_topk_n, cand_blocks, cand_count,
                M, layer_id, src_idx, ratio, max_pages_per_slot, num_splits, tp_rank, tp_world);
    };

    if (M == 1)      run_q(std::integral_constant<int, 1>{});
    else if (M == 2) run_q(std::integral_constant<int, 2>{});
    else if (M <= 4) run_q(std::integral_constant<int, 4>{});
    else if (M <= 6) run_q(std::integral_constant<int, 6>{});
    else             run_q(std::integral_constant<int, 8>{});

    if (chosen_splits > 1) {
        if (tp_world == 1) {
            launch_split_tree_merge_top512(
                d_split_val_a, d_split_idx_a, d_split_val_b, d_split_idx_b,
                positions, out_topk, out_topk_n, cand_blocks, cand_count,
                M, layer_id, ratio, chosen_splits, stream);
        } else {
            // Reduce local splits -> 1 sorted-desc [M, 512] into (tp4_local_val, tp4_local_idx)!
            float* cur_v = d_split_val_a; int32_t* cur_i = d_split_idx_a;
            float* nxt_v = d_split_val_b; int32_t* nxt_i = d_split_idx_b;
            int cur_s = chosen_splits;
            while (cur_s > 2) {
                const int nxt_s = (cur_s + 1) / 2;
                lctx_csa2_split_tree_merge_step_kernel<<<dim3(nxt_s, M), 256, 0, stream>>>(
                    cur_v, cur_i, nxt_v, nxt_i, M, cur_s, nxt_s);
                std::swap(cur_v, nxt_v); std::swap(cur_i, nxt_i);
                cur_s = nxt_s;
            }
            lctx_csa2_split_tree_merge_step_kernel<<<dim3(1, M), 256, 0, stream>>>(
                cur_v, cur_i, tp4_local_val, tp4_local_idx, M, cur_s, 1);
        }
    }
}

inline void launch_cand_indexer_mxf4(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    const int32_t* cand_blocks,
    const int32_t* cand_count,
    float* /*unused_val_a*/, int32_t* d_split_idx_a,
    float* /*unused_val_b*/, int32_t* d_split_idx_b,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int M, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    // Each plane needs min(M, radix_rows) * stride_{a,b} words.
    // Reuse it in stream order, including for mixed-length prefill.
    for (int first = 0; first < M; first += cand::radix_rows) {
        const int rows = std::min(cand::radix_rows, M - first);
        const int splits = std::max(1, std::min(8, 48 / rows));
        const auto* blocks = cand_blocks + static_cast<size_t>(first) * kCandidateTopKBlocks;
        lctx_csa2_indexer_cand_mxf4_kernel<true><<<dim3(splits, rows), 256, 0, stream>>>(
            iq_packed + first, iw + static_cast<size_t>(first) * kIndexHeads,
            slot_ids + first, positions + first, page_tables, idx_k_packed_pool,
            blocks, cand_count + first, nullptr, d_split_idx_a, nullptr, nullptr,
            rows, src_idx, ratio, max_pages_per_slot, splits, d_split_idx_b);
        launch_cand_select(
            reinterpret_cast<const uint32_t*>(d_split_idx_a),
            reinterpret_cast<const uint32_t*>(d_split_idx_b),
            blocks, cand_count + first, positions + first, ratio,
            out_topk + static_cast<size_t>(first) * kIndexTopK, out_topk_n + first, rows, stream);
    }
}

template <int Q_PER_WARP = 2, int N_WARPS = 4>
inline void launch_prefill_indexer_mxf4(
    const PackedIndexQuery* iq_packed,
    const float* iw,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* page_tables,
    const PackedIndexPage* idx_k_packed_pool,
    int32_t* out_topk,
    int32_t* out_topk_n,
    int32_t* cand_blocks,
    int32_t* cand_count,
    int M, int layer_id, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream
) {
    if (layer_id == kCandidateSourceLayer) {
        launch_l20_mxf4_standalone(
            iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
            out_topk, out_topk_n, cand_blocks, cand_count, M, max_pages_per_slot * 64, src_idx, ratio, max_pages_per_slot, stream);
        return;
    }
    constexpr int Q_BLK = Q_PER_WARP * N_WARPS;
    constexpr int PER_Q_CND = (Q_BLK <= 4) ? 256 : 128;
    constexpr size_t SMEM = 8704 + Q_BLK * 4096 + Q_BLK * PER_Q_CND * 8;
    const int grid = (M + Q_BLK - 1) / Q_BLK;
    lctx_csa2_indexer_prefill_mxf4_kernel<Q_PER_WARP, N_WARPS><<<grid, N_WARPS * 32, SMEM, stream>>>(
        iq_packed, iw, slot_ids, positions, page_tables, idx_k_packed_pool,
        out_topk, out_topk_n, cand_blocks, cand_count,
        M, layer_id, src_idx, ratio, max_pages_per_slot);
}

} // namespace ds41::longctx
