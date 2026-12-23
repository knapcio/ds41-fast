#pragma once

// ============================================================================
// include/ds41_cuda_primitives.cuh — Shared CUDA Device Primitives
//
// Consolidates genuinely identical device-side UE8M0 conversion, FP8 (E4M3)
// quantization/dequantization, and Blackwell/Hopper L2 cache-policy PTX
// helpers across `include/`, `src/runtime/`, and `kernels/`.
//
// IMPORTANT:
//   - Include at GLOBAL scope only (never first inside an anonymous namespace).
//   - Do NOT alter `asm volatile` or `"memory"` clobber qualifiers; every body
//     here is verbatim identical to the consolidated callers for 0-ULP and
//     zero SASS diff on Blackwell GB10 (sm_121a).
//   - Kernel-specialized variants (e.g., non-volatile createpolicy, extra
//     clobbers, clamping/NaN-preserving variants, or host+device helpers)
//     intentionally remain local to their respective headers.
// ============================================================================

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

#define DS41_PRIM __device__ __forceinline__
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define DS41_PRIM_L2 1
#else
#define DS41_PRIM_L2 0
#endif
#if defined(__CUDA_ARCH__) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define DS41_HAS_PTX92_DEQUANT 1
#else
#define DS41_HAS_PTX92_DEQUANT 0
#endif

namespace ds41::prim {

// ----------------------------------------------------------------------------
// UE8M0 & FP8 (E4M3) Numeric Primitives
// ----------------------------------------------------------------------------

DS41_PRIM float ue8m0_to_float(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return __uint_as_float(0x00400000u); // exact 2^-127
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

DS41_PRIM float ue8m0_to_inv_float(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}

DS41_PRIM __nv_bfloat162 u32_to_bf16x2(uint32_t v) {
    __nv_bfloat162 r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

DS41_PRIM uint32_t bf16x2_to_u32(__nv_bfloat162 v) {
    uint32_t r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

// Strict-aliasing-clean vectorized global load/store primitives (alignment-contracted:
// caller guarantees 16B/8B/4B alignment per tensor tile/stride layout).
DS41_PRIM uint4 ld_global_nc_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

DS41_PRIM void st_global_u4(void* ptr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

DS41_PRIM void st_global_u2(void* ptr, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

DS41_PRIM void st_global_u32(void* ptr, uint32_t v) {
    asm volatile("st.global.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v) : "memory");
}

DS41_PRIM uint8_t ue8m0_from_amax_fp8_stock(float amax) {
    float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

DS41_PRIM uint8_t ue8m0_from_amax_fp8(float amax) {
#if DS41_HAS_PTX92_DEQUANT
    // raw is in [~2.23e-7, ~7.60e35] for all finite/NaN amax (exp in [104, 246])
    // and +Inf iff amax == +Inf. Non-saturating cvt.rp.ue8m0x2.f32 maps +Inf -> 255
    // and computes exact ceil(log2(raw)) + 127 on all finite inputs (0-ULP across 2^32).
    const float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint16_t sf;
    asm("cvt.rp.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf) : "f"(raw), "f"(raw));
    return static_cast<uint8_t>(sf & 0xFFu);
#else
    return ue8m0_from_amax_fp8_stock(amax);
#endif
}

DS41_PRIM uint16_t ue8m0x2_from_amax_fp8(float amax0, float amax1) {
#if DS41_HAS_PTX92_DEQUANT
    const float raw0 = fmaxf(amax0, 1e-4f) * (1.0f / 448.0f);
    const float raw1 = fmaxf(amax1, 1e-4f) * (1.0f / 448.0f);
    uint16_t sf01;
    asm("cvt.rp.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf01) : "f"(raw1), "f"(raw0));
    return sf01;
#else
    return static_cast<uint16_t>(ue8m0_from_amax_fp8(amax0)) |
           (static_cast<uint16_t>(ue8m0_from_amax_fp8(amax1)) << 8);
#endif
}

DS41_PRIM uint8_t ue8m0_from_amax_fp4(float amax) {
    // 6.0 * 2^-126
    const float min_val = 6.0f * __uint_as_float(1u << 23);
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
#if DS41_HAS_PTX92_DEQUANT
    // raw is in [2^-126, ~5.67e37] for all finite/NaN amax (exp in [1, 252])
    // and +Inf iff amax == +Inf. Non-saturating cvt.rp.ue8m0x2.f32 is 0-ULP across 2^32.
    uint16_t sf;
    asm("cvt.rp.ue8m0x2.f32 %0, %1, %2;" : "=h"(sf) : "f"(raw), "f"(raw));
    return static_cast<uint8_t>(sf & 0xFFu);
#else
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
#endif
}

DS41_PRIM uint8_t float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

DS41_PRIM float fp8_e4m3_to_float(uint8_t b) {
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = b;
    return float(f8);
}

// ----------------------------------------------------------------------------
// PTX 9.1 / 9.2 Packed Quantization, Scaled Dequant & Full-Warp Amax Helpers
// (Gated under DS41_HAS_PTX92_DEQUANT so CUDA 13.0 / generic targets use the
//  exact stock fallback; every helper preserves 0-ULP output parity at its
//  documented caller contracts.)
// ----------------------------------------------------------------------------

// Exact packed BF16x2 inverse UE8M0 scale matching ue8m0_to_inv_float (s=254,255 -> 2^-126).
DS41_PRIM uint32_t ue8m0_to_inv_bf16x2_u32(uint8_t s) {
    const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return (inv_exp << 7) | (inv_exp << 23);
}

// Clamped BF16x2 * inv_s -> packed E4M3x2 (0-ULP match to float_to_fp8_e4m3(fmaxf(-448, fminf(448, f * inv_s)))).
// min.bf16x2(+448) maps NaN -> +448 (0x7E); .satfinite clamps <-448/-Inf -> -448 (0xFE) and preserves -0.0 (0x80).
DS41_PRIM uint16_t bf16x2_scale_to_fp8_e4m3x2_clamped(uint32_t b2_u32, uint32_t inv_bf2_u32) {
#if DS41_HAS_PTX92_DEQUANT
    constexpr uint32_t kMaxE4m3Bf2 = 0x43E043E0u; // {+448.0bf16, +448.0bf16}
    uint16_t out;
    asm(
        "{\n\t"
        ".reg .b32 y;\n\t"
        "mul.rn.bf16x2 y, %1, %2;\n\t"
        "min.bf16x2 y, y, %3;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 %0, y;\n\t"
        "}"
        : "=h"(out)
        : "r"(b2_u32), "r"(inv_bf2_u32), "r"(kMaxE4m3Bf2)
    );
    return out;
#else
    const float2 f = __bfloat1622float2(u32_to_bf16x2(b2_u32));
    const float inv_s = __bfloat162float(__low2bfloat16(u32_to_bf16x2(inv_bf2_u32)));
    return static_cast<uint16_t>(float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f.x * inv_s))))
         | (static_cast<uint16_t>(float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f.y * inv_s)))) << 8);
#endif
}

// Clamped 2x BF16x2 * inv_s -> packed uint32_t (4x E4M3 bytes, zero shift/OR pack overhead).
DS41_PRIM uint32_t bf16x4_scale_to_fp8_e4m3x4_clamped(
    uint32_t b0_u32, uint32_t b1_u32, uint32_t inv_bf2_u32
) {
#if DS41_HAS_PTX92_DEQUANT
    constexpr uint32_t kMaxE4m3Bf2 = 0x43E043E0u; // {+448.0bf16, +448.0bf16}
    uint32_t out;
    asm(
        "{\n\t"
        ".reg .b32 y0, y1;\n\t"
        ".reg .b16 p0, p1;\n\t"
        "mul.rn.bf16x2 y0, %1, %3;\n\t"
        "mul.rn.bf16x2 y1, %2, %3;\n\t"
        "min.bf16x2 y0, y0, %4;\n\t"
        "min.bf16x2 y1, y1, %4;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 p0, y0;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 p1, y1;\n\t"
        "mov.b32 %0, {p0, p1};\n\t"
        "}"
        : "=r"(out)
        : "r"(b0_u32), "r"(b1_u32), "r"(inv_bf2_u32), "r"(kMaxE4m3Bf2)
    );
    return out;
#else
    return static_cast<uint32_t>(bf16x2_scale_to_fp8_e4m3x2_clamped(b0_u32, inv_bf2_u32))
         | (static_cast<uint32_t>(bf16x2_scale_to_fp8_e4m3x2_clamped(b1_u32, inv_bf2_u32)) << 16);
#endif
}

// Clamped scalar BF16 * inv_s -> E4M3 byte (0-ULP match to scalar clamped FP8 quant).
DS41_PRIM uint8_t bf16_scale_to_fp8_e4m3_clamped(__nv_bfloat16 b, uint32_t inv_bf2_u32) {
    uint16_t b_u16;
    std::memcpy(&b_u16, &b, sizeof(b_u16));
    const uint16_t pk = bf16x2_scale_to_fp8_e4m3x2_clamped(static_cast<uint32_t>(b_u16), inv_bf2_u32);
    return static_cast<uint8_t>(pk & 0xFFu);
}

// Packed FP32 -> E4M3x2 (clamped: NaN -> +448.0 = 0x7E; preserves FP32 precision, no BF16 double-round).
DS41_PRIM uint16_t float2_to_fp8_e4m3x2_clamped(float lo, float hi) {
#if DS41_HAS_PTX92_DEQUANT
    const float clo = fminf(448.0f, lo);
    const float chi = fminf(448.0f, hi);
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(chi), "f"(clo));
    return out;
#else
    return static_cast<uint16_t>(float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, lo))))
         | (static_cast<uint16_t>(float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, hi)))) << 8);
#endif
}

// Packed FP32 -> E4M3x2 (unclamped: preserves NaN classification matching scalar __nv_fp8_e4m3).
DS41_PRIM uint16_t float2_to_fp8_e4m3x2_unclamped(float lo, float hi) {
#if DS41_HAS_PTX92_DEQUANT
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return static_cast<uint16_t>(float_to_fp8_e4m3(lo))
         | (static_cast<uint16_t>(float_to_fp8_e4m3(hi)) << 8);
#endif
}

// PTX 9.2 hardware MXFP8 (E4M3x2 * UE8M0) -> BF16x2 dequant (guards sc==255 sentinel for 0-ULP).
// When sc==255 (ue8m0_to_float(255) == +0.0f), substitutes scale 127 (1.0) and multiplies by +0.0bf16
// so negative E4M3 -> -0.0bf16, positive E4M3 -> +0.0bf16, and E4M3 NaN remains NaN.
DS41_PRIM uint32_t fp8x2_e4m3_ue8m0_to_bf16x2_u32(uint16_t e4m3x2, uint8_t sc_byte) {
#if DS41_HAS_PTX92_DEQUANT
    const uint8_t eff_sc = (sc_byte == 255u) ? 127u : sc_byte;
    const uint16_t sc16 = static_cast<uint16_t>(eff_sc) | (static_cast<uint16_t>(eff_sc) << 8);
    uint32_t out;
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;" : "=r"(out) : "h"(e4m3x2), "h"(sc16));
    if (sc_byte == 255u) {
        const uint32_t zero_bf2 = 0u;
        asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(out) : "r"(zero_bf2));
    }
    return out;
#else
    const float sc = ue8m0_to_float(sc_byte);
    const float f0 = fp8_e4m3_to_float(static_cast<uint8_t>(e4m3x2 & 0xFFu));
    const float f1 = fp8_e4m3_to_float(static_cast<uint8_t>(e4m3x2 >> 8));
    return bf16x2_to_u32(__floats2bfloat162_rn(f0 * sc, f1 * sc));
#endif
}

DS41_PRIM __nv_bfloat16 fp8_e4m3_ue8m0_to_bf16(uint8_t q, uint8_t sc_byte) {
#if DS41_HAS_PTX92_DEQUANT
    return __low2bfloat16(u32_to_bf16x2(fp8x2_e4m3_ue8m0_to_bf16x2_u32(static_cast<uint16_t>(q), sc_byte)));
#else
    return __float2bfloat16(fp8_e4m3_to_float(q) * ue8m0_to_float(sc_byte));
#endif
}

// Hardware FP4 E2M1 scalar/packed quantizers (0-ULP match to encode_fp4_e2m1_nibble across all 2^32 floats):
//   - __fadd_rn(x, 0.0f) canonicalizes -0.0f -> +0.0f (nibble 0) while keeping -0.1f negative (nibble 8).
//   - fminf(6.0f, ...) maps any NaN -> +6.0f (nibble 7); .satfinite maps <-6/-Inf -> -6 (0xF).
DS41_PRIM uint8_t float_to_fp4_e2m1_nibble(float scaled) {
#if DS41_HAS_PTX92_DEQUANT
    const float c = fminf(6.0f, __fadd_rn(scaled, 0.0f));
    uint16_t pk;
    asm(
        "{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\t"
        "mov.b16 %0, {q, 0};\n\t"
        "}"
        : "=h"(pk)
        : "f"(0.0f), "f"(c)
    );
    return static_cast<uint8_t>(pk & 0xFu);
#else
    const float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    const uint8_t sign = (s < 0.0f) ? 8u : 0u;
    const float mag = fabsf(s);
    uint8_t code;
    if (mag <= 0.25f)      code = 0u;
    else if (mag < 0.75f)  code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag < 1.75f)  code = 3u;
    else if (mag <= 2.5f)  code = 4u;
    else if (mag < 3.5f)   code = 5u;
    else if (mag <= 5.0f)  code = 6u;
    else                   code = 7u;
    return static_cast<uint8_t>(sign | code);
#endif
}

DS41_PRIM uint8_t float2_to_fp4_e2m1x2(float lo, float hi) {
#if DS41_HAS_PTX92_DEQUANT
    const float clo = fminf(6.0f, __fadd_rn(lo, 0.0f));
    const float chi = fminf(6.0f, __fadd_rn(hi, 0.0f));
    uint16_t pk;
    asm(
        "{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n\t"
        "mov.b16 %0, {q, 0};\n\t"
        "}"
        : "=h"(pk)
        : "f"(clo), "f"(chi)
    );
    return static_cast<uint8_t>(pk & 0xFFu);
#else
    return static_cast<uint8_t>(float_to_fp4_e2m1_nibble(lo) | (float_to_fp4_e2m1_nibble(hi) << 4));
#endif
}

DS41_PRIM uint32_t float8_to_fp4_e2m1x8_u32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
#if DS41_HAS_PTX92_DEQUANT
    const float c0 = fminf(6.0f, __fadd_rn(v0, 0.0f));
    const float c1 = fminf(6.0f, __fadd_rn(v1, 0.0f));
    const float c2 = fminf(6.0f, __fadd_rn(v2, 0.0f));
    const float c3 = fminf(6.0f, __fadd_rn(v3, 0.0f));
    const float c4 = fminf(6.0f, __fadd_rn(v4, 0.0f));
    const float c5 = fminf(6.0f, __fadd_rn(v5, 0.0f));
    const float c6 = fminf(6.0f, __fadd_rn(v6, 0.0f));
    const float c7 = fminf(6.0f, __fadd_rn(v7, 0.0f));
    uint32_t out;
    asm(
        "{\n\t"
        ".reg .b8 q0, q1, q2, q3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q3, %8, %7;\n\t"
        "mov.b32 %0, {q0, q1, q2, q3};\n\t"
        "}"
        : "=r"(out)
        : "f"(c0), "f"(c1), "f"(c2), "f"(c3), "f"(c4), "f"(c5), "f"(c6), "f"(c7)
    );
    return out;
#else
    return static_cast<uint32_t>(float2_to_fp4_e2m1x2(v0, v1))
         | (static_cast<uint32_t>(float2_to_fp4_e2m1x2(v2, v3)) << 8)
         | (static_cast<uint32_t>(float2_to_fp4_e2m1x2(v4, v5)) << 16)
         | (static_cast<uint32_t>(float2_to_fp4_e2m1x2(v6, v7)) << 24);
#endif
}

DS41_PRIM float fp4_e2m1_nibble_to_float(uint8_t nib) {
#if DS41_HAS_PTX92_DEQUANT
    const uint16_t pk = static_cast<uint16_t>(nib & 0xFu);
    uint32_t bf2_u32;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "mov.b16 {b0, b1}, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "}"
        : "=r"(bf2_u32)
        : "h"(pk)
    );
    return __bfloat162float(__low2bfloat16(u32_to_bf16x2(bf2_u32)));
#else
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
#endif
}

DS41_PRIM float quant_fp4_e2m1_scalar(float scaled) {
#if DS41_HAS_PTX92_DEQUANT
    const float c = fminf(6.0f, __fadd_rn(scaled, 0.0f));
    uint32_t bf2_u32;
    asm(
        "{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, q;\n\t"
        "}"
        : "=r"(bf2_u32)
        : "f"(0.0f), "f"(c)
    );
    return __bfloat162float(__low2bfloat16(u32_to_bf16x2(bf2_u32)));
#else
    return fp4_e2m1_nibble_to_float(float_to_fp4_e2m1_nibble(scaled));
#endif
}

// Full-warp (32-lane, 0xFFFFFFFF) non-negative FP32 amax reduction via redux.sync.max.u32.
// NEVER call on sub-warp (4/8/16-lane) reductions!
// NaN-to-0 guard maps NaN (> 0x7F800000u) -> 0u (+0.0f) while preserving +Inf (0x7F800000u),
// giving 0-ULP bit-exact results for every caller feeding ue8m0_from_amax_fp8 / ue8m0_from_amax_fp4.
DS41_PRIM float warp_amax_f32_full(float v) {
#if DS41_HAS_PTX92_DEQUANT
    uint32_t b = __float_as_uint(fabsf(v));
    b = (b > 0x7F800000u) ? 0u : b;
    uint32_t m;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(b));
    return __uint_as_float(m);
#else
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    return amax;
#endif
}

// ----------------------------------------------------------------------------
// L2 Cache-Policy Descriptors (sm_90+ / sm_121a)
// ----------------------------------------------------------------------------

DS41_PRIM uint64_t evict_first_pol() {
#if DS41_PRIM_L2
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

DS41_PRIM uint64_t evict_last_pol() {
#if DS41_PRIM_L2
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// ----------------------------------------------------------------------------
// L2 Cache-Hinted Loads & Stores (no memory clobber)
// ----------------------------------------------------------------------------

DS41_PRIM uint4 ld_u4_pol(const uint4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM uint2 ld_u2_pol(const uint2* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM uint4 ld_u4_l1na_pol(const uint4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM int32_t ld_i32_pol(const int32_t* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    int32_t v;
    asm volatile("ld.global.L2::cache_hint.s32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM float ld_f32_pol(const float* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    float v;
    asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM float4 ld_f4_pol(const float4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    float4 v;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

DS41_PRIM void st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
#if DS41_PRIM_L2
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v16), "l"(pol));
#else
    (void)pol;
    *ptr = v;
#endif
}

// ----------------------------------------------------------------------------
// L2 Cache-Hinted Loads, Stores & cp.async (with "memory" clobber)
// ----------------------------------------------------------------------------

DS41_PRIM float4 ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
#if DS41_PRIM_L2
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

DS41_PRIM void st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void st_f2_wb_pol(float2* ptr, float2 v, uint64_t pol) {
#if DS41_PRIM_L2
    asm volatile("st.global.wb.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *ptr = v;
#endif
}

DS41_PRIM void cp_async_16b_hint(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if DS41_PRIM_L2
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// ----------------------------------------------------------------------------
// Zero-Stack 0-ULP Exact sincosf (Exhaustively Verified 0/2^32 vs CUDA sincosf)
// ----------------------------------------------------------------------------
// Standard libdevice `sincosf(float)` spills a 28B (32B-aligned) local array
// for Payne-Hanek range reduction (`|x| >= 105615.0f`), forcing a 32B stack
// frame and STL/LDL traffic onto every RoPE kernel even when |x| < 105615.
// Because `idx = ((exp & 224) - 128) >> 5` takes only 4 values {0,1,2,3},
// a register-only 4-way select preserves exact 0-ULP parity across all 2^32
// IEEE-754 floats on CUDA 13.0 and CUDA 13.5 with 0B stack and 0 STL/LDL.
DS41_PRIM void sincosf_exact_nostack(float x, float* sn_out, float* cs_out) {
    const uint32_t xb = __float_as_uint(x);
    const uint32_t abits = xb & 0x7FFFFFFFu;
    float r;
    int q;

    if (abits < 0x47CE4780u) {
        // |x| < 105615.0f: |kf| < 67237.0f, guaranteed within int32 range (no UB).
        const float kf = __fmul_rn(x, __uint_as_float(0x3F22F983u));
        q = __float2int_rn(kf);
        const float qf = __int2float_rn(q);
        r = __fmaf_rn(qf, __uint_as_float(0xBFC90FDAu), x);
        r = __fmaf_rn(qf, __uint_as_float(0xB3A22168u), r);
        r = __fmaf_rn(qf, __uint_as_float(0xA7C234C5u), r);
    } else if (abits >= 0x7F800000u) {
        // Inf or NaN: produces canonical NaN matching CUDA sincosf without float-to-int UB.
        r = __fmul_rn(x, 0.0f);
        q = 0;
    } else {
        // Finite |x| >= 105615.0f: register-only 4-way Payne-Hanek range reduction.
        const uint32_t exp_u = (xb >> 23) & 0xFFu;
        const uint32_t idx = ((exp_u & 224u) - 128u) >> 5;
        const uint32_t sh  = exp_u & 31u;
        const uint32_t m   = (xb << 8) | 0x80000000u;

        uint64_t t;
        t = static_cast<uint64_t>(1011060801u) * m;
        t = static_cast<uint64_t>(3680671129u) * m + (t >> 32); const uint32_t w1 = static_cast<uint32_t>(t);
        t = static_cast<uint64_t>(4113882560u) * m + (t >> 32); const uint32_t w2 = static_cast<uint32_t>(t);
        t = static_cast<uint64_t>(4230436817u) * m + (t >> 32); const uint32_t w3 = static_cast<uint32_t>(t);
        t = static_cast<uint64_t>(1313084713u) * m + (t >> 32); const uint32_t w4 = static_cast<uint32_t>(t);
        t = static_cast<uint64_t>(2734261102u) * m + (t >> 32); const uint32_t w5 = static_cast<uint32_t>(t);
        const uint32_t w6 = static_cast<uint32_t>(t >> 32);

        uint32_t hi, mid, lo;
        if (idx == 0u)      { hi = w6; mid = w5; lo = w4; }
        else if (idx == 1u) { hi = w5; mid = w4; lo = w3; }
        else if (idx == 2u) { hi = w4; mid = w3; lo = w2; }
        else                { hi = w3; mid = w2; lo = w1; }

        if (sh != 0u) {
            hi  = __funnelshift_l(mid, hi, sh);
            mid = __funnelshift_l(lo, mid, sh);
        }
        const uint32_t q_hi = hi >> 30;
        const uint32_t f_hi = __funnelshift_l(mid, hi, 2u);
        const uint32_t f_lo = mid << 2;
        const int32_t q_abs = static_cast<int32_t>((f_hi >> 31) + q_hi);
        q = (static_cast<int32_t>(xb) < 0) ? -q_abs : q_abs;
        const int32_t sign_bit = static_cast<int32_t>(f_hi ^ xb);
        const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(f_hi) >> 31);
        const uint64_t mag = (static_cast<uint64_t>(f_hi ^ mask) << 32) | static_cast<uint64_t>(f_lo ^ mask);
        const double rd = static_cast<double>(static_cast<int64_t>(mag)) * __longlong_as_double(0x3BF921FB54442D19LL);
        const float rf = __double2float_rn(rd);
        r = (sign_bit < 0) ? -rf : rf;
    }

    const float r2 = __fmul_rn(r, r);
    float c = __fmaf_rn(r2, __uint_as_float(0x37CBAC00u), __uint_as_float(0xBAB607EDu));
    c = __fmaf_rn(c, r2, __uint_as_float(0x3D2AAABBu));
    c = __fmaf_rn(c, r2, __uint_as_float(0xBEFFFFFFu));
    c = __fmaf_rn(c, r2, 1.0f);

    const float r3 = __fmaf_rn(r2, r, 0.0f);
    float s = __fmaf_rn(r2, __uint_as_float(0xB94D4153u), __uint_as_float(0x3C0885E4u));
    s = __fmaf_rn(s, r2, __uint_as_float(0xBE2AAAA8u));
    s = __fmaf_rn(s, r3, r);

    float s_res = (q & 1) ? c : s;
    float c_res = (q & 1) ? s : c;
    if (q & 2) s_res = -s_res;
    if ((q + 1) & 2) c_res = -c_res;
    *sn_out = s_res;
    *cs_out = c_res;
}

// Inverse tail-64 RoPE (d = 448..511) of the FlashAttention epilogues: exact (sin, cos) of one of the 32 pairs.
// Do not inline this at each of the 8 unrolled uses: that costs 1.4-3% of the kernel. The 4-warp kernels let
// lane `pair` of the rotating warp compute it once and read the others with inv_rope_shfl. In the 8-warp
// cqsp64 kernels both forms spill or slow the kernel down, so their launcher precomputes a table.
DS41_PRIM float2 inv_rope_sincos(int pos, const float* freqs32, int pair) {
    float sn, cs;
    sincosf_exact_nostack(static_cast<float>(pos) * __ldg(freqs32 + pair), &sn, &cs);
    return make_float2(sn, cs);
}

// All 32 lanes must call this.
DS41_PRIM float2 inv_rope_shfl(float2 lane_sc, int pair) {
    return make_float2(__shfl_sync(0xFFFFFFFFu, lane_sc.x, pair), __shfl_sync(0xFFFFFFFFu, lane_sc.y, pair));
}

// Forward RoPE of four BF16 pairs by the angles of `sc` = (sin, cos), rounded back to BF16: the operations
// of rt_prefill_rope_tail64_bf16_kernel and of the fused wq_b epilogues.
DS41_PRIM uint4 rope_u4(uint4 v4, const float2 (&sc)[4]) {
    uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j]));
        const __nv_bfloat162 o = __floats2bfloat162_rn(
            __fmaf_rn(sc[j].y, v.x, -__fmul_rn(sc[j].x, v.y)),
            __fmaf_rn(sc[j].y, v.y,  __fmul_rn(sc[j].x, v.x)));
        w[j] = *reinterpret_cast<const uint32_t*>(&o);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Rotates the BF16-rounded pairs (x0, x1) and (y0, y1) by minus the angle of `sc` = (sin, cos). The FMA order
// is spelled out, because implicit contraction may differ between kernels. It is that of the forward RoPE.
DS41_PRIM void inv_rope_pair(float2 sc, float& x0, float& x1, float& y0, float& y1) {
    const float2 x = __bfloat1622float2(__floats2bfloat162_rn(x0, x1));
    const float2 y = __bfloat1622float2(__floats2bfloat162_rn(y0, y1));
    x0 = __fmaf_rn(sc.y, x.x,  __fmul_rn(sc.x, x.y));
    x1 = __fmaf_rn(sc.y, x.y, -__fmul_rn(sc.x, x.x));
    y0 = __fmaf_rn(sc.y, y.x,  __fmul_rn(sc.x, y.y));
    y1 = __fmaf_rn(sc.y, y.y, -__fmul_rn(sc.x, y.x));
}

// ----------------------------------------------------------------------------
// Blackwell sm_121a / Hopper sm_90+ PDL Primitives (compiled OUT when !USE_PDL)
// ----------------------------------------------------------------------------
template <bool USE_PDL>
DS41_PRIM void pdl_wait() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
DS41_PRIM void pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

// GPU-scope acquire-release CTA arrival barrier helper.
// A CTA barrier (__syncthreads) publishes all producers in this CTA to its leader;
// the atom.acq_rel.gpu chain joins all CTAs' writes at the final arriving leader,
// which resets *counter = 0 and returns true. Reuse is stream-ordered.
DS41_PRIM bool last_arrival_gpu(uint32_t* counter, uint32_t expected) {
    uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(counter) : "memory");
#else
    prev = atomicAdd(counter, 1u);
#endif
    if (prev + 1u != expected) return false;
    *counter = 0u;
    return true;
}

} // namespace ds41::prim

#undef DS41_PRIM
#undef DS41_PRIM_L2
#endif // __CUDACC__
