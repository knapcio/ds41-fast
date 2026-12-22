#pragma once

// ============================================================================
// include/ds41_lmhead_g16.hpp - two-plane 4-bit group-16 codec and certified
// bounds for the target LM head. Host and device share every function here, so
// tests/test_lmhead_g16_host.cpp checks the exact code the kernels run.
//
//   w = A1 + A2 + r2        A1: coarse 4-bit plane, A2: 4-bit plane of w - A1
//
//   stage 1   |y - x.A1|        <= B1 * |x|     every row, 2,880 B/row
//   stage 2   |y - x.A1 - x.A2| <= B2 * |x|     survivors, 2,880 B/row
//   stage 3   exact BF16 dot product            final survivors, 10,240 B/row
//
// y is the FP32 result of the ascending-K BF16 tensor-core dot product, so the
// bounds cover its rounding as well as ours (see row_bound1 / row_bound2).
//
// Codec. Sixteen consecutive weights share one scale s and store sign + 3-bit
// level, value = +-level * s. Levels {1,3,5,7,9,11,14,18} have at most 4
// significant bits and so does s, hence level * s is an exact BF16 number: the
// tensor core multiplies the decoded weight without any rounding on our side.
// On Gaussian weights this grid leaves a 7.2% residual (uniform 4-bit: 8.1%).
//
// Layout. mma.m16n8k16 wants, for lane l of a warp, column l>>2 and the k pairs
// {2t,2t+1} and {8+2t,9+2t} with t = l&3. The nibbles are stored in that order,
// so each lane loads its own fragments with one 16-byte load per 128 columns:
// no shared-memory staging, no shuffles and no barriers for the weights.
//   coarse plane   tiles of 8 rows, 20 x 1,152 B: [8 x 16 scales][2 x 512 B]
//   residual plane rows of 2,880 B:               [320 scales][40 x 64 B]
// ============================================================================

#include "ds41_cert_head_tc.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define DS41_G16_HD __host__ __device__ __forceinline__
#else
#define DS41_G16_HD inline
#endif

namespace ds41::lmhead_g16 {

inline constexpr int kHidden     = 5120;
inline constexpr int kGroup      = 16;
inline constexpr int kGroups     = kHidden / kGroup;  // 320 scales per row and plane
inline constexpr int kTileRows   = 8;                 // columns of one mma.m16n8k16
inline constexpr int kSupers     = kHidden / 256;     // 256-column steps per row
inline constexpr int kSuperBytes = 8 * 16 + 2 * 512;  // one step of a coarse tile
inline constexpr int kTileBytes  = kSupers * kSuperBytes;
inline constexpr int kRowBytes   = kGroups + kHidden / 2;
inline constexpr int kBlocks     = kHidden / 32;      // encoder unit: 32 columns, 4 words
inline constexpr int kMaxRows    = 16;                // rows of X in one tile of the tensor core
inline constexpr int kSeeds      = 8;                 // exact seeds per row of X
inline constexpr int kMaxTopK    = kSeeds;
static_assert(kTileBytes == kTileRows * kRowBytes);

// ---------------------------------------------------------------- bit helpers
DS41_G16_HD uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
DS41_G16_HD float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
DS41_G16_HD float bf16_to_f32(uint16_t b) noexcept { return bits_f32(static_cast<uint32_t>(b) << 16); }

// PTX prmt.b32 (default mode): byte i of the result is byte sel[i] of {b, a}.
// The selectors used here never set the replicate-sign bit.
DS41_G16_HD uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    const uint64_t v = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t d = 0u;
    for (int i = 0; i < 4; ++i) {
        d |= static_cast<uint32_t>((v >> (8u * ((sel >> (4 * i)) & 7u))) & 0xFFu) << (8 * i);
    }
    return d;
#endif
}

// --------------------------------------------------------------------- scales
// Code c -> s = (8 + (c & 7)) * 2^((c >> 3) - 35), i.e. 2^-32 ... 0.9375.
inline constexpr uint32_t kScaleBase = 0x2F80u; // BF16 bits of 2^-32

DS41_G16_HD uint32_t scale_bf16x2(uint32_t code) noexcept {
    return code * 0x00100010u + (kScaleBase * 0x00010001u);
}
DS41_G16_HD float scale_f32(uint32_t code) noexcept {
    return bits_f32(((code << 4) + kScaleBase) << 16);
}

// --------------------------------------------------------------------- levels
DS41_G16_HD float level_f32(uint32_t idx) noexcept {
    return static_cast<float>((idx < 6u) ? 2u * idx + 1u : (idx == 6u ? 14u : 18u));
}
DS41_G16_HD uint32_t nearest_level(float a) noexcept { // a = |w| / s
    return static_cast<uint32_t>(a > 2.0f) + static_cast<uint32_t>(a > 4.0f) +
           static_cast<uint32_t>(a > 6.0f) + static_cast<uint32_t>(a > 8.0f) +
           static_cast<uint32_t>(a > 10.0f) + static_cast<uint32_t>(a > 12.5f) +
           static_cast<uint32_t>(a > 16.0f);
}

// ------------------------------------------------------------- word <-> bf16x2
// One 32-bit word holds 8 weights = 4 bf16x2 pairs p. Element e of pair p has
// its level index in field 2p+e (bits 4(2p+e) .. +2) and its sign in bit
// 4p+3+16e, so that one shift per pair moves both signs onto bits 15 and 31.
DS41_G16_HD uint32_t pack_weight(int pair, int elem, uint32_t level, uint32_t negative) noexcept {
    return (level << (4 * (2 * pair + elem))) | (negative << (4 * pair + 3 + 16 * elem));
}

DS41_G16_HD void unpack_word(uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) noexcept {
    // BF16 of {1,3,5,7,9,11,14,18}, split into low and high bytes.
    constexpr uint32_t lo0 = 0xE0A04080u, lo1 = 0x90603010u;
    constexpr uint32_t hi0 = 0x4040403Fu, hi1 = 0x41414141u;
    const uint32_t c = w & 0x77777777u, d = c >> 16;
    const uint32_t l0 = prmt32(lo0, lo1, c), h0 = prmt32(hi0, hi1, c);
    const uint32_t l1 = prmt32(lo0, lo1, d), h1 = prmt32(hi0, hi1, d);
    p0 = prmt32(l0, h0, 0x5140u) | ((w << 12) & 0x80008000u);
    p1 = prmt32(l0, h0, 0x7362u) | ((w << 8) & 0x80008000u);
    p2 = prmt32(l1, h1, 0x5140u) | ((w << 4) & 0x80008000u);
    p3 = prmt32(l1, h1, 0x7362u) | (w & 0x80008000u);
}

// --------------------------------------------------------------------- layout
// Byte offsets. s: 256-column step (0..19), j: 128-column half of it, t = lane & 3,
// c = lane >> 2. A lane's uint4 covers eight k16 steps: word i>>1 holds the
// pairs (b0, b1) of step i in p = 2(i&1), 2(i&1)+1.
DS41_G16_HD int tile_scale_offset(int c, int s) noexcept { return s * kSuperBytes + c * 16; }
DS41_G16_HD int tile_nibble_offset(int c, int s, int j, int t) noexcept {
    return s * kSuperBytes + 128 + j * 512 + (c * 4 + t) * 16;
}
DS41_G16_HD int row_scale_offset(int s) noexcept { return s * 16; }
DS41_G16_HD int row_nibble_offset(int s, int j, int t) noexcept {
    return kGroups + (2 * s + j) * 64 + t * 16;
}

// ------------------------------------------------------------------ X fragments
// Registers a0..a3 of mma.m16n8k16 for one lane and k16 step: a0/a2 belong to
// row g = lane >> 2, a1/a3 to row g + 8. With at most 8 rows a1 = a3 = 0 and
// only (a0, a2) are stored: words = 2 instead of 4. Index of a BF16 pair of row m:
DS41_G16_HD int xfrag_index(int words, int m, int step, int half, int t) noexcept {
    return (step * 32 + (m & 7) * 4 + t) * words + half * (words / 2) + (m >> 3);
}

// -------------------------------------------------------------------- encoder
struct BlockCode {
    uint32_t words[4]; // word of lane t for this 32-column block
    uint8_t  scale[2]; // one per group
};

// Least-squares choice among the nine codes below the one that avoids clipping.
DS41_G16_HD uint32_t encode_group(const float* w, float* residual, uint32_t* level, uint32_t* negative) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < kGroup; ++i) amax = fmaxf(amax, fabsf(w[i]));
    const uint32_t need = f32_bits(amax * (1.0f / 18.0f));
    int top = static_cast<int>(need >> 20) - static_cast<int>(kScaleBase >> 4) +
              ((need & 0xFFFFFu) != 0u ? 1 : 0);
    top = top < 0 ? 0 : (top > 255 ? 255 : top);
    uint32_t best = static_cast<uint32_t>(top);
    float best_err = bits_f32(0x7F800000u);
    for (int code = top; code >= 0 && code >= top - 8; --code) {
        const float s = scale_f32(static_cast<uint32_t>(code)), inv = 1.0f / s;
        float err = 0.0f;
        for (int i = 0; i < kGroup; ++i) {
            const float a = fabsf(w[i]);
            const float d = a * inv - level_f32(nearest_level(a * inv));
            err += d * d;
        }
        err *= s * s;
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint32_t>(code);
        }
    }
    const float s = scale_f32(best), inv = 1.0f / s;
    for (int i = 0; i < kGroup; ++i) {
        level[i]    = nearest_level(fabsf(w[i]) * inv);
        negative[i] = w[i] < 0.0f ? 1u : 0u;
        const float q = level_f32(level[i]) * s;
        residual[i] = w[i] - (negative[i] ? -q : q);
    }
    return best;
}

// Encodes one plane of 32 consecutive columns; residual[] = w[] - decoded.
DS41_G16_HD BlockCode encode_block(const float* w, float* residual) noexcept {
    BlockCode out{};
    for (int g = 0; g < 2; ++g) {
        uint32_t level[kGroup], negative[kGroup];
        out.scale[g] = static_cast<uint8_t>(encode_group(w + g * kGroup, residual + g * kGroup, level, negative));
        for (int i = 0; i < kGroup; ++i) {
            const int half = i >> 3, t = (i >> 1) & 3;
            out.words[t] |= pack_weight(2 * g + half, i & 1, level[i], negative[i]);
        }
    }
    return out;
}

// --------------------------------------------------------------------- bounds
// gamma = 3.0527e-4 is the Higham factor of a 5,120-term FP32 sum. With
// |A1| <= |w| + |r1| and |A2| <= |r1| + |r2| Cauchy-Schwarz gives
//   stage 1: |r1| + gamma (|w| + |A1|)          <= 1.001 |r1| + 6.5e-4 |w|
//   stage 2: |r2| + gamma (|w| + |A1| + |A2|)   <= 1.001 |r2| + 6.5e-4 |w| + 6.5e-4 |r1|
// 6.5e-4 - 2 gamma also absorbs the single rounding of x.A1 + x.A2.
DS41_G16_HD float row_bound1(double w_norm, double r1_norm) noexcept {
    return cert_p17c::f32_next_up(cert_p17c::d2f_ru(1.001 * r1_norm + 6.5e-4 * w_norm + 1e-35));
}
DS41_G16_HD float row_bound2(double w_norm, double r1_norm, double r2_norm) noexcept {
    return cert_p17c::f32_next_up(
        cert_p17c::d2f_ru(1.001 * r2_norm + 6.5e-4 * (w_norm + r1_norm) + 1e-35));
}

} // namespace ds41::lmhead_g16
