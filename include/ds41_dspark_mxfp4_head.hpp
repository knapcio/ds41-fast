#pragma once

// ============================================================================
// include/ds41_dspark_mxfp4_head.hpp — Opt-in MXFP4 C1 Draft Head Policy,
//   Tile Layout Helpers, Startup Agreement Tag, and Host Reference Math
//
// Strictly draft-only (target LM head weights and verification are untouched):
//   - Env gate `DS41_DSPARK_HEAD_MXFP4` (default `0` = OFF):
//       0 : Off (stock Packed5 / Packed7 / INT8 path, 0-ULP identical to v0.8.0)
//       1 : MXFP4-BF16TC + Exact-BF16 Stripe-1024 Top-2 refine (default opt-in;
//           zero extra workspace, 87.91 MB/rank, saves ~114 us at M=5 & ~142 us at M=7,
//           100.00% Top-1 & 99.66% Top-8 recall vs exact BF16 on real head weights)
//       2 : MXFP4-BF16TC + Exact-BF16 Stripe-512 Top-2 refine (higher coverage;
//           saves ~100 us at M=5 & ~123 us at M=7, 99.80% Top-8 recall & 0.0201 Top-16 MAE)
//       3 : Pure unrefined MXFP4-BF16TC (0.355 ms; for A/B comparison only)
//
// Tiled weight layout (adapted from MiaAI-Lab MIT gemv_fp4.cu):
//   - W4: [N/8][K/128][512 B] (packed E2M1 nibbles, 16 B per warp lane)
//   - S4: [N/8][K/128][32 B]  (4 UE8M0 scale bytes per row in the 8-row group)
//   - Requires 1 <= UE8M0 scale <= 128 so BF16 register widening is exact.
// ============================================================================

#include "ds41_dspark_diet.hpp"
#include "ds41_fp4_e2m1.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::dspark_mxfp4_head {

enum class Mode : uint8_t {
    Off            = 0,
    Refine1024Top2 = 1,
    Refine512Top2  = 2,
    Pure           = 3,
};

inline Mode parse_mode_str(const char* v) noexcept {
    if (!v || !*v) return Mode::Off;
    const int n = std::atoi(v);
    if (n <= 0) return Mode::Off;
    if (n == 1) return Mode::Refine1024Top2;
    if (n == 2) return Mode::Refine512Top2;
    if (n == 3) return Mode::Pure;
    return Mode::Refine1024Top2;
}

inline Mode env_mode() noexcept {
    return parse_mode_str(std::getenv("DS41_DSPARK_HEAD_MXFP4"));
}

inline bool is_enabled(Mode m) noexcept {
    return m != Mode::Off;
}

inline bool needs_bf16_refine(Mode m) noexcept {
    return m == Mode::Refine1024Top2 || m == Mode::Refine512Top2;
}

// Kernel shape constraints:
//   - M in [1, 16] (uses 8-row m16n8k16 for M <= 8, 16-row m16n8k16 for 9..16)
//   - N % 16 == 0 (MT=2, WN=1 -> 16 rows/CTA; 32320 = 2020 * 16)
//   - K % 1024 == 0 (WK=8 split-K warps, each taking J/8 = K/1024 tiles of 128; 5120 = 5 * 1024)
//   - Incompatible with fused rank-16 adapter inside the head kernel
inline bool can_launch(int m, int n, int k, bool res16_fuse_in_head) noexcept {
    return m >= 1 && m <= 16 &&
           n > 0 && (n % 16) == 0 &&
           k > 0 && (k % 1024) == 0 &&
           !res16_fuse_in_head;
}

inline bool shape_valid(int n, int k) noexcept {
    return can_launch(1, n, k, false);
}

inline size_t weight_bytes(int n, int k) noexcept {
    if (!shape_valid(n, k)) return 0u;
    return static_cast<size_t>(n) * static_cast<size_t>(k >> 1);
}

inline size_t scale_bytes(int n, int k) noexcept {
    if (!shape_valid(n, k)) return 0u;
    return static_cast<size_t>(n) * static_cast<size_t>(k >> 5);
}

inline uint64_t startup_proto_tag(Mode m) noexcept {
    if (m == Mode::Off) return 0ULL;
    return 0x4D58463400000000ULL | static_cast<uint64_t>(m);
}

struct DeviceView {
    const uint8_t* w4       = nullptr; // [N/8][K/128][512 B] tiled E2M1
    const uint8_t* s4       = nullptr; // [N/8][K/128][32 B]  tiled UE8M0
    const void*    src_bf16 = nullptr; // identity of source BF16 head.weight
    int            vocab_local = 0;
    int            hidden_size = 0;

    bool valid() const noexcept {
        return w4 != nullptr && s4 != nullptr && src_bf16 != nullptr &&
               shape_valid(vocab_local, hidden_size);
    }
};

// Host/device exact tiled byte offsets for element (n, k) within [N/8][K/128]
inline size_t tiled_w4_byte_offset(int n, int k, int K) noexcept {
    const size_t J = static_cast<size_t>(K >> 7);
    const size_t tile = static_cast<size_t>(n >> 3) * J + static_cast<size_t>(k >> 7);
    const int g = n & 7;
    const int kk = k & 127;
    const int h = kk >> 6;         // 0 for k%128 in [0,63], 1 for [64,127]
    const int t = (kk & 63) >> 4;  // 0..3 (16 elements per lane)
    const int b = (kk & 15) >> 1;  // 0..7 byte within lane's 8-byte half
    return tile * 512u + static_cast<size_t>(g) * 64u +
           static_cast<size_t>(t) * 16u + static_cast<size_t>(h) * 8u + static_cast<size_t>(b);
}

inline size_t tiled_s4_byte_offset(int n, int k, int K) noexcept {
    const size_t J = static_cast<size_t>(K >> 7);
    const size_t tile = static_cast<size_t>(n >> 3) * J + static_cast<size_t>(k >> 7);
    const int g = n & 7;
    const int sub = (k & 127) >> 5; // 0..3 block-32 within k=128 tile
    return tile * 32u + static_cast<size_t>(g) * 4u + static_cast<size_t>(sub);
}

// Host reference packer for unit testing (bit-exact with GPU builder).
// Returns false if shape is invalid or any block-32 UE8M0 scale falls outside [1, 128].
inline bool pack_matrix_f32_host(
    const float* w_f32,
    int N, int K,
    std::vector<uint8_t>& out_w4,
    std::vector<uint8_t>& out_s4
) {
    out_w4.clear();
    out_s4.clear();
    if (!w_f32 || !shape_valid(N, K)) return false;
    out_w4.assign(weight_bytes(N, K), 0u);
    out_s4.assign(scale_bytes(N, K), 0u);

    const int k_blks = K >> 5;
    for (int n = 0; n < N; ++n) {
        const float* row = w_f32 + static_cast<size_t>(n) * K;
        for (int kb = 0; kb < k_blks; ++kb) {
            const float* blk = row + kb * 32;
            for (int i = 0; i < 32; ++i) {
                if (!std::isfinite(blk[i])) {
                    out_w4.clear();
                    out_s4.clear();
                    return false;
                }
            }
            uint8_t packed[16];
            const uint8_t s4 = ds41::dspark_diet_p20a::quantize_block32_to_mxfp4_mse(
                blk, packed);
            if (s4 == 0u || s4 > 128u) {
                out_w4.clear();
                out_s4.clear();
                return false;
            }
            const int k0 = kb * 32;
            out_s4[tiled_s4_byte_offset(n, k0, K)] = s4;
            for (int i = 0; i < 16; ++i) {
                out_w4[tiled_w4_byte_offset(n, k0 + 2 * i, K)] = packed[i];
            }
        }
    }
    return true;
}

// Host reference dequantizer from tiled (w4, s4) -> float [N, K]
inline void dequant_matrix_host(
    const uint8_t* w4,
    const uint8_t* s4,
    int N, int K,
    std::vector<float>& out_f32
) {
    out_f32.assign(static_cast<size_t>(N) * K, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint8_t byte = w4[tiled_w4_byte_offset(n, k, K)];
            const uint8_t nib = (k & 1) ? static_cast<uint8_t>((byte >> 4) & 0xFu)
                                        : static_cast<uint8_t>(byte & 0xFu);
            const uint8_t sc = s4[tiled_s4_byte_offset(n, k, K)];
            out_f32[static_cast<size_t>(n) * K + k] =
                ds41::decode_fp4_e2m1_nibble(nib) * ds41::dspark_diet_p20a::ue8m0_to_float_p20a(sc);
        }
    }
}

} // namespace ds41::dspark_mxfp4_head
