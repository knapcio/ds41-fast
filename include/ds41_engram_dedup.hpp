#pragma once
// ============================================================================
// ds41_engram_dedup.hpp — Pass 24D: Exact 4-Gram Engram WKV Row Dedup
//   100% lossless (0-ULP bit-exact, BINV=1).
//
//   In DeepSeek-4.1 Engram (L=1 and L=14), all 24 hash heads of row `m`
//   (2-gram, 3-gram, and 4-gram) are a pure deterministic function of the
//   4-gram token tuple `(t_m, t_{m-1}, t_{m-2}, t_{m-3})` (with out-of-range
//   positions `pos - sh < 0` using `kEngramPadTokenId`).
//
//   Therefore, whenever two rows within a projected chunk `[proj_start, proj_start + proj_m)`
//   have the IDENTICAL 4-gram tuple (and all 3 history tokens are verified
//   within the same slot & contiguous positions inside the current batch),
//   their fetched `[6144]` BF16 Engram rows are bit-for-bit identical, so
//   `engram.wkv` computes the EXACT same `[25600]` BF16 output row once!
//
//   Zero split-K approximation, zero 2-gram/3-gram partial merging, zero heap
//   allocations (stack open-addressing hash table, ~10 us for 2,048 rows).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::engram_dedup_p24d {

// Largest Engram block: a rank's quarter of the 9,216-row half of a 16K prefill chunk.
inline constexpr int kMaxEngramDedupChunk = 2304;
inline constexpr int kHashTableCap        = 4096; // Power of 2; at most 9/16 full
static_assert(kHashTableCap * 9 >= kMaxEngramDedupChunk * 16);
inline constexpr int kHashTableMask       = kHashTableCap - 1;

inline int parse_env_tristate(const char* v) noexcept {
    if (!v || v[0] == '\0') return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}

inline int env_engram_dedup_p24d_mode() noexcept {
    static const int s_mode = parse_env_tristate(std::getenv("DS41_ENGRAM_DEDUP_P24D"));
    return s_mode;
}

struct EngramDedupConfig {
    int min_saved_rows = 32;  // Must save at least 32 rows to amortize H2D + gather-quant launch
    int max_unique_pct = 95;  // Must reduce rows by >= 5% (unique_m * 100 <= orig_m * max_unique_pct)
};

struct EngramDedupPlan {
    bool    active   = false;
    int     orig_m   = 0;
    int     unique_m = 0;
    int32_t unique_src[kMaxEngramDedupChunk];    // [0..unique_m): src row index in [0..orig_m)
    int32_t row_to_unique[kMaxEngramDedupChunk]; // [0..orig_m):   unique idx in [0..unique_m)
};

namespace detail {

inline uint64_t hash_4gram(int32_t t0, int32_t t1, int32_t t2, int32_t t3) noexcept {
    uint64_t h0 = (static_cast<uint64_t>(static_cast<uint32_t>(t0)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(t1));
    uint64_t h1 = (static_cast<uint64_t>(static_cast<uint32_t>(t2)) << 32)
                | static_cast<uint64_t>(static_cast<uint32_t>(t3));
    uint64_t x = h0 ^ (h1 * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return x;
}

struct Slot4Gram {
    int32_t t0;
    int32_t t1;
    int32_t t2;
    int32_t t3;
    int32_t u; // -1 = empty
};

} // namespace detail

// Build an exact 4-gram deduplication plan for the projected slice
// `[proj_start, proj_start + proj_m)` within full batch `[0, M_total)`.
//
// `preserve_binv_cublas_boundary`: when true, if `orig_m > 1024` and `unique_m <= 1024`
// under `binv_mode == 1 && cublaslt_enabled`, we skip dedup (or caller enforces
// identical kernel class) so K-reduction order stays 0-ULP identical to non-deduped!
inline void build_exact_4gram_dedup_plan(
    const int32_t* h_slot_ids,
    const int32_t* h_token_ids,
    const int32_t* h_positions,
    int M_total,
    int proj_start,
    int proj_m,
    int env_mode,
    bool preserve_binv_cublas_boundary,
    EngramDedupPlan& out,
    const EngramDedupConfig& cfg = EngramDedupConfig{},
    bool mask_vision_boundary = false
) noexcept {
    out.active   = false;
    out.orig_m   = proj_m;
    out.unique_m = proj_m;

    if (env_mode == 0) return;
    if (!h_slot_ids || !h_token_ids || !h_positions) return;
    if (proj_m <= 16 || proj_m > kMaxEngramDedupChunk) return;
    if (proj_start < 0 || proj_start + proj_m > M_total) return;

    detail::Slot4Gram table[kHashTableCap];
    for (int i = 0; i < kHashTableCap; ++i) {
        table[i].u = -1;
    }

    int u_cnt = 0;
    for (int r = 0; r < proj_m; ++r) {
        const int g = proj_start + r;
        const int32_t slot = h_slot_ids[g];
        const int32_t pos  = h_positions[g];
        const int32_t t0   = h_token_ids[g];

        int32_t t[4] = {t0, ds41::kEngramPadTokenId, ds41::kEngramPadTokenId, ds41::kEngramPadTokenId};
        bool known = (slot >= 0 && pos >= 0);
        if (known && (!mask_vision_boundary || t0 != ds41::kImageTokenId)) {
            for (int sh = 1; sh < 4; ++sh) {
                if (pos < sh) {
                    t[sh] = ds41::kEngramPadTokenId;
                } else if (g >= sh && h_slot_ids[g - sh] == slot && h_positions[g - sh] == pos - sh) {
                    const int32_t prev = h_token_ids[g - sh];
                    if (mask_vision_boundary && prev == ds41::kImageTokenId) {
                        break; // Never cross image boundary; sh..3 remain padded!
                    }
                    t[sh] = prev;
                } else {
                    // History precedes current batch (chunk continuation) or non-contiguous slot:
                    // treat as guaranteed-unique so we NEVER merge without 100% exact 4-gram proof!
                    known = false;
                    break;
                }
            }
        }

        if (!known) {
            const int u = u_cnt++;
            out.unique_src[u]    = r;
            out.row_to_unique[r] = u;
            continue;
        }

        uint32_t idx = static_cast<uint32_t>(detail::hash_4gram(t[0], t[1], t[2], t[3])) & kHashTableMask;
        while (true) {
            detail::Slot4Gram& sl = table[idx];
            if (sl.u < 0) {
                const int u = u_cnt++;
                sl.t0 = t[0];
                sl.t1 = t[1];
                sl.t2 = t[2];
                sl.t3 = t[3];
                sl.u  = u;
                out.unique_src[u]    = r;
                out.row_to_unique[r] = u;
                break;
            }
            if (sl.t0 == t[0] && sl.t1 == t[1] && sl.t2 == t[2] && sl.t3 == t[3]) {
                out.row_to_unique[r] = sl.u;
                break;
            }
            idx = (idx + 1u) & kHashTableMask;
        }
    }

    out.unique_m = u_cnt;
    const int saved = proj_m - u_cnt;
    if (saved < cfg.min_saved_rows) return;
    if (u_cnt * 100 > proj_m * cfg.max_unique_pct) return;

    // Preserve kernel selection boundary for strict 0-ULP batch invariance when requested.
    if (preserve_binv_cublas_boundary && proj_m > 1024 && u_cnt <= 1024) return;

    out.active = true;
}

#ifdef __CUDACC__

namespace dev {

__device__ __forceinline__ uint8_t engram_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ float engram_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t engram_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }

} // namespace dev

// Fused Gather + Block-32 MXFP8 Activation Quantizer for Deduplicated Engram Rows.
// Bit-for-bit identical (0-ULP) to `rt_act_quant_mxfp8_bf16_kernel` applied to row `unique_src[u]`!
// Eliminates needing an extra [kMaxEngramDedupChunk, 6144] BF16 staging buffer (0 extra BF16 VRAM!).
__global__ void rt_engram_gather_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_src, // [orig_m, K]
    const int32_t* __restrict__ unique_src,  // [U] -> index in [0, orig_m)
    uint8_t* __restrict__ x_fp8,             // [U, K]
    uint8_t* __restrict__ x_scale,           // [U, K/32]
    int U,
    int K
) {
    const int k_blocks = K >> 5;
    const int blk_global = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 3)
                         + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7; // 0..7 (4 elems each = 32 elems)
    if (blk_global >= U * k_blocks) return;

    const int u = blk_global / k_blocks;
    const int kb = blk_global - u * k_blocks;
    const int src_row = __ldg(unique_src + u);
    const int col = kb * 32 + sub * 4;

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x_src + static_cast<size_t>(src_row) * static_cast<size_t>(K) + col));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t s = dev::engram_ue8m0_from_amax_fp8(amax);
    const float inv_s = dev::engram_ue8m0_to_inv_float(s);
    const uint32_t q0 = dev::engram_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.x * inv_s)));
    const uint32_t q1 = dev::engram_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0.y * inv_s)));
    const uint32_t q2 = dev::engram_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.x * inv_s)));
    const uint32_t q3 = dev::engram_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1.y * inv_s)));
    *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(u) * static_cast<size_t>(K) + col) =
        q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) {
        x_scale[static_cast<size_t>(u) * static_cast<size_t>(k_blocks) + kb] = s;
    }
}

inline void launch_engram_gather_quant_mxfp8(
    const __nv_bfloat16* d_x_src,
    const int32_t* d_unique_src,
    uint8_t* d_fp8,
    uint8_t* d_sc,
    int U,
    int K,
    cudaStream_t stream
) noexcept {
    const int total_blks = U * (K >> 5);
    rt_engram_gather_quant_mxfp8_kernel<<<(total_blks + 15) / 16, 128, 0, stream>>>(
        d_x_src, d_unique_src, d_fp8, d_sc, U, K);
}

#endif // __CUDACC__

} // namespace ds41::engram_dedup_p24d
