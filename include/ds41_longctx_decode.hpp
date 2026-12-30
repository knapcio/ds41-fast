#pragma once
#include "ds41_config.h"
#include "ds41_kv_layout.hpp"
#include "ds41_longctx_radix_cand.hpp"

namespace ds41::longctx {

// Exact packed MXFP4 index query (32 heads x 68B = 2,176 bytes/token) for native sm_121a mxf4.m16n8k64 MMA!
struct alignas(16) PackedIndexQuery {
    uint8_t values[kIndexHeads][64]; // [head 0..31][byte 0..63]: 128 E2M1 nibbles/head
    uint8_t scales[kIndexHeads][4];  // [head 0..31][blk 0..3]:   4 UE8M0 block-32 scales (1 uint32/head!)
};
static_assert(sizeof(PackedIndexQuery) == 2176, "PackedIndexQuery must be 2,176 bytes (32 * 68B)");

inline constexpr int kDecodeSeedKeys = 2048;
inline constexpr int kDecodeMinScale = 95;

// DS41_KV_SEARCH_ASIDE, the search for the 512 old tokens in fewer kernels (ds41_kv_search.cuh): 1 = front, 2 = back, 3 = both.
// On by default with four nodes only: with fewer it is not measured.
inline constexpr unsigned kv_search_mode(const char* env, int world_size) noexcept {
    if (!env) return world_size == 4 ? 3u : 0u;
    return env[0] >= '0' && env[0] <= '3' && !env[1] ? static_cast<unsigned>(env[0] - '0') : 0u;
}

// Per-source back-half eligibility for ds41_kv_search.cuh: fits iff visible compressed keys
// `(max_pos + 1) / ratio <= cand::max_keys` (pos <= 16,383 for ratio 1; pos <= 32,768 for ratio 2).
inline constexpr int kSearchRows = 8;
inline constexpr bool kv_search_back_fits(int max_pos, int ratio = 1) noexcept {
    static_assert(cand::max_keys == 16384);
    if (max_pos < 0 || ratio <= 0) return false;
    return ((static_cast<int64_t>(max_pos) + 1) / ratio) <= cand::max_keys;
}
inline constexpr unsigned kv_search_parts(unsigned mode, int rows, int max_pos, bool prefill, int ratio = 1) noexcept {
    static_assert(cand::max_keys == 16384);
    if (prefill || rows < 1 || rows > kSearchRows || max_pos < 0 || ratio <= 0) return 0u;
    return mode & (kv_search_back_fits(max_pos, ratio) ? 3u : 1u);
}

#ifdef __CUDACC__
#define DS41_DECODE_HD __host__ __device__
#else
#define DS41_DECODE_HD
#endif

// UE8M0 is a power of two biased by 127. Reject the entire envelope if
// any exponent is extreme, including 255 (NaN). A max reduction propagates
// the invalid sentinel. The accepted range keeps every nonzero MXFP4
// product and every upper bound below in the normal FP32 range.
DS41_DECODE_HD inline int decode_scale_code(unsigned s) {
    return s >= kDecodeMinScale && s <= 159 ? static_cast<int>(s) : 255;
}

// A conservative upper exponent for |w|, including subnormals and zero.
DS41_DECODE_HD inline int decode_weight_exp(uint32_t bits) {
    const int e = static_cast<int>((bits >> 23) & 255u) - 126;
    return e < -32 ? -32 : e;
}

// tau is the lower endpoint of the Kth seed score's 11-bit radix bin.
// At least K visible seed keys score >= tau, also after extending the
// scan. This retains the exact exponent for positive normal scores. For
// max exponents Q, K, W, |E2M1| <= 6 < 8 gives
//   |dot| <= 128 * 8 * 8 * 2^(Q+K)
//   score <= 32 * 2^W * |dot|max <= 2^(18+Q+K+W).
// The extra bit covers accumulation rounding (even 256 operations at
// 2^-20 relative error each give (1+2^-20)^256 < 2). Cancellation cannot
// increase this absolute sum bound. ReLU and signed weights are safe.
// Compare the padded power strictly against 2^floor(log2(tau)), entirely
// in integer arithmetic. Zero disables pruning. 255 never passes.
DS41_DECODE_HD inline int decode_scale_cutoff(uint32_t tau, int query_code, int weight_exp) {
    if (tau < 0x80800000u || tau >= 0xff800000u || query_code == 255 || weight_exp > 32)
        return 0;
    const int tau_exp = static_cast<int>((tau >> 23) & 255u) - 127;
    const int limit = tau_exp - 19 - (query_code - 127) - weight_exp + 127;
    return limit < 0 ? 0 : (limit > 255 ? 255 : limit);
}

DS41_DECODE_HD inline int decode_page_id(const int32_t* tables, int slot, int src,
                                         int stride, int pg, int length) {
    return pg * 64 < length ? tables[(slot * kNumKvSources + src) * stride + pg] : -1;
}

#undef DS41_DECODE_HD
} // namespace ds41::longctx
