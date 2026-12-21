#pragma once

// ============================================================================
// include/ds41_res16_adapter.hpp — Pass 19E / Pass 23A:
//   Frozen-DSpark Residual Logit Calibrator (`DS41R16A` v1 + `DS41R16B` v2 FiLM)
//   + Unbiased Global 4-Rank Live Trace Format (`DS41TRC2`)
//
// Strictly 100% mathematically lossless (`TVD = 0.0`, `BINV = 1`, `0-ULP`):
//   - NEVER modifies DSpark's transformer weights or target verification p(x).
//   - Backward-compatible with `DS41R16A` (`< 5.6 MB`, `lambda_cap = 0.25`):
//       c_proj = W_ctx @ x_norm + b_ctx                         ([128] FP32)
//       a1     = SiLU(W1_x @ c_proj + W1_cond[j] @ cond + b1[j]) ([64] FP32)
//       h_j    = W2[j] @ a1 + b2[j]                             ([16] FP32)
//       z'_v   = z_v + lambda_j * tanh(dot16(U_rank[v], h_j))
//   - Pass 23A `DS41R16B` (`< 7.0 MB`, `5.56 MB` at R=16, `1.034 MB/rank` TP4):
//       1. FiLM autoregressive `prev_tok` conditioning using resident `e_j = E_mk[prev_tok]` (R^256)
//          + recurrent coupling `W_r @ h_{j-1}`:
//            a_j = W1_x @ c_proj                               ([64] FP32)
//            u_j = SiLU(a_j * (1 + W_g @ e_j) + W_e @ e_j + W_r @ h_{j-1}
//                       + W1_cond[j] @ cond + b1[j])           ([64] FP32)
//            h_j = W2[j] @ u_j + b2[j]                         ([R] FP32, R in {16, 32})
//       2. Learned per-depth x conf-quartile scales (`8 x 4`, covers depths 0..7):
//            c_B[j][H] in [0.60, 1.35], c_M[j][H] in [0.25, 2.50]
//            z'_v = c_B[j][H] * z_base_v + c_M[j][H] * z_mk_v + lambda_j * tanh(dotR(U_rank[v], h_j))
//       3. Raised default `lambda_cap = 1.50` (env-overridable via `DS41_RES16_LAMBDA_CAP`).
//       4. Exact 0-ULP identity guarantee when `U=0 / lambda=0` and `c_B=1, c_M=1`.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define DS41_R16_HD __host__ __device__ __forceinline__
#else
#define DS41_R16_HD inline
#endif

namespace ds41::res16 {

// DS41R16A (v1) constants — preserved verbatim for backward compatibility
inline constexpr char     kFileMagic[8]      = {'D', 'S', '4', '1', 'R', '1', '6', 'A'};
inline constexpr uint32_t kFileVersion       = 1u;
inline constexpr int      kDefaultProjDim    = 128;
inline constexpr int      kDefaultMlpHidden  = 64;
inline constexpr int      kRank              = 16;
inline constexpr int      kMaxRank           = 32;
inline constexpr int      kMaxDepths         = 8;
inline constexpr int      kCondDim           = 4;   // [depth_norm, conf_raw, entropy_raw, mk_agree]
inline constexpr float    kHardLambdaCap     = 0.25f;
inline constexpr uint64_t kMaxFileBytes      = 5600000ULL; // Strict < 5.6 MB budget for DS41R16A (V=129,280)

// DS41R16B (v2 FiLM + recurrent + per-depth x conf-quartile scales) constants
inline constexpr char     kFileMagicV2[8]    = {'D', 'S', '4', '1', 'R', '1', '6', 'B'};
inline constexpr uint32_t kFileVersionV2     = 2u;
inline constexpr int      kMkEmbedDim        = 256;
inline constexpr int      kConfBuckets       = 4;
inline constexpr float    kHardLambdaCapV2   = 1.50f;
inline constexpr float    kMaxEnvLambdaCap   = 4.00f;
inline constexpr float    kCbMin             = 0.60f;
inline constexpr float    kCbMax             = 1.35f;
inline constexpr float    kCmMin             = 0.25f;
inline constexpr float    kCmMax             = 2.50f;
inline constexpr uint64_t kMaxFileBytesV2    = 7000000ULL; // Strict < 7.0 MB budget for DS41R16B (V=129,280, R=16 = 5.56 MB)

inline constexpr uint32_t kFlagHasPostHeadCond    = 1u << 0;
inline constexpr uint32_t kFlagIdentityInit       = 1u << 1;
inline constexpr uint32_t kFlagHasFiLM            = 1u << 2;
inline constexpr uint32_t kFlagHasDepthConfScales = 1u << 3;

// Legacy trace format `DS41TRC1` (v1) + Pass 23A global 4-rank format `DS41TRC2` (v2)
inline constexpr char     kTraceMagic[8]        = {'D', 'S', '4', '1', 'T', 'R', 'C', '1'};
inline constexpr uint32_t kTraceVersion         = 1u;
inline constexpr char     kTraceMagicV2[8]      = {'D', 'S', '4', '1', 'T', 'R', 'C', '2'};
inline constexpr uint32_t kTraceVersionV2       = 2u;
inline constexpr int      kTraceTopK            = 32;
inline constexpr uint32_t kTraceFlagHiddenFp16  = 1u << 0; // 1 = IEEE FP16 dspark_h[H], 0 = BF16

#pragma pack(push, 1)
struct Res16FileHeader {
    char     magic[8];        // "DS41R16A" (v1) or "DS41R16B" (v2)
    uint32_t version;         // 1 or 2
    uint32_t vocab_size;      // 129280
    uint32_t hidden_size;     // 5120
    uint32_t proj_dim;        // 128
    uint32_t mlp_hidden;      // 64
    uint32_t rank;            // 16 (or 32 in v2)
    uint32_t max_depths;      // 8
    uint32_t cond_dim;        // 4
    uint32_t flags;           // kFlag*
    float    lambda_cap;      // <= 0.25f (v1) or <= 1.50f (v2, env-overridable)
    uint32_t payload_crc32;   // IEEE CRC-32 of payload bytes
    uint64_t payload_bytes;   // exact byte length of payload following header
    uint64_t payload_fnv64;   // FNV-1a 64-bit hash of payload bytes
    uint64_t total_bytes;     // sizeof(Res16FileHeader) + payload_bytes
    // Bytes 76..127 (all zero in DS41R16A; populated in DS41R16B):
    uint32_t mk_dim;          // 256 in v2, 0 in v1
    uint32_t conf_buckets;    // 4 in v2, 0 in v1
    float    conf_q_edges[3]; // {0.25f, 0.50f, 0.75f} in v2, {0,0,0} in v1
    uint8_t  reserved[32];    // zero-padded to exact 128 bytes
};
#pragma pack(pop)
static_assert(sizeof(Res16FileHeader) == 128, "Res16FileHeader must be 128 bytes");

#pragma pack(push, 1)
struct TraceFileHeader {
    char     magic[8];        // "DS41TRC1"
    uint32_t version;         // 1
    uint32_t hidden_size;     // 5120
    uint32_t topk;            // 32
    uint32_t vocab_size;      // 129280
    uint32_t reserved[2];     // 0
};
struct TraceRecordHeader {
    uint64_t step_id;
    uint32_t seq_pos;
    int32_t  slot_id;
    int32_t  depth_j;
    int32_t  prev_tok;
    int32_t  draft_tok;
    int32_t  accepted;        // 1 if accepted by target verifier, else 0
    float    conf_raw;
    float    temperature;
    int32_t  draft_top_ids[kTraceTopK];
    float    draft_top_logits[kTraceTopK];
    int32_t  target_top_ids[kTraceTopK];
    float    target_top_logits[kTraceTopK];
    // Immediately followed by `hidden_size` uint16_t BF16 values of `x_norm`
};
struct TraceFileHeaderV2 {
    char     magic[8];        // "DS41TRC2"
    uint32_t version;         // 2
    uint32_t hidden_size;     // 5120
    uint32_t topk;            // 32
    uint32_t vocab_size;      // 129280
    uint32_t world_size;      // 4 (or 1)
    uint32_t flags;           // kTraceFlagHiddenFp16
};
struct TraceRecordHeaderV2 {
    uint64_t step_id;                     // 8  (Q)
    uint32_t seq_pos;                     // 4  (I)
    int32_t  slot_id;                     // 4  (i)
    int32_t  depth_j;                     // 4  (i)
    int32_t  k_actual;                    // 4  (i) ragged K in 1..7 for this step
    int32_t  prev_tok;                    // 4  (i) exact prev_tok_id[j]
    int32_t  draft_tok;                   // 4  (i)
    int32_t  target_tok;                  // 4  (i) exact realized target token y_j (or -1 if unavailable)
    int32_t  accepted;                    // 4  (i) 1 if j < accepted_primary else 0
    float    conf_raw;                    // 4  (f)
    float    temperature;                 // 4  (f)
    float    draft_lse;                   // 4  (f) exact global 4-rank LSE of draft logits
    float    target_lse;                  // 4  (f) exact global 4-rank LSE of target logits
    float    draft_y_logit;               // 4  (f) exact draft logit z_draft(y_j), -1e30f if invalid
    float    target_y_logit;              // 4  (f) exact target logit z_target(y_j), -1e30f if invalid
    int32_t  draft_top_ids[kTraceTopK];   // 128 (32i) global 4-rank Top-32
    float    draft_top_logits[kTraceTopK];// 128 (32f)
    int32_t  target_top_ids[kTraceTopK];  // 128 (32i) global 4-rank Top-32
    float    target_top_logits[kTraceTopK]; // 128 (32f)
    // Immediately followed by `hidden_size` uint16_t (FP16 when header.flags & kTraceFlagHiddenFp16)
};
#pragma pack(pop)
static_assert(sizeof(TraceFileHeader) == 32, "TraceFileHeader must be 32 bytes");
static_assert(sizeof(TraceRecordHeader) == 552, "TraceRecordHeader (v1) must be exactly 552 bytes");
static_assert(sizeof(TraceFileHeaderV2) == 32, "TraceFileHeaderV2 must be 32 bytes");
static_assert(sizeof(TraceRecordHeaderV2) == 576, "TraceRecordHeaderV2 (v2) must be exactly 576 bytes");

// POD exchanged across TP ranks via `allgather_host_small` to form unbiased global Top-32 + exact LSE.
struct TraceShardTop32Packet {
    int32_t draft_ids[kTraceTopK];
    float   draft_logits[kTraceTopK];
    double  draft_lse;
    float   draft_y_logit;
    int32_t target_ids[kTraceTopK];
    float   target_logits[kTraceTopK];
    double  target_lse;
    float   target_y_logit;
};

struct TraceGlobalTop32Merged {
    int32_t draft_ids[kTraceTopK];
    float   draft_logits[kTraceTopK];
    float   draft_lse;
    float   draft_y_logit;
    int32_t target_ids[kTraceTopK];
    float   target_logits[kTraceTopK];
    float   target_lse;
    float   target_y_logit;
};

// ============================================================================
// Exact BF16 / FP16 / FP32 & Checksum Utilities (Host-Safe, Zero Dependencies)
// ============================================================================

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
        }
        return static_cast<uint16_t>(u >> 16); // Inf
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// IEEE-754 FP32 -> FP16 round-to-nearest-even (clamps finite magnitudes > 65504 to +/-65504).
inline uint16_t f32_to_f16_rn(float f) noexcept {
    if (!std::isfinite(f)) {
        if (std::isnan(f)) return 0x7E00u;
        return (f < 0.0f) ? 0xFC00u : 0x7C00u;
    }
    if (f > 65504.0f)  f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant       = u & 0x007FFFFFu;
    if (exp == 0u) {
        return static_cast<uint16_t>(sign);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - new_exp;
        const uint32_t half_lsb = (mant >> shift) & 1u;
        const uint32_t rounded  = (mant + ((1u << (shift - 1)) - 1u) + half_lsb) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t half_lsb = (mant >> 13) & 1u;
    mant += 0x00000FFFu + half_lsb;
    if (mant & 0x00800000u) {
        mant = 0u;
        ++new_exp;
        if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13));
}

inline uint16_t bf16_bits_to_f16_rn(uint16_t bf16_bits) noexcept {
    return f32_to_f16_rn(bf16_bits_to_f32(bf16_bits));
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a64(const void* data, size_t nbytes) noexcept {
    return fnv1a64_update(14695981039346656037ULL, data, nbytes);
}

inline uint32_t crc32_ieee_update(uint32_t crc, const void* data, size_t nbytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < nbytes; ++i) {
        c ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

inline uint32_t crc32_ieee(const void* data, size_t nbytes) noexcept {
    return crc32_ieee_update(0u, data, nbytes);
}

// Clamping utilities
inline float clamp_lambda(float raw_lam, float cap = kHardLambdaCap) noexcept {
    if (!std::isfinite(raw_lam)) return 0.0f;
    const float eff_cap = (std::isfinite(cap) && cap > 0.0f)
        ? std::min(cap, kHardLambdaCap)
        : 0.0f;
    if (raw_lam <= 0.0f) return 0.0f;
    if (raw_lam >= eff_cap) return eff_cap;
    return raw_lam;
}

inline float clamp_lambda_v2(float raw_lam, float cap = kHardLambdaCapV2) noexcept {
    if (!std::isfinite(raw_lam)) return 0.0f;
    const float eff_cap = (std::isfinite(cap) && cap > 0.0f)
        ? std::min(cap, kMaxEnvLambdaCap)
        : 0.0f;
    if (raw_lam <= 0.0f) return 0.0f;
    if (raw_lam >= eff_cap) return eff_cap;
    return raw_lam;
}

inline float clamp_cb(float v) noexcept {
    if (!std::isfinite(v)) return 1.0f;
    return (v < kCbMin) ? kCbMin : ((v > kCbMax) ? kCbMax : v);
}

inline float clamp_cm(float v) noexcept {
    if (!std::isfinite(v)) return 1.0f;
    return (v < kCmMin) ? kCmMin : ((v > kCmMax) ? kCmMax : v);
}

DS41_R16_HD int conf_to_quartile(float conf_raw, float e0 = 0.25f, float e1 = 0.50f, float e2 = 0.75f) noexcept {
#ifdef __CUDACC__
    if (!isfinite(conf_raw) || conf_raw < 0.0f) return 1;
#else
    if (!std::isfinite(conf_raw) || conf_raw < 0.0f) return 1;
#endif
    if (conf_raw < e0) return 0;
    if (conf_raw < e1) return 1;
    if (conf_raw < e2) return 2;
    return 3;
}

inline float env_res16_lambda_cap(float default_cap, bool* out_explicit = nullptr) noexcept {
    if (out_explicit) *out_explicit = false;
    if (const char* v = std::getenv("DS41_RES16_LAMBDA_CAP"); v && v[0] != '\0') {
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end != v && std::isfinite(parsed) && parsed >= 0.0f && parsed <= kMaxEnvLambdaCap) {
            if (out_explicit) *out_explicit = true;
            return parsed;
        }
    }
    return default_cap;
}

inline std::string env_res16_adapter_path() {
    const char* v = std::getenv("DS41_DSPARK_RES16_ADAPTER");
    if (!v || v[0] == '\0') return std::string();
    return std::string(v);
}

inline std::string env_trace_dump_path() {
    const char* v = std::getenv("DS41_TRACE_DUMP_PATH");
    if (!v || v[0] == '\0') return std::string();
    return std::string(v);
}

// ============================================================================
// Pass 23A: Deterministic Global 4-Rank Top-32 + Exact FP64 LSE Merger (`DS41TRC2`)
// ============================================================================

inline double compute_local_lse_f64(const float* logits, int n) noexcept {
    if (!logits || n <= 0) return -std::numeric_limits<double>::infinity();
    double m = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (std::isfinite(v) && static_cast<double>(v) > m) m = static_cast<double>(v);
    }
    if (!std::isfinite(m)) return -std::numeric_limits<double>::infinity();
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double d = static_cast<double>(v) - m;
        if (d > -745.0) s += std::exp(d);
    }
    return (s > 0.0) ? (m + std::log(s)) : m;
}

inline void extract_shard_top32_lse_host(
    const float* logits_local,
    int V_local,
    int vocab_off,
    int32_t target_tok,
    int32_t out_ids[kTraceTopK],
    float out_logits[kTraceTopK],
    double& out_lse,
    float& out_y_logit
) noexcept {
    for (int k = 0; k < kTraceTopK; ++k) {
        out_ids[k]    = -1;
        out_logits[k] = -1e30f;
    }
    out_lse = -std::numeric_limits<double>::infinity();
    out_y_logit = -std::numeric_limits<float>::infinity();
    if (!logits_local || V_local <= 0) return;

    out_lse = compute_local_lse_f64(logits_local, V_local);
    if (target_tok >= vocab_off && target_tok < vocab_off + V_local) {
        const float yv = logits_local[target_tok - vocab_off];
        out_y_logit = std::isfinite(yv) ? yv : -1e30f;
    }
    for (int v = 0; v < V_local; ++v) {
        const float lv = logits_local[v];
        if (!std::isfinite(lv)) continue;
        const int32_t gid = vocab_off + v;
        if (lv < out_logits[kTraceTopK - 1] ||
            (lv == out_logits[kTraceTopK - 1] && out_ids[kTraceTopK - 1] >= 0 && gid >= out_ids[kTraceTopK - 1])) {
            continue;
        }
        int pos = kTraceTopK - 1;
        while (pos > 0 &&
               (lv > out_logits[pos - 1] ||
                (lv == out_logits[pos - 1] && (out_ids[pos - 1] < 0 || gid < out_ids[pos - 1])))) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos]    = out_ids[pos - 1];
            --pos;
        }
        out_logits[pos] = lv;
        out_ids[pos]    = gid;
    }
}

inline TraceGlobalTop32Merged merge_global_top32_shards(
    const TraceShardTop32Packet* shards,
    int world_size
) noexcept {
    TraceGlobalTop32Merged out{};
    for (int k = 0; k < kTraceTopK; ++k) {
        out.draft_ids[k]     = -1;
        out.draft_logits[k]  = -1e30f;
        out.target_ids[k]    = -1;
        out.target_logits[k] = -1e30f;
    }
    out.draft_lse      = -1e30f;
    out.target_lse     = -1e30f;
    out.draft_y_logit  = -1e30f;
    out.target_y_logit = -1e30f;
    if (!shards || world_size <= 0) return out;

    auto merge_side = [&](bool is_draft) {
        struct Cand { float v; int32_t id; };
        std::vector<Cand> pool;
        pool.reserve(static_cast<size_t>(world_size) * static_cast<size_t>(kTraceTopK));
        double max_lse = -std::numeric_limits<double>::infinity();
        float  y_best  = -1e30f;
        bool   y_found = false;

        for (int r = 0; r < world_size; ++r) {
            const int32_t* ids = is_draft ? shards[r].draft_ids     : shards[r].target_ids;
            const float*   lgs = is_draft ? shards[r].draft_logits  : shards[r].target_logits;
            const double   lse = is_draft ? shards[r].draft_lse     : shards[r].target_lse;
            const float    yl  = is_draft ? shards[r].draft_y_logit : shards[r].target_y_logit;
            if (std::isfinite(lse) && lse > max_lse) max_lse = lse;
            if (std::isfinite(yl) && (!y_found || yl > y_best)) {
                y_best  = yl;
                y_found = true;
            }
            for (int k = 0; k < kTraceTopK; ++k) {
                if (ids[k] >= 0 && std::isfinite(lgs[k])) {
                    pool.push_back({lgs[k], ids[k]});
                }
            }
        }
        std::sort(pool.begin(), pool.end(), [](const Cand& a, const Cand& b) noexcept {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        });

        int32_t* dst_ids = is_draft ? out.draft_ids    : out.target_ids;
        float*   dst_lgs = is_draft ? out.draft_logits : out.target_logits;
        int w = 0;
        for (const auto& c : pool) {
            bool dup = false;
            for (int u = 0; u < w; ++u) {
                if (dst_ids[u] == c.id) { dup = true; break; }
            }
            if (dup) continue;
            dst_ids[w] = c.id;
            dst_lgs[w] = c.v;
            if (++w >= kTraceTopK) break;
        }

        double lse_glob = -1e30;
        if (std::isfinite(max_lse)) {
            double s = 0.0;
            for (int r = 0; r < world_size; ++r) {
                const double lse = is_draft ? shards[r].draft_lse : shards[r].target_lse;
                if (!std::isfinite(lse)) continue;
                const double d = lse - max_lse;
                if (d > -745.0) s += std::exp(d);
            }
            lse_glob = (s > 0.0) ? (max_lse + std::log(s)) : max_lse;
        }
        if (is_draft) {
            out.draft_lse     = static_cast<float>(lse_glob);
            out.draft_y_logit = y_best;
        } else {
            out.target_lse     = static_cast<float>(lse_glob);
            out.target_y_logit = y_best;
        }
    };

    merge_side(true);
    merge_side(false);
    return out;
}

// ============================================================================
// Payload Offset Calculation & Validation (`DS41R16A` v1 + `DS41R16B` v2)
// ============================================================================

struct Res16PayloadLayout {
    uint64_t off_w_ctx   = 0;
    uint64_t off_b_ctx   = 0;
    uint64_t off_w1_x    = 0;
    uint64_t off_w1_cond = 0;
    uint64_t off_b1      = 0;
    uint64_t off_w2      = 0;
    uint64_t off_b2      = 0;
    uint64_t off_lambda  = 0;
    // DS41R16B (v2) FiLM + recurrent + per-depth x conf-quartile scales (0 in v1)
    uint64_t off_w_g     = 0;
    uint64_t off_w_e     = 0;
    uint64_t off_w_r     = 0;
    uint64_t off_c_b     = 0;
    uint64_t off_c_m     = 0;
    // Sharded vocab residual basis (always last for direct rank slicing!)
    uint64_t off_u_rank  = 0;
    uint64_t payload_bytes = 0;
};

inline Res16PayloadLayout compute_payload_layout(
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t proj_dim,
    uint32_t mlp_hidden,
    uint32_t rank,
    uint32_t max_depths,
    uint32_t cond_dim,
    uint32_t version = kFileVersion,
    uint32_t mk_dim = 0u,
    uint32_t conf_buckets = 0u
) noexcept {
    Res16PayloadLayout l{};
    uint64_t off = 0;
    l.off_w_ctx   = off; off += static_cast<uint64_t>(proj_dim) * hidden_size * 2ULL;
    l.off_b_ctx   = off; off += static_cast<uint64_t>(proj_dim) * 4ULL;
    l.off_w1_x    = off; off += static_cast<uint64_t>(mlp_hidden) * proj_dim * 2ULL;
    l.off_w1_cond = off; off += static_cast<uint64_t>(max_depths) * mlp_hidden * cond_dim * 4ULL;
    l.off_b1      = off; off += static_cast<uint64_t>(max_depths) * mlp_hidden * 4ULL;
    l.off_w2      = off; off += static_cast<uint64_t>(max_depths) * rank * mlp_hidden * 2ULL;
    l.off_b2      = off; off += static_cast<uint64_t>(max_depths) * rank * 4ULL;
    l.off_lambda  = off; off += static_cast<uint64_t>(max_depths) * 4ULL;
    if (version == kFileVersionV2) {
        l.off_w_g = off; off += static_cast<uint64_t>(mlp_hidden) * mk_dim * 2ULL;
        l.off_w_e = off; off += static_cast<uint64_t>(mlp_hidden) * mk_dim * 2ULL;
        l.off_w_r = off; off += static_cast<uint64_t>(mlp_hidden) * rank * 4ULL;
        l.off_c_b = off; off += static_cast<uint64_t>(max_depths) * conf_buckets * 4ULL;
        l.off_c_m = off; off += static_cast<uint64_t>(max_depths) * conf_buckets * 4ULL;
    }
    l.off_u_rank  = off; off += static_cast<uint64_t>(vocab_size) * rank * 2ULL;
    l.payload_bytes = off;
    return l;
}

inline bool validate_header(
    const Res16FileHeader& hdr,
    int expected_hidden,
    int local_vocab_offset,
    int local_vocab_rows,
    uint64_t file_size_bytes = 0ULL
) noexcept {
    const bool is_v1 = (std::memcmp(hdr.magic, kFileMagic, 8) == 0 && hdr.version == kFileVersion);
    const bool is_v2 = (std::memcmp(hdr.magic, kFileMagicV2, 8) == 0 && hdr.version == kFileVersionV2);
    if (!is_v1 && !is_v2) return false;
    if (hdr.vocab_size == 0u || hdr.hidden_size == 0u || (hdr.hidden_size & 7u) != 0u) return false;
    if (expected_hidden > 0 && static_cast<int>(hdr.hidden_size) != expected_hidden) return false;
    if (hdr.proj_dim != static_cast<uint32_t>(kDefaultProjDim)) return false;
    if (hdr.mlp_hidden != static_cast<uint32_t>(kDefaultMlpHidden)) return false;
    if (is_v1) {
        if (hdr.rank != static_cast<uint32_t>(kRank)) return false;
    } else {
        if (hdr.rank != static_cast<uint32_t>(kRank) && hdr.rank != static_cast<uint32_t>(kMaxRank)) return false;
        if (hdr.mk_dim != static_cast<uint32_t>(kMkEmbedDim)) return false;
        if (hdr.conf_buckets != static_cast<uint32_t>(kConfBuckets)) return false;
    }
    if (hdr.max_depths == 0u || hdr.max_depths > static_cast<uint32_t>(kMaxDepths)) return false;
    if (hdr.cond_dim != static_cast<uint32_t>(kCondDim)) return false;
    if (!std::isfinite(hdr.lambda_cap) || hdr.lambda_cap < 0.0f) return false;
    if (local_vocab_offset < 0 || local_vocab_rows <= 0) return false;
    if (static_cast<uint64_t>(local_vocab_offset) + static_cast<uint64_t>(local_vocab_rows) >
        static_cast<uint64_t>(hdr.vocab_size)) {
        return false;
    }
    const auto lay = compute_payload_layout(
        hdr.vocab_size, hdr.hidden_size, hdr.proj_dim,
        hdr.mlp_hidden, hdr.rank, hdr.max_depths, hdr.cond_dim,
        hdr.version, is_v2 ? hdr.mk_dim : 0u, is_v2 ? hdr.conf_buckets : 0u);
    if (hdr.payload_bytes != lay.payload_bytes) return false;
    if (hdr.total_bytes != sizeof(Res16FileHeader) + lay.payload_bytes) return false;
    if (file_size_bytes > 0ULL && file_size_bytes != hdr.total_bytes) return false;
    return true;
}

inline uint64_t header_digest_u64(const Res16FileHeader& hdr) noexcept {
    uint64_t h = fnv1a64(&hdr, sizeof(Res16FileHeader));
    return (h == 0ULL) ? 1ULL : h;
}

// ============================================================================
// Host Adapter Representation, Loader & Binary Writer (`DS41R16A` + `DS41R16B`)
// ============================================================================

struct Res16HostAdapter {
    Res16FileHeader hdr{};
    bool     is_v2        = false;
    int      vocab_total  = 0;
    int      vocab_offset = 0;
    int      vocab_local  = 0;
    int      hidden_size  = 0;
    int      proj_dim     = kDefaultProjDim;
    int      mlp_hidden   = kDefaultMlpHidden;
    int      rank         = kRank;
    int      max_depths   = kMaxDepths;
    int      cond_dim     = kCondDim;
    int      mk_dim       = 0;
    int      conf_buckets = 0;
    float    conf_q_edges[3] = {0.25f, 0.50f, 0.75f};
    float    lambda_cap   = kHardLambdaCap;
    bool     has_post_head_cond  = false;
    bool     has_nonunit_scales  = false;
    uint64_t digest_u64   = 0ULL;

    std::vector<uint16_t> w_ctx;    // [proj_dim, hidden_size] BF16
    std::vector<float>    b_ctx;    // [proj_dim] FP32
    std::vector<uint16_t> w1_x;     // [mlp_hidden, proj_dim] BF16
    std::vector<float>    w1_cond;  // [max_depths, mlp_hidden, cond_dim] FP32
    std::vector<float>    b1;       // [max_depths, mlp_hidden] FP32
    std::vector<uint16_t> w2;       // [max_depths, rank, mlp_hidden] BF16
    std::vector<float>    b2;       // [max_depths, rank] FP32
    std::vector<float>    lambda;   // [max_depths] FP32
    // DS41R16B (v2) FiLM + recurrent + per-depth x conf-quartile scales
    std::vector<uint16_t> w_g;      // [mlp_hidden, mk_dim] BF16
    std::vector<uint16_t> w_e;      // [mlp_hidden, mk_dim] BF16
    std::vector<float>    w_r;      // [mlp_hidden, rank] FP32
    std::vector<float>    c_b;      // [max_depths, conf_buckets] FP32 in [0.60, 1.35]
    std::vector<float>    c_m;      // [max_depths, conf_buckets] FP32 in [0.25, 2.50]
    std::vector<uint16_t> u_rank;   // [vocab_local, rank] BF16

    bool valid() const noexcept {
        const bool base_ok =
            vocab_local > 0 && hidden_size > 0 &&
            (rank == kRank || (is_v2 && rank == kMaxRank)) &&
            w_ctx.size()   == static_cast<size_t>(proj_dim) * hidden_size &&
            b_ctx.size()   == static_cast<size_t>(proj_dim) &&
            w1_x.size()    == static_cast<size_t>(mlp_hidden) * proj_dim &&
            w1_cond.size() == static_cast<size_t>(max_depths) * mlp_hidden * cond_dim &&
            b1.size()      == static_cast<size_t>(max_depths) * mlp_hidden &&
            w2.size()      == static_cast<size_t>(max_depths) * rank * mlp_hidden &&
            b2.size()      == static_cast<size_t>(max_depths) * rank &&
            lambda.size()  == static_cast<size_t>(max_depths) &&
            u_rank.size()  == static_cast<size_t>(vocab_local) * rank;
        if (!base_ok) return false;
        if (!is_v2) return true;
        return mk_dim == kMkEmbedDim && conf_buckets == kConfBuckets &&
               w_g.size() == static_cast<size_t>(mlp_hidden) * mk_dim &&
               w_e.size() == static_cast<size_t>(mlp_hidden) * mk_dim &&
               w_r.size() == static_cast<size_t>(mlp_hidden) * rank &&
               c_b.size() == static_cast<size_t>(max_depths) * conf_buckets &&
               c_m.size() == static_cast<size_t>(max_depths) * conf_buckets;
    }

    bool all_lambdas_zero() const noexcept {
        for (float lv : lambda) {
            if (lv != 0.0f) return false;
        }
        return true;
    }

    bool all_u_zero() const noexcept {
        for (uint16_t u : u_rank) {
            if ((u & 0x7FFFu) != 0u) return false;
        }
        return true;
    }

    bool all_scales_unit() const noexcept {
        if (!is_v2) return true;
        for (float v : c_b) if (v != 1.0f) return false;
        for (float v : c_m) if (v != 1.0f) return false;
        return true;
    }
};

inline Res16HostAdapter make_identity_adapter(
    int vocab_size,
    int hidden_size,
    int max_depths = kMaxDepths,
    float lambda_cap = kHardLambdaCap
) {
    Res16HostAdapter a{};
    a.is_v2        = false;
    a.vocab_total  = vocab_size;
    a.vocab_offset = 0;
    a.vocab_local  = vocab_size;
    a.hidden_size  = hidden_size;
    a.proj_dim     = kDefaultProjDim;
    a.mlp_hidden   = kDefaultMlpHidden;
    a.rank         = kRank;
    a.max_depths   = std::min(std::max(1, max_depths), kMaxDepths);
    a.cond_dim     = kCondDim;
    a.lambda_cap   = clamp_lambda(lambda_cap, kHardLambdaCap);
    if (a.lambda_cap == 0.0f && lambda_cap > 0.0f) a.lambda_cap = kHardLambdaCap;
    a.has_post_head_cond = false;
    a.has_nonunit_scales = false;

    a.w_ctx.assign(static_cast<size_t>(a.proj_dim) * hidden_size, 0u);
    a.b_ctx.assign(static_cast<size_t>(a.proj_dim), 0.0f);
    a.w1_x.assign(static_cast<size_t>(a.mlp_hidden) * a.proj_dim, 0u);
    a.w1_cond.assign(static_cast<size_t>(a.max_depths) * a.mlp_hidden * a.cond_dim, 0.0f);
    a.b1.assign(static_cast<size_t>(a.max_depths) * a.mlp_hidden, 0.0f);
    a.w2.assign(static_cast<size_t>(a.max_depths) * a.rank * a.mlp_hidden, 0u);
    a.b2.assign(static_cast<size_t>(a.max_depths) * a.rank, 0.0f);
    a.lambda.assign(static_cast<size_t>(a.max_depths), 0.0f);
    a.u_rank.assign(static_cast<size_t>(vocab_size) * a.rank, 0u);
    return a;
}

inline Res16HostAdapter make_identity_adapter_v2(
    int vocab_size,
    int hidden_size,
    int rank = kRank,
    int max_depths = kMaxDepths,
    float lambda_cap = kHardLambdaCapV2
) {
    Res16HostAdapter a{};
    a.is_v2        = true;
    a.vocab_total  = vocab_size;
    a.vocab_offset = 0;
    a.vocab_local  = vocab_size;
    a.hidden_size  = hidden_size;
    a.proj_dim     = kDefaultProjDim;
    a.mlp_hidden   = kDefaultMlpHidden;
    a.rank         = (rank == kMaxRank) ? kMaxRank : kRank;
    a.max_depths   = std::min(std::max(1, max_depths), kMaxDepths);
    a.cond_dim     = kCondDim;
    a.mk_dim       = kMkEmbedDim;
    a.conf_buckets = kConfBuckets;
    a.conf_q_edges[0] = 0.25f;
    a.conf_q_edges[1] = 0.50f;
    a.conf_q_edges[2] = 0.75f;
    a.lambda_cap   = clamp_lambda_v2(lambda_cap, kMaxEnvLambdaCap);
    if (a.lambda_cap == 0.0f && lambda_cap > 0.0f) a.lambda_cap = kHardLambdaCapV2;
    a.has_post_head_cond = false;
    a.has_nonunit_scales = false;

    a.w_ctx.assign(static_cast<size_t>(a.proj_dim) * hidden_size, 0u);
    a.b_ctx.assign(static_cast<size_t>(a.proj_dim), 0.0f);
    a.w1_x.assign(static_cast<size_t>(a.mlp_hidden) * a.proj_dim, 0u);
    a.w1_cond.assign(static_cast<size_t>(a.max_depths) * a.mlp_hidden * a.cond_dim, 0.0f);
    a.b1.assign(static_cast<size_t>(a.max_depths) * a.mlp_hidden, 0.0f);
    a.w2.assign(static_cast<size_t>(a.max_depths) * a.rank * a.mlp_hidden, 0u);
    a.b2.assign(static_cast<size_t>(a.max_depths) * a.rank, 0.0f);
    a.lambda.assign(static_cast<size_t>(a.max_depths), 0.0f);
    a.w_g.assign(static_cast<size_t>(a.mlp_hidden) * a.mk_dim, 0u);
    a.w_e.assign(static_cast<size_t>(a.mlp_hidden) * a.mk_dim, 0u);
    a.w_r.assign(static_cast<size_t>(a.mlp_hidden) * a.rank, 0.0f);
    a.c_b.assign(static_cast<size_t>(a.max_depths) * a.conf_buckets, 1.0f);
    a.c_m.assign(static_cast<size_t>(a.max_depths) * a.conf_buckets, 1.0f);
    a.u_rank.assign(static_cast<size_t>(vocab_size) * a.rank, 0u);
    return a;
}

inline bool write_res16_file(
    const std::string& path,
    const Res16HostAdapter& full_adapter,
    std::string* err_out = nullptr
) {
    if (!full_adapter.valid() || full_adapter.vocab_offset != 0 ||
        full_adapter.vocab_local != full_adapter.vocab_total) {
        if (err_out) *err_out = "write_res16_file requires a valid full (unsharded) Res16HostAdapter";
        return false;
    }

    const bool is_v2 = full_adapter.is_v2;
    const uint32_t ver = is_v2 ? kFileVersionV2 : kFileVersion;
    const auto lay = compute_payload_layout(
        static_cast<uint32_t>(full_adapter.vocab_total),
        static_cast<uint32_t>(full_adapter.hidden_size),
        static_cast<uint32_t>(full_adapter.proj_dim),
        static_cast<uint32_t>(full_adapter.mlp_hidden),
        static_cast<uint32_t>(full_adapter.rank),
        static_cast<uint32_t>(full_adapter.max_depths),
        static_cast<uint32_t>(full_adapter.cond_dim),
        ver,
        is_v2 ? static_cast<uint32_t>(full_adapter.mk_dim) : 0u,
        is_v2 ? static_cast<uint32_t>(full_adapter.conf_buckets) : 0u);

    std::vector<uint8_t> payload(static_cast<size_t>(lay.payload_bytes), 0u);
    auto put = [&](uint64_t off, const void* src, size_t nbytes) {
        std::memcpy(payload.data() + off, src, nbytes);
    };

    bool has_post_cond = false;
    for (int d = 0; d < full_adapter.max_depths && !has_post_cond; ++d) {
        for (int h = 0; h < full_adapter.mlp_hidden && !has_post_cond; ++h) {
            for (int c = 1; c < full_adapter.cond_dim; ++c) {
                const float w = full_adapter.w1_cond[(static_cast<size_t>(d) * full_adapter.mlp_hidden + h) * full_adapter.cond_dim + c];
                if (w != 0.0f) { has_post_cond = true; break; }
            }
        }
    }

    const float default_cap = is_v2 ? kHardLambdaCapV2 : kHardLambdaCap;
    const float max_cap = is_v2 ? kMaxEnvLambdaCap : kHardLambdaCap;
    const float eff_cap = (full_adapter.lambda_cap > 0.0f)
        ? std::min(full_adapter.lambda_cap, max_cap)
        : default_cap;

    std::vector<float> clamped_lam(full_adapter.lambda.size());
    bool all_zero_lam = true;
    for (size_t i = 0; i < full_adapter.lambda.size(); ++i) {
        clamped_lam[i] = is_v2
            ? clamp_lambda_v2(full_adapter.lambda[i], eff_cap)
            : clamp_lambda(full_adapter.lambda[i], eff_cap);
        if (clamped_lam[i] != 0.0f) all_zero_lam = false;
    }

    put(lay.off_w_ctx,   full_adapter.w_ctx.data(),   full_adapter.w_ctx.size() * sizeof(uint16_t));
    put(lay.off_b_ctx,   full_adapter.b_ctx.data(),   full_adapter.b_ctx.size() * sizeof(float));
    put(lay.off_w1_x,    full_adapter.w1_x.data(),    full_adapter.w1_x.size() * sizeof(uint16_t));
    put(lay.off_w1_cond, full_adapter.w1_cond.data(), full_adapter.w1_cond.size() * sizeof(float));
    put(lay.off_b1,      full_adapter.b1.data(),      full_adapter.b1.size() * sizeof(float));
    put(lay.off_w2,      full_adapter.w2.data(),      full_adapter.w2.size() * sizeof(uint16_t));
    put(lay.off_b2,      full_adapter.b2.data(),      full_adapter.b2.size() * sizeof(float));
    put(lay.off_lambda,  clamped_lam.data(),          clamped_lam.size() * sizeof(float));

    bool nonunit_scales = false;
    if (is_v2) {
        std::vector<float> cb_c(full_adapter.c_b.size());
        std::vector<float> cm_c(full_adapter.c_m.size());
        for (size_t i = 0; i < cb_c.size(); ++i) {
            cb_c[i] = clamp_cb(full_adapter.c_b[i]);
            if (cb_c[i] != 1.0f) nonunit_scales = true;
        }
        for (size_t i = 0; i < cm_c.size(); ++i) {
            cm_c[i] = clamp_cm(full_adapter.c_m[i]);
            if (cm_c[i] != 1.0f) nonunit_scales = true;
        }
        put(lay.off_w_g, full_adapter.w_g.data(), full_adapter.w_g.size() * sizeof(uint16_t));
        put(lay.off_w_e, full_adapter.w_e.data(), full_adapter.w_e.size() * sizeof(uint16_t));
        put(lay.off_w_r, full_adapter.w_r.data(), full_adapter.w_r.size() * sizeof(float));
        put(lay.off_c_b, cb_c.data(), cb_c.size() * sizeof(float));
        put(lay.off_c_m, cm_c.data(), cm_c.size() * sizeof(float));
    }
    put(lay.off_u_rank, full_adapter.u_rank.data(), full_adapter.u_rank.size() * sizeof(uint16_t));

    Res16FileHeader hdr{};
    std::memcpy(hdr.magic, is_v2 ? kFileMagicV2 : kFileMagic, 8);
    hdr.version       = ver;
    hdr.vocab_size    = static_cast<uint32_t>(full_adapter.vocab_total);
    hdr.hidden_size   = static_cast<uint32_t>(full_adapter.hidden_size);
    hdr.proj_dim      = static_cast<uint32_t>(full_adapter.proj_dim);
    hdr.mlp_hidden    = static_cast<uint32_t>(full_adapter.mlp_hidden);
    hdr.rank          = static_cast<uint32_t>(full_adapter.rank);
    hdr.max_depths    = static_cast<uint32_t>(full_adapter.max_depths);
    hdr.cond_dim      = static_cast<uint32_t>(full_adapter.cond_dim);
    hdr.flags         = (has_post_cond ? kFlagHasPostHeadCond : 0u) |
                        ((all_zero_lam && !nonunit_scales) ? kFlagIdentityInit : 0u) |
                        (is_v2 ? (kFlagHasFiLM | (nonunit_scales ? kFlagHasDepthConfScales : 0u)) : 0u);
    hdr.lambda_cap    = eff_cap;
    hdr.payload_crc32 = crc32_ieee(payload.data(), payload.size());
    hdr.payload_bytes = lay.payload_bytes;
    hdr.payload_fnv64 = fnv1a64(payload.data(), payload.size());
    hdr.total_bytes   = sizeof(Res16FileHeader) + lay.payload_bytes;
    if (is_v2) {
        hdr.mk_dim          = static_cast<uint32_t>(full_adapter.mk_dim);
        hdr.conf_buckets    = static_cast<uint32_t>(full_adapter.conf_buckets);
        hdr.conf_q_edges[0] = full_adapter.conf_q_edges[0];
        hdr.conf_q_edges[1] = full_adapter.conf_q_edges[1];
        hdr.conf_q_edges[2] = full_adapter.conf_q_edges[2];
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        if (err_out) *err_out = "Failed to open DS41R16 output path: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (!f) {
        if (err_out) *err_out = "Failed while writing DS41R16 file: " + path;
        return false;
    }
    return true;
}

inline bool load_res16_file(
    const std::string& path,
    int expected_hidden,
    int local_vocab_offset,
    int local_vocab_rows,
    Res16HostAdapter& out,
    std::string* err_out = nullptr
) {
    out = Res16HostAdapter{};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err_out) *err_out = "DS41R16 file not found: " + path;
        return false;
    }
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < static_cast<std::streamoff>(sizeof(Res16FileHeader))) {
        if (err_out) *err_out = "DS41R16 file too small: " + path;
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    f.seekg(0, std::ios::beg);

    Res16FileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f) {
        if (err_out) *err_out = "Short read on DS41R16 header: " + path;
        return false;
    }
    const int v_off = local_vocab_offset;
    const int v_loc = (local_vocab_rows > 0) ? local_vocab_rows : static_cast<int>(hdr.vocab_size);
    if (!validate_header(hdr, expected_hidden, v_off, v_loc, fsize)) {
        if (err_out) *err_out = "Invalid DS41R16 header or dimensions in: " + path;
        return false;
    }

    std::vector<uint8_t> payload(static_cast<size_t>(hdr.payload_bytes));
    f.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (!f) {
        if (err_out) *err_out = "Short read on DS41R16 payload: " + path;
        return false;
    }

    const uint32_t got_crc = crc32_ieee(payload.data(), payload.size());
    if (got_crc != hdr.payload_crc32) {
        if (err_out) *err_out = "DS41R16 CRC-32 mismatch (corrupted adapter): " + path;
        return false;
    }
    const uint64_t got_fnv = fnv1a64(payload.data(), payload.size());
    if (got_fnv != hdr.payload_fnv64) {
        if (err_out) *err_out = "DS41R16 FNV-64 mismatch (corrupted adapter): " + path;
        return false;
    }

    const bool is_v2 = (hdr.version == kFileVersionV2);
    const auto lay = compute_payload_layout(
        hdr.vocab_size, hdr.hidden_size, hdr.proj_dim,
        hdr.mlp_hidden, hdr.rank, hdr.max_depths, hdr.cond_dim,
        hdr.version, is_v2 ? hdr.mk_dim : 0u, is_v2 ? hdr.conf_buckets : 0u);

    out.hdr          = hdr;
    out.is_v2        = is_v2;
    out.vocab_total  = static_cast<int>(hdr.vocab_size);
    out.vocab_offset = v_off;
    out.vocab_local  = v_loc;
    out.hidden_size  = static_cast<int>(hdr.hidden_size);
    out.proj_dim     = static_cast<int>(hdr.proj_dim);
    out.mlp_hidden   = static_cast<int>(hdr.mlp_hidden);
    out.rank         = static_cast<int>(hdr.rank);
    out.max_depths   = static_cast<int>(hdr.max_depths);
    out.cond_dim     = static_cast<int>(hdr.cond_dim);
    out.mk_dim       = is_v2 ? static_cast<int>(hdr.mk_dim) : 0;
    out.conf_buckets = is_v2 ? static_cast<int>(hdr.conf_buckets) : 0;
    if (is_v2 && std::isfinite(hdr.conf_q_edges[0]) && std::isfinite(hdr.conf_q_edges[1]) &&
        std::isfinite(hdr.conf_q_edges[2]) &&
        hdr.conf_q_edges[0] < hdr.conf_q_edges[1] && hdr.conf_q_edges[1] < hdr.conf_q_edges[2]) {
        out.conf_q_edges[0] = hdr.conf_q_edges[0];
        out.conf_q_edges[1] = hdr.conf_q_edges[1];
        out.conf_q_edges[2] = hdr.conf_q_edges[2];
    } else {
        out.conf_q_edges[0] = 0.25f;
        out.conf_q_edges[1] = 0.50f;
        out.conf_q_edges[2] = 0.75f;
    }

    bool env_cap_explicit = false;
    const float default_cap = is_v2 ? kHardLambdaCapV2 : kHardLambdaCap;
    const float env_cap = env_res16_lambda_cap(default_cap, &env_cap_explicit);
    out.lambda_cap = env_cap_explicit
        ? env_cap
        : std::min(hdr.lambda_cap, default_cap);
    out.digest_u64 = header_digest_u64(hdr);

    auto get = [&](uint64_t off, void* dst, size_t nbytes) {
        std::memcpy(dst, payload.data() + off, nbytes);
    };

    out.w_ctx.resize(static_cast<size_t>(out.proj_dim) * out.hidden_size);
    out.b_ctx.resize(static_cast<size_t>(out.proj_dim));
    out.w1_x.resize(static_cast<size_t>(out.mlp_hidden) * out.proj_dim);
    out.w1_cond.resize(static_cast<size_t>(out.max_depths) * out.mlp_hidden * out.cond_dim);
    out.b1.resize(static_cast<size_t>(out.max_depths) * out.mlp_hidden);
    out.w2.resize(static_cast<size_t>(out.max_depths) * out.rank * out.mlp_hidden);
    out.b2.resize(static_cast<size_t>(out.max_depths) * out.rank);
    out.lambda.resize(static_cast<size_t>(out.max_depths));
    out.u_rank.resize(static_cast<size_t>(out.vocab_local) * out.rank);

    get(lay.off_w_ctx,   out.w_ctx.data(),   out.w_ctx.size() * sizeof(uint16_t));
    get(lay.off_b_ctx,   out.b_ctx.data(),   out.b_ctx.size() * sizeof(float));
    get(lay.off_w1_x,    out.w1_x.data(),    out.w1_x.size() * sizeof(uint16_t));
    get(lay.off_w1_cond, out.w1_cond.data(), out.w1_cond.size() * sizeof(float));
    get(lay.off_b1,      out.b1.data(),      out.b1.size() * sizeof(float));
    get(lay.off_w2,      out.w2.data(),      out.w2.size() * sizeof(uint16_t));
    get(lay.off_b2,      out.b2.data(),      out.b2.size() * sizeof(float));
    get(lay.off_lambda,  out.lambda.data(),  out.lambda.size() * sizeof(float));

    // Hard-clamp lambda on load regardless of file contents (defense in depth!)
    for (float& lv : out.lambda) {
        lv = is_v2
            ? clamp_lambda_v2(lv, out.lambda_cap)
            : clamp_lambda(lv, out.lambda_cap);
    }

    if (is_v2) {
        out.w_g.resize(static_cast<size_t>(out.mlp_hidden) * out.mk_dim);
        out.w_e.resize(static_cast<size_t>(out.mlp_hidden) * out.mk_dim);
        out.w_r.resize(static_cast<size_t>(out.mlp_hidden) * out.rank);
        out.c_b.resize(static_cast<size_t>(out.max_depths) * out.conf_buckets);
        out.c_m.resize(static_cast<size_t>(out.max_depths) * out.conf_buckets);
        get(lay.off_w_g, out.w_g.data(), out.w_g.size() * sizeof(uint16_t));
        get(lay.off_w_e, out.w_e.data(), out.w_e.size() * sizeof(uint16_t));
        get(lay.off_w_r, out.w_r.data(), out.w_r.size() * sizeof(float));
        get(lay.off_c_b, out.c_b.data(), out.c_b.size() * sizeof(float));
        get(lay.off_c_m, out.c_m.data(), out.c_m.size() * sizeof(float));
        bool nonunit = false;
        for (float& v : out.c_b) { v = clamp_cb(v); if (v != 1.0f) nonunit = true; }
        for (float& v : out.c_m) { v = clamp_cm(v); if (v != 1.0f) nonunit = true; }
        out.has_nonunit_scales = nonunit;
    } else {
        out.has_nonunit_scales = false;
    }

    // Recompute post-head conditioning flag directly from weights
    bool has_post = is_v2; // v2 always uses per-depth prev_tok FiLM & recurrent h_{j-1}
    for (int d = 0; d < out.max_depths && !has_post; ++d) {
        for (int h = 0; h < out.mlp_hidden && !has_post; ++h) {
            for (int c = 1; c < out.cond_dim; ++c) {
                const float w = out.w1_cond[(static_cast<size_t>(d) * out.mlp_hidden + h) * out.cond_dim + c];
                if (w != 0.0f) { has_post = true; break; }
            }
        }
    }
    out.has_post_head_cond = has_post;

    // Slice ONLY this rank's [vocab_offset .. vocab_offset + vocab_local) rows of U_rank!
    const uint64_t u_slice_off = lay.off_u_rank +
        static_cast<uint64_t>(v_off) * static_cast<uint64_t>(out.rank) * sizeof(uint16_t);
    get(u_slice_off, out.u_rank.data(), out.u_rank.size() * sizeof(uint16_t));
    return true;
}

// ============================================================================
// Exact Canonical Host Math (Matches GPU Kernels Bit-for-Bit on dot16 / dot32)
// ============================================================================

inline float dot16_bf16_f32_canonical(const uint16_t u_bf16[kRank], const float h[kRank]) noexcept {
    const float s0 = std::fma(bf16_bits_to_f32(u_bf16[0]),  h[0],  bf16_bits_to_f32(u_bf16[1])  * h[1]);
    const float s1 = std::fma(bf16_bits_to_f32(u_bf16[2]),  h[2],  bf16_bits_to_f32(u_bf16[3])  * h[3]);
    const float s2 = std::fma(bf16_bits_to_f32(u_bf16[4]),  h[4],  bf16_bits_to_f32(u_bf16[5])  * h[5]);
    const float s3 = std::fma(bf16_bits_to_f32(u_bf16[6]),  h[6],  bf16_bits_to_f32(u_bf16[7])  * h[7]);
    const float s4 = std::fma(bf16_bits_to_f32(u_bf16[8]),  h[8],  bf16_bits_to_f32(u_bf16[9])  * h[9]);
    const float s5 = std::fma(bf16_bits_to_f32(u_bf16[10]), h[10], bf16_bits_to_f32(u_bf16[11]) * h[11]);
    const float s6 = std::fma(bf16_bits_to_f32(u_bf16[12]), h[12], bf16_bits_to_f32(u_bf16[13]) * h[13]);
    const float s7 = std::fma(bf16_bits_to_f32(u_bf16[14]), h[14], bf16_bits_to_f32(u_bf16[15]) * h[15]);
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

inline float dotR_bf16_f32_canonical(const uint16_t* u_bf16, const float* h, int rank) noexcept {
    if (rank == kMaxRank) {
        return dot16_bf16_f32_canonical(u_bf16, h) + dot16_bf16_f32_canonical(u_bf16 + kRank, h + kRank);
    }
    return dot16_bf16_f32_canonical(u_bf16, h);
}

inline void project_ctx_host(
    const Res16HostAdapter& a,
    const uint16_t* x_norm_bf16, // [H]
    float c_proj_out[kDefaultProjDim]
) noexcept {
    const int H = a.hidden_size;
    for (int p = 0; p < kDefaultProjDim; ++p) {
        const uint16_t* wrow = a.w_ctx.data() + static_cast<size_t>(p) * H;
        float acc = a.b_ctx[static_cast<size_t>(p)];
        for (int k = 0; k < H; ++k) {
            acc = std::fma(bf16_bits_to_f32(wrow[k]), bf16_bits_to_f32(x_norm_bf16[k]), acc);
        }
        c_proj_out[p] = acc;
    }
}

inline void compute_latent_from_ctx_host(
    const Res16HostAdapter& a,
    const float c_proj[kDefaultProjDim],
    int depth_j,
    float conf_raw,
    float entropy_raw,
    float mk_agree,
    float h_out[kRank],
    float& lam_out
) noexcept {
    const int d = std::min(std::max(0, depth_j), a.max_depths - 1);
    lam_out = a.is_v2
        ? clamp_lambda_v2(a.lambda[static_cast<size_t>(d)], a.lambda_cap)
        : clamp_lambda(a.lambda[static_cast<size_t>(d)], a.lambda_cap);
    if (lam_out == 0.0f) {
        for (int r = 0; r < kRank; ++r) h_out[r] = 0.0f;
        return;
    }
    const float cond[kCondDim] = {
        static_cast<float>(d) * (1.0f / static_cast<float>(kMaxDepths - 1)),
        conf_raw,
        entropy_raw,
        mk_agree
    };

    float a1[kDefaultMlpHidden];
    for (int m = 0; m < kDefaultMlpHidden; ++m) {
        const uint16_t* wx = a.w1_x.data() + static_cast<size_t>(m) * kDefaultProjDim;
        const float* wc = a.w1_cond.data() +
            (static_cast<size_t>(d) * kDefaultMlpHidden + m) * kCondDim;
        float s = a.b1[static_cast<size_t>(d) * kDefaultMlpHidden + m];
        for (int p = 0; p < kDefaultProjDim; ++p) {
            s = std::fma(bf16_bits_to_f32(wx[p]), c_proj[p], s);
        }
        for (int c = 0; c < kCondDim; ++c) {
            s = std::fma(wc[c], cond[c], s);
        }
        const float sig = 1.0f / (1.0f + std::exp(-s));
        a1[m] = s * sig; // SiLU
    }

    for (int r = 0; r < kRank; ++r) {
        const uint16_t* w2r = a.w2.data() +
            (static_cast<size_t>(d) * a.rank + r) * kDefaultMlpHidden;
        float s = a.b2[static_cast<size_t>(d) * a.rank + r];
        for (int m = 0; m < kDefaultMlpHidden; ++m) {
            s = std::fma(bf16_bits_to_f32(w2r[m]), a1[m], s);
        }
        h_out[r] = s;
    }
}

inline void compute_latent_host(
    const Res16HostAdapter& a,
    const uint16_t* x_norm_bf16,
    int depth_j,
    float conf_raw,
    float entropy_raw,
    float mk_agree,
    float h_out[kRank],
    float& lam_out
) noexcept {
    const int d = std::min(std::max(0, depth_j), a.max_depths - 1);
    lam_out = a.is_v2
        ? clamp_lambda_v2(a.lambda[static_cast<size_t>(d)], a.lambda_cap)
        : clamp_lambda(a.lambda[static_cast<size_t>(d)], a.lambda_cap);
    if (lam_out == 0.0f) {
        for (int r = 0; r < kRank; ++r) h_out[r] = 0.0f;
        return;
    }
    float c_proj[kDefaultProjDim];
    project_ctx_host(a, x_norm_bf16, c_proj);
    compute_latent_from_ctx_host(a, c_proj, d, conf_raw, entropy_raw, mk_agree, h_out, lam_out);
}

// Pass 23A: Exact DS41R16B FiLM + recurrent + per-depth x conf-quartile host step!
inline void compute_latent_step_v2_host(
    const Res16HostAdapter& a,
    const float c_proj[kDefaultProjDim],
    int depth_j,
    int32_t prev_tok,
    const uint16_t* mk_embed_bf16, // [mk_embed_rows, 256] (nullable)
    int mk_embed_rows,
    const float* h_prev,           // [rank] (nullable; ignored at depth_j == 0)
    float conf_raw,
    float entropy_raw,
    float mk_agree,
    float* h_out,                  // [rank]
    float& lam_out,
    float& cB_out,
    float& cM_out
) noexcept {
    const int d = std::min(std::max(0, depth_j), a.max_depths - 1);
    const int R = a.rank;
    if (a.is_v2 && a.conf_buckets == kConfBuckets) {
        const int q = conf_to_quartile(conf_raw, a.conf_q_edges[0], a.conf_q_edges[1], a.conf_q_edges[2]);
        cB_out = clamp_cb(a.c_b[static_cast<size_t>(d) * kConfBuckets + q]);
        cM_out = clamp_cm(a.c_m[static_cast<size_t>(d) * kConfBuckets + q]);
    } else {
        cB_out = 1.0f;
        cM_out = 1.0f;
    }
    lam_out = a.is_v2
        ? clamp_lambda_v2(a.lambda[static_cast<size_t>(d)], a.lambda_cap)
        : clamp_lambda(a.lambda[static_cast<size_t>(d)], a.lambda_cap);
    if (lam_out == 0.0f) {
        for (int r = 0; r < R; ++r) h_out[r] = 0.0f;
        return;
    }

    float e_j[kMkEmbedDim]{};
    const bool has_e = a.is_v2 && (mk_embed_bf16 != nullptr) && (prev_tok >= 0) && (prev_tok < mk_embed_rows);
    if (has_e) {
        const uint16_t* erow = mk_embed_bf16 + static_cast<size_t>(prev_tok) * kMkEmbedDim;
        for (int k = 0; k < kMkEmbedDim; ++k) e_j[k] = bf16_bits_to_f32(erow[k]);
    }

    const float cond[kCondDim] = {
        static_cast<float>(d) * (1.0f / static_cast<float>(kMaxDepths - 1)),
        conf_raw,
        entropy_raw,
        mk_agree
    };

    float u_j[kDefaultMlpHidden];
    for (int m = 0; m < kDefaultMlpHidden; ++m) {
        const uint16_t* wx = a.w1_x.data() + static_cast<size_t>(m) * kDefaultProjDim;
        float a_m = 0.0f;
        for (int p = 0; p < kDefaultProjDim; ++p) {
            a_m = std::fma(bf16_bits_to_f32(wx[p]), c_proj[p], a_m);
        }
        float g_m = 0.0f;
        float e_m = 0.0f;
        if (has_e) {
            const uint16_t* wg = a.w_g.data() + static_cast<size_t>(m) * kMkEmbedDim;
            const uint16_t* we = a.w_e.data() + static_cast<size_t>(m) * kMkEmbedDim;
            for (int k = 0; k < kMkEmbedDim; ++k) {
                g_m = std::fma(bf16_bits_to_f32(wg[k]), e_j[k], g_m);
                e_m = std::fma(bf16_bits_to_f32(we[k]), e_j[k], e_m);
            }
        }
        float r_m = 0.0f;
        if (a.is_v2 && depth_j > 0 && h_prev != nullptr) {
            const float* wr = a.w_r.data() + static_cast<size_t>(m) * R;
            for (int r = 0; r < R; ++r) {
                r_m = std::fma(wr[r], h_prev[r], r_m);
            }
        }
        const float* wc = a.w1_cond.data() +
            (static_cast<size_t>(d) * kDefaultMlpHidden + m) * kCondDim;
        float c_m = a.b1[static_cast<size_t>(d) * kDefaultMlpHidden + m];
        for (int c = 0; c < kCondDim; ++c) {
            c_m = std::fma(wc[c], cond[c], c_m);
        }
        const float s = std::fma(a_m, 1.0f + g_m, e_m + r_m + c_m);
        const float sig = 1.0f / (1.0f + std::exp(-s));
        u_j[m] = s * sig;
    }

    for (int r = 0; r < R; ++r) {
        const uint16_t* w2r = a.w2.data() +
            (static_cast<size_t>(d) * R + r) * kDefaultMlpHidden;
        float s = a.b2[static_cast<size_t>(d) * R + r];
        for (int m = 0; m < kDefaultMlpHidden; ++m) {
            s = std::fma(bf16_bits_to_f32(w2r[m]), u_j[m], s);
        }
        h_out[r] = s;
    }
}

inline void apply_res16_logits_host(
    const Res16HostAdapter& a,
    const float* z_in,
    float* z_out,
    int v_local,
    const float* h,
    float lam
) noexcept {
    if (lam == 0.0f) {
        if (z_out != z_in) {
            std::memcpy(z_out, z_in, static_cast<size_t>(v_local) * sizeof(float));
        }
        return;
    }
    const int R = a.rank;
    for (int v = 0; v < v_local; ++v) {
        const uint16_t* u_row = a.u_rank.data() + static_cast<size_t>(v) * R;
        const float dot = dotR_bf16_f32_canonical(u_row, h, R);
        z_out[v] = std::fma(lam, std::tanh(dot), z_in[v]);
    }
}

inline void apply_res16_logits_v2_host(
    const Res16HostAdapter& a,
    const float* z_base,
    const float* z_mk,
    float* z_out,
    int v_local,
    const float* h,
    float lam,
    float cB,
    float cM
) noexcept {
    const bool unit = (cB == 1.0f && cM == 1.0f);
    if (unit && lam == 0.0f) {
        if (!z_mk) {
            if (z_out != z_base) {
                std::memcpy(z_out, z_base, static_cast<size_t>(v_local) * sizeof(float));
            }
            return;
        }
        for (int v = 0; v < v_local; ++v) {
            z_out[v] = z_base[v] + z_mk[v];
        }
        return;
    }
    const int R = a.rank;
    for (int v = 0; v < v_local; ++v) {
        const float mkv = z_mk ? z_mk[v] : 0.0f;
        float lv = unit ? (z_base[v] + mkv) : std::fma(z_base[v], cB, mkv * cM);
        if (lam != 0.0f) {
            const uint16_t* u_row = a.u_rank.data() + static_cast<size_t>(v) * R;
            const float dot = dotR_bf16_f32_canonical(u_row, h, R);
            lv = std::fma(lam, std::tanh(dot), lv);
        }
        z_out[v] = lv;
    }
}

// ============================================================================
// CUDA Device Adapter, Scratch, Canonical Device dot16/dot32 & FiLM Kernels
// ============================================================================
#ifdef __CUDACC__

struct Res16DeviceAdapter {
    __nv_bfloat16* d_w_ctx   = nullptr; // [128, H] BF16
    float*         d_b_ctx   = nullptr; // [128] FP32
    __nv_bfloat16* d_w1_x    = nullptr; // [64, 128] BF16
    float*         d_w1_cond = nullptr; // [max_depths, 64, 4] FP32
    float*         d_b1      = nullptr; // [max_depths, 64] FP32
    __nv_bfloat16* d_w2      = nullptr; // [max_depths, R, 64] BF16
    float*         d_b2      = nullptr; // [max_depths, R] FP32
    float*         d_lambda  = nullptr; // [max_depths] FP32
    // DS41R16B (v2) FiLM + recurrent + per-depth x conf-quartile scales (nullptr in v1)
    __nv_bfloat16* d_w_g     = nullptr; // [64, 256] BF16
    __nv_bfloat16* d_w_e     = nullptr; // [64, 256] BF16
    float*         d_w_r     = nullptr; // [64, R] FP32
    float*         d_c_b     = nullptr; // [max_depths, 4] FP32
    float*         d_c_m     = nullptr; // [max_depths, 4] FP32
    __nv_bfloat16* d_u_rank  = nullptr; // [V_local, R] BF16

    bool     is_v2        = false;
    int      vocab_total  = 0;
    int      vocab_offset = 0;
    int      vocab_local  = 0;
    int      hidden_size  = 0;
    int      rank         = kRank;
    int      max_depths   = 0;
    float    conf_q_edges[3] = {0.25f, 0.50f, 0.75f};
    float    lambda_cap   = kHardLambdaCap;
    bool     has_post_head_cond  = false;
    bool     has_nonunit_scales  = false;
    bool     all_lambdas_zero    = true;
    bool     all_lambdas_zero_global = true;
    uint64_t digest_u64   = 0ULL;
    size_t   vram_bytes   = 0;

    bool valid() const noexcept {
        const bool base_ok =
            d_w_ctx != nullptr && d_b_ctx != nullptr && d_w1_x != nullptr &&
            d_w1_cond != nullptr && d_b1 != nullptr && d_w2 != nullptr &&
            d_b2 != nullptr && d_lambda != nullptr && d_u_rank != nullptr &&
            vocab_local > 0 && hidden_size > 0 && max_depths > 0;
        if (!base_ok) return false;
        if (!is_v2) return true;
        return d_w_g != nullptr && d_w_e != nullptr && d_w_r != nullptr &&
               d_c_b != nullptr && d_c_m != nullptr;
    }

    bool is_identity_noop() const noexcept {
        return all_lambdas_zero && !has_nonunit_scales;
    }

    // Rank-independent identity check (ignores rank-local U slice) for TP4 collective decisions.
    bool is_global_identity_noop() const noexcept {
        return all_lambdas_zero_global && !has_nonunit_scales;
    }
};

struct Res16DeviceScratch {
    float* d_c_proj = nullptr; // [max_rows, 128] FP32
    float* d_h      = nullptr; // [max_rows, kMaxRank] FP32
    float* d_h_prev = nullptr; // [max_rows, kMaxRank] FP32 (recurrent state h_{j-1})
    float* d_lam    = nullptr; // [max_rows] FP32
    float* d_cB     = nullptr; // [max_rows] FP32 (per-slot c_B[j][H])
    float* d_cM     = nullptr; // [max_rows] FP32 (per-slot c_M[j][H])
    int    max_rows = 0;

    bool valid_for(int rows) const noexcept {
        return d_c_proj != nullptr && d_h != nullptr && d_h_prev != nullptr &&
               d_lam != nullptr && d_cB != nullptr && d_cM != nullptr &&
               rows > 0 && rows <= max_rows;
    }
};

inline void free_device_adapter(Res16DeviceAdapter& dev) noexcept {
    auto freep = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    freep(dev.d_w_ctx);
    freep(dev.d_b_ctx);
    freep(dev.d_w1_x);
    freep(dev.d_w1_cond);
    freep(dev.d_b1);
    freep(dev.d_w2);
    freep(dev.d_b2);
    freep(dev.d_lambda);
    freep(dev.d_w_g);
    freep(dev.d_w_e);
    freep(dev.d_w_r);
    freep(dev.d_c_b);
    freep(dev.d_c_m);
    freep(dev.d_u_rank);
    dev = Res16DeviceAdapter{};
}

inline void free_device_scratch(Res16DeviceScratch& sc) noexcept {
    if (sc.d_c_proj) { cudaFree(sc.d_c_proj); sc.d_c_proj = nullptr; }
    if (sc.d_h)      { cudaFree(sc.d_h);      sc.d_h      = nullptr; }
    if (sc.d_h_prev) { cudaFree(sc.d_h_prev); sc.d_h_prev = nullptr; }
    if (sc.d_lam)    { cudaFree(sc.d_lam);    sc.d_lam    = nullptr; }
    if (sc.d_cB)     { cudaFree(sc.d_cB);     sc.d_cB     = nullptr; }
    if (sc.d_cM)     { cudaFree(sc.d_cM);     sc.d_cM     = nullptr; }
    sc.max_rows = 0;
}

inline bool upload_device_adapter(
    const Res16HostAdapter& h,
    Res16DeviceAdapter& dev,
    std::string* err_out = nullptr
) {
    free_device_adapter(dev);
    if (!h.valid()) {
        if (err_out) *err_out = "upload_device_adapter: invalid Res16HostAdapter";
        return false;
    }
    auto alloc_copy = [&](auto*& dst, const void* src, size_t nbytes, const char* tag) -> bool {
        cudaError_t ce = cudaMalloc(&dst, nbytes);
        if (ce != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc failed for ") + tag + ": " + cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMemcpy H2D failed for ") + tag + ": " + cudaGetErrorString(ce);
            return false;
        }
        dev.vram_bytes += nbytes;
        return true;
    };

    if (!alloc_copy(dev.d_w_ctx,   h.w_ctx.data(),   h.w_ctx.size() * sizeof(uint16_t),   "res16.w_ctx") ||
        !alloc_copy(dev.d_b_ctx,   h.b_ctx.data(),   h.b_ctx.size() * sizeof(float),      "res16.b_ctx") ||
        !alloc_copy(dev.d_w1_x,    h.w1_x.data(),    h.w1_x.size() * sizeof(uint16_t),    "res16.w1_x") ||
        !alloc_copy(dev.d_w1_cond, h.w1_cond.data(), h.w1_cond.size() * sizeof(float),    "res16.w1_cond") ||
        !alloc_copy(dev.d_b1,      h.b1.data(),      h.b1.size() * sizeof(float),         "res16.b1") ||
        !alloc_copy(dev.d_w2,      h.w2.data(),      h.w2.size() * sizeof(uint16_t),      "res16.w2") ||
        !alloc_copy(dev.d_b2,      h.b2.data(),      h.b2.size() * sizeof(float),         "res16.b2") ||
        !alloc_copy(dev.d_lambda,  h.lambda.data(),  h.lambda.size() * sizeof(float),     "res16.lambda") ||
        !alloc_copy(dev.d_u_rank,  h.u_rank.data(),  h.u_rank.size() * sizeof(uint16_t),  "res16.u_rank")) {
        free_device_adapter(dev);
        return false;
    }
    if (h.is_v2) {
        if (!alloc_copy(dev.d_w_g, h.w_g.data(), h.w_g.size() * sizeof(uint16_t), "res16.w_g") ||
            !alloc_copy(dev.d_w_e, h.w_e.data(), h.w_e.size() * sizeof(uint16_t), "res16.w_e") ||
            !alloc_copy(dev.d_w_r, h.w_r.data(), h.w_r.size() * sizeof(float),    "res16.w_r") ||
            !alloc_copy(dev.d_c_b, h.c_b.data(), h.c_b.size() * sizeof(float),    "res16.c_b") ||
            !alloc_copy(dev.d_c_m, h.c_m.data(), h.c_m.size() * sizeof(float),    "res16.c_m")) {
            free_device_adapter(dev);
            return false;
        }
    }

    dev.is_v2              = h.is_v2;
    dev.vocab_total        = h.vocab_total;
    dev.vocab_offset       = h.vocab_offset;
    dev.vocab_local        = h.vocab_local;
    dev.hidden_size        = h.hidden_size;
    dev.rank               = h.rank;
    dev.max_depths         = h.max_depths;
    dev.conf_q_edges[0]    = h.conf_q_edges[0];
    dev.conf_q_edges[1]    = h.conf_q_edges[1];
    dev.conf_q_edges[2]    = h.conf_q_edges[2];
    dev.lambda_cap         = h.lambda_cap;
    dev.has_post_head_cond = h.has_post_head_cond;
    dev.has_nonunit_scales = h.has_nonunit_scales;
    dev.all_lambdas_zero_global = h.all_lambdas_zero();
    dev.all_lambdas_zero   = dev.all_lambdas_zero_global || h.all_u_zero();
    dev.digest_u64         = h.digest_u64;
    return true;
}

inline bool ensure_device_scratch(
    Res16DeviceScratch& sc,
    int min_rows,
    std::string* err_out = nullptr
) {
    if (min_rows <= 0) return true;
    if (sc.valid_for(min_rows)) return true;
    const int cap = std::max(min_rows, std::max(sc.max_rows, 128));
    float* d_c  = nullptr;
    float* d_h  = nullptr;
    float* d_hp = nullptr;
    float* d_l  = nullptr;
    float* d_cb = nullptr;
    float* d_cm = nullptr;
    if (cudaMalloc(&d_c,  static_cast<size_t>(cap) * kDefaultProjDim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_h,  static_cast<size_t>(cap) * kMaxRank * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_hp, static_cast<size_t>(cap) * kMaxRank * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_l,  static_cast<size_t>(cap) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cb, static_cast<size_t>(cap) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_cm, static_cast<size_t>(cap) * sizeof(float)) != cudaSuccess) {
        if (d_c)  cudaFree(d_c);
        if (d_h)  cudaFree(d_h);
        if (d_hp) cudaFree(d_hp);
        if (d_l)  cudaFree(d_l);
        if (d_cb) cudaFree(d_cb);
        if (d_cm) cudaFree(d_cm);
        if (err_out) *err_out = "cudaMalloc failed for Res16DeviceScratch";
        return false;
    }
    free_device_scratch(sc);
    sc.d_c_proj = d_c;
    sc.d_h      = d_h;
    sc.d_h_prev = d_hp;
    sc.d_lam    = d_l;
    sc.d_cB     = d_cb;
    sc.d_cM     = d_cm;
    sc.max_rows = cap;
    return true;
}

// Canonical 0-ULP device dot16 matching `dot16_bf16_f32_canonical` bit-for-bit!
__device__ __forceinline__ float res16_dot16_u4(
    uint4 u0, uint4 u1, const float h[kRank]
) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
    const float s0 = fmaf(a0.x, h[0],  a0.y * h[1]);
    const float s1 = fmaf(a1.x, h[2],  a1.y * h[3]);
    const float s2 = fmaf(a2.x, h[4],  a2.y * h[5]);
    const float s3 = fmaf(a3.x, h[6],  a3.y * h[7]);
    const float s4 = fmaf(b0.x, h[8],  b0.y * h[9]);
    const float s5 = fmaf(b1.x, h[10], b1.y * h[11]);
    const float s6 = fmaf(b2.x, h[12], b2.y * h[13]);
    const float s7 = fmaf(b3.x, h[14], b3.y * h[15]);
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

__device__ __forceinline__ void res16_load_u4_pair(
    const __nv_bfloat16* __restrict__ u_rank, // [V_local, 16]
    int v_row,
    uint4& u0,
    uint4& u1
) {
    const uint4* u4 = reinterpret_cast<const uint4*>(
        u_rank + static_cast<size_t>(v_row) * kRank);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t el = 0ULL;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(el));
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w)
                 : "l"(u4), "l"(el));
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w)
                 : "l"(u4 + 1), "l"(el));
#else
    u0 = __ldg(u4);
    u1 = __ldg(u4 + 1);
#endif
}

__device__ __forceinline__ float res16_apply_u4_f32(
    float z_in,
    uint4 u0,
    uint4 u1,
    const float h[kRank],
    float lam
) {
    if (lam == 0.0f) return z_in;
    return fmaf(lam, tanhf(res16_dot16_u4(u0, u1, h)), z_in);
}

__device__ __forceinline__ float res16_apply_f32(
    float z_in,
    const __nv_bfloat16* __restrict__ u_rank, // [V_local, 16]
    int v_row,
    const float h[kRank],
    float lam
) {
    if (lam == 0.0f) return z_in;
    uint4 u0, u1;
    res16_load_u4_pair(u_rank, v_row, u0, u1);
    return fmaf(lam, tanhf(res16_dot16_u4(u0, u1, h)), z_in);
}

__device__ __forceinline__ float res16_apply_rank_f32(
    float z_in,
    const __nv_bfloat16* __restrict__ u_rank, // [V_local, R]
    int v_row,
    const float* h,
    float lam,
    int rank
) {
    if (lam == 0.0f) return z_in;
    if (rank == kMaxRank) {
        const uint4* u4 = reinterpret_cast<const uint4*>(
            u_rank + static_cast<size_t>(v_row) * kMaxRank);
        const uint4 u0 = __ldg(u4 + 0);
        const uint4 u1 = __ldg(u4 + 1);
        const uint4 u2 = __ldg(u4 + 2);
        const uint4 u3 = __ldg(u4 + 3);
        const float dot = res16_dot16_u4(u0, u1, h) + res16_dot16_u4(u2, u3, h + kRank);
        return fmaf(lam, tanhf(dot), z_in);
    }
    return res16_apply_f32(z_in, u_rank, v_row, h, lam);
}

// Kernel 1: Context projection `c_proj[m, p] = W_ctx[p] @ x_norm[m] + b_ctx[p]`
// Pass 23A: 128 CTAs x 4 warps (split-K) x up to 8 rows/CTA so `W_ctx` (1.25 MiB)
// saturates GB10 HBM/L2 bandwidth in ~6-8 us while staying 100% BINV=1 batch-invariant!
template <int = 0>
__global__ __launch_bounds__(128, 4)
void res16_project_ctx_kernel(
    const __nv_bfloat16* __restrict__ x_norm,  // [M, H]
    const __nv_bfloat16* __restrict__ w_ctx,   // [128, H]
    const float* __restrict__ b_ctx,           // [128]
    float* __restrict__ c_proj,                // [M, 128]
    int M, int H
) {
    const int wid  = static_cast<int>(threadIdx.y); // 0..3
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int tid  = (wid << 5) + lane;             // 0..127
    const int p    = static_cast<int>(blockIdx.x);  // 0..127
    const int m0   = static_cast<int>(blockIdx.y) * 8;
    if (p >= kDefaultProjDim || m0 >= M) return;
    const int mt = ((M - m0) < 8) ? (M - m0) : 8;

    const int n8 = H >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_ctx + static_cast<size_t>(p) * H);
    const uint4* x_base = reinterpret_cast<const uint4*>(x_norm + static_cast<size_t>(m0) * H);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_u4 + i);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
            if (tm < mt) {
                const uint4 xv = __ldg(x_base + static_cast<size_t>(tm) * n8 + i);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                float a = acc[tm];
                a = fmaf(w0.x, x0.x, a); a = fmaf(w0.y, x0.y, a);
                a = fmaf(w1.x, x1.x, a); a = fmaf(w1.y, x1.y, a);
                a = fmaf(w2.x, x2.x, a); a = fmaf(w2.y, x2.y, a);
                a = fmaf(w3.x, x3.x, a); a = fmaf(w3.y, x3.y, a);
                acc[tm] = a;
            }
        }
    }
    __shared__ float sm_part[4][8];
    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) {
        if (tm < mt) {
            float a = acc[tm];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xFFFFFFFFu, a, off);
            }
            if (lane == 0) sm_part[wid][tm] = a;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < mt) {
        const float s01 = sm_part[0][lane] + sm_part[1][lane];
        const float s23 = sm_part[2][lane] + sm_part[3][lane];
        c_proj[static_cast<size_t>(m0 + lane) * kDefaultProjDim + p] = (s01 + s23) + __ldg(b_ctx + p);
    }
}

// Kernel 2a (DS41R16A v1): Compact per-depth MLP (128 + 4 -> 64 -> 16)
template <int = 0>
__global__ __launch_bounds__(64, 4)
void res16_mlp_step_kernel(
    const float* __restrict__ c_proj,           // [bc * n_base, 128]
    const __nv_bfloat16* __restrict__ w1_x,     // [64, 128]
    const float* __restrict__ w1_cond,          // [max_depths, 64, 4]
    const float* __restrict__ b1,               // [max_depths, 64]
    const __nv_bfloat16* __restrict__ w2,       // [max_depths, 16, 64]
    const float* __restrict__ b2,               // [max_depths, 16]
    const float* __restrict__ lambda_tbl,       // [max_depths]
    const float* __restrict__ conf_raw,         // [bc] (nullable)
    const float* __restrict__ entropy_raw,      // [bc] (nullable)
    const float* __restrict__ mk_agree,         // [bc] (nullable)
    float* __restrict__ h_out,                  // [bc, 16]
    float* __restrict__ lam_out,                // [bc]
    int bc, int n_base, int j, int j_base, int max_depths
) {
    const int bi  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (bi >= bc || tid >= kDefaultMlpHidden) return;

    const int d = (j < 0) ? 0 : ((j < max_depths) ? j : (max_depths - 1));
    const float lam = __ldg(lambda_tbl + d);
    if (tid == 0) lam_out[bi] = lam;
    if (lam == 0.0f) {
        if (tid < kRank) h_out[static_cast<size_t>(bi) * kRank + tid] = 0.0f;
        return;
    }

    __shared__ float sm_c[kDefaultProjDim];
    __shared__ float sm_a1[kDefaultMlpHidden];

    const int c_row = bi * n_base + j_base;
    const float* c_ptr = c_proj + static_cast<size_t>(c_row) * kDefaultProjDim;
    sm_c[tid] = __ldg(c_ptr + tid);
    sm_c[tid + 64] = __ldg(c_ptr + tid + 64);
    __syncthreads();

    const float cond0 = static_cast<float>(d) * (1.0f / static_cast<float>(kMaxDepths - 1));
    const float cond1 = conf_raw    ? __ldg(conf_raw + bi)    : 0.0f;
    const float cond2 = entropy_raw ? __ldg(entropy_raw + bi) : 0.0f;
    const float cond3 = mk_agree    ? __ldg(mk_agree + bi)    : 0.0f;

    const __nv_bfloat16* wx = w1_x + static_cast<size_t>(tid) * kDefaultProjDim;
    const float* wc = w1_cond + (static_cast<size_t>(d) * kDefaultMlpHidden + tid) * kCondDim;
    float s = __ldg(b1 + static_cast<size_t>(d) * kDefaultMlpHidden + tid);
    #pragma unroll 8
    for (int p = 0; p < kDefaultProjDim; ++p) {
        s = fmaf(__bfloat162float(__ldg(wx + p)), sm_c[p], s);
    }
    s = fmaf(__ldg(wc + 0), cond0, s);
    s = fmaf(__ldg(wc + 1), cond1, s);
    s = fmaf(__ldg(wc + 2), cond2, s);
    s = fmaf(__ldg(wc + 3), cond3, s);
    sm_a1[tid] = s / (1.0f + expf(-s));
    __syncthreads();

    if (tid < kRank) {
        const __nv_bfloat16* w2r = w2 + (static_cast<size_t>(d) * kRank + tid) * kDefaultMlpHidden;
        float ho = __ldg(b2 + static_cast<size_t>(d) * kRank + tid);
        #pragma unroll 8
        for (int m = 0; m < kDefaultMlpHidden; ++m) {
            ho = fmaf(__bfloat162float(__ldg(w2r + m)), sm_a1[m], ho);
        }
        h_out[static_cast<size_t>(bi) * kRank + tid] = ho;
    }
}

// Kernel 2a-v2 (DS41R16B): Coalesced 128-bit uint4 FiLM + recurrent h_{j-1} + per-depth x conf-quartile (c_B, c_M)
// Grid: bc blocks, Block: (32, 32) = 1024 threads (32 warps, 2 rows/warp, 100% coalesced uint4 loads!)
template <int = 0>
__global__ __launch_bounds__(1024, 1)
void res16_mlp_step_v2_kernel(
    const float* __restrict__ c_proj,           // [bc * n_base, 128]
    const int32_t* __restrict__ prev_toks,      // [bc] (nullable)
    const __nv_bfloat16* __restrict__ mk_embed, // [mk_embed_rows, 256] BF16 (nullable)
    int mk_embed_rows,
    const __nv_bfloat16* __restrict__ w1_x,     // [64, 128]
    const __nv_bfloat16* __restrict__ w_g,      // [64, 256]
    const __nv_bfloat16* __restrict__ w_e,      // [64, 256]
    const float* __restrict__ w_r,              // [64, R]
    const float* __restrict__ w1_cond,          // [max_depths, 64, 4]
    const float* __restrict__ b1,               // [max_depths, 64]
    const __nv_bfloat16* __restrict__ w2,       // [max_depths, R, 64]
    const float* __restrict__ b2,               // [max_depths, R]
    const float* __restrict__ lambda_tbl,       // [max_depths]
    const float* __restrict__ c_b_tbl,          // [max_depths, 4]
    const float* __restrict__ c_m_tbl,          // [max_depths, 4]
    float edge0, float edge1, float edge2,
    const float* __restrict__ conf_raw,         // [bc] (nullable)
    const float* __restrict__ entropy_raw,      // [bc] (nullable)
    const float* __restrict__ mk_agree,         // [bc] (nullable)
    float* __restrict__ h_prev_io,              // [bc, R] (read at j>0, written with h_j for j+1)
    float* __restrict__ h_out,                  // [bc, R]
    float* __restrict__ lam_out,                // [bc]
    float* __restrict__ cB_out,                 // [bc]
    float* __restrict__ cM_out,                 // [bc]
    int bc, int n_base, int j, int j_base, int max_depths, int rank
) {
    const int bi   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int wid  = static_cast<int>(threadIdx.y);
    const int tid  = (wid << 5) + lane;
    if (bi >= bc) return;

    const int d = (j < 0) ? 0 : ((j < max_depths) ? j : (max_depths - 1));
    const float conf_j = conf_raw ? __ldg(conf_raw + bi) : -1.0f;
    const float lam = __ldg(lambda_tbl + d);
    if (tid == 0) {
        const int q = conf_to_quartile(conf_j, edge0, edge1, edge2);
        lam_out[bi] = lam;
        cB_out[bi]  = __ldg(c_b_tbl + d * kConfBuckets + q);
        cM_out[bi]  = __ldg(c_m_tbl + d * kConfBuckets + q);
    }
    if (lam == 0.0f) {
        if (tid < rank) {
            h_out[static_cast<size_t>(bi) * rank + tid] = 0.0f;
            h_prev_io[static_cast<size_t>(bi) * rank + tid] = 0.0f;
        }
        return;
    }

    __shared__ float sm_c[kDefaultProjDim];
    __shared__ float sm_e[kMkEmbedDim];
    __shared__ float sm_hp[kMaxRank];
    __shared__ float sm_u[kDefaultMlpHidden];

    const int c_row = bi * n_base + j_base;
    const float* c_ptr = c_proj + static_cast<size_t>(c_row) * kDefaultProjDim;
    if (tid < kDefaultProjDim) {
        sm_c[tid] = __ldg(c_ptr + tid);
    }

    const int32_t ptok = (prev_toks != nullptr) ? __ldg(prev_toks + bi) : -1;
    const bool has_e = (mk_embed != nullptr) && (ptok >= 0) && (ptok < mk_embed_rows);
    if (tid < kMkEmbedDim) {
        sm_e[tid] = has_e
            ? __bfloat162float(__ldg(mk_embed + static_cast<size_t>(ptok) * kMkEmbedDim + tid))
            : 0.0f;
    }
    if (tid < rank) {
        sm_hp[tid] = (j > 0) ? __ldg(h_prev_io + static_cast<size_t>(bi) * rank + tid) : 0.0f;
    }
    __syncthreads();

    const float cond0 = static_cast<float>(d) * (1.0f / static_cast<float>(kMaxDepths - 1));
    const float cond1 = conf_raw    ? conf_j                  : 0.0f;
    const float cond2 = entropy_raw ? __ldg(entropy_raw + bi) : 0.0f;
    const float cond3 = mk_agree    ? __ldg(mk_agree + bi)    : 0.0f;

    // 32 warps cooperatively process 64 hidden rows (2 rows/warp, 100% coalesced 128-bit uint4 loads!)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int m = wid + it * 32;

        // a_m = W1_x[m, 0..127] . sm_c[0..127]: 16 lanes x 8 BF16 (1 uint4 per lane)
        float a_m = 0.0f;
        if (lane < 16) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w1_x + static_cast<size_t>(m) * kDefaultProjDim) + lane);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const int k0 = lane << 3;
            a_m = fmaf(w0.x, sm_c[k0 + 0], a_m); a_m = fmaf(w0.y, sm_c[k0 + 1], a_m);
            a_m = fmaf(w1.x, sm_c[k0 + 2], a_m); a_m = fmaf(w1.y, sm_c[k0 + 3], a_m);
            a_m = fmaf(w2.x, sm_c[k0 + 4], a_m); a_m = fmaf(w2.y, sm_c[k0 + 5], a_m);
            a_m = fmaf(w3.x, sm_c[k0 + 6], a_m); a_m = fmaf(w3.y, sm_c[k0 + 7], a_m);
        }

        // g_m = W_g[m, 0..255] . sm_e, e_m = W_e[m, 0..255] . sm_e: 32 lanes x 8 BF16 (1 uint4 per lane!)
        float g_m = 0.0f;
        float e_m = 0.0f;
        if (has_e) {
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(w_g + static_cast<size_t>(m) * kMkEmbedDim) + lane);
            const uint4 ev = __ldg(reinterpret_cast<const uint4*>(w_e + static_cast<size_t>(m) * kMkEmbedDim) + lane);
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
            const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.z));
            const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.w));
            const float2 e0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
            const float2 e1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
            const float2 e2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
            const float2 e3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
            const int k0 = lane << 3;
            const float s0 = sm_e[k0 + 0], s1 = sm_e[k0 + 1], s2 = sm_e[k0 + 2], s3 = sm_e[k0 + 3];
            const float s4 = sm_e[k0 + 4], s5 = sm_e[k0 + 5], s6 = sm_e[k0 + 6], s7 = sm_e[k0 + 7];
            g_m = fmaf(g0.x, s0, g_m); g_m = fmaf(g0.y, s1, g_m);
            g_m = fmaf(g1.x, s2, g_m); g_m = fmaf(g1.y, s3, g_m);
            g_m = fmaf(g2.x, s4, g_m); g_m = fmaf(g2.y, s5, g_m);
            g_m = fmaf(g3.x, s6, g_m); g_m = fmaf(g3.y, s7, g_m);
            e_m = fmaf(e0.x, s0, e_m); e_m = fmaf(e0.y, s1, e_m);
            e_m = fmaf(e1.x, s2, e_m); e_m = fmaf(e1.y, s3, e_m);
            e_m = fmaf(e2.x, s4, e_m); e_m = fmaf(e2.y, s5, e_m);
            e_m = fmaf(e3.x, s6, e_m); e_m = fmaf(e3.y, s7, e_m);
        }

        // r_m = W_r[m, 0..rank-1] . sm_hp[0..rank-1]
        float r_m = 0.0f;
        if (j > 0 && lane < rank) {
            r_m = __ldg(w_r + static_cast<size_t>(m) * rank + lane) * sm_hp[lane];
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            g_m += __shfl_down_sync(0xFFFFFFFFu, g_m, off);
            e_m += __shfl_down_sync(0xFFFFFFFFu, e_m, off);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            a_m += __shfl_down_sync(0xFFFFFFFFu, a_m, off);
        }
        if (j > 0) {
            for (int off = (rank >> 1); off > 0; off >>= 1) {
                r_m += __shfl_down_sync(0xFFFFFFFFu, r_m, off);
            }
        }

        if (lane == 0) {
            const float* wc = w1_cond + (static_cast<size_t>(d) * kDefaultMlpHidden + m) * kCondDim;
            float c_m = __ldg(b1 + static_cast<size_t>(d) * kDefaultMlpHidden + m);
            c_m = fmaf(__ldg(wc + 0), cond0, c_m);
            c_m = fmaf(__ldg(wc + 1), cond1, c_m);
            c_m = fmaf(__ldg(wc + 2), cond2, c_m);
            c_m = fmaf(__ldg(wc + 3), cond3, c_m);
            const float s = fmaf(a_m, 1.0f + g_m, e_m + r_m + c_m);
            sm_u[m] = s / (1.0f + expf(-s));
        }
    }
    __syncthreads();

    // Phase 2: h_j[r] = W2[d, r, 0..63] . sm_u[0..63] + b2[d, r] (all R<=32 rows in 1 parallel wave!)
    if (wid < rank) {
        const int r = wid;
        float ho = 0.0f;
        if (lane < 8) {
            const uint4 wv = __ldg(
                reinterpret_cast<const uint4*>(w2 + (static_cast<size_t>(d) * rank + r) * kDefaultMlpHidden) + lane);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const int m0 = lane << 3;
            ho = fmaf(w0.x,  sm_u[m0 + 0], ho); ho = fmaf(w0.y,  sm_u[m0 + 1], ho);
            ho = fmaf(w1.x,  sm_u[m0 + 2], ho); ho = fmaf(w1.y,  sm_u[m0 + 3], ho);
            ho = fmaf(w2f.x, sm_u[m0 + 4], ho); ho = fmaf(w2f.y, sm_u[m0 + 5], ho);
            ho = fmaf(w3.x,  sm_u[m0 + 6], ho); ho = fmaf(w3.y,  sm_u[m0 + 7], ho);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ho += __shfl_down_sync(0xFFFFFFFFu, ho, off);
        }
        if (lane == 0) {
            ho += __ldg(b2 + static_cast<size_t>(d) * rank + r);
            h_out[static_cast<size_t>(bi) * rank + r]     = ho;
            h_prev_io[static_cast<size_t>(bi) * rank + r] = ho;
        }
    }
}

// Kernel 2b (DS41R16A v1): Pre-head batch MLP for ALL `M = bc * n_base` rows at once
template <int = 0>
__global__ __launch_bounds__(64, 4)
void res16_mlp_all_rows_kernel(
    const float* __restrict__ c_proj,           // [M, 128]
    const __nv_bfloat16* __restrict__ w1_x,     // [64, 128]
    const float* __restrict__ w1_cond,          // [max_depths, 64, 4]
    const float* __restrict__ b1,               // [max_depths, 64]
    const __nv_bfloat16* __restrict__ w2,       // [max_depths, 16, 64]
    const float* __restrict__ b2,               // [max_depths, 16]
    const float* __restrict__ lambda_tbl,       // [max_depths]
    float* __restrict__ h_out,                  // [M, 16]
    float* __restrict__ lam_out,                // [M]
    int M, int n_base, int max_depths
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= M || tid >= kDefaultMlpHidden) return;

    const int j = (n_base > 0) ? (row % n_base) : 0;
    const int d = (j < max_depths) ? j : (max_depths - 1);
    const float lam = __ldg(lambda_tbl + d);
    if (tid == 0) lam_out[row] = lam;
    if (lam == 0.0f) {
        if (tid < kRank) h_out[static_cast<size_t>(row) * kRank + tid] = 0.0f;
        return;
    }

    __shared__ float sm_c[kDefaultProjDim];
    __shared__ float sm_a1[kDefaultMlpHidden];

    const float* c_ptr = c_proj + static_cast<size_t>(row) * kDefaultProjDim;
    sm_c[tid]      = __ldg(c_ptr + tid);
    sm_c[tid + 64] = __ldg(c_ptr + tid + 64);
    __syncthreads();

    const float cond0 = static_cast<float>(d) * (1.0f / static_cast<float>(kMaxDepths - 1));
    const __nv_bfloat16* wx = w1_x + static_cast<size_t>(tid) * kDefaultProjDim;
    const float* wc = w1_cond + (static_cast<size_t>(d) * kDefaultMlpHidden + tid) * kCondDim;
    float s = __ldg(b1 + static_cast<size_t>(d) * kDefaultMlpHidden + tid);
    #pragma unroll 8
    for (int p = 0; p < kDefaultProjDim; ++p) {
        s = fmaf(__bfloat162float(__ldg(wx + p)), sm_c[p], s);
    }
    s = fmaf(__ldg(wc + 0), cond0, s);
    sm_a1[tid] = s / (1.0f + expf(-s));
    __syncthreads();

    if (tid < kRank) {
        const __nv_bfloat16* w2r = w2 + (static_cast<size_t>(d) * kRank + tid) * kDefaultMlpHidden;
        float ho = __ldg(b2 + static_cast<size_t>(d) * kRank + tid);
        #pragma unroll 8
        for (int m = 0; m < kDefaultMlpHidden; ++m) {
            ho = fmaf(__bfloat162float(__ldg(w2r + m)), sm_a1[m], ho);
        }
        h_out[static_cast<size_t>(row) * kRank + tid] = ho;
    }
}

// Fallback standalone in-place add kernel (supports both R=16 and R=32!)
template <int = 0>
__global__ __launch_bounds__(256, 4)
void res16_add_logits_inplace_kernel(
    const __nv_bfloat16* __restrict__ u_rank, // [V_local, R]
    const float* __restrict__ h_step,         // [bc, R]
    const float* __restrict__ lam_step,       // [bc]
    float* __restrict__ logits_local,         // [bc * K, V_local]
    int bc, int K, int j, int V_local, int rank
) {
    const int bi = static_cast<int>(blockIdx.y);
    const int v  = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (bi >= bc || v >= V_local) return;

    const float lam = __ldg(lam_step + bi);
    if (lam == 0.0f) return;

    float h[kMaxRank];
    const float* hp = h_step + static_cast<size_t>(bi) * rank;
    for (int r = 0; r < rank; ++r) h[r] = __ldg(hp + r);

    const size_t off = static_cast<size_t>(bi * K + j) * static_cast<size_t>(V_local) + static_cast<size_t>(v);
    logits_local[off] = res16_apply_rank_f32(logits_local[off], u_rank, v, h, lam, rank);
}

inline void launch_res16_project_ctx(
    const Res16DeviceAdapter& dev,
    Res16DeviceScratch& sc,
    const __nv_bfloat16* d_x_norm,
    int M_rows,
    cudaStream_t stream
) {
    if (!dev.valid() || dev.all_lambdas_zero_global || !sc.valid_for(M_rows)) return;
    res16_project_ctx_kernel<><<<dim3(kDefaultProjDim, (M_rows + 7) / 8), dim3(32, 4), 0, stream>>>(
        d_x_norm, dev.d_w_ctx, dev.d_b_ctx, sc.d_c_proj, M_rows, dev.hidden_size);
}

inline void launch_res16_mlp_all_rows(
    const Res16DeviceAdapter& dev,
    Res16DeviceScratch& sc,
    int M_rows,
    int n_base,
    cudaStream_t stream
) {
    if (!dev.valid() || dev.is_v2 || !sc.valid_for(M_rows)) return;
    res16_mlp_all_rows_kernel<><<<M_rows, kDefaultMlpHidden, 0, stream>>>(
        sc.d_c_proj, dev.d_w1_x, dev.d_w1_cond, dev.d_b1,
        dev.d_w2, dev.d_b2, dev.d_lambda, sc.d_h, sc.d_lam,
        M_rows, n_base, dev.max_depths);
}

inline void launch_res16_mlp_step(
    const Res16DeviceAdapter& dev,
    Res16DeviceScratch& sc,
    const float* d_conf_raw,
    const float* d_entropy_raw,
    const float* d_mk_agree,
    int bc, int n_base, int j, int j_base,
    cudaStream_t stream,
    const int32_t* d_prev_toks = nullptr,
    const __nv_bfloat16* d_mk_embed = nullptr,
    int mk_embed_rows = 0
) {
    if (!dev.valid() || !sc.valid_for(bc * n_base)) return;
    if (dev.is_v2) {
        res16_mlp_step_v2_kernel<><<<bc, dim3(32, 32), 0, stream>>>(
            sc.d_c_proj, d_prev_toks, d_mk_embed, mk_embed_rows,
            dev.d_w1_x, dev.d_w_g, dev.d_w_e, dev.d_w_r,
            dev.d_w1_cond, dev.d_b1, dev.d_w2, dev.d_b2,
            dev.d_lambda, dev.d_c_b, dev.d_c_m,
            dev.conf_q_edges[0], dev.conf_q_edges[1], dev.conf_q_edges[2],
            d_conf_raw, d_entropy_raw, d_mk_agree,
            sc.d_h_prev, sc.d_h, sc.d_lam, sc.d_cB, sc.d_cM,
            bc, n_base, j, j_base, dev.max_depths, dev.rank);
    } else {
        res16_mlp_step_kernel<><<<bc, kDefaultMlpHidden, 0, stream>>>(
            sc.d_c_proj, dev.d_w1_x, dev.d_w1_cond, dev.d_b1,
            dev.d_w2, dev.d_b2, dev.d_lambda,
            d_conf_raw, d_entropy_raw, d_mk_agree,
            sc.d_h, sc.d_lam,
            bc, n_base, j, j_base, dev.max_depths);
    }
}

inline void launch_res16_add_logits_fallback(
    const Res16DeviceAdapter& dev,
    const Res16DeviceScratch& sc,
    float* d_logits_local,
    int bc, int K, int j, int V_local,
    cudaStream_t stream
) {
    if (!dev.valid() || dev.all_lambdas_zero || !sc.valid_for(bc)) return;
    res16_add_logits_inplace_kernel<><<<dim3((V_local + 255) / 256, bc), 256, 0, stream>>>(
        dev.d_u_rank, sc.d_h, sc.d_lam, d_logits_local, bc, K, j, V_local, dev.rank);
}

#endif // __CUDACC__

} // namespace ds41::res16
