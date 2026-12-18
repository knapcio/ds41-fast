#pragma once
// ============================================================================
// include/ds41_pb_cert_bv.hpp — Pass 15N `PB-Cert-BV`
//   Rateless Progressive-Bitplane Exact 0-ULP Certified `BlockVerify` &
//   Gumbel-Max Target LM Head (`Block-32 INT8 + Outlier-64 BF16`, 8.36 b/w)
//
// Mathematical Guarantee (Strictly 0 / N certification errors, TVD = 0):
//   1. Weight Packing (`pack_lm_head_pb_cert_int8_o64`):
//        Splits `head.weight [V_local, H]` BF16 (`331 MB/rank` @ V_local=32320,
//        H=5120) into:
//          - Top-O (O = 64) outlier channels stored in EXACT BF16 (`4.14 MB`)
//          - Remaining K_rem = H - O (5056) channels as Block-32 Symmetric INT8
//            (`163.41 MB`) + normalized uint8 block scale (`5.17 MB`, zero
//            dynamic-range underflow across all FP32 magnitudes!) + per-row
//            FP32 `row_scale[v]` (`0.13 MB`) + strictly outward-rounded FP32
//            residual L2 norm `err_norm[v]` (`0.13 MB`) & full-row L2 norm
//            `w_norm[v]` (`0.13 MB`) -> ~173.1 MB/rank (`8.36 b/w`, 1.91x
//            smaller than 331 MB BF16!).
//   2. Provable Cauchy-Schwarz + Higham Logit Interval Enclosure:
//        For every finite BF16 activation `x_m` and weight row `w_v`:
//          eps_{m,v} = err_norm[v] * ||x_{m,rem}||_2^up
//                    + 6.5e-4 * w_norm[v] * ||x_{m,full}||_2^up + 1e-6
//        with outward FP64 guard (1 + 1e-9), strictly guaranteeing:
//          z_{m,v}^exact in [z_hat_{m,v} - eps_{m,v}, z_hat_{m,v} + eps_{m,v}].
//   3. Active-Set Exact BF16 Rescore & Partition-Function Enclosure:
//        Rescoring ONLY the top-A (`A = 256` + drafted tokens `d_0..d_{K-1}`)
//        tokens in exact BF16 collapses their interval width to 0, enclosing
//        the full distributed (`W = 1..4`) partition function Z_m in
//        [Z_m^lo, Z_m^hi] to within ~0.3%-0.8%.
//   4. Monotonic `BlockVerify` & Gumbel-Max Certification:
//        - Cumulative weights w_i = min(1, w_{i-1} p_{i-1}(d_{i-1})/q_{i-1}(d_{i-1}))
//          propagate monotonically into [w_lo[i], w_hi[i]] & [log_w_lo, log_w_hi].
//        - Residual mass S_i = sum_v max(0, w_i p_i(v) - q_i(v)) and stopping
//          rule h_i(S, w) = S / (S + 1 - w) are monotonically non-decreasing
//          in (S, w), giving provable [h_lo[i], h_hi[i]].
//        - Stopping depth `tau` certifies iff each checked depth satisfies
//          u_acc[i] <= h_lo[i] (CERTIFIED STOP) or u_acc[i] > h_hi[i]
//          (CERTIFIED CONTINUE).
//        - Emitted residual/bonus Gumbel-Max winner at depth `tau` certifies
//          iff global best lower-bound score strictly exceeds global best
//          competing upper-bound score (via exact 2-best upper-bound shard
//          merge across W ranks).
//        - Any uncertified row/slot (~4%-8% boundary cases) sets `uncert_mask`
//          for fail-closed exact BF16 fallback -> 0 / N bit diffs!
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_config.h"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#define DS41_PBC_HD __host__ __device__ __forceinline__
#else
#define DS41_PBC_HD inline
#endif

namespace ds41 {
namespace pb_cert {

static constexpr int32_t kDefaultVLocal     = 32320;
static constexpr int32_t kDefaultHiddenSize = 5120;
static constexpr int32_t kOutlierChannels   = 64;
static constexpr int32_t kQuantBlockSize    = 32;
static constexpr int32_t kDefaultActiveCap  = 256;
static constexpr int32_t kMaxSupportedM     = 64;

// Conservative Higham FP32 accumulation slack (matches rt_cert_int8_build_kernel)
static constexpr double kFp32RoundingCoeff  = 6.5e-4;
static constexpr double kLogitAbsFloor      = 1e-6;
static constexpr double kEpsOutwardMul      = 1.0 + 1e-9;
static constexpr double kLogZGuard          = 1e-10;
static constexpr double kProbGuard          = 1e-11;
static constexpr double kHGuard             = 1e-11;

// ============================================================================
// Portable BF16 & Outward Rounding Helpers (Host + Device, Zero UB)
// ============================================================================

DS41_PBC_HD float bf16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

DS41_PBC_HD uint16_t f32_to_bf16_bits_rn(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    // Handle NaN cleanly (preserve quiet NaN)
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

DS41_PBC_HD float round_up_f32(double x) noexcept {
#if defined(__CUDACC__) && defined(__CUDA_ARCH__)
    if (!isfinite(x)) return static_cast<float>(x);
    if (x <= 0.0) return 0.0f;
    float f = static_cast<float>(x);
    if (static_cast<double>(f) < x) {
        f = nextafterf(f, __int_as_float(0x7F800000));
    }
    return nextafterf(f, __int_as_float(0x7F800000));
#else
    if (!std::isfinite(x)) return static_cast<float>(x);
    if (x <= 0.0) return 0.0f;
    float f = static_cast<float>(x);
    if (static_cast<double>(f) < x) {
        f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return std::nextafter(f, std::numeric_limits<float>::infinity());
#endif
}

// Strict conservative Cauchy-Schwarz + Higham FP32 accumulation error bound (FP64)
DS41_PBC_HD double compute_logit_eps_f64(
    float err_norm_v,
    float w_norm_v,
    float x_rem_norm,
    float x_full_norm
) noexcept {
    const double quant_term = static_cast<double>(err_norm_v) * static_cast<double>(x_rem_norm);
    const double fp32_term  = kFp32RoundingCoeff * static_cast<double>(w_norm_v) * static_cast<double>(x_full_norm);
    return (quant_term + fp32_term + kLogitAbsFloor) * kEpsOutwardMul;
}

// Fast pure-FP32 outward-rounded upper bound (provably >= compute_logit_eps_f64 for all
// finite non-negative inputs; avoids 1:64 FP64 throughput bottleneck on GB10 sm_121a!)
DS41_PBC_HD float compute_logit_eps_f32_up(
    float err_norm_v,
    float w_norm_v,
    float x_rem_norm,
    float x_full_norm
) noexcept {
    const float q = err_norm_v * x_rem_norm;
    const float f = 6.501e-4f * w_norm_v * x_full_norm;
    return (q + f + 1.001e-6f) * 1.0001f;
}

// ============================================================================
// Packed Head Layout & Views
// ============================================================================

struct PbCertHeadLayout {
    int32_t V_local    = 0;
    int32_t H          = 0;
    int32_t O          = kOutlierChannels;
    int32_t K_rem      = 0;
    int32_t n_blocks   = 0;
    int32_t blk_stride = 0; // padded to multiple of 16 bytes for vectorized loads

    DS41_PBC_HD static PbCertHeadLayout make(
        int32_t v_local,
        int32_t hidden_size = kDefaultHiddenSize,
        int32_t outlier_ch  = kOutlierChannels
    ) noexcept {
        PbCertHeadLayout l{};
        l.V_local    = v_local;
        l.H          = hidden_size;
        l.O          = outlier_ch;
        l.K_rem      = hidden_size - outlier_ch;
        l.n_blocks   = l.K_rem / kQuantBlockSize;
        l.blk_stride = ((l.n_blocks + 15) / 16) * 16;
        return l;
    }

    DS41_PBC_HD bool valid() const noexcept {
        return V_local > 0 && H >= O && O > 0 && (O % 16) == 0 &&
               K_rem > 0 && (K_rem % kQuantBlockSize) == 0 &&
               n_blocks == (K_rem / kQuantBlockSize) &&
               blk_stride >= n_blocks && (blk_stride % 16) == 0;
    }

    DS41_PBC_HD size_t w_out_bytes() const noexcept {
        return static_cast<size_t>(V_local) * static_cast<size_t>(O) * sizeof(uint16_t);
    }
    DS41_PBC_HD size_t w_int8_bytes() const noexcept {
        return static_cast<size_t>(V_local) * static_cast<size_t>(K_rem) * sizeof(int8_t);
    }
    DS41_PBC_HD size_t blk_scale_bytes() const noexcept {
        return static_cast<size_t>(V_local) * static_cast<size_t>(blk_stride) * sizeof(uint8_t);
    }
    DS41_PBC_HD size_t row_meta_bytes() const noexcept {
        // row_scale + err_norm + w_norm (3 x float per row)
        return static_cast<size_t>(V_local) * 3u * sizeof(float);
    }
    DS41_PBC_HD size_t total_bytes() const noexcept {
        return w_out_bytes() + w_int8_bytes() + blk_scale_bytes() + row_meta_bytes();
    }
    DS41_PBC_HD double bits_per_weight() const noexcept {
        if (V_local <= 0 || H <= 0) return 0.0;
        const double total_w = static_cast<double>(V_local) * static_cast<double>(H);
        return (static_cast<double>(total_bytes()) * 8.0) / total_w;
    }
};

struct PbCertHeadHost {
    PbCertHeadLayout      layout{};
    std::vector<int32_t>  outlier_idx;  // [O], strictly ascending
    std::vector<int32_t>  rem_idx;      // [K_rem], strictly ascending
    std::vector<uint16_t> w_out_bf16;   // [V_local * O]
    std::vector<int8_t>   w_int8;       // [V_local * K_rem]
    std::vector<uint8_t>  blk_scale_u8; // [V_local * blk_stride]
    std::vector<float>    row_scale;    // [V_local]
    std::vector<float>    err_norm;     // [V_local], strictly outward-rounded residual L2 norm
    std::vector<float>    w_norm;       // [V_local], strictly outward-rounded full-row L2 norm
};

struct PbCertHeadDeviceView {
    PbCertHeadLayout layout{};
    const int32_t*   outlier_idx  = nullptr; // [O]
    const int32_t*   rem_idx      = nullptr; // [K_rem]
    const uint16_t*  w_out_bf16   = nullptr; // [V_local, O]
    const int8_t*    w_int8       = nullptr; // [V_local, K_rem]
    const uint8_t*   blk_scale_u8 = nullptr; // [V_local, blk_stride]
    const float*     row_scale    = nullptr; // [V_local]
    const float*     err_norm     = nullptr; // [V_local]
    const float*     w_norm       = nullptr; // [V_local]

    DS41_PBC_HD bool valid() const noexcept {
        return layout.valid() && outlier_idx && rem_idx && w_out_bf16 &&
               w_int8 && blk_scale_u8 && row_scale && err_norm && w_norm;
    }
};

// ============================================================================
// Deterministic Top-O Outlier Channel Selector & Host Packer
// ============================================================================

// Selects top-O channels ranked by |channel_scores[k]| (tie-break: smaller k),
// then returns them sorted in strictly ascending order for coalesced access.
inline std::vector<int32_t> select_outlier_channels_top64(
    const float* channel_scores,
    int32_t H,
    int32_t O = kOutlierChannels
) {
    std::vector<int32_t> idx(static_cast<size_t>(std::max<int32_t>(0, H)));
    std::iota(idx.begin(), idx.end(), 0);
    if (H <= 0 || O <= 0) return {};
    const int32_t take = std::min(O, H);
    if (channel_scores != nullptr) {
        std::partial_sort(
            idx.begin(), idx.begin() + take, idx.end(),
            [channel_scores](int32_t a, int32_t b) {
                const float sa = std::fabs(channel_scores[a]);
                const float sb = std::fabs(channel_scores[b]);
                const bool fa = std::isfinite(sa);
                const bool fb = std::isfinite(sb);
                if (fa != fb) return fa;
                if (sa != sb) return sa > sb;
                return a < b;
            });
    }
    idx.resize(static_cast<size_t>(take));
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Packs `head_bf16 [V_local, H]` into Block-32 INT8 + Outlier-64 exact BF16
// with strictly outward-rounded `err_norm[v]` and `w_norm[v]`.
inline bool pack_lm_head_pb_cert_int8_o64(
    const uint16_t* head_bf16,
    int32_t V_local,
    int32_t H,
    const int32_t* outlier_idx_in,
    int32_t O,
    PbCertHeadHost& out
) {
    const PbCertHeadLayout layout = PbCertHeadLayout::make(V_local, H, O);
    if (!head_bf16 || !outlier_idx_in || !layout.valid()) return false;

    std::vector<int32_t> out_idx(outlier_idx_in, outlier_idx_in + O);
    std::sort(out_idx.begin(), out_idx.end());
    for (int32_t i = 0; i < O; ++i) {
        if (out_idx[static_cast<size_t>(i)] < 0 || out_idx[static_cast<size_t>(i)] >= H) return false;
        if (i > 0 && out_idx[static_cast<size_t>(i)] == out_idx[static_cast<size_t>(i - 1)]) return false;
    }

    std::vector<uint8_t> is_out(static_cast<size_t>(H), 0u);
    for (int32_t k : out_idx) is_out[static_cast<size_t>(k)] = 1u;

    std::vector<int32_t> rem_idx;
    rem_idx.reserve(static_cast<size_t>(layout.K_rem));
    for (int32_t k = 0; k < H; ++k) {
        if (!is_out[static_cast<size_t>(k)]) rem_idx.push_back(k);
    }
    if (static_cast<int32_t>(rem_idx.size()) != layout.K_rem) return false;

    out.layout      = layout;
    out.outlier_idx = std::move(out_idx);
    out.rem_idx     = std::move(rem_idx);
    out.w_out_bf16.assign(static_cast<size_t>(V_local) * static_cast<size_t>(O), 0u);
    out.w_int8.assign(static_cast<size_t>(V_local) * static_cast<size_t>(layout.K_rem), 0);
    out.blk_scale_u8.assign(static_cast<size_t>(V_local) * static_cast<size_t>(layout.blk_stride), 0u);
    out.row_scale.assign(static_cast<size_t>(V_local), 0.0f);
    out.err_norm.assign(static_cast<size_t>(V_local), 0.0f);
    out.w_norm.assign(static_cast<size_t>(V_local), 0.0f);

    for (int32_t v = 0; v < V_local; ++v) {
        const uint16_t* row = head_bf16 + static_cast<size_t>(v) * static_cast<size_t>(H);
        uint16_t* dst_out   = out.w_out_bf16.data() + static_cast<size_t>(v) * static_cast<size_t>(O);
        int8_t*   dst_q     = out.w_int8.data() + static_cast<size_t>(v) * static_cast<size_t>(layout.K_rem);
        uint8_t*  dst_bsc   = out.blk_scale_u8.data() + static_cast<size_t>(v) * static_cast<size_t>(layout.blk_stride);

        double wn2 = 0.0;
        for (int32_t oi = 0; oi < O; ++oi) {
            const uint16_t bits = row[out.outlier_idx[static_cast<size_t>(oi)]];
            dst_out[oi] = bits;
            const double val = static_cast<double>(bf16_bits_to_f32(bits));
            wn2 += val * val;
        }

        double row_amax = 0.0;
        for (int32_t ri = 0; ri < layout.K_rem; ++ri) {
            const double val = static_cast<double>(bf16_bits_to_f32(row[out.rem_idx[static_cast<size_t>(ri)]]));
            const double av = std::fabs(val);
            if (av > row_amax) row_amax = av;
            wn2 += val * val;
        }

        // Normalized per-row scale: s_{v,b} = row_scale[v] * blk_scale_u8[v,b]
        // where blk_scale_u8 in [0..255] -> full FP32 dynamic range, 0 underflow!
        const float rsc = (row_amax > 0.0)
            ? static_cast<float>(row_amax / (127.0 * 255.0))
            : 0.0f;
        const bool rsc_usable = std::isfinite(rsc) && (rsc > 0.0f);
        out.row_scale[static_cast<size_t>(v)] = rsc_usable ? rsc : 0.0f;

        double res2 = 0.0;
        for (int32_t b = 0; b < layout.n_blocks; ++b) {
            const int32_t base = b * kQuantBlockSize;
            double blk_amax = 0.0;
            double vals[kQuantBlockSize];
            for (int32_t t = 0; t < kQuantBlockSize; ++t) {
                const double val = static_cast<double>(
                    bf16_bits_to_f32(row[out.rem_idx[static_cast<size_t>(base + t)]]));
                vals[t] = val;
                const double av = std::fabs(val);
                if (av > blk_amax) blk_amax = av;
            }

            uint8_t b_u8 = 0u;
            if (rsc_usable && blk_amax > 0.0) {
                const double denom = 127.0 * static_cast<double>(rsc);
                const double raw = std::ceil(blk_amax / denom);
                if (raw <= 1.0) b_u8 = 1u;
                else if (raw >= 255.0) b_u8 = 255u;
                else b_u8 = static_cast<uint8_t>(raw);
            }
            dst_bsc[b] = b_u8;

            const double step = static_cast<double>(rsc) * static_cast<double>(b_u8);
            const double inv_step = (b_u8 > 0u && step > 0.0) ? (1.0 / step) : 0.0;

            for (int32_t t = 0; t < kQuantBlockSize; ++t) {
                int32_t qi = 0;
                if (b_u8 > 0u) {
                    const double qf = std::max(-127.0, std::min(127.0, vals[t] * inv_step));
                    qi = static_cast<int32_t>(std::nearbyint(qf));
                    if (qi < -127) qi = -127;
                    if (qi > 127)  qi = 127;
                }
                dst_q[base + t] = static_cast<int8_t>(qi);
                // Exact dequantized value matching GPU `float(row_scale) * (float(b_u8) * float(qi))`
                const double deq = static_cast<double>(out.row_scale[static_cast<size_t>(v)]) *
                                   static_cast<double>(static_cast<float>(b_u8) * static_cast<float>(qi));
                const double diff = vals[t] - deq;
                res2 += diff * diff;
            }
        }

        const double res_norm = std::sqrt(res2);
        const double w_norm_d = std::sqrt(wn2);
        out.err_norm[static_cast<size_t>(v)] = round_up_f32(res_norm * 1.001 + 1e-35);
        out.w_norm[static_cast<size_t>(v)]   = round_up_f32(w_norm_d * 1.0001);
    }

    return true;
}

// ============================================================================
// Distributed Interval Reduction Records (Trivially Copyable for RoCE Exchange)
// ============================================================================

struct ShardIntervalLseTok {
    double  max_lo    = -1e300;
    double  sum_lo    = 0.0;
    double  max_hi    = -1e300;
    double  sum_hi    = 0.0;
    double  tok_logit = -1e300;
    int32_t tok_found = 0; // 1 on owner rank of draft token
    int32_t tok_exact = 0; // 1 iff draft token was rescored in exact BF16
};
static_assert(sizeof(ShardIntervalLseTok) == 48, "ShardIntervalLseTok must be 48 bytes");

struct MergedIntervalLseTok {
    double log_z_lo     = 0.0;
    double log_z_hi     = 0.0;
    double log_p_tok_lo = -1e300;
    double log_p_tok_hi = -1e300;
    bool   valid        = false;
};

struct ShardIntervalCand {
    double  res_mass_lo   = 0.0;
    double  res_mass_hi   = 0.0;
    double  best_lb_score = -1e300;
    double  ub1_score     = -1e300;
    double  ub2_score     = -1e300;
    int32_t best_lb_id    = -1;
    int32_t ub1_id        = -1;
    int32_t ub2_id        = -1;
    int32_t valid         = 0;
    int32_t pad           = 0;
};
static_assert(sizeof(ShardIntervalCand) == 64, "ShardIntervalCand must be 64 bytes");

struct MergedIntervalCand {
    double  S_lo             = 0.0;
    double  S_hi             = 0.0;
    double  best_lb_score    = -1e300;
    double  best_other_ub    = -1e300;
    int32_t best_lb_id       = -1;
    bool    gumbel_certified = false;
    bool    valid            = false;
};

struct CertBlockVerifyDecision {
    int32_t accepted_count = 0;     // valid iff certified == true
    int32_t emitted_token  = -1;    // valid iff certified == true
    int32_t uncert_depth   = -1;    // depth i in [0..K] that failed certification
    int32_t max_row_needed = 0;     // fallback rows needed in [0..K] (or K only if bonus_only_uncert)
    bool    certified         = false;
    bool    gumbel_uncert     = false;
    bool    bonus_only_uncert = false; // tau == K certified; ONLY bonus row K needs BF16 fallback!
    double  h_lo[bverify::kBvMaxK + 1]{};
    double  h_hi[bverify::kBvMaxK + 1]{};
};

// Device-friendly compact per-slot R1 & Final records (CUDA Graph capturable!)
struct DevicePbCertR1Slot {
    int32_t k_slot = 0;
    int32_t valid  = 0;
    double  log_z_p_lo[bverify::kBvMaxK]{};
    double  log_z_p_hi[bverify::kBvMaxK]{};
    double  log_z_q[bverify::kBvMaxK]{};
    double  log_p_x_lo[bverify::kBvMaxK]{};
    double  log_p_x_hi[bverify::kBvMaxK]{};
    double  log_q_x[bverify::kBvMaxK]{};
    double  w_lo[bverify::kBvMaxK + 1]{};
    double  w_hi[bverify::kBvMaxK + 1]{};
    double  log_w_lo[bverify::kBvMaxK + 1]{};
    double  log_w_hi[bverify::kBvMaxK + 1]{};
    double  u_acc[bverify::kBvMaxK + 1]{};
};

struct DevicePbCertBvResult {
    int32_t accepted_count    = 0;
    int32_t emitted_token     = -1;
    int32_t proposed_count    = 0;
    int32_t certified         = 0; // 1 iff 0-ULP proven exact on Pass 1
    int32_t uncert_depth      = -1;
    int32_t bonus_only_uncert = 0; // 1 iff tau==K & only row K uncert; 2 iff primary cert & fork hit bonus uncert
    int32_t gumbel_uncert     = 0;
    int32_t fork_sib_bonus_tok = -1; // Pass 19A: certified fork sibling bonus token (replaces pad0, 32B intact!)
};
static_assert(sizeof(DevicePbCertBvResult) == 32, "DevicePbCertBvResult must be 32 bytes");

// Pass 19A: Zero-overhead PB-Cert-BV step telemetry reason codes (printed when DS41_PROFILE_STEP=1)
enum class PbCertSkipReason : uint32_t {
    None            = 0u, // PB-Cert-BV active & certified
    NotReady        = 1u, // PB-Cert-BV head not initialized / OOM floor
    ModeNotBlock    = 2u, // Gumbel or Token verify mode active
    W1ForkHost      = 3u, // W==1 host FP64 fork path required full BF16 logits
    NoGpuMerge      = 4u, // GPU merge unavailable (e.g. total_drafts > 96)
    MExceedsCap     = 5u, // M > kMaxSupportedM (64)
    UncertFallback  = 6u, // Stage 3 per-row BF16 fallback triggered on >=1 uncertified row
    ScratchMissing  = 7u, // Device/host PB-Cert scratch missing or dtype mismatch
};

inline const char* pb_cert_skip_reason_name(uint32_t r) noexcept {
    switch (static_cast<PbCertSkipReason>(r)) {
        case PbCertSkipReason::None:           return "none";
        case PbCertSkipReason::NotReady:       return "not_ready";
        case PbCertSkipReason::ModeNotBlock:   return "mode_not_block";
        case PbCertSkipReason::W1ForkHost:     return "w1_fork_host";
        case PbCertSkipReason::NoGpuMerge:     return "no_gpu_merge";
        case PbCertSkipReason::MExceedsCap:    return "m_gt_64";
        case PbCertSkipReason::UncertFallback: return "uncert_fb";
        case PbCertSkipReason::ScratchMissing: return "scratch";
        default:                               return "other";
    }
}

// ============================================================================
// Top-2 Distinct Upper-Bound Tracker Helper (Host + Device)
// ============================================================================

DS41_PBC_HD void update_top2_ub(
    double score,
    int32_t id,
    double& ub1_score,
    int32_t& ub1_id,
    double& ub2_score,
    int32_t& ub2_id
) noexcept {
    if (id < 0) return;
    if (id == ub1_id) {
        if (score > ub1_score) ub1_score = score;
        return;
    }
    if (ub1_id < 0 || score > ub1_score || (score == ub1_score && id < ub1_id)) {
        ub2_score = ub1_score;
        ub2_id    = ub1_id;
        ub1_score = score;
        ub1_id    = id;
    } else if (id == ub2_id) {
        if (score > ub2_score) ub2_score = score;
    } else if (ub2_id < 0 || score > ub2_score || (score == ub2_score && id < ub2_id)) {
        ub2_score = score;
        ub2_id    = id;
    }
}

// ============================================================================
// Canonical Distributed Interval LSE Merge (W = 1..4 Ranks, 0-ULP Sound!)
// ============================================================================

DS41_PBC_HD MergedIntervalLseTok merge_interval_lse_shards(
    const ShardIntervalLseTok* shards,
    int world_size,
    double inv_temp
) noexcept {
    MergedIntervalLseTok out{};
    if (!shards || world_size <= 0 || !bverify::bv_isfinite(inv_temp) || inv_temp <= 0.0) {
        return out;
    }
    double m_lo = -1e300, s_lo = 0.0;
    double m_hi = -1e300, s_hi = 0.0;
    if (world_size == 4) {
        bverify::merge_logsumexp4(
            shards[0].max_lo, shards[0].sum_lo,
            shards[1].max_lo, shards[1].sum_lo,
            shards[2].max_lo, shards[2].sum_lo,
            shards[3].max_lo, shards[3].sum_lo,
            m_lo, s_lo);
        bverify::merge_logsumexp4(
            shards[0].max_hi, shards[0].sum_hi,
            shards[1].max_hi, shards[1].sum_hi,
            shards[2].max_hi, shards[2].sum_hi,
            shards[3].max_hi, shards[3].sum_hi,
            m_hi, s_hi);
    } else {
        for (int r = 0; r < world_size; ++r) {
            bverify::merge_logsumexp2(m_lo, s_lo, shards[r].max_lo, shards[r].sum_lo, m_lo, s_lo);
            bverify::merge_logsumexp2(m_hi, s_hi, shards[r].max_hi, shards[r].sum_hi, m_hi, s_hi);
        }
    }
    if (!(s_lo > 0.0) || !(s_hi > 0.0) ||
        !bverify::bv_isfinite(m_lo) || !bverify::bv_isfinite(s_lo) ||
        !bverify::bv_isfinite(m_hi) || !bverify::bv_isfinite(s_hi)) {
        return out;
    }

    // Strict outward FP64 rounding guard on logZ bounds
    out.log_z_lo = (m_lo + bverify::bv_log(s_lo)) - kLogZGuard;
    out.log_z_hi = (m_hi + bverify::bv_log(s_hi)) + kLogZGuard;
    if (!bverify::bv_isfinite(out.log_z_lo) || !bverify::bv_isfinite(out.log_z_hi) ||
        out.log_z_lo > out.log_z_hi) {
        return out;
    }

    double tok_logit = bverify::bv_neg_inf();
    bool found = false;
    bool exact = false;
    for (int r = 0; r < world_size; ++r) {
        if (shards[r].tok_found != 0) {
            tok_logit = shards[r].tok_logit;
            found = true;
            exact = (shards[r].tok_exact != 0);
            break;
        }
    }
    // Fail closed unless drafted token logit was computed in exact BF16!
    if (!found || !exact || !bverify::bv_isfinite(tok_logit)) {
        out.valid = false;
        return out;
    }

    // Anti-monotonicity of -logZ: larger logZ => smaller log p(x)
    const double scaled_tok = tok_logit * inv_temp;
    out.log_p_tok_lo = scaled_tok - out.log_z_hi - kProbGuard;
    out.log_p_tok_hi = scaled_tok - out.log_z_lo + kProbGuard;
    out.valid = bverify::bv_isfinite(out.log_p_tok_lo) && bverify::bv_isfinite(out.log_p_tok_hi);
    return out;
}

// ============================================================================
// Exact Monotonic Interval Block-Weight Propagation
// ============================================================================

DS41_PBC_HD void compute_block_weights_interval(
    const double* log_p_x_lo,
    const double* log_p_x_hi,
    const double* log_q_x,
    int K,
    double* out_w_lo,
    double* out_w_hi,
    double* out_log_w_lo,
    double* out_log_w_hi
) noexcept {
    out_w_lo[0]     = 1.0;
    out_w_hi[0]     = 1.0;
    out_log_w_lo[0] = 0.0;
    out_log_w_hi[0] = 0.0;

    for (int i = 1; i <= K; ++i) {
        const double lpl = log_p_x_lo[i - 1];
        const double lph = log_p_x_hi[i - 1];
        const double lq  = log_q_x[i - 1];

        // Lower bound propagation
        if (!bverify::bv_isfinite(out_log_w_lo[i - 1]) || !bverify::bv_isfinite(lpl)) {
            out_log_w_lo[i] = bverify::bv_neg_inf();
            out_w_lo[i]     = 0.0;
        } else if (!bverify::bv_isfinite(lq)) {
            out_log_w_lo[i] = 0.0;
            out_w_lo[i]     = 1.0;
        } else {
            const double cand_lo = out_log_w_lo[i - 1] + (lpl - lq) - kProbGuard;
            if (cand_lo >= 0.0) {
                out_log_w_lo[i] = 0.0;
                out_w_lo[i]     = 1.0;
            } else {
                out_log_w_lo[i] = cand_lo;
                const double wv = bverify::bv_exp(cand_lo);
                out_w_lo[i]     = bverify::bv_isfinite(wv) ? bverify::bv_clamp01(wv) : 0.0;
            }
        }

        // Upper bound propagation
        if (!bverify::bv_isfinite(out_log_w_hi[i - 1]) || !bverify::bv_isfinite(lph)) {
            out_log_w_hi[i] = bverify::bv_neg_inf();
            out_w_hi[i]     = 0.0;
        } else if (!bverify::bv_isfinite(lq)) {
            out_log_w_hi[i] = 0.0;
            out_w_hi[i]     = 1.0;
        } else {
            const double cand_hi = out_log_w_hi[i - 1] + (lph - lq) + kProbGuard;
            if (cand_hi >= 0.0) {
                out_log_w_hi[i] = 0.0;
                out_w_hi[i]     = 1.0;
            } else {
                out_log_w_hi[i] = cand_hi;
                const double wv = bverify::bv_exp(cand_hi);
                out_w_hi[i]     = bverify::bv_isfinite(wv) ? bverify::bv_clamp01(wv) : 0.0;
            }
        }

        // Ensure ordering invariant
        if (out_log_w_lo[i] > out_log_w_hi[i]) out_log_w_lo[i] = out_log_w_hi[i];
        if (out_w_lo[i] > out_w_hi[i])         out_w_lo[i]     = out_w_hi[i];
    }
}

// ============================================================================
// Canonical Distributed Interval Residual/Bonus Candidate Merge (W = 1..4)
// ============================================================================

DS41_PBC_HD MergedIntervalCand merge_interval_cand_shards(
    const ShardIntervalCand* shards,
    int world_size
) noexcept {
    MergedIntervalCand out{};
    if (!shards || world_size <= 0) return out;

    bool all_ok = true;
    for (int r = 0; r < world_size; ++r) {
        if (shards[r].valid == 0) {
            all_ok = false;
            break;
        }
    }
    if (!all_ok) {
        out.valid = false;
        return out;
    }

    double s_lo = 0.0, s_hi = 0.0;
    if (world_size == 4) {
        s_lo = (shards[0].res_mass_lo + shards[1].res_mass_lo) +
               (shards[2].res_mass_lo + shards[3].res_mass_lo);
        s_hi = (shards[0].res_mass_hi + shards[1].res_mass_hi) +
               (shards[2].res_mass_hi + shards[3].res_mass_hi);
    } else {
        for (int r = 0; r < world_size; ++r) {
            s_lo += shards[r].res_mass_lo;
            s_hi += shards[r].res_mass_hi;
        }
    }

    // Strict outward FP64 rounding guard on S_lo, S_hi
    out.S_lo = (s_lo > 0.0) ? (s_lo * (1.0 - 1e-11)) : 0.0;
    out.S_hi = (s_hi > 0.0) ? (s_hi * (1.0 + 1e-11) + 1e-15) : 0.0;

    int32_t best_lb_id = -1;
    double  best_lb_sc = bverify::bv_neg_inf();
    double  ub1_sc = bverify::bv_neg_inf();
    int32_t ub1_id = -1;
    double  ub2_sc = bverify::bv_neg_inf();
    int32_t ub2_id = -1;

    for (int r = 0; r < world_size; ++r) {
        if (shards[r].best_lb_id >= 0) {
            const double sc = shards[r].best_lb_score;
            const int32_t id = shards[r].best_lb_id;
            if (best_lb_id < 0 || sc > best_lb_sc || (sc == best_lb_sc && id < best_lb_id)) {
                best_lb_sc = sc;
                best_lb_id = id;
            }
        }
        update_top2_ub(shards[r].ub1_score, shards[r].ub1_id, ub1_sc, ub1_id, ub2_sc, ub2_id);
        update_top2_ub(shards[r].ub2_score, shards[r].ub2_id, ub1_sc, ub1_id, ub2_sc, ub2_id);
    }

    out.best_lb_id    = best_lb_id;
    out.best_lb_score = (best_lb_id >= 0) ? best_lb_sc : bverify::bv_neg_inf();

    // Best competing upper bound across ALL tokens v != best_lb_id across all W shards!
    if (ub1_id < 0) {
        out.best_other_ub = bverify::bv_neg_inf();
    } else if (ub1_id != best_lb_id) {
        out.best_other_ub = ub1_sc;
    } else if (ub2_id >= 0) {
        out.best_other_ub = ub2_sc;
    } else {
        out.best_other_ub = bverify::bv_neg_inf();
    }

    out.valid = bverify::bv_isfinite(out.S_lo) && bverify::bv_isfinite(out.S_hi);
    // Strict separation theorem: if best_lb_id >= 0 and its proven lower bound strictly
    // exceeds the proven upper bound of EVERY other token v != best_lb_id, it is 0-ULP exact!
    if (out.valid && best_lb_id >= 0 && bverify::bv_isfinite(out.best_lb_score)) {
        if (!bverify::bv_isfinite(out.best_other_ub) && out.best_other_ub < 0.0) {
            // No competing candidate has positive residual / finite score
            out.gumbel_certified = true;
        } else if (bverify::bv_isfinite(out.best_other_ub)) {
            out.gumbel_certified = (out.best_lb_score > out.best_other_ub + kProbGuard);
        }
    }
    return out;
}

// ============================================================================
// Exact Monotonic `BlockVerify` & `TokenVerify` Certifiers (Host + Device!)
// ============================================================================

DS41_PBC_HD void certify_block_verify_from_u(
    const double* w_lo,
    const double* w_hi,
    const double* log_w_lo,
    const double* log_w_hi,
    const double* S_lo,
    const double* S_hi,
    const MergedIntervalCand* cands, // [K + 1]
    int K,
    const double* u_acc,             // [K + 1]
    CertBlockVerifyDecision& out
) noexcept {
    out = CertBlockVerifyDecision{};
    if (K < 0 || K > bverify::kBvMaxK || !w_lo || !w_hi || !log_w_lo || !log_w_hi ||
        !S_lo || !S_hi || !cands || !u_acc) {
        out.certified = false;
        out.uncert_depth = 0;
        out.max_row_needed = (K > 0) ? K : 0;
        return;
    }

    int32_t tau = 0;
    bool depth_cert = true;

    for (int i = K; i >= 1; --i) {
        double h_l = 0.0;
        double h_u = 1.0;

        if (i == K) {
            h_l = bverify::bv_isfinite(w_lo[K]) ? bverify::bv_clamp01(w_lo[K] - kHGuard) : 0.0;
            h_u = bverify::bv_isfinite(w_hi[K]) ? bverify::bv_clamp01(w_hi[K] + kHGuard) : 1.0;
        } else {
            if (!cands[i].valid) {
                depth_cert = false;
                out.uncert_depth = i;
                out.max_row_needed = i;
                break;
            }
            const double sl = (bverify::bv_isfinite(S_lo[i]) && S_lo[i] > 0.0) ? S_lo[i] : 0.0;
            const double su = (bverify::bv_isfinite(S_hi[i]) && S_hi[i] > 0.0) ? S_hi[i] : 0.0;

            // one_minus_w = -expm1(log_w) is monotonically non-increasing in log_w:
            //   omw_hi uses log_w_lo (minimizes h_i), omw_lo uses log_w_hi (maximizes h_i).
            double omw_hi = 1.0;
            if (bverify::bv_isfinite(log_w_lo[i])) {
                omw_hi = (log_w_lo[i] >= 0.0) ? 0.0 : bverify::bv_clamp01(-bverify::bv_expm1(log_w_lo[i]));
            }
            double omw_lo = 1.0;
            if (bverify::bv_isfinite(log_w_hi[i])) {
                omw_lo = (log_w_hi[i] >= 0.0) ? 0.0 : bverify::bv_clamp01(-bverify::bv_expm1(log_w_hi[i]));
            }

            const double denom_lo = sl + omw_hi;
            if (sl > 0.0 && denom_lo > 0.0) {
                const double r = sl / denom_lo;
                h_l = bverify::bv_clamp01(((r > 1.0) ? 1.0 : r) - kHGuard);
            } else {
                h_l = 0.0;
            }

            const double denom_hi = su + omw_lo;
            if (su > 0.0 && denom_hi > 0.0) {
                const double r = su / denom_hi;
                h_u = bverify::bv_clamp01(((r > 1.0) ? 1.0 : r) + kHGuard);
            } else {
                h_u = 0.0;
            }
        }

        out.h_lo[i] = h_l;
        out.h_hi[i] = h_u;

        if (u_acc[i] <= h_l) {
            tau = i;
            break;
        } else if (u_acc[i] > h_u) {
            continue;
        } else {
            // Boundary case: u_acc[i] falls inside (h_lo[i], h_hi[i]] -> fail closed!
            depth_cert = false;
            out.uncert_depth = i;
            out.max_row_needed = i;
            break;
        }
    }

    if (!depth_cert) {
        out.certified = false;
        out.gumbel_uncert = false;
        out.bonus_only_uncert = false;
        return;
    }

    // Stopping depth `tau` is 0-ULP proven! Now certify ONLY the emitted token at `tau`!
    const MergedIntervalCand& c_tau = cands[tau];
    if (c_tau.valid && c_tau.gumbel_certified && c_tau.best_lb_id >= 0) {
        out.certified         = true;
        out.accepted_count    = tau;
        out.emitted_token     = c_tau.best_lb_id;
        out.uncert_depth      = -1;
        out.gumbel_uncert     = false;
        out.bonus_only_uncert = false;
        out.max_row_needed    = -1;
    } else {
        out.certified         = false;
        out.accepted_count    = tau;
        out.uncert_depth      = tau;
        out.gumbel_uncert     = true;
        out.bonus_only_uncert = (tau == K);
        out.max_row_needed    = tau;
    }
}

// Leviathan et al. TokenVerify interval certifier (0-ULP exact!)
DS41_PBC_HD void certify_token_verify_from_u(
    const double* log_p_x_lo,
    const double* log_p_x_hi,
    const double* log_q_x,
    const MergedIntervalCand* cands, // [K + 1]
    int K,
    const double* u_acc,             // [K]
    CertBlockVerifyDecision& out
) noexcept {
    out = CertBlockVerifyDecision{};
    if (K < 0 || K > bverify::kBvMaxK || !log_p_x_lo || !log_p_x_hi || !log_q_x || !cands || !u_acc) {
        out.certified = false;
        out.uncert_depth = 0;
        out.max_row_needed = (K > 0) ? K : 0;
        return;
    }

    int32_t tau = 0;
    for (int j = 0; j < K; ++j) {
        const double lpl = log_p_x_lo[j];
        const double lph = log_p_x_hi[j];
        const double lq  = log_q_x[j];
        if (!bverify::bv_isfinite(lph)) {
            break; // guaranteed reject
        }
        double acc_lo = 0.0;
        double acc_hi = 1.0;
        if (bverify::bv_isfinite(lpl)) {
            if (!bverify::bv_isfinite(lq)) {
                acc_lo = 1.0;
            } else {
                const double d_lo = lpl - lq;
                acc_lo = (d_lo >= 0.0) ? 1.0 : bverify::bv_clamp01(bverify::bv_exp(d_lo) - kHGuard);
            }
        }
        if (!bverify::bv_isfinite(lq)) {
            acc_hi = 1.0;
        } else {
            const double d_hi = lph - lq;
            acc_hi = (d_hi >= 0.0) ? 1.0 : bverify::bv_clamp01(bverify::bv_exp(d_hi) + kHGuard);
        }

        if (u_acc[j] <= acc_lo) {
            ++tau;
        } else if (u_acc[j] > acc_hi) {
            break;
        } else {
            out.certified = false;
            out.uncert_depth = j;
            out.max_row_needed = j;
            return;
        }
    }

    const MergedIntervalCand& c_tau = cands[tau];
    if (c_tau.valid && c_tau.gumbel_certified && c_tau.best_lb_id >= 0) {
        out.certified         = true;
        out.accepted_count    = tau;
        out.emitted_token     = c_tau.best_lb_id;
        out.uncert_depth      = -1;
        out.max_row_needed    = -1;
    } else {
        out.certified         = false;
        out.accepted_count    = tau;
        out.uncert_depth      = tau;
        out.gumbel_uncert     = true;
        out.bonus_only_uncert = (tau == K);
        out.max_row_needed    = tau;
    }
}

// ============================================================================
// Host Reference Implementation of `PB-Cert-BV` (End-to-End W = 1..4 Shards)
// ============================================================================

struct HostPbCertDiagnostics {
    bool    pass1_certified    = false;
    bool    bonus_only_uncert  = false;
    bool    gumbel_uncert      = false;
    int32_t uncert_depth       = -1;
    int32_t accepted_drafts    = 0;
    int32_t final_token        = -1;
    size_t  total_rescored     = 0; // total BF16 rows rescored across all rows & shards
    double  max_logit_err      = 0.0;
    double  max_eps_bound      = 0.0;
    double  min_bound_slack    = 1e300; // min(eps - |z_exact - z_hat|); MUST be >= 0!
    double  max_logz_width     = 0.0;   // max_j (logZ_hi[j] - logZ_lo[j])
};

// Exact canonical FP32 dot product matching BF16 inputs (reference ground truth on host)
inline float host_exact_bf16_dot(
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int32_t H
) noexcept {
    float acc = 0.0f;
    for (int32_t k = 0; k < H; ++k) {
        acc = std::fma(bf16_bits_to_f32(x_bf16[k]), bf16_bits_to_f32(w_bf16[k]), acc);
    }
    return acc;
}

// Single-row packed base pass dot product on host (matches GPU Block-32 INT8 + Outlier-64 BF16)
inline float host_packed_dot_row(
    const PbCertHeadHost& head,
    int32_t v,
    const float* x_out_f32, // [O]
    const float* x_rem_f32  // [K_rem]
) noexcept {
    const int32_t O = head.layout.O;
    const int32_t nb = head.layout.n_blocks;
    const uint16_t* wo = head.w_out_bf16.data() + static_cast<size_t>(v) * static_cast<size_t>(O);
    const int8_t*   wq = head.w_int8.data() + static_cast<size_t>(v) * static_cast<size_t>(head.layout.K_rem);
    const uint8_t*  bs = head.blk_scale_u8.data() + static_cast<size_t>(v) * static_cast<size_t>(head.layout.blk_stride);

    float acc_out = 0.0f;
    for (int32_t oi = 0; oi < O; ++oi) {
        acc_out = std::fma(bf16_bits_to_f32(wo[oi]), x_out_f32[oi], acc_out);
    }

    float acc_rem = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float bsc = static_cast<float>(bs[b]);
        const int32_t base = b * kQuantBlockSize;
        float bd = 0.0f;
        for (int32_t t = 0; t < kQuantBlockSize; ++t) {
            const float wf = static_cast<float>(wq[base + t]) * bsc;
            bd = std::fma(wf, x_rem_f32[base + t], bd);
        }
        acc_rem += bd;
    }
    return std::fma(acc_rem, head.row_scale[static_cast<size_t>(v)], acc_out);
}

// Full distributed W-shard `PB-Cert-BV` host verification (with automatic fail-closed fallback!)
// Pass 19A: Optional `sam_specs` [K] supports PureNeural, Mixture, and PointMass proposals with exact TVD = 0.0!
inline HostPbCertDiagnostics run_pb_cert_bv_host(
    bverify::SpecVerifyMode mode,
    const uint16_t* head_bf16_full,         // [V_total, H] exact BF16 weights
    const std::vector<PbCertHeadHost>& shards, // [W], sharded across V_total
    const uint16_t* x_bf16,                 // [K + 1, H] BF16 hidden states
    const float* draft_logits,              // [K, V_total] exact draft logits q (nullable if all PointMass)
    const int32_t* draft_tokens,            // [K]
    int32_t K,
    int32_t V_total,
    int32_t H,
    double temp_p,
    double temp_q,
    uint64_t step_seed,
    uint64_t base_pos,
    int32_t active_cap_per_shard = kDefaultActiveCap,
    const stoch_sam::SamProposalSpec* sam_specs = nullptr
) {
    HostPbCertDiagnostics diag{};
    const int W = static_cast<int>(shards.size());
    if (K <= 0 || K > bverify::kBvMaxK || W <= 0 || W > ds41::kMaxWorldSize ||
        !head_bf16_full || !x_bf16 || !draft_tokens) {
        return diag;
    }
    bool need_draft = false;
    for (int32_t j = 0; j < K; ++j) {
        if (!sam_specs || sam_specs[j].kind != stoch_sam::SamProposalKind::PointMass) {
            need_draft = true;
            break;
        }
    }
    if (need_draft && !draft_logits) {
        return diag;
    }

    const int32_t M = K + 1;
    const double inv_tp = 1.0 / temp_p;
    const double inv_tq = 1.0 / temp_q;

    // 1. Pre-split X into outlier & remaining subspaces and compute outward-rounded norms
    const int32_t O = shards[0].layout.O;
    const int32_t K_rem = shards[0].layout.K_rem;
    std::vector<float> x_out_f(static_cast<size_t>(M) * static_cast<size_t>(O));
    std::vector<float> x_rem_f(static_cast<size_t>(M) * static_cast<size_t>(K_rem));
    std::vector<float> x_rem_norm(static_cast<size_t>(M), 0.0f);
    std::vector<float> x_full_norm(static_cast<size_t>(M), 0.0f);

    for (int32_t m = 0; m < M; ++m) {
        const uint16_t* xm = x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
        double out2 = 0.0, rem2 = 0.0;
        for (int32_t oi = 0; oi < O; ++oi) {
            const float xf = bf16_bits_to_f32(xm[shards[0].outlier_idx[static_cast<size_t>(oi)]]);
            x_out_f[static_cast<size_t>(m) * static_cast<size_t>(O) + static_cast<size_t>(oi)] = xf;
            out2 += static_cast<double>(xf) * static_cast<double>(xf);
        }
        for (int32_t ri = 0; ri < K_rem; ++ri) {
            const float xf = bf16_bits_to_f32(xm[shards[0].rem_idx[static_cast<size_t>(ri)]]);
            x_rem_f[static_cast<size_t>(m) * static_cast<size_t>(K_rem) + static_cast<size_t>(ri)] = xf;
            rem2 += static_cast<double>(xf) * static_cast<double>(xf);
        }
        x_rem_norm[static_cast<size_t>(m)]  = round_up_f32(std::sqrt(rem2) * 1.0001);
        x_full_norm[static_cast<size_t>(m)] = round_up_f32(std::sqrt(out2 + rem2) * 1.0001);
    }

    // 2. Stage 1 (Base Pass) + Stage 2a/b (Top-A + draft token exact BF16 rescore) per shard
    std::vector<std::vector<float>>   shard_z(static_cast<size_t>(W));
    std::vector<std::vector<uint8_t>> shard_exact(static_cast<size_t>(W));
    std::vector<int32_t> shard_off(static_cast<size_t>(W), 0);

    int32_t v_cur = 0;
    for (int r = 0; r < W; ++r) {
        shard_off[static_cast<size_t>(r)] = v_cur;
        const int32_t vl = shards[static_cast<size_t>(r)].layout.V_local;
        shard_z[static_cast<size_t>(r)].assign(static_cast<size_t>(M) * static_cast<size_t>(vl), 0.0f);
        shard_exact[static_cast<size_t>(r)].assign(static_cast<size_t>(M) * static_cast<size_t>(vl), 0u);
        v_cur += vl;
    }

    std::vector<std::vector<ShardIntervalLseTok>> p_lse_shards(
        static_cast<size_t>(K), std::vector<ShardIntervalLseTok>(static_cast<size_t>(W)));
    std::vector<std::vector<bverify::ShardLogSumExpTok>> q_lse_shards(
        static_cast<size_t>(K), std::vector<bverify::ShardLogSumExpTok>(static_cast<size_t>(W)));

    for (int r = 0; r < W; ++r) {
        const PbCertHeadHost& sh = shards[static_cast<size_t>(r)];
        const int32_t vl = sh.layout.V_local;
        const int32_t voff = shard_off[static_cast<size_t>(r)];

        for (int32_t m = 0; m < M; ++m) {
            const float* xo = x_out_f.data() + static_cast<size_t>(m) * static_cast<size_t>(O);
            const float* xr = x_rem_f.data() + static_cast<size_t>(m) * static_cast<size_t>(K_rem);
            float* zm = shard_z[static_cast<size_t>(r)].data() + static_cast<size_t>(m) * static_cast<size_t>(vl);
            uint8_t* em = shard_exact[static_cast<size_t>(r)].data() + static_cast<size_t>(m) * static_cast<size_t>(vl);

            // Base pass & collect top-A by upper bound z_hi
            std::vector<std::pair<double, int32_t>> cand_ub;
            cand_ub.reserve(static_cast<size_t>(vl));
            for (int32_t v = 0; v < vl; ++v) {
                const float z_hat = host_packed_dot_row(sh, v, xo, xr);
                zm[v] = z_hat;
                const double eps = compute_logit_eps_f64(
                    sh.err_norm[static_cast<size_t>(v)],
                    sh.w_norm[static_cast<size_t>(v)],
                    x_rem_norm[static_cast<size_t>(m)],
                    x_full_norm[static_cast<size_t>(m)]);
                if (eps > diag.max_eps_bound) diag.max_eps_bound = eps;
                cand_ub.emplace_back(static_cast<double>(z_hat) + eps, v);
            }

            const int32_t take = std::min(active_cap_per_shard, vl);
            if (take > 0 && take < vl) {
                std::nth_element(
                    cand_ub.begin(), cand_ub.begin() + take, cand_ub.end(),
                    [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                        return a.first > b.first;
                    });
            }

            // Rescore top-A in exact BF16
            const uint16_t* xm = x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
            auto rescore_one = [&](int32_t v) {
                if (em[v]) return;
                const float z_hat = zm[v];
                const double eps = compute_logit_eps_f64(
                    sh.err_norm[static_cast<size_t>(v)],
                    sh.w_norm[static_cast<size_t>(v)],
                    x_rem_norm[static_cast<size_t>(m)],
                    x_full_norm[static_cast<size_t>(m)]);
                const uint16_t* wv = head_bf16_full + static_cast<size_t>(voff + v) * static_cast<size_t>(H);
                const float z_ex = host_exact_bf16_dot(xm, wv, H);
                const double abs_err = std::fabs(static_cast<double>(z_ex) - static_cast<double>(z_hat));
                if (abs_err > diag.max_logit_err) diag.max_logit_err = abs_err;
                const double slack = eps - abs_err;
                if (slack < diag.min_bound_slack) diag.min_bound_slack = slack;
                zm[v] = z_ex;
                em[v] = 1u;
                ++diag.total_rescored;
            };

            for (int32_t i = 0; i < take; ++i) {
                rescore_one(cand_ub[static_cast<size_t>(i)].second);
            }
            if (m < K) {
                const int32_t dk = draft_tokens[m];
                if (dk >= voff && dk < voff + vl) {
                    rescore_one(dk - voff);
                }
                if (sam_specs && sam_specs[m].kind != stoch_sam::SamProposalKind::PureNeural) {
                    const int32_t st = sam_specs[m].sam_tok;
                    if (st >= voff && st < voff + vl) {
                        rescore_one(st - voff);
                    }
                }
            }

            // Stage 2c: Shard interval LSE for rows 0..K-1
            if (m < K) {
                double max_lo = -std::numeric_limits<double>::infinity();
                double max_hi = -std::numeric_limits<double>::infinity();
                for (int32_t v = 0; v < vl; ++v) {
                    const double zc = static_cast<double>(zm[v]);
                    const double eps = em[v] ? 0.0 : compute_logit_eps_f64(
                        sh.err_norm[static_cast<size_t>(v)],
                        sh.w_norm[static_cast<size_t>(v)],
                        x_rem_norm[static_cast<size_t>(m)],
                        x_full_norm[static_cast<size_t>(m)]);
                    const double xl = (zc - eps) * inv_tp;
                    const double xh = (zc + eps) * inv_tp;
                    if (xl > max_lo) max_lo = xl;
                    if (xh > max_hi) max_hi = xh;
                }
                double sum_lo = 0.0, sum_hi = 0.0;
                for (int32_t v = 0; v < vl; ++v) {
                    const double zc = static_cast<double>(zm[v]);
                    const double eps = em[v] ? 0.0 : compute_logit_eps_f64(
                        sh.err_norm[static_cast<size_t>(v)],
                        sh.w_norm[static_cast<size_t>(v)],
                        x_rem_norm[static_cast<size_t>(m)],
                        x_full_norm[static_cast<size_t>(m)]);
                    const double dxl = (zc - eps) * inv_tp - max_lo;
                    const double dxh = (zc + eps) * inv_tp - max_hi;
                    if (dxl > -745.0) sum_lo += std::exp(dxl);
                    if (dxh > -745.0) sum_hi += std::exp(dxh);
                }
                ShardIntervalLseTok rec{};
                rec.max_lo = max_lo;
                rec.sum_lo = sum_lo;
                rec.max_hi = max_hi;
                rec.sum_hi = sum_hi;
                const int32_t dk = draft_tokens[m];
                if (dk >= voff && dk < voff + vl) {
                    rec.tok_found = 1;
                    rec.tok_exact = em[dk - voff] ? 1 : 0;
                    rec.tok_logit = static_cast<double>(zm[dk - voff]);
                }
                p_lse_shards[static_cast<size_t>(m)][static_cast<size_t>(r)] = rec;

                const bool is_pm = sam_specs && (sam_specs[m].kind == stoch_sam::SamProposalKind::PointMass);
                if (!is_pm) {
                    const float* q_row = draft_logits + static_cast<size_t>(m) * static_cast<size_t>(V_total) + voff;
                    q_lse_shards[static_cast<size_t>(m)][static_cast<size_t>(r)] =
                        bverify::compute_shard_lse_and_tok_cpu(q_row, vl, voff, dk, inv_tq);
                }
            }
        }
    }

    // 3. Stage 2d: Merge W-shard LSE & propagate exact interval block weights
    double log_z_p_lo[bverify::kBvMaxK]{}, log_z_p_hi[bverify::kBvMaxK]{};
    double log_p_x_lo[bverify::kBvMaxK]{}, log_p_x_hi[bverify::kBvMaxK]{};
    double log_z_q[bverify::kBvMaxK]{}, log_q_x[bverify::kBvMaxK]{};
    bool r1_valid = true;

    for (int32_t j = 0; j < K; ++j) {
        const MergedIntervalLseTok mp = merge_interval_lse_shards(
            p_lse_shards[static_cast<size_t>(j)].data(), W, inv_tp);
        if (!mp.valid) {
            r1_valid = false;
            break;
        }
        log_z_p_lo[j] = mp.log_z_lo;
        log_z_p_hi[j] = mp.log_z_hi;
        log_p_x_lo[j] = mp.log_p_tok_lo;
        log_p_x_hi[j] = mp.log_p_tok_hi;
        const stoch_sam::SamProposalSpec sp = sam_specs ? sam_specs[j] : stoch_sam::SamProposalSpec::pure_neural();
        if (sp.kind == stoch_sam::SamProposalKind::PointMass) {
            log_z_q[j] = 0.0;
            log_q_x[j] = stoch_sam::log_q_point_mass(draft_tokens[j], sp.sam_tok);
        } else {
            const bverify::MergedLogSumExpTok mq = bverify::merge_logsumexp_shards(
                q_lse_shards[static_cast<size_t>(j)].data(), W, inv_tq);
            if (!mq.valid) {
                r1_valid = false;
                break;
            }
            log_z_q[j] = mq.log_z;
            log_q_x[j] = stoch_sam::compute_sam_log_q(sp, draft_tokens[j], mq.log_prob_tok);
        }
        const double w_lz = mp.log_z_hi - mp.log_z_lo;
        if (w_lz > diag.max_logz_width) diag.max_logz_width = w_lz;
    }

    double w_lo[bverify::kBvMaxK + 1]{}, w_hi[bverify::kBvMaxK + 1]{};
    double log_w_lo[bverify::kBvMaxK + 1]{}, log_w_hi[bverify::kBvMaxK + 1]{};
    double u_acc[bverify::kBvMaxK + 1]{};
    for (int32_t i = 0; i <= K; ++i) {
        u_acc[i] = bverify::philox_verify_uniform_f64(
            step_seed, base_pos, static_cast<uint32_t>(i), bverify::kDomainVerifyUniform);
    }

    CertBlockVerifyDecision dec{};
    if (r1_valid) {
        compute_block_weights_interval(log_p_x_lo, log_p_x_hi, log_q_x, K, w_lo, w_hi, log_w_lo, log_w_hi);

        // 4. Stage 2e: Interval Residual Mass [S_lo, S_hi] + Residual/Bonus Gumbel-Max
        MergedIntervalCand merged_cands[bverify::kBvMaxK + 1]{};
        double S_lo[bverify::kBvMaxK + 1]{}, S_hi[bverify::kBvMaxK + 1]{};

        for (int32_t j = 0; j <= K; ++j) {
            ShardIntervalCand sc_arr[ds41::kMaxWorldSize]{};
            const uint64_t pos_j = base_pos + static_cast<uint64_t>(j);
            const double lw_l = (mode == bverify::SpecVerifyMode::Token) ? 0.0 : log_w_lo[j];
            const double lw_h = (mode == bverify::SpecVerifyMode::Token) ? 0.0 : log_w_hi[j];

            for (int r = 0; r < W; ++r) {
                const PbCertHeadHost& sh = shards[static_cast<size_t>(r)];
                const int32_t vl = sh.layout.V_local;
                const int32_t voff = shard_off[static_cast<size_t>(r)];
                const float* zm = shard_z[static_cast<size_t>(r)].data() + static_cast<size_t>(j) * static_cast<size_t>(vl);
                const uint8_t* em = shard_exact[static_cast<size_t>(r)].data() + static_cast<size_t>(j) * static_cast<size_t>(vl);

                ShardIntervalCand sc{};
                sc.valid = 1;
                sc.best_lb_score = bverify::bv_neg_inf();
                sc.ub1_score = bverify::bv_neg_inf();
                sc.ub2_score = bverify::bv_neg_inf();

                if (j == K) {
                    // Bonus row: exact Gumbel-Max on z_K(v) * inv_tp + g_v
                    for (int32_t v = 0; v < vl; ++v) {
                        const double zc = static_cast<double>(zm[v]);
                        const double eps = em[v] ? 0.0 : compute_logit_eps_f64(
                            sh.err_norm[static_cast<size_t>(v)],
                            sh.w_norm[static_cast<size_t>(v)],
                            x_rem_norm[static_cast<size_t>(j)],
                            x_full_norm[static_cast<size_t>(j)]);
                        const int32_t gid = voff + v;
                        const double g = bverify::philox_verify_gumbel_f64(
                            step_seed, pos_j, static_cast<uint32_t>(gid), bverify::kDomainVerifyBonus);
                        const double s_l = (zc - eps) * inv_tp + g;
                        const double s_h = (zc + eps) * inv_tp + g;
                        if (sc.best_lb_id < 0 || s_l > sc.best_lb_score ||
                            (s_l == sc.best_lb_score && gid < sc.best_lb_id)) {
                            sc.best_lb_score = s_l;
                            sc.best_lb_id = gid;
                        }
                        update_top2_ub(s_h, gid, sc.ub1_score, sc.ub1_id, sc.ub2_score, sc.ub2_id);
                    }
                } else {
                    const stoch_sam::SamProposalSpec sp = sam_specs ? sam_specs[j] : stoch_sam::SamProposalSpec::pure_neural();
                    const bool is_pm = (sp.kind == stoch_sam::SamProposalKind::PointMass);
                    const float* q_row = is_pm
                        ? nullptr
                        : (draft_logits + static_cast<size_t>(j) * static_cast<size_t>(V_total) + voff);
                    double s_acc_lo = 0.0, s_acc_hi = 0.0;
                    for (int32_t v = 0; v < vl; ++v) {
                        const int32_t gid = voff + v;
                        if (is_pm && gid == sp.sam_tok) continue;
                        const double zc = static_cast<double>(zm[v]);
                        const double eps = em[v] ? 0.0 : compute_logit_eps_f64(
                            sh.err_norm[static_cast<size_t>(v)],
                            sh.w_norm[static_cast<size_t>(v)],
                            x_rem_norm[static_cast<size_t>(j)],
                            x_full_norm[static_cast<size_t>(j)]);
                        const double a_l = lw_l + (zc - eps) * inv_tp - log_z_p_hi[j] - kProbGuard;
                        const double a_h = lw_h + (zc + eps) * inv_tp - log_z_p_lo[j] + kProbGuard;
                        double rl_lo = 0.0, lr_lo = -1e300;
                        double rl_hi = 0.0, lr_hi = -1e300;
                        bool pos_hi = false, pos_lo = false;
                        if (is_pm) {
                            pos_hi = stoch_sam::compute_sam_log_residual_exact(sp, gid, a_h, bverify::bv_neg_inf(), rl_hi, lr_hi);
                            if (!pos_hi) continue;
                            pos_lo = stoch_sam::compute_sam_log_residual_exact(sp, gid, a_l, bverify::bv_neg_inf(), rl_lo, lr_lo);
                        } else {
                            const float lq_f = q_row[v];
                            const double b_d = std::isfinite(lq_f)
                                ? (static_cast<double>(lq_f) * inv_tq - log_z_q[j])
                                : bverify::bv_neg_inf();
                            const double b = stoch_sam::compute_sam_log_q(sp, gid, b_d);
                            pos_hi = bverify::compute_log_residual_exact(a_h, b, rl_hi, lr_hi);
                            if (!pos_hi) continue;
                            pos_lo = bverify::compute_log_residual_exact(a_l, b, rl_lo, lr_lo);
                        }
                        s_acc_lo += rl_lo;
                        s_acc_hi += rl_hi;

                        const double g = bverify::philox_verify_gumbel_f64(
                            step_seed, pos_j, static_cast<uint32_t>(gid), bverify::kDomainVerifyResidual);
                        if (pos_lo) {
                            const double s_l = lr_lo + g;
                            if (sc.best_lb_id < 0 || s_l > sc.best_lb_score ||
                                (s_l == sc.best_lb_score && gid < sc.best_lb_id)) {
                                sc.best_lb_score = s_l;
                                sc.best_lb_id = gid;
                            }
                        }
                        const double s_h = lr_hi + g;
                        update_top2_ub(s_h, gid, sc.ub1_score, sc.ub1_id, sc.ub2_score, sc.ub2_id);
                    }
                    sc.res_mass_lo = s_acc_lo;
                    sc.res_mass_hi = s_acc_hi;
                }
                sc_arr[r] = sc;
            }

            merged_cands[j] = merge_interval_cand_shards(sc_arr, W);
            S_lo[j] = merged_cands[j].S_lo;
            S_hi[j] = merged_cands[j].S_hi;
        }

        // 5. Stage 2f: Exact Monotonic Certification!
        if (mode == bverify::SpecVerifyMode::Token) {
            certify_token_verify_from_u(log_p_x_lo, log_p_x_hi, log_q_x, merged_cands, K, u_acc, dec);
        } else {
            certify_block_verify_from_u(w_lo, w_hi, log_w_lo, log_w_hi, S_lo, S_hi, merged_cands, K, u_acc, dec);
        }
    }

    diag.pass1_certified   = dec.certified;
    diag.bonus_only_uncert = dec.bonus_only_uncert;
    diag.gumbel_uncert     = dec.gumbel_uncert;
    diag.uncert_depth      = dec.uncert_depth;

    if (dec.certified) {
        diag.accepted_drafts = dec.accepted_count;
        diag.final_token     = dec.emitted_token;
        return diag;
    }

    // 6. Stage 3: Guaranteed Fail-Closed Exact BF16 Fallback (0 / N bit diffs!)
    if (dec.bonus_only_uncert) {
        // Depth tau == K is 0-ULP proven; ONLY row K needs exact BF16 GEMV!
        std::vector<float> exact_row_k(static_cast<size_t>(V_total), 0.0f);
        const uint16_t* xk = x_bf16 + static_cast<size_t>(K) * static_cast<size_t>(H);
        for (int32_t v = 0; v < V_total; ++v) {
            exact_row_k[static_cast<size_t>(v)] = host_exact_bf16_dot(
                xk, head_bf16_full + static_cast<size_t>(v) * static_cast<size_t>(H), H);
        }
        bverify::ShardResidualCand sh_b[ds41::kMaxWorldSize]{};
        for (int r = 0; r < W; ++r) {
            const int32_t vl = shards[static_cast<size_t>(r)].layout.V_local;
            const int32_t voff = shard_off[static_cast<size_t>(r)];
            sh_b[r] = bverify::compute_shard_bonus_cpu(
                exact_row_k.data() + voff, vl, voff, inv_tp,
                step_seed, base_pos + static_cast<uint64_t>(K));
        }
        int32_t best_tok = -1;
        bverify::merge_residual_shards(sh_b, W, nullptr, &best_tok, nullptr);
        diag.accepted_drafts = K;
        diag.final_token     = best_tok;
        return diag;
    }

    // General fail-closed exact BF16 fallback for uncertified slot
    std::vector<float> exact_logits(static_cast<size_t>(M) * static_cast<size_t>(V_total), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
        const uint16_t* xm = x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(H);
        for (int32_t v = 0; v < V_total; ++v) {
            exact_logits[static_cast<size_t>(m) * static_cast<size_t>(V_total) + static_cast<size_t>(v)] =
                host_exact_bf16_dot(xm, head_bf16_full + static_cast<size_t>(v) * static_cast<size_t>(H), H);
        }
    }
    if (sam_specs != nullptr) {
        const bverify::CpuVerifyResult ref = stoch_sam::verify_sam_block_distributed_cpu(
            mode, exact_logits.data(), draft_logits, draft_tokens, sam_specs,
            K, V_total, W, temp_p, temp_q, step_seed, base_pos);
        diag.accepted_drafts = ref.accepted_drafts;
        diag.final_token     = ref.final_token;
    } else {
        const bverify::CpuVerifyResult ref = bverify::verify_block_distributed_cpu(
            mode, exact_logits.data(), draft_logits, draft_tokens,
            K, V_total, W, temp_p, temp_q, step_seed, base_pos);
        diag.accepted_drafts = ref.accepted_drafts;
        diag.final_token     = ref.final_token;
    }
    return diag;
}

} // namespace pb_cert
} // namespace ds41
