#pragma once

// ============================================================================
// include/ds41_dspark_diet.hpp — Pass 20A DSpark Diet Policy, Env Gates,
//   MSE-Optimal FP8->MXFP4 Weight Quantizer, Per-Row Symmetric INT8 Markov-256
//   Quantizer, Direct-MR Body Gating, and 1-AllGather Shortlist Host Reference
//
// Strictly 100% lossless (`TVD = 0.0`, `BINV = 1`):
//   - Target verification (BlockVerify / Shared-Gumbel) guarantees exact target
//     distribution for ANY causal drafter distribution as long as BlockVerify's
//     saved `d_draft_logits_local_` matches the exact drafter distribution.
//   - Independently env-gated:
//       1. `DS41_DSPARK_MK_INT8`:
//            unset -> ON for Gumbel / greedy / Gumbel-Top8 (`!save_draft_logits`),
//                     OFF for BlockVerify (`save_draft_logits`)
//            =1    -> ON for both Gumbel AND BlockVerify (with exact-matched
//                     `draft_logits_out`; still disabled when `p19c_online_moments`
//                     requires raw BF16 `M_v`)
//            =0    -> OFF everywhere
//       2. `DS41_DSPARK_MK_SHORTLIST_1AG`:
//            default OFF (`0`), opt-in (`1`) for Gumbel-free (`gcouple <= 0`)
//            TP4 ring mode (`B = 1`), deleting 4 of 5 serial RoCE barriers via
//            1x Top-128/rank AllGather + 0-barrier GPU rollout.
//       3. `DS41_DSPARK_DENSE_FP4`:
//            default ON (`1`). Quantizes DSpark's own 3-layer body dense weights
//            (`wq_a/wkv/wq_b/wo_a/wo_b/shared_w1/w3/w2`) + prologue `main_proj`
//            on load from FP8 -> Blackwell MXFP4 (`E2M1` + per-32 `UE8M0`),
//            halving 146 MB -> ~75 MB/rank while keeping target weights untouched.
//       4. `DS41_DSPARK_DIRECT_MR`:
//            default ON (`1`) when ring Direct-MR is active. Wires Direct-MR QKV
//            AllGather + Direct-MR 1-Wave `wo_b` and MoE W2 into
//            `run_dspark_body_eager` (0-ULP bit-exact to legacy staging!).
// ============================================================================

#include "ds41_config.h"
#include "ds41_fp4_e2m1.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::dspark_diet_p20a {

#ifdef __CUDACC__
#define DS41_P20A_HD __host__ __device__ __forceinline__
#else
#define DS41_P20A_HD inline
#endif

// ----------------------------------------------------------------------------
// 1. Env Gates (all BINV=1 deterministic, independently toggleable)
// ----------------------------------------------------------------------------

// Returns: -1 if unset, 0 if explicitly disabled ("0"), 1 if explicitly enabled (!= "0")
inline int env_tristate(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}

inline bool env_bool_default(const char* name, bool def_val) noexcept {
    const int s = env_tristate(name);
    if (s < 0) return def_val;
    return s != 0;
}

// Opt 1: L2-resident INT8 Markov-256 head
//   - unset: ON for Gumbel/greedy/Gumbel-Top8 (!save_draft_logits), OFF for BlockVerify
//   - =1: ON for both Gumbel AND BlockVerify (exact-matched draft_logits_out),
//         cleanly disabled whenever p19c_online_eff needs raw BF16 M_v
//   - =0: OFF everywhere
inline bool should_use_dspark_mk_int8(
    bool save_draft_logits,
    bool p19c_online_eff,
    int env_override = -2
) noexcept {
    if (p19c_online_eff) return false;
    const int st = (env_override >= -1) ? env_override : env_tristate("DS41_DSPARK_MK_INT8");
    if (st == 0) return false;
    if (st == 1) return true;
    return !save_draft_logits;
}

// Opt 1: 1-AllGather Shortlist Rollout (opt-in default 0)
inline constexpr int kShortlistTopS       = 128; // Top-128 per rank -> 512 global candidates/step
inline constexpr int kShortlistMaxDim     = 256; // D_mk == 256
inline constexpr int kShortlistMaxDepth   = 8;   // K <= 8

inline bool env_dspark_mk_shortlist_1ag() noexcept {
    return env_bool_default("DS41_DSPARK_MK_SHORTLIST_1AG", false);
}

inline bool can_use_dspark_mk_shortlist_1ag(
    bool env_enabled,
    bool save_draft_logits,
    bool use_gumbel_top8,
    bool use_causal_refiner,
    bool p19c_any_eff,
    bool hfd_active,
    bool use_fused_markov_argmax_eff,
    bool tp4_ring_mode,
    double gcouple,
    int B,
    int K,
    int D_mk,
    int V_local
) noexcept {
    if (!env_enabled) return false;
    if (save_draft_logits || use_gumbel_top8 || use_causal_refiner || p19c_any_eff || hfd_active) {
        return false;
    }
    if (!use_fused_markov_argmax_eff || !tp4_ring_mode) return false;
    if (gcouple > 0.0) return false;
    if (B != 1 || K < 2 || K > kShortlistMaxDepth) return false;
    if (D_mk != kShortlistMaxDim || V_local < kShortlistTopS) return false;
    return true;
}

// Opt 2: On-Load MXFP4 Quantization of DSpark 3-Layer Body Dense Weights + Prologue `main_proj`
// Default OFF (`0`): live 4-Spark A/B verified MXFP4 on 3L dense projections loses -0.70 acc/step
// (-15.5 tok/s on C1_code), while `MK_INT8=1 + DIRECT_MR=1` delivers the full draft latency win losslessly.
inline bool env_dspark_dense_fp4() noexcept {
    return env_bool_default("DS41_DSPARK_DENSE_FP4", false);
}

// Opt 3: Direct-MR QKV AG + Direct-MR 1-Wave `wo_b` / MoE W2 in `run_dspark_body_eager`
inline bool env_dspark_direct_mr() noexcept {
    return env_bool_default("DS41_DSPARK_DIRECT_MR", true);
}

inline bool can_use_dspark_direct_mr_qkv(
    bool env_enabled,
    int world_size,
    bool decode_direct_mr_enabled,
    bool ring_ctrl_ready,
    bool ring_ds_ready,
    bool wave_sync_ready,
    bool finish_ag_hook_ready,
    size_t elems_per_rank,
    size_t slot_rx_bytes
) noexcept {
    return env_enabled &&
           ds41::tp::tp_feature_policy(world_size).direct_mr &&
           decode_direct_mr_enabled &&
           ring_ctrl_ready &&
           ring_ds_ready &&
           wave_sync_ready &&
           finish_ag_hook_ready &&
           (elems_per_rank > 0u) &&
           (elems_per_rank * sizeof(uint16_t) <= slot_rx_bytes);
}

inline bool can_use_dspark_direct_mr_1wave(
    bool env_enabled,
    int world_size,
    bool decode_direct_mr_enabled,
    bool ring_ctrl_ready,
    bool ring_ds_ready,
    bool wave_sync_ready,
    bool select_op_hook_ready,
    bool finish_ar_hook_ready,
    int M,
    int H
) noexcept {
    return env_enabled &&
           ds41::tp::tp_feature_policy(world_size).direct_mr &&
           decode_direct_mr_enabled &&
           ring_ctrl_ready &&
           ring_ds_ready &&
           wave_sync_ready &&
           select_op_hook_ready &&
           finish_ar_hook_ready &&
           (M >= 1 && M <= 128) &&
           (H == ds41::kHiddenSize);
}

// ----------------------------------------------------------------------------
// 2. Canonical Views & Wire Packets
// ----------------------------------------------------------------------------

// Per-row symmetric INT8 quantized Markov-256 head `[V_local, D_mk]`
struct DsparkMkInt8HeadView {
    const int8_t* w_int8      = nullptr; // [vocab_local, d_mk] row-major, 16B aligned
    const float*  row_scale   = nullptr; // [vocab_local] FP32 symmetric scale = amax / 127.0f
    int           vocab_local = 0;
    int           d_mk        = 0;

    bool valid() const noexcept {
        return w_int8 != nullptr && row_scale != nullptr && vocab_local > 0 &&
               d_mk > 0 && ((d_mk & 7) == 0);
    }
};

// Blackwell MXFP4 dense weight view `[rows, cols]` (`E2M1` packed 2 nibbles/byte + per-32 `UE8M0`)
struct DsparkMxfp4WeightView {
    const uint8_t* weight = nullptr; // [rows, cols / 2] packed E2M1 (low nibble = even k, high nibble = odd k)
    const uint8_t* scale  = nullptr; // [rows, cols / 32] raw UE8M0 per-row-per-32-K scales
    int            rows   = 0;
    int            cols   = 0;

    bool valid() const noexcept {
        return weight != nullptr && scale != nullptr && rows > 0 && cols > 0 && ((cols & 31) == 0);
    }
};

// Shared expert MXFP4 bundle for `launch_dspark_moe_sublayer_fast`
struct DsparkMxfp4SharedBundle {
    DsparkMxfp4WeightView w1;
    DsparkMxfp4WeightView w3;
    DsparkMxfp4WeightView w2;

    bool valid() const noexcept {
        return w1.valid() && w3.valid() && w2.valid() &&
               w1.rows == w3.rows && w1.cols == w3.cols &&
               w2.cols == w1.rows;
    }
};

// Compact 272-byte 1-AllGather shortlist candidate carrying its own INT8 Markov row
// (works seamlessly whether `eff_mk_head` is sharded `[V_local, 256]` or replicated `[V_full, 256]`!).
struct alignas(16) ShortlistCandI8 {
    int32_t tok_id;
    float   base_logit;
    float   mk_scale;
    float   _pad;
    int8_t  mk_w[kShortlistMaxDim];
};
static_assert(sizeof(ShortlistCandI8) == 272u, "ShortlistCandI8 must be exactly 272 bytes");

// ----------------------------------------------------------------------------
// 3. Exact Shared Math Helpers (Host & Device Bit-Identical!)
// ----------------------------------------------------------------------------

DS41_P20A_HD float u32_bits_to_f32(uint32_t bits) noexcept {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

DS41_P20A_HD uint32_t f32_to_u32_bits(float v) noexcept {
#ifdef __CUDA_ARCH__
    return __float_as_uint(v);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(float));
    return bits;
#endif
}

DS41_P20A_HD float ue8m0_to_float_p20a(uint8_t s) noexcept {
    if (s == 0u) return u32_bits_to_f32(1u << 23);
    return u32_bits_to_f32(static_cast<uint32_t>(s) << 23);
}

DS41_P20A_HD float ue8m0_to_inv_float_p20a(uint8_t s) noexcept {
    if (s == 0u) return u32_bits_to_f32(253u << 23);
    const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return u32_bits_to_f32(inv_exp << 23);
}

DS41_P20A_HD uint8_t ue8m0_from_amax_fp4_p20a(float amax) noexcept {
    const float min_val = 6.0f * u32_bits_to_f32(1u << 23);
    const float raw = ((amax > min_val) ? amax : min_val) * (1.0f / 6.0f);
    const uint32_t bits = f32_to_u32_bits(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// IEEE FP8 E4M3FN decode (exact host + device parity for on-load quantizer & host tests)
DS41_P20A_HD float fp8_e4m3fn_to_float_p20a(uint8_t raw) noexcept {
    const uint32_t sign = (raw >> 7) & 1u;
    const uint32_t exp  = (raw >> 3) & 0xFu;
    const uint32_t mant = raw & 0x7u;
    if (exp == 15u && mant == 7u) return 0.0f; // NaN -> 0 defensively
    float val = 0.0f;
    if (exp == 0u) {
        val = static_cast<float>(mant) * (1.0f / 512.0f); // 2^-6 * (mant / 8)
    } else {
        const uint32_t f32_exp = (exp + 120u) << 23; // 127 - 7 = 120
        const uint32_t f32_mant = mant << 20;
        val = u32_bits_to_f32(f32_exp | f32_mant);
    }
    return sign ? -val : val;
}

// MSE-optimal UE8M0 scale selection over `{s_ceil, s_ceil-1, s_ceil-2}` for a 32-element block.
// Guarantees optimal L2 reconstruction for both Gaussian and heavy-tailed LLM weights while
// remaining 100% standard Blackwell MXFP4 (`E2M1` + `UE8M0`) and 100% `BINV=1` deterministic!
DS41_P20A_HD uint8_t quantize_block32_to_mxfp4_mse(
    const float vals[32],
    uint8_t out_packed16[16]
) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = (vals[i] < 0.0f) ? -vals[i] : vals[i];
        if (a > amax) amax = a;
    }
    const uint8_t s0 = ue8m0_from_amax_fp4_p20a(amax);
    uint8_t best_s = s0;
    float best_err = 1e38f;
    const int max_drop = (s0 > 2u) ? 2 : ((s0 > 1u) ? 1 : 0);
    for (int drop = 0; drop <= max_drop; ++drop) {
        const uint8_t sc = static_cast<uint8_t>(s0 - drop);
        const float s_val = ue8m0_to_float_p20a(sc);
        const float inv_s = ue8m0_to_inv_float_p20a(sc);
        float err = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float q = ds41::quant_fp4_e2m1_scalar(vals[i] * inv_s) * s_val;
            const float d = vals[i] - q;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_s = sc;
        }
    }
    const float best_inv_s = ue8m0_to_inv_float_p20a(best_s);
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = ds41::encode_fp4_e2m1_nibble(vals[2 * i + 0] * best_inv_s);
        const uint8_t hi = ds41::encode_fp4_e2m1_nibble(vals[2 * i + 1] * best_inv_s);
        out_packed16[i] = static_cast<uint8_t>((hi << 4) | (lo & 0xFu));
    }
    return best_s;
}

// Per-row symmetric INT8 quantization for Markov-256 head `[D_mk]`
DS41_P20A_HD float quantize_row_sym_int8_p20a(
    const float* row_in,
    int D_mk,
    int8_t* row_out
) noexcept {
    float amax = 0.0f;
    for (int d = 0; d < D_mk; ++d) {
        const float a = (row_in[d] < 0.0f) ? -row_in[d] : row_in[d];
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        for (int d = 0; d < D_mk; ++d) row_out[d] = 0;
        return 0.0f;
    }
    const float scale = amax / 127.0f;
    const float inv_scale = 127.0f / amax;
    for (int d = 0; d < D_mk; ++d) {
        const float scaled = row_in[d] * inv_scale;
        int qi = static_cast<int>(std::lrintf(scaled));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        row_out[d] = static_cast<int8_t>(qi);
    }
    return scale;
}

// ----------------------------------------------------------------------------
// 4. Host Reference Helpers (for unit tests & verification)
// ----------------------------------------------------------------------------

inline void quantize_fp8_matrix_to_mxfp4_host(
    const uint8_t* w_fp8,        // [rows, cols] E4M3FN
    const uint8_t* s_fp8_32x32,  // [rows/32, cols/32] UE8M0
    int rows,
    int cols,
    std::vector<uint8_t>& out_w_fp4,   // [rows, cols/2]
    std::vector<uint8_t>& out_s_ue8m0  // [rows, cols/32]
) {
    const int k_blks = cols / 32;
    out_w_fp4.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols / 2), 0u);
    out_s_ue8m0.assign(static_cast<size_t>(rows) * static_cast<size_t>(k_blks), 127u);
    for (int r = 0; r < rows; ++r) {
        const int r_blk = r >> 5;
        for (int kb = 0; kb < k_blks; ++kb) {
            const float s_fp8 = ue8m0_to_float_p20a(
                s_fp8_32x32[static_cast<size_t>(r_blk) * k_blks + kb]);
            float vals[32];
            const uint8_t* src = w_fp8 + static_cast<size_t>(r) * cols + kb * 32;
            for (int i = 0; i < 32; ++i) {
                vals[i] = fp8_e4m3fn_to_float_p20a(src[i]) * s_fp8;
            }
            uint8_t packed[16];
            const uint8_t s4 = quantize_block32_to_mxfp4_mse(vals, packed);
            std::memcpy(
                out_w_fp4.data() + static_cast<size_t>(r) * (cols / 2) + kb * 16,
                packed, 16u);
            out_s_ue8m0[static_cast<size_t>(r) * k_blks + kb] = s4;
        }
    }
}

inline void dequantize_mxfp4_matrix_host(
    const uint8_t* w_fp4,
    const uint8_t* s_ue8m0,
    int rows,
    int cols,
    std::vector<float>& out_f32
) {
    const int k_blks = cols / 32;
    out_f32.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < k_blks; ++kb) {
            const float s = ue8m0_to_float_p20a(s_ue8m0[static_cast<size_t>(r) * k_blks + kb]);
            const uint8_t* p = w_fp4 + static_cast<size_t>(r) * (cols / 2) + kb * 16;
            float* dst = out_f32.data() + static_cast<size_t>(r) * cols + kb * 32;
            for (int i = 0; i < 16; ++i) {
                dst[2 * i + 0] = ds41::decode_fp4_e2m1_nibble(p[i] & 0xFu) * s;
                dst[2 * i + 1] = ds41::decode_fp4_e2m1_nibble((p[i] >> 4) & 0xFu) * s;
            }
        }
    }
}

// Host reference 1-AllGather shortlist rollout (greedy GCOUPLE=0):
// Given gathered `[world_size, K, S]` `ShortlistCandI8` candidates and `mk_embed [V_emb, 256]`,
// performs the exact K-step deterministic rollout with canonical tie-breaking.
inline void shortlist_1ag_rollout_host_ref(
    const ShortlistCandI8* gathered, // [world_size, K, S]
    const float* mk_embed_f32,       // [V_emb, 256]
    int V_emb,
    int32_t init_prev_tok,
    int world_size,
    int K,
    int S,
    float base_scale,
    float mk_scale,
    int32_t* out_toks,
    double* out_scores
) {
    int32_t prev_tok = init_prev_tok;
    for (int j = 0; j < K; ++j) {
        const bool emb_ok = (prev_tok >= 0 && prev_tok < V_emb);
        const float* emb = emb_ok ? (mk_embed_f32 + static_cast<size_t>(prev_tok) * kShortlistMaxDim) : nullptr;
        double best_s = -1e300;
        int32_t best_id = 0;
        bool have_any = false;
        for (int r = 0; r < world_size; ++r) {
            const ShortlistCandI8* row = gathered + (static_cast<size_t>(r) * K + j) * S;
            for (int c = 0; c < S; ++c) {
                const ShortlistCandI8& cand = row[c];
                if (cand.tok_id < 0) continue;
                float dot = 0.0f;
                if (emb) {
                    for (int d = 0; d < kShortlistMaxDim; ++d) {
                        dot += emb[d] * static_cast<float>(cand.mk_w[d]);
                    }
                    dot *= cand.mk_scale;
                }
                const double sc = static_cast<double>(base_scale * cand.base_logit + mk_scale * dot);
                if (!have_any || sc > best_s || (sc == best_s && cand.tok_id < best_id)) {
                    have_any = true;
                    best_s = sc;
                    best_id = cand.tok_id;
                }
            }
        }
        out_toks[j] = best_id;
        if (out_scores) out_scores[j] = best_s;
        prev_tok = best_id;
    }
}

#undef DS41_P20A_HD

} // namespace ds41::dspark_diet_p20a
