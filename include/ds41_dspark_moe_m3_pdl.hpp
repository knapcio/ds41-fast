#pragma once

// ============================================================================
// include/ds41_dspark_moe_m3_pdl.hpp — Opt-In DSpark M3 Dual-PDL MoE Policy,
//   Strict Env Gating, Complete Dispatch Guards, and Pure Index/Offset Math
//
// Controls `DS41_DSPARK_MOE_M3_PDL=0|1` (default 0 -> 100% v0.8.0 parity):
//   1-stream Dual-PDL DSpark MoE chain for M <= 8, I_rank == I_shared == 576 (four ranks),
//   768 (three ranks), 1152 (two) or 2304 (one). The constants below are those of 576, the 768 ones come from
//   moe_w2::Geom<768>:
//     dspark_router_warp_pdl -> dspark_router_topk3_csr_pdl ->
//     dspark_moe_w1w3_fused_pdl (shared + routed) ->
//     dspark_moe_w2_compact_pdl (FP32 SMEM fold + optional Direct-MR 1-Wave)
//
// Zero CUDA-only dependencies so host unit tests can include this header
// directly without nvcc.
// ============================================================================

#include "ds41_config.h"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_pack.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::dspark_moe_m3 {

#ifdef __CUDACC__
#define DS41_M3_HD __host__ __device__ __forceinline__
#else
#define DS41_M3_HD inline
#endif

inline constexpr int kDsparkM3MaxM          = 8;
inline constexpr int kDsparkM3ExtMaxM       = 16; // specialized M_TILE=16 opt-in path (3 CTAs/SM, 0 change to M<=8)
inline constexpr int kDsparkM3Hidden        = ds41::kHiddenSize; // 5120
inline constexpr int kDsparkM3InterDim      = 576;
inline constexpr int kDsparkM3NBlocks       = kDsparkM3InterDim / 32; // 18
inline constexpr int kDsparkM3KBlocksHidden = kDsparkM3Hidden / 32;   // 160
inline constexpr int kDsparkM3MaxExperts    = ds41::kDsparkRoutedExperts; // 128
inline constexpr int kDsparkM3TopK          = ds41::kDsparkTopK;          // 3
inline constexpr int kDsparkM3CompactW2Ctas = kDsparkM3Hidden / 32;       // 160
inline constexpr int kDsparkM3BurstU4       = 32 * kDsparkM3NBlocks;      // 576

// Direct-MR 1-Wave op codes supported by Compact W2 (matching GpuDirectRingOp):
//   1u = ALLREDUCE_F32_1HOP, 3u = RS_F32_AG_BF16_2ROUND.
inline constexpr uint32_t kRingOpAllreduceF32_1Hop   = 1u;
inline constexpr uint32_t kRingOpRsF32AgBf16_2Round  = 3u;

// StartupAgreement control-flag bits folded when DS41_DSPARK_MOE_M3_PDL=1.
enum DsparkM3ControlFlags : uint32_t {
    kCtrlNone                 = 0u,
    kCtrlPdlEnabled           = 1u << 0, // DS41_DECODE_PDL
    kCtrlMtp2DemandPrune      = 1u << 1, // DS41_DSPARK_MTP2_DEMAND_PRUNE
    kCtrlDsparkDirectMrEnv    = 1u << 2, // DS41_DSPARK_DIRECT_MR
    kCtrlDsparkDenseFp4Env    = 1u << 3, // DS41_DSPARK_DENSE_FP4 requested
    kCtrlDsparkDenseFp4Ready  = 1u << 4, // dspark_dense_fp4_ready_ effective
    kCtrlDsparkBodyOpt        = 1u << 5, // DS41_DSPARK_BODY_OPT
    kCtrlDecodeDirectMrActive = 1u << 6, // comm_.decode_direct_mr_enabled && decode_moe_lpt::decode_direct_mr_enabled()
    kCtrlFastP17f             = 1u << 7, // DS41_DSPARK_FAST_P17F
    kCtrlC16BlkShift          = 8u,      // DS41_DSPARK_C16_BLK encoded in bits [9:8] (0, 2, or 3)
    kCtrlC16BlkMask           = 3u << 8,
    kCtrlTcDecodeGemv         = 1u << 10, // DS41_TC_DECODE_GEMV (affects legacy BF16 router arithmetic)
    kCtrlPrefillAttnOpt       = 1u << 11, // DS41_PREFILL_ATTN_OPT (affects legacy BF16 router M>=33)
    kCtrlBatchInvariantExact  = 1u << 12, // DS41_BATCH_INVARIANT_EXACT > 0
    kCtrlDecodeFused          = 1u << 13, // DS41_DECODE_FUSED (affects DSpark QKV/wo Direct-MR eligibility)
    kCtrlAllowM16             = 1u << 14, // Opt-in M_TILE=16 extension (DS41_CONC_UNIFY=1 / DS41_DSPARK_MOE_M3_MAX_M=16)
};

// Shared production builder for StartupAgreement control flags (used by both
// Ds41Tp4Runtime and host unit tests so every control bit is tested directly).
inline constexpr uint32_t pack_dspark_m3_control_flags(
    bool pdl_enabled,
    bool mtp2_demand_prune,
    bool dspark_direct_mr_env,
    bool dspark_dense_fp4_env,
    bool dspark_dense_fp4_ready,
    bool dspark_body_opt,
    bool decode_direct_mr_active,
    bool fast_p17f,
    int  c16_blk,
    bool tc_decode_gemv,
    bool prefill_attn_opt,
    bool batch_invariant_exact,
    bool decode_fused = true,
    bool allow_m16 = false
) noexcept {
    uint32_t f = kCtrlNone;
    if (pdl_enabled)             f |= kCtrlPdlEnabled;
    if (mtp2_demand_prune)       f |= kCtrlMtp2DemandPrune;
    if (dspark_direct_mr_env)    f |= kCtrlDsparkDirectMrEnv;
    if (dspark_dense_fp4_env)    f |= kCtrlDsparkDenseFp4Env;
    if (dspark_dense_fp4_ready)  f |= kCtrlDsparkDenseFp4Ready;
    if (dspark_body_opt)         f |= kCtrlDsparkBodyOpt;
    if (decode_direct_mr_active) f |= kCtrlDecodeDirectMrActive;
    if (fast_p17f)               f |= kCtrlFastP17f;
    const uint32_t c16_enc = (c16_blk == 2 || c16_blk == 3)
        ? static_cast<uint32_t>(c16_blk) : 0u;
    f |= (c16_enc << kCtrlC16BlkShift);
    if (tc_decode_gemv)          f |= kCtrlTcDecodeGemv;
    if (prefill_attn_opt)        f |= kCtrlPrefillAttnOpt;
    if (batch_invariant_exact)   f |= kCtrlBatchInvariantExact;
    if (decode_fused)            f |= kCtrlDecodeFused;
    if (allow_m16)               f |= kCtrlAllowM16;
    return f;
}

// Per-layer geometry & fallback-path summary folded into StartupAgreement when
// DS41_DSPARK_MOE_M3_PDL=1 (covers both M3-active and stock/legacy fallback
// parity using full-width 32-bit dimensions with zero truncation).
struct DsparkM3LayerGeom {
    uint32_t num_experts         = 0u;
    uint32_t gate_rows           = 0u;
    uint32_t routed_inter_rank   = 0u;
    uint32_t shared_inter_dim    = 0u;
    uint32_t gate_weight_dtype   = 0u;
    uint32_t gate_bias_dtype     = 0u;
    uint8_t  shared_replicated   = 0u;
    uint8_t  stock_fast_eligible = 0u;
    uint8_t  m3_eligible         = 0u;
    uint8_t  has_hybrid_scales   = 0u;
};

// Deterministic per-layer geometry digest folded into StartupAgreement when
// DS41_DSPARK_MOE_M3_PDL=1. Covers bound layer count, eligibility bitmask, and
// every layer's full-width expert count, gate dimensions/dtypes, routed/shared
// intermediate dimensions, shared ownership, hybrid-scale status, and stock-fast eligibility.
inline uint64_t dspark_m3_layer_geometry_digest(
    uint32_t bound_layer_count,
    uint32_t eligible_layer_mask,
    const DsparkM3LayerGeom* layers
) noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime  = 1099511628211ULL;
    auto mix_u64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (int b = 0; b < 8; ++b) {
            h ^= (v >> (b * 8)) & 0xFFULL;
            h *= kFnvPrime;
        }
        return h;
    };
    uint64_t h = kFnvOffset;
    h = mix_u64(h, 0x44534D3347454F34ULL); // "DSM3GEO4"
    h = mix_u64(h, (static_cast<uint64_t>(bound_layer_count) << 32) |
                   static_cast<uint64_t>(eligible_layer_mask));
    for (uint32_t i = 0; i < bound_layer_count; ++i) {
        const DsparkM3LayerGeom g = layers ? layers[i] : DsparkM3LayerGeom{};
        const uint64_t w0 = (static_cast<uint64_t>(g.num_experts) << 32) |
                            static_cast<uint64_t>(g.gate_rows);
        const uint64_t w1 = (static_cast<uint64_t>(g.routed_inter_rank) << 32) |
                            static_cast<uint64_t>(g.shared_inter_dim);
        const uint64_t w2 = (static_cast<uint64_t>(g.gate_weight_dtype) << 32) |
                            static_cast<uint64_t>(g.gate_bias_dtype);
        const uint64_t w3 = (static_cast<uint64_t>(i) << 32) |
                            (static_cast<uint64_t>(g.shared_replicated) << 24) |
                            (static_cast<uint64_t>(g.stock_fast_eligible) << 16) |
                            (static_cast<uint64_t>(g.m3_eligible) << 8) |
                            static_cast<uint64_t>(g.has_hybrid_scales);
        h = mix_u64(h, w0);
        h = mix_u64(h, w1);
        h = mix_u64(h, w2);
        h = mix_u64(h, w3);
    }
    return h;
}

inline constexpr bool kDefaultDsparkMoeM3Pdl = true;

// Standard boolean kill-switch parser (`DS41_DSPARK_MOE_M3_PDL=0|1`, unset = default).
inline constexpr bool parse_dspark_moe_m3_pdl_env(
    const char* v, bool default_val = kDefaultDsparkMoeM3Pdl
) noexcept {
    return ds41::parse_bool_with_default(v, default_val);
}

inline bool env_dspark_moe_m3_pdl() noexcept {
    return parse_dspark_moe_m3_pdl_env(std::getenv("DS41_DSPARK_MOE_M3_PDL"));
}

// Expert widths of the M3 chain: those of the fast draft body except 512.
inline constexpr bool m3_width(int inter_rank) noexcept {
    return ds41::moe_w2::dspark_width(inter_rank) && inter_rank != 512;
}

// DS41_TP1_DSPARK_FAST_MOE=0|1, one node only: may the drafter leave the older MoE path of about ten kernels at
// expert width 2304? Both write the same bytes. The other widths do not read the switch.
inline constexpr bool kDefaultTp1DsparkFastMoe = false;
inline bool env_tp1_dspark_fast_moe() noexcept {
    return ds41::parse_bool_with_default(std::getenv("DS41_TP1_DSPARK_FAST_MOE"), kDefaultTp1DsparkFastMoe);
}
inline constexpr bool dspark_fast_moe_allowed(int inter_rank, bool tp1_on) noexcept {
    return ds41::moe_w2::dspark_width(inter_rank) && (tp1_on || inter_rank != ds41::moe_w2::kTp1InterPerRank);
}

inline constexpr bool dmr_op_supported_for_m3(uint32_t op) noexcept {
    return (op == kRingOpAllreduceF32_1Hop) || (op == kRingOpRsF32AgBf16_2Round);
}

inline constexpr bool gate_bias_dtype_supported(uint32_t dtype) noexcept {
    return (dtype == ds41::pack::DTYPE_F32) || (dtype == ds41::pack::DTYPE_BF16);
}

// Structural bind-time gate weight validator (enforced before EITHER stock OR M3):
// accepts BF16 (16B-aligned for stock M>16 cp.async & legacy TC router) or legacy F32
// (4B natural alignment), requiring exact 2D [E_mtp, H] and exact byte count.
inline bool gate_weight_structurally_valid(
    const void* data, uint32_t dtype, uint32_t ndim, int rows, int cols, uint64_t nbytes,
    int E_mtp, int H
) noexcept {
    if (data == nullptr || E_mtp <= 0 || H <= 0) return false;
    const bool dt_ok = (dtype == ds41::pack::DTYPE_BF16) || (dtype == ds41::pack::DTYPE_F32);
    if (!dt_ok) return false;
    if (ndim != 2u || rows != E_mtp || cols != H) return false;
    const uintptr_t align_mask = (dtype == ds41::pack::DTYPE_BF16) ? 15u : 3u;
    if ((reinterpret_cast<uintptr_t>(data) & align_mask) != 0u) return false;
    const size_t elem_bytes = (dtype == ds41::pack::DTYPE_F32) ? sizeof(float) : sizeof(uint16_t);
    const uint64_t expected = static_cast<uint64_t>(E_mtp) * static_cast<uint64_t>(H) * static_cast<uint64_t>(elem_bytes);
    return nbytes == expected;
}

// Complete M3 gate weight validator: exact 2D BF16 [E_mtp, H], exact byte count, 4B aligned for uint32_t loads.
inline bool gate_weight_tensor_valid(
    const void* data, uint32_t dtype, uint32_t ndim, int rows, int cols, uint64_t nbytes,
    int E_mtp, int H
) noexcept {
    if (dtype != ds41::pack::DTYPE_BF16) return false;
    return gate_weight_structurally_valid(data, dtype, ndim, rows, cols, nbytes, E_mtp, H);
}

// Complete gate bias validator: exact 1D [E_mtp] (or 2D [E_mtp, 1]), F32 or BF16,
// exact byte count, and natural alignment for typed scalar loads.
inline bool gate_bias_tensor_valid(
    const void* data, uint32_t dtype, uint32_t ndim, int rows, int cols, uint64_t nbytes,
    int E_mtp
) noexcept {
    if (data == nullptr || E_mtp <= 0) return false;
    if (!gate_bias_dtype_supported(dtype)) return false;
    const bool shape_valid = (ndim == 1u && rows == E_mtp && cols == 1) ||
                             (ndim == 2u && rows == E_mtp && cols == 1);
    if (!shape_valid) return false;
    const size_t elem_bytes = (dtype == ds41::pack::DTYPE_F32) ? sizeof(float) : sizeof(uint16_t);
    if ((reinterpret_cast<uintptr_t>(data) & (elem_bytes - 1u)) != 0u) return false;
    const uint64_t expected = static_cast<uint64_t>(E_mtp) * static_cast<uint64_t>(elem_bytes);
    return nbytes == expected;
}

// Structural bind-time validator for 32x32 blockwise MXFP8 weight + scale
// (enforced before reaching EITHER M3 OR stock DSpark shared kernels; both
// issue 16-byte cp.async / uint4 loads on weights while allowing bytewise scales).
inline bool shared_fp8_block32_structurally_valid(
    const void* weight_ptr, uint32_t w_dtype, uint32_t w_ndim, int w_rows, int w_cols, uint64_t w_nbytes,
    const void* scale_ptr, uint32_t s_dtype, uint32_t s_ndim, int s_rows, int s_cols, uint64_t s_decoded_nbytes
) noexcept {
    if (weight_ptr == nullptr || scale_ptr == nullptr) return false;
    if (w_dtype != ds41::pack::DTYPE_F8_E4M3 || w_ndim != 2u) return false;
    if (w_rows <= 0 || w_cols <= 0 || (w_rows & 31) != 0 || (w_cols & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weight_ptr) & 15u) != 0u) return false;
    const uint64_t exp_w_bytes = static_cast<uint64_t>(w_rows) * static_cast<uint64_t>(w_cols);
    if (w_nbytes != exp_w_bytes) return false;

    const bool s_dtype_ok = (s_dtype == ds41::pack::DTYPE_F8_E8M0) ||
                            (s_dtype == ds41::pack::DTYPE_SCALE_HYB);
    if (!s_dtype_ok || s_ndim != 2u) return false;
    const int exp_sr = w_rows / 32;
    const int exp_sc = w_cols / 32;
    if (s_rows != exp_sr || s_cols != exp_sc) return false;
    const uint64_t exp_s_bytes = static_cast<uint64_t>(exp_sr) * static_cast<uint64_t>(exp_sc);
    return s_decoded_nbytes == exp_s_bytes;
}

// Complete bind-time validator for shared MXFP8 weight + 32x32 blockwise UE8M0 scale eligible for M3.
inline bool shared_fp8_m3_layout_valid(
    const void* weight_ptr, uint32_t w_dtype, uint32_t w_ndim, int w_rows, int w_cols, uint64_t w_nbytes,
    const void* scale_ptr, uint32_t s_dtype, uint32_t s_ndim, int s_rows, int s_cols, uint64_t s_decoded_nbytes
) noexcept {
    return shared_fp8_block32_structurally_valid(
        weight_ptr, w_dtype, w_ndim, w_rows, w_cols, w_nbytes,
        scale_ptr, s_dtype, s_ndim, s_rows, s_cols, s_decoded_nbytes);
}

// Per-expert tensor descriptor for bind-time routed MXFP4/UE8M0 validation.
struct RawTensorDesc {
    const void* data   = nullptr;
    uint32_t    dtype  = 0u;
    uint32_t    ndim   = 0u;
    int         rows   = 0;
    int         cols   = 0;
    uint64_t    nbytes = 0ull;
};

// Universal structural bind-time validator for one routed expert (enforced before
// reaching EITHER stock OR M3 kernels): requires hidden_dim == 5120, positive
// 32-aligned inter_rank, exact MXFP4 2D shapes/bytes with 16B weight alignment
// (required by stock & M3 uint4 / ld.global.v4.u32 weight loads), and exact 2D
// scale shapes (raw UE8M0 with exact byte count OR hybrid SCALE_HYB; scales may
// be byte-aligned).
inline bool routed_expert_structurally_valid(
    int inter_rank,
    int hidden_dim,
    const RawTensorDesc& w1,
    const RawTensorDesc& w3,
    const RawTensorDesc& w2,
    const RawTensorDesc& s1,
    const RawTensorDesc& s3,
    const RawTensorDesc& s2
) noexcept {
    if (hidden_dim != kDsparkM3Hidden) return false;
    if (inter_rank <= 0 || (inter_rank & 31) != 0) return false;
    auto chk_mxfp4 = [](const RawTensorDesc& t, int exp_r, int exp_c_packed) noexcept -> bool {
        if (t.data == nullptr || t.dtype != ds41::pack::DTYPE_MXFP4_I8 || t.ndim != 2u) return false;
        if (t.rows != exp_r || t.cols != exp_c_packed) return false;
        if ((reinterpret_cast<uintptr_t>(t.data) & 15u) != 0u) return false;
        return t.nbytes == static_cast<uint64_t>(exp_r) * static_cast<uint64_t>(exp_c_packed);
    };
    auto chk_sc = [](const RawTensorDesc& t, int exp_r, int exp_kb) noexcept -> bool {
        if (t.data == nullptr || t.ndim != 2u) return false;
        if (t.rows != exp_r || t.cols != exp_kb) return false;
        if (t.dtype == ds41::pack::DTYPE_F8_E8M0) {
            return t.nbytes == static_cast<uint64_t>(exp_r) * static_cast<uint64_t>(exp_kb);
        }
        return (t.dtype == ds41::pack::DTYPE_SCALE_HYB) && (t.nbytes > 0ull);
    };
    return chk_mxfp4(w1, inter_rank, hidden_dim / 2) &&
           chk_mxfp4(w3, inter_rank, hidden_dim / 2) &&
           chk_mxfp4(w2, hidden_dim, inter_rank / 2) &&
           chk_sc(s1, inter_rank, hidden_dim / 32) &&
           chk_sc(s3, inter_rank, hidden_dim / 32) &&
           chk_sc(s2, hidden_dim, inter_rank / 32);
}

// Complete M3-eligibility validator for one routed expert: structural validity PLUS
// an M3 inter_rank (m3_width). Supports BOTH raw DTYPE_F8_E8M0 AND DTYPE_SCALE_HYB
// routed scales (hybrid row-offset streams are additionally validated at bind time).
inline bool routed_expert_m3_layout_valid(
    int inter_rank,
    int hidden_dim,
    const RawTensorDesc& w1,
    const RawTensorDesc& w3,
    const RawTensorDesc& w2,
    const RawTensorDesc& s1,
    const RawTensorDesc& s3,
    const RawTensorDesc& s2
) noexcept {
    if (!m3_width(inter_rank)) return false;
    return routed_expert_structurally_valid(inter_rank, hidden_dim, w1, w3, w2, s1, s3, s2);
}

struct DsparkMoeM3DispatchParams {
    bool     env_enabled                = false;
    int      M                          = 0;
    int      H                          = 0;
    int      E_mtp                      = 0;
    int      topk                       = 0;
    int      I_rank                     = 0;
    int      I_shared                   = 0;
    int      sm_count                   = 0;
    bool     run_shared                 = false;
    bool     shared_replicated          = false;
    bool     use_dense_fp4              = false;
    bool     hybrid_scales_valid        = true;
    bool     gate_weight_bf16_valid     = false;
    bool     gate_bias_valid            = false;
    bool     shared_weights_valid       = false;
    bool     experts_ptrs_valid         = false;
    bool     scratch_ptrs_valid         = false;
    bool     dmr_armed                  = false;
    bool     dmr_sink_valid             = false;
    uint32_t dmr_op                     = 0u;
    int      dmr_M                      = 0;
    bool     allow_m16                  = false;
};

// Complete dispatch predicate. Returns true ONLY when every shape,
// layout, scale (raw UE8M0 or hybrid DTYPE_SCALE_HYB with valid row offsets),
// shared-ownership, and Direct-MR invariant holds.
// Any failure falls back cleanly to the stock DSpark MoE path.
inline constexpr bool can_use_dspark_moe_m3_pdl(const DsparkMoeM3DispatchParams& p) noexcept {
    if (!p.env_enabled) return false;
    const int max_m = p.allow_m16 ? kDsparkM3ExtMaxM : kDsparkM3MaxM;
    if (p.M < 1 || p.M > max_m) return false;
    if (p.H != kDsparkM3Hidden) return false;
    if (!m3_width(p.I_rank) || p.I_shared != p.I_rank) return false;
    if (p.topk != kDsparkM3TopK) return false;
    if (p.E_mtp <= 0 || p.E_mtp > kDsparkM3MaxExperts || (p.E_mtp & 7) != 0) return false;
    if (p.sm_count <= 0) return false;
    if (!p.run_shared || p.shared_replicated) return false;
    if (p.use_dense_fp4) return false;
    if (!p.hybrid_scales_valid) return false;
    if (!p.gate_weight_bf16_valid || !p.gate_bias_valid) return false;
    if (!p.shared_weights_valid || !p.experts_ptrs_valid || !p.scratch_ptrs_valid) return false;
    if (p.dmr_armed) {
        if (!p.dmr_sink_valid || p.dmr_M != p.M || !dmr_op_supported_for_m3(p.dmr_op)) {
            return false;
        }
    }
    return true;
}

// Persistent CTA count for Fused Shared+Routed W1W3:
// 2 CTAs/SM on GB10 (96 CTAs on 48 SMs), leaving 2 CTAs/SM free for Compact W2
// PDL weight preload while guaranteeing >= n_blocks CTAs (18, or 24 at width 768) so
// the first n_blocks CTAs cover all shared-expert N-tiles on their initial preloaded iteration.
inline constexpr int fused_w1w3_grid_ctas(int sm_count, int n_blocks = kDsparkM3NBlocks) noexcept {
    const int two_per_sm = (sm_count > 0) ? (sm_count * 2) : n_blocks;
    return (two_per_sm > n_blocks) ? two_per_sm : n_blocks;
}

inline constexpr int fused_w1w3_total_tasks(int n_active, int n_blocks = kDsparkM3NBlocks) noexcept {
    const int n = (n_active > 0) ? n_active : 0;
    return (1 + n) * n_blocks;
}

struct FusedW1W3TaskCoord {
    bool is_shared = false;
    int  ei        = -1;
    int  nb        = 0;
};

inline constexpr FusedW1W3TaskCoord fused_w1w3_decode_task(int task, int n_blocks = kDsparkM3NBlocks) noexcept {
    if (task < n_blocks) {
        return {true, -1, task};
    }
    const int rtask = task - n_blocks;
    const int ei    = rtask / n_blocks;
    const int nb    = rtask - ei * n_blocks;
    return {false, ei, nb};
}

inline constexpr int compact_w2_grid_ctas(int H) noexcept {
    return (H > 0) ? ((H + 31) / 32) : 0;
}

// CTAs per SM the W2 kernel is built for. No CTA waits for another one, so a larger grid is safe.
// The 16-row tile at width 768 has 34.6 KiB of shared memory, too much for three.
inline constexpr int compact_w2_ctas_per_sm(int m_tile, int inter_rank) noexcept {
    return m_tile <= kDsparkM3MaxM ? 4 : (inter_rank == ds41::moe_w2::kTp3InterPerRank ? 2 : 3);
}

// Static shared memory of one W2 CTA, without the padding between the arrays.
// Widths 1152 (TP=2) and 2304 (TP=1) stage 576-wide (18-block) chunks, sharing the exact 576 SMEM footprint.
inline constexpr int compact_w2_smem_bytes(int m_tile, int inter_rank) noexcept {
    const bool w768 = inter_rank == ds41::moe_w2::kTp3InterPerRank;
    const int blks = (inter_rank == ds41::moe_w2::kTp2InterPerRank ||
                      inter_rank == ds41::moe_w2::kTp1InterPerRank) ? 18 : (inter_rank / 32);
    const int a_stride = w768 ? 48 : 40, sf_bytes = w768 ? 24 : 20;
    return (m_tile * a_stride + 32 * (blks + 1)) * 16 // activations and one weight tile
         + (m_tile + 32) * sf_bytes                   // routed scales
         + (m_tile + 1) * blks                        // shared scales
         + m_tile * 5                                 // token and slot
         + m_tile * 4 * 34 * 4                        // FP32 fold
         + 8;                                         // output pointer
}

// Exact integer division by 18 for u in [0, 575]: floor(u * 3641 / 65536) == u / 18.
DS41_M3_HD constexpr int compact_w2_fast_div18(int u) noexcept {
    return (u * 3641) >> 16;
}

// smOut[m][slot][c]: slot 0 holds shared expert W2, slots 1..3 hold routed pair_slot 0..2.
DS41_M3_HD constexpr int compact_w2_smout_slot(int pair_slot) noexcept {
    return pair_slot + 1;
}

#undef DS41_M3_HD

} // namespace ds41::dspark_moe_m3
