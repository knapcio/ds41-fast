#pragma once
// Layer-sliced, deadline-aware prefill scheduling (DS41_PREFILL_SLICE).
//
// A long prefill chunk is suspended BETWEEN encoder layers so that resident streams can decode, and
// is then resumed with the same kernels, buffers and reductions. The chunk geometry (sizes,
// boundaries, dispatch classes) never changes.
//
//   * Rank 0 chooses a cut mask (bit L = suspend before layer L) and sends it inside CMD_FORWARD and
//     CMD_PREFILL_RESUME. No rank-local clock ever decides where a worker stops.
//   * The layered forward runs on its own stack (Coroutine), so every local variable, scope guard
//     and dispatch decision of the suspended chunk survives unchanged.
//   * Shared device scratch that is live across the boundary is saved and restored by the runtime
//     (Ds41Tp4Runtime::prefill_slice_point).
//
// Scheduling ideas adopted from MiaAI-Lab and @habituallyidle (interruptible prefill, deadline
// accounting), Jason's dsgb10 (adaptive long-read weave, multi-step decode turns) and Christopher
// Owen's spark-ds41f (deterministic layer yields). Independent implementation.

#include "ds41_config.h"
#include "ds41_packed_short_prefill.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <utility>

#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace ds41::prefill_slice {

// Folded into the startup agreement: ranks with a different wire protocol must not start together.
inline constexpr uint32_t kProtocolTag = 0x534C4331u; // "SLC1"

// L1's Engram exchange is in flight during L0, so the first cut is before L2. L20 is the CED
// boundary: the remaining layers are the short decoder trapezoid and run as one piece.
inline constexpr int kMinCutLayer = 2;
inline constexpr int kMaxCutLayer = 20;
inline constexpr uint32_t kCutMaskAll = ((1u << (kMaxCutLayer + 1)) - 1u) & ~((1u << kMinCutLayer) - 1u);
// Layers whose Engram producer/consumer boundary adaptive slicing skips so an in-flight or
// unconsumed Engram batch is consumed in place rather than parked and unparked.
inline constexpr uint32_t kEngramNoYieldMask =
    (1u << ds41::kEngramLayers[0]) | (1u << ds41::kEngramLayers[1]);

// Stage B W3: Dual-Regime TP=2 Prefill Layer-Segment Schedule (Credit: Christopher Owen
// `spark-ds41f` `prefill_layer_segments` [2,5,8,11,14,17,20], Carsen Klock `RAD_PREFILL_INTERLEAVE`,
// MiaAI-Lab `0077`/`0099`/`0120`):
//   - Canonical 3-layer boundaries (`rows <= 8192`): [2, 5, 8, 11, 14, 17, 20]
//   - Engram-safe variant shifts L14 -> L13 so an in-flight Engram L14 read is consumed in place!
//   - Wide-chunk 2-layer boundaries (`rows > 8192`, e.g. 16K 1-sweep C4):
//     [2, 4, 6, 8, 10, 12, 13, 15, 17, 19, 20] keeps every segment <= 2 layers (~0.6-0.9 s ->
//     max_visible_gap <= 1.2 s) while cutting Staggered C4 from 14 encoder sweeps -> 4 sweeps!
inline constexpr uint32_t kTp2LayerSegmentsMask =
    (1u << 2) | (1u << 5) | (1u << 8) | (1u << 11) | (1u << 14) | (1u << 17) | (1u << 20);
inline constexpr uint32_t kTp2LayerSegmentsEngramSafeMask =
    (1u << 2) | (1u << 5) | (1u << 8) | (1u << 11) | (1u << 13) | (1u << 17) | (1u << 20);
inline constexpr uint32_t kTp2WideLayerSegmentsMask =
    (1u << 2) | (1u << 4) | (1u << 6) | (1u << 8) | (1u << 10) | (1u << 12) | (1u << 14) |
    (1u << 16) | (1u << 18) | (1u << 20);
inline constexpr uint32_t kTp2WideLayerSegmentsEngramSafeMask =
    (1u << 2) | (1u << 4) | (1u << 6) | (1u << 8) | (1u << 10) | (1u << 12) | (1u << 13) |
    (1u << 15) | (1u << 17) | (1u << 19) | (1u << 20);
inline constexpr int kTp2WideSegmentRowThreshold = 8192;

enum class PrefillRegime : uint8_t {
    SoloMaxThroughput      = 0, // active_decoders == 0 -> full 16K/Paired-32K, 0 cuts!
    ActiveDecodeInterleave = 1, // active_decoders >  0 -> full 16K 1-sweep + layer-segment yields (C4: 14->4 sweeps!)
};

struct DualRegimeConfig {
    bool enabled                 = false; // Auto-ON for world_size == 2 (DS41_TP2_DUAL_REGIME_PREFILL)
    int  active_decode_chunk_cap = 16384; // Full 16K 1-sweep under layer slicing (overridable via DS41_TP2_INTERLEAVE_CHUNK)
    bool respect_engram_no_yield = true;  // Shift L14 cut -> L13 when Engram is active
    int  target_max_gap_ms       = 450;   // Target Staggered C4 max_visible_gap

    static DualRegimeConfig from_env(int world_size = kWorldSize) noexcept {
        DualRegimeConfig c{};
        c.enabled = (world_size == 2);
        if (const char* e = std::getenv("DS41_TP2_DUAL_REGIME_PREFILL"); e && *e) {
            c.enabled = (std::atoi(e) != 0);
        }
        if (const char* ch = std::getenv("DS41_TP2_INTERLEAVE_CHUNK"); ch && *ch) {
            const int v = std::atoi(ch);
            if (v >= 1024 && v <= 16384) c.active_decode_chunk_cap = v;
        }
        if (const char* mg = std::getenv("DS41_TP2_INTERLEAVE_MAX_GAP_MS"); mg && *mg) {
            const int v = std::atoi(mg);
            if (v >= 150 && v <= 2000) c.target_max_gap_ms = v;
        }
        return c;
    }
};

struct DualRegimeDecision {
    PrefillRegime regime           = PrefillRegime::SoloMaxThroughput;
    int           chunk_cap        = 16384;
    bool          allow_paired_32k = true;
    uint32_t      next_cut_mask    = 0u;
    uint32_t      full_segment_mask = 0u;
};

inline constexpr uint32_t tp2_segment_mask_for_rows(
    int chunk_rows,
    bool has_tail,
    bool respect_engram_no_yield = true
) noexcept {
    const bool wide = (chunk_rows > kTp2WideSegmentRowThreshold);
    uint32_t mask = wide
        ? (respect_engram_no_yield ? kTp2WideLayerSegmentsEngramSafeMask : kTp2WideLayerSegmentsMask)
        : (respect_engram_no_yield ? kTp2LayerSegmentsEngramSafeMask : kTp2LayerSegmentsMask);
    if (!has_tail) mask &= ~(1u << kMaxCutLayer);
    return mask;
}

// Returns the next single layer cut bit in the TP=2 segment schedule strictly after `next_layer`,
// or 0 when the remainder of the chunk runs to completion.
inline constexpr uint32_t next_tp2_segment_cut(
    int next_layer,
    bool has_tail,
    bool respect_engram_no_yield = true,
    int chunk_rows = 4096
) noexcept {
    if (next_layer >= kMaxCutLayer) return 0u;
    const uint32_t mask = tp2_segment_mask_for_rows(chunk_rows, has_tail, respect_engram_no_yield);
    const int min_cut = (next_layer <= 0) ? kMinCutLayer : (next_layer + 1);
    for (int l = min_cut; l <= kMaxCutLayer; ++l) {
        if (((mask >> l) & 1u) != 0u) return (1u << l);
    }
    return 0u;
}

// Dual-regime prefill planner:
//   - active_decoders == 0 -> SoloMaxThroughput (full 16K/Paired-32K, 0 cuts)
//   - active_decoders >  0 -> ActiveDecodeInterleave (default 16K 1-sweep chunk + Engram-safe
//     2-layer yields for rows > 8192 or 3-layer [2,5,8,11,13,17,20] yields for rows <= 8192!)
inline DualRegimeDecision plan_dual_regime_prefill(
    const DualRegimeConfig& cfg,
    int active_decoders,
    int solo_max_chunk,
    int next_layer,
    int chunk_rows,
    bool has_tail,
    int min_slice_rows = 2048
) noexcept {
    DualRegimeDecision d{};
    d.chunk_cap = std::max(1, solo_max_chunk);
    if (!cfg.enabled || active_decoders <= 0) {
        d.regime           = PrefillRegime::SoloMaxThroughput;
        d.allow_paired_32k = true;
        d.next_cut_mask    = 0u;
        d.full_segment_mask = 0u;
        return d;
    }
    d.regime           = PrefillRegime::ActiveDecodeInterleave;
    d.chunk_cap        = std::min(d.chunk_cap, std::max(1024, cfg.active_decode_chunk_cap));
    d.allow_paired_32k = false;
    d.full_segment_mask = tp2_segment_mask_for_rows(chunk_rows, has_tail, cfg.respect_engram_no_yield);
    if (chunk_rows >= min_slice_rows) {
        d.next_cut_mask = next_tp2_segment_cut(next_layer, has_tail, cfg.respect_engram_no_yield, chunk_rows);
    }
    return d;
}

inline constexpr bool valid_mask(uint32_t cuts) noexcept { return (cuts & ~kCutMaskAll) == 0u; }
inline constexpr bool cut_before(uint32_t cuts, int layer) noexcept {
    return layer >= kMinCutLayer && layer <= kMaxCutLayer && ((cuts >> layer) & 1u) != 0u;
}
// Cuts still ahead of a chunk that is suspended before `layer`.
inline constexpr uint32_t cuts_after(uint32_t cuts, int layer) noexcept {
    return layer >= kMaxCutLayer ? 0u : (cuts & kCutMaskAll & ~((1u << (std::max(layer, 0) + 1)) - 1u));
}

// Inverse chunk-width encoder slice step: keeps full GEMM/ping-pong chunk width while bounding
// per-slice wall time as rows grow (rows <= 585 -> 7, 1024 -> 4, 2048 -> 2, >= 4096 -> 1).
inline constexpr int adaptive_slice_step(int rows) noexcept {
    return std::clamp(4096 / std::max(rows, 1), 1, 7);
}

// Next adaptive cut layer in [kMinCutLayer, kMaxCutLayer], or 0 when the rest of the chunk runs
// whole. Skips layers in `no_yield_mask` (Engram L1/L14) and omits a cut at kMaxCutLayer only
// when `has_tail` is false (guaranteed immediate CED exit after the L20 KV source write).
inline constexpr int adaptive_next_cut_layer(
    int begin, int rows, bool has_tail, uint32_t no_yield_mask = kEngramNoYieldMask
) noexcept {
    if (begin >= kMaxCutLayer) return 0;
    const int start = std::max(begin, 0);
    int end = std::min(kMaxCutLayer, start + adaptive_slice_step(rows));
    if (end < kMinCutLayer) end = kMinCutLayer;
    while (end < kMaxCutLayer && ((no_yield_mask >> end) & 1u) != 0u) ++end;
    if (end >= kMaxCutLayer) {
        return (has_tail && ((no_yield_mask >> kMaxCutLayer) & 1u) == 0u) ? kMaxCutLayer : 0;
    }
    return end;
}

// Rank-uniform single-batch SP and ping-pong mHC-p13e / skip_h4b eligibility. Must use
// collective strides (`M_sp_stride`), never rank-local valid row counts, so all ranks agree on
// every chunk width including odd remainders (e.g. 4093..4095 single-batch, 8061..8063 ping-pong
// with DS41_PREFILL_MHC64=1).
inline constexpr int kMhc64MinStride = 1024;
inline constexpr bool sp_use_mhc_p13e(
    bool mhc_p13e_env, bool mhc64_env, int M_sp_stride
) noexcept {
    return mhc_p13e_env && !(mhc64_env && M_sp_stride >= kMhc64MinStride);
}
inline constexpr bool pp_use_mhc_p13e(
    bool mhc_p13e_env, bool mhc64_env, int ma_sp_stride, int mb_sp_stride
) noexcept {
    const int M_sp_stride = std::max(ma_sp_stride, mb_sp_stride);
    return mhc_p13e_env && !(mhc64_env && M_sp_stride >= kMhc64MinStride);
}
inline constexpr bool pp_use_skip_h4b(
    bool mhc_p13e_env, bool mhc64_env, bool skip_h4b_env, bool has_band_buf,
    int ma, int mb, int ma_sp_stride, int mb_sp_stride
) noexcept {
    return pp_use_mhc_p13e(mhc_p13e_env, mhc64_env, ma_sp_stride, mb_sp_stride) &&
           skip_h4b_env && has_band_buf &&
           ma_sp_stride > 0 && mb_sp_stride > 0 &&
           2 * ma_sp_stride <= ma && 2 * mb_sp_stride <= mb;
}
inline constexpr bool pp_encoder_cuts_supported(
    bool mhc_p13e_env, bool mhc64_env, bool skip_h4b_env, bool has_band_buf,
    int ma, int mb, int world = kWorldSize
) noexcept {
    const int ma_stride = static_cast<int>(tp::sp_stride(ma, tp::sp_layout_world(world)));
    const int mb_stride = static_cast<int>(tp::sp_stride(mb, tp::sp_layout_world(world)));
    return pp_use_skip_h4b(mhc_p13e_env, mhc64_env, skip_h4b_env, has_band_buf,
                           ma, mb, ma_stride, mb_stride);
}

// Collective vote verdict after every rank has participated in the allgather (so no rank can
// hang by skipping the collective): returns true ONLY when local_ok is true, agreement != 0,
// and every rank submitted the identical non-zero agreement word.
inline constexpr bool all_ranks_agree_nonzero(
    bool local_ok, uint64_t agreement, const uint64_t* gathered, int world_size
) noexcept {
    if (!local_ok || agreement == 0ULL || !gathered || world_size <= 0) return false;
    for (int r = 0; r < world_size; ++r) {
        if (gathered[r] != agreement) return false;
    }
    return true;
}

// Execution capabilities that determine whether every rank executes the same prefill geometry,
// CED continuation/exit, ping-pong split, W2 banding/transport, strided encoder indexing, and
// wire slice mask. Folded into StartupAgreement::binary_digest_u64; rank-0-only scheduling knobs
// stay excluded.
struct ExecCapabilities {
    bool    mhc_skip_h4b               = true;
    bool    mhc_p13e                   = true;
    bool    mhc64                      = false;
    bool    profile_step               = false;
    bool    profile_ops                = false;
    bool    pp_hybrid_16k_w1w3         = true;
    bool    pp_h16_asym_split          = true;
    bool    ced_cyclic4_sp             = true;
    bool    ced_c4_fused_idx_ag        = true;
    bool    pp_m1_staged_p24a          = false;
    bool    w2_direct_mr_tx            = true;
    bool    sp_prefill_env             = true;
    bool    sp_w2_overlap              = true;
    bool    h16_unified_w2             = false;
    bool    w2_dual_mb                 = false;
    bool    w2_dual_mb_p24a            = false;
    bool    w2_direct_mr_cdfp16        = false;
    bool    w2_p24a                    = true;
    bool    prefill_opt                = true;
    bool    prefill_w2_p13e            = true;
    bool    prefill_w2_l2pin           = false;
    bool    prefill_mhc_direct_moe_ag  = true;
    bool    enc_cqsp64                 = true;
    bool    longctx_opt                = true;
    bool    longctx_shared_idx         = true;
    bool    csa2_shared_bigm           = true;
    bool    ced_w2_stream_p18b         = true;
    bool    decode_moe_opt             = true;
    bool    tc_decode_gemv             = true;
    bool    local_pair_kv_any_m        = true;
    bool    dec_cqsp64                 = true;
    bool    l39_prefill_tail_trim      = true;
    bool    ttft_lpt                   = true;
    bool    ttft_lpt_pair              = false;
    bool    wormhole_low_m             = false;
    bool    decode_fused               = true;
    bool    prefill_attn_opt           = true;
    bool    graph_ring_argmax          = true;
    bool    defer_dspark_seed          = true;
    bool    dspark_mtp2_demand_prune   = true;
    bool    cqsp64_all_chunks          = false;
    bool    dspark_direct_mr           = true;
    bool    graph_engram_split         = true;
    bool    dspark_fast_p17f           = true;
    bool    cuda_graph                 = true;
    bool    dspark_graph               = true;
    bool    dspark_ring_graph          = true;
    bool    dspark_int8_head           = true;
    bool    cert_split_nibble          = false;
    int32_t pp_requested_mode          = 3;     // PingPongMode::kAuto
    int32_t pp_min_tokens              = 3584;
    int32_t pp_auto_min_tokens         = 7168;
    int32_t pp_effective_min_rows      = 7168;  // pingpong_min_rows() including active GLP override
    int32_t pp_hybrid_16k_min_m        = 8193;
    int32_t pp_h16_ma_tokens           = 0;
    int32_t pp_m1_bands_override       = 0;     // DS41_PP_M1_BANDS in {2,4,5,10}, else 0 (auto)
    int32_t w2_direct_mr_bands         = 0;     // DS41_W2_DIRECT_MR_BANDS (0 = auto)
    int32_t h16_w2_bands               = 0;     // DS41_H16_W2_BANDS (0 = auto)
    int32_t strided_enc_indexer_mode   = -1;    // DS41_STRIDED_ENC_INDEXER (-1 auto, 0 off, 1 on)
    int32_t strided_enc_indexer_min_clen = -1;  // DS41_STRIDED_ENC_INDEXER_MIN_CLEN (-1 default)
    int32_t ced_c4_cont_min_m          = 500;
    int32_t ced_c4_exit_layer          = 37;
    int32_t raw_sp_min_m               = 640;
    int32_t ced_w2_stream_min_m        = 577;
    int32_t ced_w2_stream_max_m        = 1700;
    int32_t decode_moe_lpt_mode        = 2;     // LptGateMode: 0=Off, 1=ForceOn, 2=Auto
    int32_t prefill_moe_tma_w2_mode    = -1;    // DS41_PREFILL_MOE_TMA_W2 (-1=auto, 0=off, 1=on)
    int32_t dspark_c16_blk             = 0;     // DS41_DSPARK_C16_BLK (0=default 5, or 2|3)
    int32_t early_work_collective_mask = 0;     // effective initialized early_mask_ & kCollectiveBits
    int32_t dspark_base_scale_bits     = 0x3F800000; // IEEE-754 bits of DS41_DSPARK_BASE_SCALE (1.0f)
    int32_t dspark_mk_scale_bits       = 0x3F800000; // IEEE-754 bits of DS41_DSPARK_MK_SCALE (1.0f)

    constexpr uint64_t flags_mask() const noexcept {
        return (mhc_skip_h4b              ? (1ULL << 0)  : 0ULL) |
               (mhc_p13e                  ? (1ULL << 1)  : 0ULL) |
               (mhc64                     ? (1ULL << 2)  : 0ULL) |
               (profile_step              ? (1ULL << 3)  : 0ULL) |
               (profile_ops               ? (1ULL << 4)  : 0ULL) |
               (pp_hybrid_16k_w1w3        ? (1ULL << 5)  : 0ULL) |
               (pp_h16_asym_split         ? (1ULL << 6)  : 0ULL) |
               (ced_cyclic4_sp            ? (1ULL << 7)  : 0ULL) |
               (ced_c4_fused_idx_ag       ? (1ULL << 8)  : 0ULL) |
               (pp_m1_staged_p24a         ? (1ULL << 9)  : 0ULL) |
               (w2_direct_mr_tx           ? (1ULL << 10) : 0ULL) |
               (sp_prefill_env            ? (1ULL << 11) : 0ULL) |
               (sp_w2_overlap             ? (1ULL << 12) : 0ULL) |
               (h16_unified_w2            ? (1ULL << 13) : 0ULL) |
               (w2_dual_mb                ? (1ULL << 14) : 0ULL) |
               (w2_dual_mb_p24a           ? (1ULL << 15) : 0ULL) |
               (w2_direct_mr_cdfp16       ? (1ULL << 16) : 0ULL) |
               (w2_p24a                   ? (1ULL << 17) : 0ULL) |
               (prefill_opt               ? (1ULL << 18) : 0ULL) |
               (prefill_w2_p13e           ? (1ULL << 19) : 0ULL) |
               (prefill_w2_l2pin          ? (1ULL << 20) : 0ULL) |
               (prefill_mhc_direct_moe_ag ? (1ULL << 21) : 0ULL) |
               (enc_cqsp64                ? (1ULL << 22) : 0ULL) |
               (longctx_opt               ? (1ULL << 23) : 0ULL) |
               (longctx_shared_idx        ? (1ULL << 24) : 0ULL) |
               (ced_w2_stream_p18b        ? (1ULL << 25) : 0ULL) |
               (decode_moe_opt            ? (1ULL << 26) : 0ULL) |
               (tc_decode_gemv            ? (1ULL << 27) : 0ULL) |
               (local_pair_kv_any_m       ? (1ULL << 28) : 0ULL) |
               (dec_cqsp64                ? (1ULL << 29) : 0ULL) |
               (l39_prefill_tail_trim     ? (1ULL << 30) : 0ULL) |
               (ttft_lpt                  ? (1ULL << 31) : 0ULL) |
               (ttft_lpt_pair             ? (1ULL << 32) : 0ULL) |
               (wormhole_low_m            ? (1ULL << 33) : 0ULL) |
               (decode_fused              ? (1ULL << 34) : 0ULL) |
               (prefill_attn_opt          ? (1ULL << 35) : 0ULL) |
               (graph_ring_argmax         ? (1ULL << 36) : 0ULL) |
               (defer_dspark_seed         ? (1ULL << 37) : 0ULL) |
               (dspark_mtp2_demand_prune  ? (1ULL << 38) : 0ULL) |
               /* bit 39 reserved */
               (cqsp64_all_chunks         ? (1ULL << 40) : 0ULL) |
               (dspark_direct_mr          ? (1ULL << 41) : 0ULL) |
               (graph_engram_split        ? (1ULL << 42) : 0ULL) |
               /* bit 43 reserved */
               (dspark_fast_p17f          ? (1ULL << 44) : 0ULL) |
               (cuda_graph                ? (1ULL << 45) : 0ULL) |
               (dspark_graph              ? (1ULL << 46) : 0ULL) |
               (dspark_ring_graph         ? (1ULL << 47) : 0ULL) |
               (dspark_int8_head          ? (1ULL << 48) : 0ULL) |
               (cert_split_nibble         ? (1ULL << 49) : 0ULL) |
               (csa2_shared_bigm          ? (1ULL << 50) : 0ULL);
    }
};

inline uint64_t fold_startup_digest(uint64_t h, const ExecCapabilities& caps) noexcept {
    auto mix = [&](const void* p, size_t n) noexcept {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
    };
    mix(&kProtocolTag, sizeof(kProtocolTag));
    const uint64_t m = caps.flags_mask();
    mix(&m, sizeof(m));
    const int32_t vals[] = {
        caps.pp_requested_mode,
        caps.pp_min_tokens,
        caps.pp_auto_min_tokens,
        caps.pp_effective_min_rows,
        caps.pp_hybrid_16k_min_m,
        caps.pp_h16_ma_tokens,
        caps.pp_m1_bands_override,
        caps.w2_direct_mr_bands,
        caps.h16_w2_bands,
        caps.strided_enc_indexer_mode,
        caps.strided_enc_indexer_min_clen,
        caps.ced_c4_cont_min_m,
        caps.ced_c4_exit_layer,
        caps.raw_sp_min_m,
        caps.ced_w2_stream_min_m,
        caps.ced_w2_stream_max_m,
        caps.decode_moe_lpt_mode,
        caps.prefill_moe_tma_w2_mode,
        caps.dspark_c16_blk,
        caps.early_work_collective_mask,
        caps.dspark_base_scale_bits,
        caps.dspark_mk_scale_bits,
    };
    mix(vals, sizeof(vals));
    return h;
}

// The suspended state is parked in the tail of d_h4_b_, which is dead between encoder layers.
// Decode and DSpark use only the first rows of that buffer (<= 96 verify rows, <= 64 x 9 draft rows).
inline constexpr int kReservedRows = 2048;
// Rows of any shared row buffer that decode, draft and slot work may write while a chunk is
// suspended. Live prefill rows past this limit are disjoint from them and stay where they are; only
// the overlap is parked. Enforced by guards in forward_tokens() and draft_dspark_block().
inline constexpr int kForeignRows = 640;
static_assert(kForeignRows >= 64 * 8 && kForeignRows <= kReservedRows);
// Bytes of a live region [off, off + bytes) of its buffer that foreign work may overwrite.
inline constexpr size_t overlap_bytes(size_t off, size_t bytes, size_t row_bytes) noexcept {
    const size_t limit = size_t(kForeignRows) * row_bytes;
    return off >= limit ? 0u : std::min(bytes, limit - off);
}
inline constexpr size_t kH4RowBytes = size_t(kHcMult) * size_t(kHiddenSize) * 2u;
inline constexpr size_t kCqsp64TopkPhysRowBytes = size_t(kIndexTopK) * sizeof(int32_t);

// Full-state upper bound (poison mode: parks every live byte regardless of kForeignRows overlap).
inline constexpr size_t live_bytes_bound(int rows, int world = kWorldSize) noexcept {
    const size_t stride = static_cast<size_t>(tp::sp_stride(rows, tp::sp_layout_world(world))) + 2u;
    const size_t h = size_t(kHiddenSize);
    // h4 + x_norm + act_fp8 + act_scale + two BF16 sublayer outputs, per owned row
    const size_t owned = kH4RowBytes + h * 2u + h + h / 32u + h * 4u + size_t(kIndexTopK) * 4u;
    // pre_mix a/b, mixes, post, comb, rsqrt, full top-k, counts, metadata, explicit SWA table
    const size_t full = 16u + 16u + 96u + 16u + 64u + 4u + size_t(kIndexTopK) * 4u + 8u + 16u + 512u;
    return stride * owned + size_t(rows + 8) * full + 64u * 256u;
}
// Exact non-poison overlap upper bound matching `27b_prefill_slice.cuh:444` (`overlap_bytes()`):
// Foreign decode/draft/slot work touches at most the first `kForeignRows` (640) rows of any shared
// buffer (`row_bytes > 0`); live prefill rows past `kForeignRows` stay untouched in place, and
// SP-only buffers (`d_sub_out_bf16_`, `d_sub_out_band_bf16_`) have `row_bytes == 0`.
// Accounts for the exact per-world decode activation row stride (`max(8192, max_heads(world)*512)`,
// which is 16,384 B on TP=2, 11,264 B on TP=3, and 8,192 B on TP=4).
inline constexpr size_t live_bytes_bound_overlap(int rows, int world = kWorldSize) noexcept {
    if (rows <= 0) return 0u;
    const size_t stride   = static_cast<size_t>(tp::sp_stride(rows, tp::sp_layout_world(world))) + 2u;
    const size_t h        = size_t(kHiddenSize);
    const size_t foreign  = size_t(kForeignRows);
    const size_t act_row  = std::max<size_t>(8192u, static_cast<size_t>(tp::max_heads(world)) * size_t(kHeadDim));
    const size_t own_rows = std::min(stride, foreign);
    const size_t full_rows = std::min(static_cast<size_t>(rows), foreign);
    // Owned/Block-SP buffers (d_h4_a_, d_x_norm_, d_act_fp8_, d_act_scale_, d_cqsp64_topk_phys_):
    const size_t h4_b     = own_rows * kH4RowBytes;
    const size_t xnorm_b  = own_rows * (h * 2u);
    const size_t act_b    = std::min(stride * h, foreign * act_row);
    const size_t act_sc_b = std::min(stride * (h / 32u), foreign * (act_row / 32u));
    const size_t cq_b     = own_rows * kCqsp64TopkPhysRowBytes;
    // Full-row buffers (pre_mix a/b, hc_mixes, hc_post, hc_comb, rsqrt, 6 x int32 meta, comp_topk, win_prev):
    const size_t full_per_row = 16u + 16u + 96u + 16u + 64u + 4u + 6u * 4u +
                                size_t(kIndexTopK) * 4u + size_t(kSwaWindow) * 4u;
    // Plus 256-byte alignment slack across all live regions (<= 20 regions; 64*256 is conservative).
    return h4_b + xnorm_b + act_b + act_sc_b + cq_b + full_rows * full_per_row + 64u * 256u;
}
// The parking area: the rows of d_h4_b_ behind the first kReservedRows. A buffer with fewer rows has none.
inline constexpr size_t parking_bytes(int max_rows) noexcept {
    return max_rows > kReservedRows ? size_t(max_rows - kReservedRows) * kH4RowBytes : 0u;
}
inline constexpr bool parking_fits(
    int rows, int max_rows, int world = kWorldSize, bool poison_mode = false
) noexcept {
    if (max_rows <= kReservedRows || rows <= 0 || rows > max_rows) return false;
    const size_t cap = parking_bytes(max_rows);
    // Production non-poison TP=2 parking copies only the <= kForeignRows overlap (`27b_prefill_slice.cuh:444`),
    // unlocking full 16K sliced chunks on TP=2 with >500 MiB slack (poison mode keeps the full bound;
    // TP=3/TP=4 already fit 8K/16K under the conservative full bound).
    const size_t need = (poison_mode || world >= 3)
        ? live_bytes_bound(rows, world)
        : live_bytes_bound_overlap(rows, world);
    return need <= cap;
}

inline constexpr bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

inline bool parse_int_trimmed(const char* e, long& out) noexcept {
    if (!e) return false;
    while (is_ascii_space(*e)) ++e;
    if (*e == '\0') return false;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 0);
    if (end == e) return false;
    while (is_ascii_space(*end)) ++end;
    if (*end != '\0') return false;
    out = v;
    return true;
}

inline int env_int(const char* name, int def, int lo, int hi) noexcept {
    long v = 0;
    if (!parse_int_trimmed(std::getenv(name), v)) return def;
    return int(std::clamp<long>(v, lo, hi));
}

inline bool env_has_nonblank(const char* name) noexcept {
    const char* e = std::getenv(name);
    if (!e) return false;
    while (is_ascii_space(*e)) ++e;
    return *e != '\0';
}

enum TestBits : int {
    kTestChecksum = 1, // all live state, parked or left in place, is bitwise unchanged after a resume
    kTestPoison   = 2, // park everything, overwrite all scratch, restore: finds state missing from the live set
};

// Default of DS41_PREFILL_SLICE_GRACE_MS: longer than a cold 16,384-token prompt takes, shorter than one of
// 32,768 tokens. Three ranks need 1.4 to 1.6 s for the short one, four ranks 1.0 to 1.3 s.
inline constexpr int default_grace_ms(int world_size) noexcept { return world_size == 3 ? 1900 : 1500; }

// Smallest DS41_PREFILL_SLICE_MAX_GAP_MS other than 0. Every piece costs all prompts a decode step.
inline constexpr int kMinMaxGapMs = 300;

struct Config {
    bool enabled = false;     // DS41_PREFILL_SLICE: follows DS41_PREFILL_SLICE_ADAPTIVE when unset (default 1)
    bool adaptive = false;    // DS41_PREFILL_SLICE_ADAPTIVE: inverse chunk-width layer slicing (default 1)
    int gap_ms = 250;         // DS41_PREFILL_SLICE_GAP_MS: largest visible pause of a resident stream
    int grace_ms = default_grace_ms(kWorldSize); // DS41_PREFILL_SLICE_GRACE_MS: a prompt that finishes within this many ms
                              // of its start is never interrupted, whatever the gap target says
    int max_gap_ms = 0;       // DS41_PREFILL_SLICE_MAX_GAP_MS: longest pause of a resident stream while a prompt
                              // inside the grace runs; it is cut into as few equal pieces as that takes.
                              // 0 (default): such a prompt is not cut
    int min_rows = 2048;      // DS41_PREFILL_SLICE_MIN_ROWS
    uint32_t force_mask = 0u; // DS41_PREFILL_SLICE_FORCE: fixed mask, also without decoders (tests)
    bool log = false;         // DS41_PREFILL_SLICE_LOG: one line per sliced chunk
    DualRegimeConfig dual_regime{};
    ds41::packed_prefill::PackedShortPrefillConfig packed_short{};
    ds41::packed_prefill::DecodeSuffixReplayConfig suffix_replay{};

    static Config from_env(int world_size = kWorldSize) noexcept {
        Config c{};
        if (env_has_nonblank("DS41_PREFILL_SLICE_ADAPTIVE")) {
            c.adaptive = env_int("DS41_PREFILL_SLICE_ADAPTIVE", 0, 0, 1) != 0;
        } else {
            c.adaptive = true;
        }
        if (env_has_nonblank("DS41_PREFILL_SLICE")) {
            c.enabled = env_int("DS41_PREFILL_SLICE", 0, 0, 1) != 0;
        } else {
            c.enabled = c.adaptive;
        }
        if (!c.enabled) c.adaptive = false;
        c.gap_ms = env_int("DS41_PREFILL_SLICE_GAP_MS", 250, 60, 5000);
        c.grace_ms = env_int("DS41_PREFILL_SLICE_GRACE_MS", default_grace_ms(world_size), 0, 5000);
        c.max_gap_ms = env_int("DS41_PREFILL_SLICE_MAX_GAP_MS", 0, 0, 5000);
        if (c.max_gap_ms > 0) c.max_gap_ms = std::max(c.max_gap_ms, kMinMaxGapMs);
        c.min_rows = env_int("DS41_PREFILL_SLICE_MIN_ROWS", 2048, 1025, 1 << 20);
        c.force_mask = uint32_t(env_int("DS41_PREFILL_SLICE_FORCE", 0, 0, int(kCutMaskAll))) & kCutMaskAll;
        c.log = env_int("DS41_PREFILL_SLICE_LOG", 0, 0, 1) != 0;
        c.dual_regime = DualRegimeConfig::from_env(world_size);
        c.packed_short = ds41::packed_prefill::PackedShortPrefillConfig::from_env(world_size);
        c.suffix_replay = ds41::packed_prefill::DecodeSuffixReplayConfig::from_env(world_size);
        return c;
    }
};

// Rank-0 wall-clock estimates. They move cuts and decode turns, never arithmetic.
struct CostModel {
    double layer_ms_16k = 55.0; // one encoder layer at 16,384 rows (cold 16K chunk: 1.1 s / 20)
    double tail_ms = 150.0;     // L20..L39 trapezoid plus head of a final chunk
    double start_ms = 50.0;     // once per prompt: embed and the first Engram read, not overlapped
    double decode_ms = 30.0;
    double overhead_ms = 3.0;   // fence, park and restart of one suspension

    static double blend(double old_v, double v) noexcept { return old_v + 0.3 * (v - old_v); }
    double layer_ms(int rows) const noexcept { return std::max(0.5, layer_ms_16k * double(rows) / 16384.0); }

    void note_slice(int rows, int layers, double ms) noexcept {
        if (rows <= 0 || layers <= 0 || !(ms > 0.0)) return;
        const double v = ms / double(layers) * 16384.0 / double(rows);
        // A single stall (NVMe, allocator) must not collapse every later slice to one layer.
        layer_ms_16k = std::clamp(blend(layer_ms_16k, std::min(v, 3.0 * layer_ms_16k)), 5.0, 400.0);
    }
    void note_tail(double ms) noexcept {
        if (ms > 0.0) tail_ms = std::clamp(blend(tail_ms, std::min(ms, 3.0 * tail_ms)), 5.0, 2000.0);
    }
    // Last piece of a prompt, begun before L20: some encoder layers and the tail in one time.
    void note_rest(int rows, int layers, double ms) noexcept { note_slice(rows, layers, ms - tail_ms); }
    // First slice of a prompt: what it took beyond its layers.
    void note_start(double ms) noexcept {
        start_ms = std::clamp(blend(start_ms, std::min(ms, 3.0 * start_ms + 10.0)), 0.0, 500.0);
    }
    void note_overhead(double ms) noexcept {
        if (ms >= 0.0) overhead_ms = std::clamp(blend(overhead_ms, std::min(ms, 20.0)), 0.2, 20.0);
    }
    void note_decode(double ms) noexcept {
        if (ms > 0.0) decode_ms = std::clamp(blend(decode_ms, std::min(ms, 3.0 * decode_ms)), 2.0, 1000.0);
    }
};

// ---------------------------------------------------------------------------
// Verified-token inventory policy.
//
// The front end paces each stream from a FIFO of tokens that are already committed, and before every
// step reports `slack`: the time until the first resident stream would miss its next visible token
// if no further token were committed. Prefill may use all of that time except what one decode step
// needs. With enough reserve a chunk is not cut at all and no decode step runs beside it.
// Verified-token reserve plus deadline slicing.
// ---------------------------------------------------------------------------

struct Chunk {
    int rows = 0;
    bool first = false;          // first chunk of its prompt
    bool last = false;           // samples the prompt's first token
    int next_rows = 0;           // rows of the prompt after this chunk
    bool ced_active = true;      // false when DS41_CED_PREFILL=0 (every chunk runs L20..L39)
    bool ced_exact_trim = true;  // DS41_CED_EXACT_TRIM=1 (2541) vs 0 (2560)
};

// Prompt tail rows CED retains at L20: exact trim retains 128 + 127 * 19 = 2541; non-exact trim
// retains 2560 (ced_keep_tail_for_layer(20)). A non-final chunk exits immediately after the L20
// KV source write only when CED is active AND at least this many prompt rows follow it.
inline constexpr int kCedL20ExactTail = 2541;
inline constexpr int kCedL20MaxTail   = 2560;
inline constexpr int ced_l20_tail_cutoff(bool ced_exact_trim) noexcept {
    return ced_exact_trim ? kCedL20ExactTail : kCedL20MaxTail;
}
// The last rows of a prompt that run in L20..L39: all of them without CED.
inline constexpr int decoder_window(bool ced_active, bool ced_exact_trim) noexcept {
    return ced_active ? ced_l20_tail_cutoff(ced_exact_trim) : 1 << 30;
}
inline constexpr bool has_decoder_tail(const Chunk& k) noexcept {
    return !k.ced_active || k.last || k.next_rows < ced_l20_tail_cutoff(k.ced_exact_trim);
}

// Separates requests that can decode IN THIS STEP from all live non-terminal decoding streams
// (including newly sampled exact-prefix hits that will decode starting next step).
struct DecoderCounts {
    int step_eligible = 0; // drives hold_for_decode and this step's decode admission
    int live_streams  = 0; // drives plan_cut so newly active exact-prefix hits are never starved
    int newly_active  = 0; // non-terminal streams in just_prefilled (not yet in reported slack)
};

inline constexpr void classify_stream(
    DecoderCounts& out,
    bool cancelled,
    bool faulted,
    bool prefill_complete,
    bool just_prefilled_this_step,
    bool terminal
) noexcept {
    if (cancelled || faulted || !prefill_complete || terminal) return;
    ++out.live_streams;
    if (just_prefilled_this_step) {
        ++out.newly_active;
    } else {
        ++out.step_eligible;
    }
}

// Cost of L20..L39 for chunk `k`: negligible KV-write exit when CED skips the decoder stack,
// CED trapezoid `tail_ms` when CED is active, or full-width 20-layer stack when CED is disabled.
inline double decoder_tail_ms(const CostModel& cost, const Chunk& k) noexcept {
    const double l = cost.layer_ms(k.rows);
    if (!has_decoder_tail(k)) return 0.1 * l;
    return k.ced_active ? cost.tail_ms : std::max(cost.tail_ms, double(kNumLayers - kMaxCutLayer) * l);
}

// Shortest advance of a chunk that is suspended before `layer` (0 = not started).
inline double piece_ms(const CostModel& cost, int layer, const Chunk& k) noexcept {
    if (layer >= kMaxCutLayer) return decoder_tail_ms(cost, k);
    const double l = cost.layer_ms(k.rows);
    return layer <= 0 ? kMinCutLayer * l + (k.first ? cost.start_ms : 0.0) : l;
}

// Shortest legal advance respecting adaptive Engram no-yield boundaries (e.g. L13+L14 runs as 2 layers).
inline double min_piece_ms(const Config& cfg, const CostModel& cost, int layer, const Chunk& k) noexcept {
    if (!cfg.adaptive || layer >= kMaxCutLayer) return piece_ms(cost, layer, k);
    const bool tail = has_decoder_tail(k);
    const int adapt_end = adaptive_next_cut_layer(layer, k.rows, tail);
    const int stop = adapt_end > 0 ? adapt_end : (kMaxCutLayer + 1);
    const int first_next = layer <= 0 ? kMinCutLayer : layer + 1;
    int min_end = first_next;
    while (min_end < kMaxCutLayer && ((kEngramNoYieldMask >> min_end) & 1u) != 0u) ++min_end;
    if (min_end >= kMaxCutLayer && !tail) min_end = kMaxCutLayer + 1;
    const int eff_end = std::min(stop, min_end);
    double ms = piece_ms(cost, layer, k);
    for (int l = first_next; l < eff_end && l <= kMaxCutLayer; ++l) {
        ms += piece_ms(cost, l, k);
    }
    return ms;
}
// Everything from `layer` to the prompt's first token.
inline double remaining_ms(const CostModel& cost, int layer, const Chunk& k) noexcept {
    double ms = layer <= 0 && k.first ? cost.start_ms : 0.0;
    ms += double(std::max(0, kMaxCutLayer - std::max(0, layer))) * cost.layer_ms(k.rows);
    if (k.last) {
        return ms + decoder_tail_ms(cost, k);
    }
    if (has_decoder_tail(k)) {
        ms += decoder_tail_ms(cost, k);
    }
    ms += k.ced_active
        ? (double(kMaxCutLayer) * cost.layer_ms(k.next_rows) + cost.tail_ms)
        : (double(kNumLayers) * cost.layer_ms(k.next_rows));
    return ms;
}

// Prefill time available before the decode step that refills the reserve has to start. The last
// term covers layer and decode jitter plus delivery.
inline double prefill_budget_ms(const CostModel& cost, double slack_ms) noexcept {
    return slack_ms - 1.2 * cost.decode_ms - cost.overhead_ms - 16.0;
}

// True while a short prompt may still run undisturbed (DS41_PREFILL_SLICE_GRACE_MS).
inline bool in_grace(const Config& cfg, const CostModel& cost, int layer, const Chunk& k,
                     double since_start_ms) noexcept {
    return cfg.grace_ms > 0 && since_start_ms + remaining_ms(cost, layer, k) <= double(cfg.grace_ms);
}

// Next cut of a chunk inside the grace (DS41_PREFILL_SLICE_MAX_GAP_MS), or 0. The rest of the chunk is
// split into the fewest equal pieces that each leave room for one decode step within the gap. Equal
// pieces give the smallest pause for that number of cuts, also when the estimates are off by a
// common factor. A resume re-plans with one piece less to go.
inline uint32_t plan_grace_cut(const Config& cfg, const CostModel& cost, int next_layer, const Chunk& k,
                               int decoders, bool paced_vision = false) noexcept {
    if (!cfg.enabled || cfg.max_gap_ms <= 0 || decoders <= 0 || k.rows < cfg.min_rows || next_layer >= kMaxCutLayer) return 0u;
    const double l = cost.layer_ms(k.rows);
    const int from = std::max(next_layer, 0);
    const double head = next_layer <= 0 && k.first ? cost.start_ms : 0.0;
    const double rest = head + double(kMaxCutLayer - from) * l + decoder_tail_ms(cost, k);
    // Sharing rows shortens the encode phase but leaves every image position
    // in prefill. A single decode between long slices may yield no visible
    // text. Keep the stream budget during grace when these rows are shared.
    const int gap = paced_vision && cfg.adaptive ? std::min(cfg.gap_ms, cfg.max_gap_ms) : cfg.max_gap_ms;
    const double limit = std::max(prefill_budget_ms(cost, double(gap)), 0.25 * double(gap));
    if (rest <= limit) return 0u;
    const double target = rest / std::ceil(rest / limit);
    int best = 0;
    double best_err = 0.0;
    for (int cut = std::max(from + 1, kMinCutLayer); cut <= kMaxCutLayer; ++cut) {
        if (((kEngramNoYieldMask >> cut) & 1u) != 0u || (cut == kMaxCutLayer && !has_decoder_tail(k))) continue;
        const double err = std::abs(head + double(cut - from) * l - target);
        if (best == 0 || err < best_err) { best = cut; best_err = err; }
    }
    return best > 0 ? (1u << best) : 0u;
}

// The single next cut, or 0 when the rest of the chunk fits the budget. Every resume re-plans, so
// one cut is enough. The slice holds at least one piece.
// `queued`: another long prompt waits behind this one. Every cut then delays all waiting prompts, so
// adaptive mode cuts only where the decoders' deadline requires it, not after every layer.
inline uint32_t plan_cut(const Config& cfg, const CostModel& cost, int next_layer, const Chunk& k,
                         int decoders, double slack_ms, bool queued = false) noexcept {
    if (cfg.force_mask != 0u) return cuts_after(cfg.force_mask, next_layer);
    if (!cfg.enabled || decoders <= 0 || k.rows < cfg.min_rows) return 0u;
    const double budget = prefill_budget_ms(cost, slack_ms);
    const int min_cut = next_layer <= 0 ? kMinCutLayer : next_layer + 1;
    double acc = piece_ms(cost, next_layer, k);
    int deadline_cut = 0;
    for (int l = min_cut; l <= kMaxCutLayer; ++l) {
        acc += piece_ms(cost, l, k);
        if (acc > budget) {
            deadline_cut = l;
            break;
        }
    }
    if (!cfg.adaptive) {
        return deadline_cut > 0 ? (1u << deadline_cut) : 0u;
    }
    const bool tail = has_decoder_tail(k);
    if (deadline_cut > 0) {
        // Never push a deadline cut forward past a forbidden Engram boundary (e.g. L14 -> L15)
        // when an earlier legal cut (e.g. L13) is still ahead of `next_layer`.
        int back = deadline_cut;
        while (back > min_cut && ((kEngramNoYieldMask >> back) & 1u) != 0u) --back;
        if (((kEngramNoYieldMask >> back) & 1u) == 0u) {
            deadline_cut = back;
        } else {
            while (deadline_cut < kMaxCutLayer && ((kEngramNoYieldMask >> deadline_cut) & 1u) != 0u) ++deadline_cut;
            if (deadline_cut >= kMaxCutLayer && !tail) deadline_cut = 0;
        }
    }
    const int adapt_cut = queued ? 0 : adaptive_next_cut_layer(next_layer, k.rows, tail);
    // Treat adapt_cut == 0 as unrestricted so an earlier valid deadline_cut is never discarded.
    int chosen = 0;
    if (adapt_cut > 0 && deadline_cut > 0) {
        chosen = std::min(adapt_cut, deadline_cut);
    } else {
        chosen = adapt_cut > 0 ? adapt_cut : deadline_cut;
    }
    if (chosen == 0) return 0u;
    if (chosen >= kMaxCutLayer) {
        chosen = tail ? kMaxCutLayer : 0;
    }
    return chosen > 0 ? (1u << chosen) : 0u;
}

// Prompt that DS41_PREFILL_SLICE_MAX_GAP_MS cuts. It stays inside the grace until it is done: the
// decode steps between its pieces count as elapsed time and must not push it into plan_cut's
// layer-by-layer cadence half way. With the switch on, a prompt of one chunk is always inside, so
// that a slow moment in the estimates cannot do that either.
struct GraceHold {
    uint64_t request_id = 0;
    bool     active     = false;
    bool holds(uint64_t id, int layer, const Chunk& k) const noexcept {
        return active && request_id == id && !(layer <= 0 && k.first);
    }
};

inline bool in_grace(const Config& cfg, const CostModel& cost, const GraceHold& hold, uint64_t id, int layer,
                     const Chunk& k, double since_start_ms) noexcept {
    const bool one_chunk = cfg.max_gap_ms > 0 && cfg.grace_ms > 0 && layer <= 0 && k.first && k.last;
    return one_chunk || hold.holds(id, layer, k) || in_grace(cfg, cost, layer, k, since_start_ms);
}

// The cut rank 0 sends for chunk `k` of request `id`, about to run from `layer` (0 = not started).
inline uint32_t next_cut(const Config& cfg, const CostModel& cost, GraceHold& hold, uint64_t id, int layer,
                         const Chunk& k, double since_start_ms, int decoders, double slack_ms, bool queued,
                         bool paced_vision = false) noexcept {
    if (cfg.force_mask == 0u) {
        const bool grace = in_grace(cfg, cost, hold, id, layer, k, since_start_ms);
        if (cfg.max_gap_ms > 0) hold = {id, grace};
        if (grace) return plan_grace_cut(cfg, cost, layer, k, decoders, paced_vision); // 0 without DS41_PREFILL_SLICE_MAX_GAP_MS
    }
    return plan_cut(cfg, cost, layer, k, decoders, slack_ms, queued);
}

// Decode first when not even one piece fits. Two decode-only steps in a row at most: prefill always
// makes progress, also when decode steps are so slow that the target cannot be met.
inline bool hold_for_decode(const CostModel& cost, int next_layer, const Chunk& k, double slack_ms,
                            int held) noexcept {
    return held < 2 && prefill_budget_ms(cost, slack_ms) < piece_ms(cost, next_layer, k);
}

// Adaptive-aware overload: without frontend token-reserve pacing (`has_reserve == false`), extra
// decode-only steps cannot grow slack beyond gap_ms, so hold at most once and only when overdue.
// With pacing (`has_reserve == true`), account for mandatory Engram boundary advances (e.g. L13+L14).
inline bool hold_for_decode(const Config& cfg, const CostModel& cost, int next_layer, const Chunk& k,
                            double slack_ms, int held, bool has_reserve) noexcept {
    if (cfg.adaptive && !has_reserve) {
        return held < 1 && slack_ms <= 0.0;
    }
    if (cfg.adaptive) {
        return held < 2 && prefill_budget_ms(cost, slack_ms) < min_piece_ms(cfg, cost, next_layer, k);
    }
    return hold_for_decode(cost, next_layer, k, slack_ms, held);
}

// After prefill work with more to come: no decode step now if the next piece still fits before it.
inline bool defer_decode(const CostModel& cost, int next_layer, const Chunk& k, double slack_ms) noexcept {
    return prefill_budget_ms(cost, slack_ms) >= piece_ms(cost, next_layer, k);
}

// Adaptive-aware overload: adaptive slicing yields specifically to interleave active decoders, so
// run the resident decode step between prefill slices rather than deferring it.
inline bool defer_decode(const Config& cfg, const CostModel& cost, int next_layer, const Chunk& k,
                         double slack_ms) noexcept {
    if (cfg.adaptive) return false;
    return defer_decode(cost, next_layer, k, slack_ms);
}

// Bounded burst prefill drain (rank 0 only, 0-ULP, zero new env flags):
// Unified pass budget shared across the `pf_groups` loop AND post-prefill decode deferral.
// When >= kBurstMinWaiting (4) non-ultralong requests are simultaneously waiting for prefill
// (e.g. a 64-agent arrival burst), at most kBurstMaxPasses (3) consecutive prefill forward passes
// may run before any live/resident decoder is guaranteed a decode step.
// Never fires on C=1 or trickle arrivals (< 4 waiting), mid-chunk suspended slices, held prefills,
// ultralong (>256K) chunks/debt, non-TP4 topologies, or when DS41_PACKED_SHORT_PREFILL=0.
inline constexpr int kBurstMinWaiting = 4;
inline constexpr int kBurstMaxPasses  = 3;

inline constexpr bool should_yield_cold_group_for_decode(
    bool has_live_decoders,
    bool burst_active,
    int  cumulative_burst_passes
) noexcept {
    if (!has_live_decoders) return false;
    if (!burst_active) return true;
    return cumulative_burst_passes >= kBurstMaxPasses;
}

inline constexpr bool should_defer_decode_for_burst(
    bool burst_enabled,
    bool suspended,
    bool hold_prefill,
    bool next_is_ultralong,
    int  pending_ul_decode,
    int  ran_prefill_passes,
    int  waiting_non_ul_prefills,
    int  cumulative_burst_passes
) noexcept {
    if (!burst_enabled || suspended || hold_prefill || next_is_ultralong || pending_ul_decode > 0 ||
        ran_prefill_passes <= 0) {
        return false;
    }
    return waiting_non_ul_prefills >= kBurstMinWaiting &&
           cumulative_burst_passes < kBurstMaxPasses;
}

// One suspendable call on a private stack. Caller and body always run on the same OS thread (the
// engine driver), so thread-local CUDA and C++ runtime state is shared as in a plain call.
#if defined(__APPLE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations" // ucontext, host tests only
#endif
class Coroutine {
public:
    enum class State { Idle, Suspended, Done };

    Coroutine() = default;
    Coroutine(const Coroutine&) = delete;
    Coroutine& operator=(const Coroutine&) = delete;
    ~Coroutine() {
        abort();
        if (stack_) ::munmap(stack_, map_bytes_);
    }

    bool suspended() const noexcept { return state_ == State::Suspended; }
    bool result() const noexcept { return result_; }

    // Runs `body` until its first yield() or its return. Rethrows what the body throws.
    State start(std::function<bool()> body) {
        if (state_ == State::Suspended || !ensure_stack() || ::getcontext(&body_ctx_) != 0) {
            result_ = false;
            return state_ == State::Suspended ? state_ : (state_ = State::Done);
        }
        body_ = std::move(body);
        error_ = nullptr;
        abort_ = false;
        result_ = false;
        body_ctx_.uc_stack.ss_sp = static_cast<char*>(stack_) + guard_bytes_;
        body_ctx_.uc_stack.ss_size = map_bytes_ - guard_bytes_;
        body_ctx_.uc_link = nullptr;
        const auto self = reinterpret_cast<uintptr_t>(this);
        ::makecontext(&body_ctx_, reinterpret_cast<void (*)()>(&Coroutine::entry), 2,
                      static_cast<unsigned>(uint64_t(self) >> 32), static_cast<unsigned>(self));
        return switch_in();
    }

    State resume() { return state_ == State::Suspended ? switch_in() : state_; }

    // Unwinds a suspended body: its yield() returns false and its scope guards run normally.
    void abort() noexcept {
        if (state_ != State::Suspended) return;
        abort_ = true;
        try {
            while (state_ == State::Suspended) (void)switch_in();
        } catch (...) {
        }
        result_ = false;
    }

    // Called by the body. False means: return now, without any further collective.
    bool yield() noexcept {
        if (abort_) return false;
        state_ = State::Suspended;
        ::swapcontext(&body_ctx_, &caller_ctx_);
        return !abort_;
    }

private:
    static void entry(unsigned hi, unsigned lo) {
        auto* self = reinterpret_cast<Coroutine*>(uintptr_t((uint64_t(hi) << 32) | uint64_t(lo)));
        try {
            self->result_ = self->body_();
        } catch (...) {
            self->result_ = false;
            self->error_ = std::current_exception();
        }
        self->state_ = State::Done;
        ::setcontext(&self->caller_ctx_);
    }

    State switch_in() {
        ::swapcontext(&caller_ctx_, &body_ctx_);
        if (state_ == State::Done) {
            body_ = nullptr;
            if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        }
        return state_;
    }

    bool ensure_stack() noexcept {
        if (stack_) return true;
        const size_t page = size_t(std::max<long>(4096, ::sysconf(_SC_PAGESIZE)));
        guard_bytes_ = page;
        map_bytes_ = (size_t(8) << 20) + page; // committed on first touch
        void* p = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) return false;
        if (::mprotect(p, guard_bytes_, PROT_NONE) != 0) {
            ::munmap(p, map_bytes_);
            return false;
        }
        stack_ = p;
        return true;
    }

    ucontext_t caller_ctx_{};
    ucontext_t body_ctx_{};
    std::function<bool()> body_;
    std::exception_ptr error_;
    void* stack_ = nullptr;
    size_t map_bytes_ = 0;
    size_t guard_bytes_ = 0;
    State state_ = State::Idle;
    bool abort_ = false;
    bool result_ = false;
};
#if defined(__APPLE__)
#pragma clang diagnostic pop
#endif

} // namespace ds41::prefill_slice
