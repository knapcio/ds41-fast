#pragma once
// ============================================================================
// include/ds41_prefill_pingpong.hpp — Pass 15H Lossless 0-ULP Dual-Microbatch
//   A/B Prefill Ping-Pong Planner, Stream/Event DAG Orchestrator, Memory
//   Budget Verifier, Calibrated 4-Spark GB10+RoCE Timeline Simulator &
//   Bit-Exact Reference Parity Engine (Blackwell GB10 sm_121a)
//
// Clean-room header-only C++17 library in `namespace ds41::pingpong`.
// Zero CUDA runtime dependency required for host compilation & verification.
//
// Architectural motivation (live 4-Spark GB10 M=8192 L=20 X-ray = 917.8 ms):
//   Every prefill layer executes 3 heavy 200G ConnectX-7 RoCE collectives:
//     1. `wo_a -> wo_b` All-to-All (`12.375 MiB/L`, ~20 ms / 20L exposed)
//     2. `sp_moe_ag` Packed MoE AllGather (`33.03 MB/L`, ~60 ms / 20L exposed)
//     3. `w2_rs` FP32 ReduceScatter (`125.83 MB/L`, ~113 ms / 20L pure wire;
//        ~30 ms / 20L Band-3 tail exposed even with 4-band overlap SM_RESERVE=8)
//
// Dual-Microbatch A/B Ping-Pong splits a chunk `M >= 4096` into two causal
// halves `A = [0, M/2)` and `B = [M/2, M)` across `stream_compute_` (40 SMs
// when overlapping, 48 SMs when uncontested) and `stream_comm_` (8 SMs):
//
//   CRITICAL 0-ULP CAUSAL INVARIANTS (formally verified by `verify_dag_invariants`):
//     1. `A`'s CSA2 KV write (`comp_kv` + `idx_k` on KV-source layers {2,8,14,20})
//        AND `A`'s SWA-128 `win_ring_commit` (after `FlashAttn_A` reads pre-chunk
//        `win_ring`) strictly precede `B`'s `Indexer` and `FlashAttention`.
//     2. `B`'s `mHC_pre + attn_norm + wq_a + wkv + wq_b` does NOT depend on
//        `A`'s KV or `A`'s `wo_a2a`, so `B` QKV overlaps 100% with `A wo_a2a`.
//     3. ALL RoCE collectives execute strictly sequentially in deterministic
//        lockstep order on the SINGLE `stream_comm_` across all 4 ranks ->
//        ZERO RoCE sequence collision, ZERO CRS812 switch incast, 0-ULP exact!
//     4. Disjoint logical buffer ownership across all unordered DAG node pairs
//        -> ZERO read-write or write-write hazards.
//
// Two lossless ping-pong modes (honest 384-expert MXFP4 cold-weight trade-off):
//   - Mode 1 (`kAttnPingPongUnifiedMoe`): A/B ping-pong across Attention
//     (hiding `A wo_a2a`, `A sp_moe_ag`, `B wo_a2a`, and `w2_rs Band3_B` behind
//     next-layer `A`), then MERGE `A+B` into ONE unified `M`-token MoE pass
//     (reads 384 cold MXFP4 experts ONLY ONCE — optimal at M=8192!).
//   - Mode 2 (`kFullPingPong`): Full A/B ping-pong across Attention + MoE +
//     cross-layer `L -> L+1`, hiding ~97% of ALL 3 collectives (`wo_a2a`,
//     `sp_moe_ag`, `w2_rs`). Optimal at M=16384 (`8192 A + 8192 B`), where each
//     microbatch is compute-bound (128 tok/expert, 45.6 TF L2 sweet spot) and
//     avoids unsplit 16K's 24 MiB L2 spill!
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

namespace ds41::pingpong {

// ============================================================================
// 0. Architectural & Wire-Byte Constants (4x GB10 sm_121a + 200G ConnectX-7)
// ============================================================================

inline constexpr int32_t kGb10SmCount             = 48;
inline constexpr int32_t kDefaultSmReserveComm    = 4;     // Pass 15R GB10 receipt: 44 SMs compute, 4 SMs comm (>=16 CDFP-16 CTAs fit on 4 SMs)
inline constexpr int32_t kMaxSmReserveComm        = 16;
inline constexpr int32_t kDefaultW2Bands          = 4;     // 4 x 1280 cols = 5120
inline constexpr int32_t kMinPingPongChunkTokens  = 3584;  // Minimum eligible chunk for explicit Mode 1/2/4 & DAG builder
inline constexpr int32_t kAutoPingPongMinTokens   = 7168;  // Unified with kGlpPingPongMinTokens: Mode 0 beats Mode 1 at 4K by -42..-62ms under CQSP-64 + Direct-MR; Mode 4 wins for M >= 8193!
// With an active GLP vector. On four nodes, ping-pong loses 9 % at 3.9K rows and gains 5 % at 7.9K and 9-10 % from 16K.
inline constexpr int32_t kGlpPingPongMinTokens    = 7168;
inline constexpr int32_t kHybrid16kMinTokens      = 8193;  // Mode 4 Hybrid-16K default threshold (M >= 8193)
inline constexpr int32_t kScaleTileAlignRows      = 128;   // cuBLASLt 128x4 UE8M0 tile height
inline constexpr int32_t kSpWoA2aRowBytes         = 2112;  // 2048 FP8 + 64 UE8M0 scales
inline constexpr int32_t kSingleBatchMoeAgRowBytes = 5328; // No alignment pad on the legacy path
inline constexpr int32_t kSpMoeAgRowBytes         = 5376;  // 5120 FP8 + 160 sc + 24 eids + 24 rw + 48 pad
inline constexpr double  kRoceUniBwGBs            = 22.25; // 200G ConnectX-7 sustained uni GB/s

inline constexpr bool is_index_source_layer(int32_t layer) noexcept {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20 ||
           layer == 24 || layer == 28 || layer == 32 || layer == 36;
}

// ============================================================================
// 1. Enums, Configuration & Microbatch Split
// ============================================================================

enum class PingPongMode : uint8_t {
    kSingleBatch            = 0, // Unsplit chunk + 4-band W2 overlap
    kAttnPingPongUnifiedMoe = 1, // Mode 1: A/B Attn ping-pong + unified MoE (1x expert read)
    kFullPingPong           = 2, // Mode 2: Full A/B Attn + MoE + cross-layer ping-pong
    kAuto                   = 3, // Policy auto-select based on M & MemAvailable
    kHybrid16kW1W3          = 4, // Pass 16A: A/B Attn -> Unified W1W3 (1x cold weights!) -> Split W2 A + RS A <-> W2 B + RS B
};

inline const char* mode_name(PingPongMode m) noexcept {
    switch (m) {
        case PingPongMode::kSingleBatch:            return "SingleBatch";
        case PingPongMode::kAttnPingPongUnifiedMoe: return "Mode1_AttnPingPong_UnifiedMoE";
        case PingPongMode::kFullPingPong:           return "Mode2_FullPingPong";
        case PingPongMode::kAuto:                   return "Auto";
        case PingPongMode::kHybrid16kW1W3:          return "Mode4_Hybrid16K_UnifiedW1W3_SplitW2";
    }
    return "Unknown";
}

enum class MicrobatchId : uint8_t {
    kUnified = 0, // Whole chunk [0, M)
    kA       = 1, // First causal half [0, M_a)
    kB       = 2, // Second causal half [M_a, M)
};

inline const char* mb_name(MicrobatchId mb) noexcept {
    switch (mb) {
        case MicrobatchId::kUnified: return "U";
        case MicrobatchId::kA:       return "A";
        case MicrobatchId::kB:       return "B";
    }
    return "?";
}

enum class StreamId : uint8_t {
    kCompute = 0, // stream_compute_ (48 SMs solo, 40 SMs during comm overlap)
    kComm    = 1, // stream_comm_ (8 SMs reserved, strictly serialized RoCE)
};

enum class StageKind : uint8_t {
    kMhcPreQkv = 0,         // mHC_pre + attn_norm + act_quant + wq_a + wkv + q_norm + kv_norm + wq_b + rope
    kKvWrite,               // KV-source layers {2,8,14,20}: comp_kv + idx_k append to paged KV pool
    kIdxFlashAttnWinCommit, // Indexer + FlashAttn (SWA-128 + CSA2 Top-512) + win_ring_commit + wo_a + pack
    kCommWoA2a,             // 4-rank Token-Owner All-to-All (2112 B/row) on stream_comm_
    kWoBMhcPostRouterPack,  // wo_b (4x) + reduce4 + mHC_post_attn + ffn_norm + router + topk6 + pack_moe_ag
    kCommSpMoeAg,           // 4-rank Packed MoE AllGather (5376 B/row for A/B) on stream_comm_
    kUnpackMoeSharedW1W3,   // unpack_moe_ag + shared_w1w3 (and CSR pack in Full/Single mode)
    kCsrPackUnified,        // Unified CSR histogram/scan/scatter over merged [0..M) (Mode 1)
    kRoutedW1W3,            // Routed 384-expert MXFP4 W1+W3+SwiGLU+Quant
    kRoutedW2Band,          // Shared W2 + Routed 384-expert MXFP4 W2 (single band or full)
    kCommW2Rs,              // 4-rank FP32 ReduceScatter -> RNE BF16 on stream_comm_
    kStitchMhcPostFfn,      // Band stitch (if banded) + mHC_post_ffn residual update
};

inline const char* stage_name(StageKind s) noexcept {
    switch (s) {
        case StageKind::kMhcPreQkv:             return "mHC_pre+QKV";
        case StageKind::kKvWrite:               return "KV_write";
        case StageKind::kIdxFlashAttnWinCommit: return "Idx+FlashAttn+winCommit+wo_a";
        case StageKind::kCommWoA2a:             return "COMM_wo_a2a";
        case StageKind::kWoBMhcPostRouterPack:  return "wo_b+mHC_post+router+pack";
        case StageKind::kCommSpMoeAg:           return "COMM_sp_moe_ag";
        case StageKind::kUnpackMoeSharedW1W3:   return "unpack_moe+shared_w1w3";
        case StageKind::kCsrPackUnified:        return "CSR_pack_unified";
        case StageKind::kRoutedW1W3:            return "routed_w1w3";
        case StageKind::kRoutedW2Band:          return "routed_w2";
        case StageKind::kCommW2Rs:              return "COMM_w2_rs";
        case StageKind::kStitchMhcPostFfn:      return "stitch+mHC_post_ffn";
    }
    return "unknown";
}

inline constexpr bool is_comm_stage(StageKind s) noexcept {
    return s == StageKind::kCommWoA2a ||
           s == StageKind::kCommSpMoeAg ||
           s == StageKind::kCommW2Rs;
}

// Logical buffer bitmask for formal static hazard / data-race verification.
enum BufBit : uint32_t {
    kBufNone          = 0u,
    kBufH4A           = 1u << 0,  // Residual stream h4 half A (SP-sharded)
    kBufH4B           = 1u << 1,  // Residual stream h4 half B (SP-sharded)
    kBufAttnScratch   = 1u << 2,  // d_q_local_ / d_o_local_ / d_kv_win_cur_ / d_qr_ (shared, M/2!)
    kBufKvPoolA       = 1u << 3,  // Append-only paged CSA2 KV+idx_k slots for A
    kBufKvPoolB       = 1u << 4,  // Append-only paged CSA2 KV+idx_k slots for B
    kBufWinRing       = 1u << 5,  // 128-slot SWA sliding-window ring buffer
    kBufWoA2aA        = 1u << 6,  // Dedicated wo_a2a TX/RX staging for A
    kBufWoA2aB        = 1u << 7,  // Dedicated wo_a2a TX/RX staging for B
    kBufMoeAgStageA   = 1u << 8,  // Packed sp_moe_ag staging for A
    kBufMoeAgStageB   = 1u << 9,  // Packed sp_moe_ag staging for B
    kBufActFp8A       = 1u << 10, // MoE input (act_fp8, act_scale, eids, rw) slice A
    kBufActFp8B       = 1u << 11, // MoE input (act_fp8, act_scale, eids, rw) slice B
    kBufSharedActA    = 1u << 12, // Shared W1W3 output slice A
    kBufSharedActB    = 1u << 13, // Shared W1W3 output slice B
    kBufCsrAndMoeAct  = 1u << 14, // Routed CSR metadata + d_moe_act_fp8_/sc_
    kBufMoeOutA       = 1u << 15, // FP32 W2 output buffer A (or Bands 0..3 A-slice)
    kBufMoeOutB       = 1u << 16, // FP32 W2 output buffer B (or Bands 0..3 B-slice)
    kBufMoeOutBand0   = 1u << 17, // Band-0 FP32 W2 buffer (4-band Mode 0/1)
    kBufMoeOutBand1   = 1u << 18, // Band-1 FP32 W2 buffer
    kBufMoeOutBand2   = 1u << 19, // Band-2 FP32 W2 buffer
    kBufMoeOutBand3   = 1u << 20, // Band-3 FP32 W2 buffer
    kBufSubOutBf16A   = 1u << 21, // Reduced BF16 FFN output slice A
    kBufSubOutBf16B   = 1u << 22, // Reduced BF16 FFN output slice B
    kBufAttnOutBf16A  = 1u << 23, // Reduced BF16 Attention output slice A
    kBufAttnOutBf16B  = 1u << 24, // Reduced BF16 Attention output slice B
};

// Smallest chunk that runs ping-pong. The runtime, the Engram prefetch split and the prefix cache's
// chunk class all use this value. DS41_PREFILL_PINGPONG_MIN_M overrides it with and without GLP.
inline int32_t effective_min_rows(bool glp_steered) noexcept {
    const char* e = std::getenv("DS41_PREFILL_PINGPONG_MIN_M");
    if (e && e[0] != '\0') return std::max(64, std::atoi(e));
    return glp_steered ? kGlpPingPongMinTokens : kAutoPingPongMinTokens;
}

struct PingPongConfig {
    int32_t      total_tokens           = 8192;
    int32_t      hidden_size            = kHiddenSize;       // 5120 production; lowerable for toy parity tests
    int32_t      prefix_len             = 0;
    int32_t      start_layer            = 0;
    int32_t      num_layers             = kNumEncoderLayers; // 20 (encoder) or 40 (full)
    int32_t      world_size             = kWorldSize;        // 4
    int32_t      sm_count               = kGb10SmCount;      // 48
    int32_t      sm_reserve_comm        = kDefaultSmReserveComm; // 8
    int32_t      w2_num_bands           = kDefaultW2Bands;   // 4
    int32_t      min_pingpong_tokens    = kMinPingPongChunkTokens; // Minimum eligible chunk for explicit Mode 1/2/4 (lowerable for unit tests)
    int32_t      auto_min_pingpong_tokens = kAutoPingPongMinTokens; // Mode 1 for 7168 <= M <= 8192, Mode 4 for M >= 8193 (live 4-Spark A/B verified)
    bool         sp_active              = true;
    uint64_t     worst_rank_free_mib    = 16384;
    uint64_t     hard_ram_floor_mib     = kHardMinFreeRamMiB; // 8192 MiB hard floor
    PingPongMode requested_mode         = PingPongMode::kAuto;
    bool         hybrid_16k_w1w3        = true; // Default ON: DS41_PREFILL_HYBRID_16K_W1W3=0 to disable
    int32_t      hybrid_16k_min_tokens  = kHybrid16kMinTokens; // Mode 4 beats Mode 0/1 from M >= 8193 (10K..16K), while Mode 1 wins 7168..8192!
    bool         h16_asym_split         = true;  // Pass 21A: Asymmetric (Ma=9344, Mb=7040 @ 16K) to hide WAIT_moe_ag_B!
    int32_t      h16_ma_tokens          = 0;     // Pass 21A: Optional explicit Ma override (DS41_H16_MA_TOKENS, 0=auto)
    bool         runtime_checks_scratch = false;
    int32_t      preallocated_scratch_mb = 0;    // Cluster-agreed already-allocated ping-pong MB capacity (0 = none)

    static PingPongConfig from_env() noexcept {
        PingPongConfig cfg;
        // Both boot and forward call ensure_pingpong_scratch after selecting
        // geometry. It checks every buffer and its actual row capacity, then
        // charges the 8 GiB floor only on allocation. Forward also votes on
        // success across ranks. Engine prefetch must predict the same split.
        cfg.runtime_checks_scratch = true;
        if (const char* e = std::getenv("DS41_PREFILL_PINGPONG")) {
            if (e[0] != '\0') {
                if (std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0) {
                    cfg.requested_mode = PingPongMode::kAuto;
                } else {
                    const int v = std::atoi(e);
                    if (v <= 0)      cfg.requested_mode = PingPongMode::kSingleBatch;
                    else if (v == 1) cfg.requested_mode = PingPongMode::kAttnPingPongUnifiedMoe;
                    else if (v == 4) cfg.requested_mode = PingPongMode::kHybrid16kW1W3;
                    else             cfg.requested_mode = PingPongMode::kFullPingPong;
                }
            }
        }
        if (const char* e = std::getenv("DS41_PREFILL_HYBRID_16K_W1W3")) {
            if (e[0] != '\0') {
                cfg.hybrid_16k_w1w3 = (std::atoi(e) != 0);
            }
        }
        if (const char* e = std::getenv("DS41_PREFILL_HYBRID_16K_MIN_M")) {
            if (e[0] != '\0') {
                const int v = std::atoi(e);
                if (v >= 256) cfg.hybrid_16k_min_tokens = v;
            }
        }
        if (const char* e = std::getenv("DS41_H16_ASYM_SPLIT")) {
            if (e[0] != '\0') {
                cfg.h16_asym_split = (std::atoi(e) != 0);
            }
        }
        if (const char* e = std::getenv("DS41_H16_MA_TOKENS")) {
            if (e[0] != '\0') {
                const int v = std::atoi(e);
                if (v >= 128) cfg.h16_ma_tokens = v;
            }
        }
        if (const char* e = std::getenv("DS41_PREFILL_PINGPONG_MIN_M")) {
            if (e[0] != '\0') {
                const int v = std::max(64, std::atoi(e));
                cfg.min_pingpong_tokens = v;
                cfg.auto_min_pingpong_tokens = v;
            }
        }
        if (const char* e = std::getenv("DS41_W2_OVERLAP_SM_RESERVE")) {
            if (e[0] != '\0') {
                int v = std::atoi(e);
                if (v < 0) v = 0;
                if (v > kMaxSmReserveComm) v = kMaxSmReserveComm;
                cfg.sm_reserve_comm = v;
            }
        }
        return cfg;
    }

    int32_t overlap_compute_sms() const noexcept {
        const int32_t r = std::max<int32_t>(0, std::min<int32_t>(sm_reserve_comm, sm_count - 1));
        return std::max<int32_t>(1, sm_count - r);
    }
};

struct MicrobatchSplit {
    int32_t total_tokens = 0;
    int32_t a_offset     = 0;
    int32_t a_tokens     = 0;
    int32_t b_offset     = 0;
    int32_t b_tokens     = 0;
    bool    valid        = false;
    bool    even_aligned = false; // Required for CSA2 2:1 KV compressor carry cleanliness
    bool    sp4_aligned  = false; // Required for 4-way SP sharding
    bool    tile128_ok   = false; // Required for cuBLASLt 128x4 SFA tiles at M >= 256
};

// Rows A must be a multiple of. Four ranks: 128-row tiles (a multiple of 4). Three ranks: 384, so that
// A / 3 is itself a multiple of 128. Chunks below 256 rows use the SP half alignment only.
inline constexpr int32_t split_align_rows(int32_t total_tokens, bool sp_active, int32_t world) noexcept {
    if (total_tokens >= 256) return (sp_active && world == 3) ? 3 * kScaleTileAlignRows : kScaleTileAlignRows;
    return sp_active ? tp::sp_half_align(world) : 2;
}

inline MicrobatchSplit compute_microbatch_split(
    int32_t total_tokens,
    bool sp_active = true,
    int32_t min_tokens = kMinPingPongChunkTokens,
    int32_t world = kWorldSize
) noexcept {
    MicrobatchSplit s;
    s.total_tokens = total_tokens;
    if (total_tokens < std::max<int32_t>(2, min_tokens)) {
        return s;
    }
    const int32_t align = split_align_rows(total_tokens, sp_active, world);
    const int32_t sp_align = tp::sp_half_align(world);
    // Pass 22A: Round Ma to the NEAREST multiple of `align` (instead of flooring `total_tokens/2`).
    // Keeps |Ma - Mb| <= align and prevents odd-M Half-B from crossing L2/W2 thresholds
    // (e.g. M=16380: 8192+8188 instead of 8064+8316>8192; M=16115: 8064+8051 instead of 7936+8179;
    // M=8179: 4096+4083 instead of 3968+4211>4096) while preserving Ma % 128 == 0 & 0-ULP parity!
    int32_t ma = ((total_tokens / 2 + align / 2) / align) * align;
    if (ma >= total_tokens || (sp_active && (total_tokens - ma) < 12 && total_tokens >= 24)) {
        ma = ((total_tokens / 2) / align) * align;
    }
    if (ma <= 0) ma = sp_active ? (total_tokens / 2 / sp_align) * sp_align : ((total_tokens / 2) & ~1);
    const int32_t mb = total_tokens - ma;
    if (ma <= 0 || mb <= 0) return s;

    s.a_offset     = 0;
    s.a_tokens     = ma;
    s.b_offset     = ma;
    s.b_tokens     = mb;
    s.even_aligned = ((ma & 1) == 0) && ((mb & 1) == 0);
    s.sp4_aligned  = ((ma & 3) == 0) && ((mb & 3) == 0);
    s.tile128_ok   = (total_tokens < 256) || (((ma % kScaleTileAlignRows) == 0) && ((mb % kScaleTileAlignRows) == 0));
    // Pass 15R: Microbatch A is always even (and % 4 == 0 when SP4 is active; % 128 == 0 for M >= 256)
    // so A has zero CSA2 2:1 carry into B and exact rank-uniform quarters. Microbatch B natively
    // supports ANY remainder Mb % 4 in {0, 1, 2, 3} via Mb_sp_stride = (Mb + 3) / 4 & Mb_pad = 4 * Mb_sp_stride!
    // Three ranks keep the same two properties with A % 6 == 0 and tp::sp_stride(B, 3).
    s.valid        = ((ma & 1) == 0) && (!sp_active || (ma % sp_align) == 0);
    return s;
}

// One all-gather round of the GPU ring and of the host path (kRingSlotTxBytes).
inline constexpr size_t kSlotBytesPerRound = 12u * 1024u * 1024u;

// The local B quarter is ready on the router stream. Only split the
// strided shared GEMM if all nonempty slices keep the BINV >1024 path
// and their output scale offsets remain 16-byte aligned. A row has 18 scale
// bytes at expert width 576 (four ranks), so the stride must divide by 8. At
// width 768 (three ranks) it has 24, and any even stride will do.
struct LocalBRows {
    int first = 0;
    int count = 0;
};

inline constexpr LocalBRows local_b_rows(int mb, int rank, bool skips_self, int world = kWorldSize) noexcept {
    if (!skips_self || mb <= 0 || mb > 16384 || !tp::sp_capable(world) || rank < 0 || rank >= world) return {};
    const int q = static_cast<int>(tp::sp_stride(mb, world));
    const int mask = world == 3 ? 1 : 7;
    if ((q & mask) || mb - (world - 1) * q <= 1024) return {};
    return {rank * q, rank == world - 1 ? mb - (world - 1) * q : q};
}

// Default of DS41_PP_LOCAL_B. Four ranks: together with one of the two schedules it was measured with. Three
// ranks: always, because a third of B is a larger share than a quarter. It moves work of this rank only.
inline constexpr bool local_b_default(int world, bool native_p24a, bool p39e_overlap) noexcept {
    return world == 3 || native_p24a || p39e_overlap;
}

// Pass 21A: Asymmetric (Ma > Mb) split for Mode 4 (H16=1) to hide WAIT_moe_ag_B.
// Shrinks COMM6 (B moe_ag) while growing A's overlapped compute (unpack_A + shared_w1w3_A + hoisted shared_w2_A),
// while strictly respecting:
//   1. Single-chunk 1-round RDMA AllGather bound: (Ma/4) * kSpMoeAgRowBytes <= max_moe_ag_q_bytes (12 MiB -> Ma <= 9344!)
//   2. Ma % 128 == 0, even Ma_sp_stride (and even Mb_sp_stride when M % 8 == 0) for local-pair 2:1 comp_kv
//   3. skip_h4b disjoint quarter bounds: 2 * Ma_sp_stride <= Ma && 2 * Mb_sp_stride <= Mb
//   4. Mb >= 1024 so B's attention still completely hides COMM4 (A moe_ag)!
// At M=16384: Ma=9216, Mb=7168 (Ma_sp=2304 = 18 exact 128-row tiles, Mb_sp=1792 = 14 exact 128-row tiles;
// 32 total tiles vs 33 at 9344/7040, +200..300 tok/s across 32K..256K cold prefill).
// Three ranks send A / 3 rows each, 15.75 MiB at A = 9216, which does not fit one 12 MiB round. They use
// two rounds instead of a smaller A: 9216/7168 is also their split (3072 rows per rank in A).
inline MicrobatchSplit compute_h16_asymmetric_split(
    int32_t total_tokens,
    bool sp_active = true,
    int32_t min_tokens = kMinPingPongChunkTokens,
    int32_t explicit_ma = 0,
    size_t max_moe_ag_q_bytes = kSlotBytesPerRound,
    int32_t world = kWorldSize
) noexcept {
    const MicrobatchSplit sym = compute_microbatch_split(total_tokens, sp_active, min_tokens, world);
    if (!sym.valid || !sp_active || total_tokens < 12288) {
        return sym;
    }
    const int32_t align = split_align_rows(total_tokens, sp_active, world); // 128: Ma % 8 == 0 and Ma_sp_stride % 2 == 0!
    const int32_t sp_world = tp::sp_layout_world(world);
    const size_t ag_rounds = world == 3 ? 2u : 1u;
    const int32_t max_q_rows = static_cast<int32_t>(
        ag_rounds * (max_moe_ag_q_bytes / static_cast<size_t>(kSpMoeAgRowBytes)));
    const int32_t max_ma_rdma = ((max_q_rows * sp_world) / align) * align;
    const int32_t max_ma_mb   = ((total_tokens - 1024) / align) * align;
    const int32_t max_ma      = std::min(max_ma_rdma, max_ma_mb);
    if (max_ma <= sym.a_tokens) {
        return sym;
    }

    int32_t target_ma = (explicit_ma > 0)
        ? ((explicit_ma / align) * align)
        : (((total_tokens * 563) / 1000) / align) * align;
    if (target_ma > max_ma) target_ma = max_ma;
    if (target_ma < sym.a_tokens) target_ma = sym.a_tokens;

    auto legal_ma = [&](int32_t ma) noexcept -> bool {
        const int32_t mb = total_tokens - ma;
        if (ma < 1024 || mb < 1024) return false;
        if ((ma % align) != 0) return false;
        const int32_t ma_sp = static_cast<int32_t>(tp::sp_stride(ma, sp_world));
        const int32_t mb_sp = static_cast<int32_t>(tp::sp_stride(mb, sp_world));
        if ((ma_sp & 1) != 0) return false;
        if ((total_tokens % 8) == 0 && (mb_sp & 1) != 0) return false;
        if (2 * ma_sp > ma || 2 * mb_sp > mb) return false;
        if ((sp_world - 1) * mb_sp > mb) return false; // Guarantees last-rank-only odd-M padding in Direct-MR!
        return true;
    };

    int32_t chosen_ma = target_ma;
    while (chosen_ma > sym.a_tokens && !legal_ma(chosen_ma)) {
        chosen_ma -= align;
    }
    if (chosen_ma <= sym.a_tokens || !legal_ma(chosen_ma)) {
        return sym;
    }

    MicrobatchSplit s{};
    const int32_t mb = total_tokens - chosen_ma;
    s.total_tokens = total_tokens;
    s.a_offset     = 0;
    s.a_tokens     = chosen_ma;
    s.b_offset     = chosen_ma;
    s.b_tokens     = mb;
    s.even_aligned = ((chosen_ma & 1) == 0) && ((mb & 1) == 0);
    s.sp4_aligned  = ((chosen_ma & 3) == 0) && ((mb & 3) == 0);
    s.tile128_ok   = ((chosen_ma % align) == 0) && ((mb % align) == 0);
    s.valid        = true;
    return s;
}

// ============================================================================
// 2. Exact Per-Rank Scratch Memory Budget & 8192 MiB Hard RAM Floor Verifier
// ============================================================================

struct PingPongMemoryBudget {
    PingPongMode mode                  = PingPongMode::kSingleBatch;
    int32_t      total_tokens          = 0;
    int32_t      mb_tokens             = 0; // M for SingleBatch, max(M_a, M_b) for Mode 1/2
    uint64_t     h4_and_mhc_bytes      = 0; // Sharded M/4 residual h4 + mHC coeffs
    uint64_t     x_norm_bytes          = 0; // Sharded M/4 BF16 x_norm
    uint64_t     act_fp8_router_bytes  = 0; // [M, 5120] FP8 + [M, 160] sc + eids/rw (A/B disjoint halves)
    uint64_t     attn_scratch_bytes    = 0; // q_local + o_local + kv_win_cur + qr (HALVED in Mode 1/2!)
    uint64_t     comm_staging_bytes    = 0; // Dedicated wo_a2a + sp_moe_ag + w2_rs buffers
    uint64_t     moe_inter_bytes       = 0; // d_moe_act_fp8_/sc_ + shared_act + CSR metadata
    uint64_t     cublaslt_ws_bytes     = 0; // 18 MiB cuBLASLt + swizzled SFA
    uint64_t     total_bytes           = 0;
    uint64_t     baseline_8k_bytes     = 0;
    int64_t      delta_vs_8k_mib       = 0; // Signed MiB delta vs Single-8K baseline
    uint64_t     worst_rank_free_mib   = 0;
    uint64_t     projected_free_mib    = 0; // After accounting for any positive delta over 8K baseline
    uint64_t     hard_floor_mib        = kHardMinFreeRamMiB;
    bool         ram_floor_ok          = true;

    uint64_t total_mib() const noexcept {
        return (total_bytes + (1ULL << 20) - 1ULL) >> 20;
    }
};

inline PingPongMemoryBudget estimate_memory_budget(
    PingPongMode mode,
    int32_t M,
    bool sp_active = true,
    uint64_t worst_rank_free_mib = 16384,
    uint64_t hard_floor_mib = kHardMinFreeRamMiB,
    int32_t max_mb_tokens_override = 0,
    bool runtime_checks_scratch = false,
    int32_t preallocated_scratch_mb = 0,
    int32_t world = kWorldSize
) noexcept {
    PingPongMemoryBudget b;
    b.mode = (mode == PingPongMode::kAuto) ? PingPongMode::kSingleBatch : mode;
    b.total_tokens = M;
    b.worst_rank_free_mib = worst_rank_free_mib;
    b.hard_floor_mib = hard_floor_mib;
    if (M <= 0) {
        b.projected_free_mib = worst_rank_free_mib;
        b.ram_floor_ok = (worst_rank_free_mib >= hard_floor_mib);
        return b;
    }

    const bool split = (b.mode == PingPongMode::kAttnPingPongUnifiedMoe ||
                        b.mode == PingPongMode::kFullPingPong ||
                        b.mode == PingPongMode::kHybrid16kW1W3);
    const int32_t m_mb_default = split ? ((M + 1) / 2) : M;
    const int32_t m_mb = (split && max_mb_tokens_override > m_mb_default && max_mb_tokens_override <= M)
        ? max_mb_tokens_override
        : m_mb_default;
    b.mb_tokens = m_mb;

    const uint64_t m_u    = static_cast<uint64_t>(M);
    const uint64_t m_mb_u = static_cast<uint64_t>(m_mb);
    const int sp_world    = tp::sp_layout_world(world);
    const uint64_t m_sp   = sp_active ? static_cast<uint64_t>(tp::sp_stride(M, sp_world)) : m_u;
    const uint64_t inter  = static_cast<uint64_t>(tp::moe_inter_range(0, sp_world).size()); // 576 / 768
    const uint64_t q_cols = static_cast<uint64_t>(tp::max_heads(sp_world)) * kHeadDim;      // 8192 / 12288

    // 1. Residual h4 [m_sp, 4, 5120] BF16 (2 copies A/B-step) + mHC coeffs (~32B/row)
    b.h4_and_mhc_bytes = m_sp * (2ULL * static_cast<uint64_t>(kHcMult) * kHiddenSize * 2ULL + 128ULL);

    // 2. x_norm [m_sp, 5120] BF16 + sub_out_bf16 [m_sp, 5120] BF16 (attn + ffn, disjoint A/B halves)
    b.x_norm_bytes = m_sp * static_cast<uint64_t>(kHiddenSize) * 2ULL * 3ULL;

    // 3. MoE FP8 activation + UE8M0 scales + Top-6 router (eids + rw):
    //    In Mode 1 & Mode 2, A owns [0..M/2) and B owns [M/2..M) -> SAME total bytes as unsplit M!
    b.act_fp8_router_bytes =
        m_u * static_cast<uint64_t>(kHiddenSize + (kHiddenSize / 32) + kTopK * 8);

    // 4. Attention scratch (q_local [m_attn, 8192] BF16 + o_local [m_attn, 8192] BF16 +
    //    kv_win_cur [m_attn, 512] BF16 + qr [m_attn, 1280] BF16 + iq [m_attn, 4096] BF16):
    //    ONLY ONE microbatch runs Attention on stream_compute_ at a time -> HALVED in Mode 1 & Mode 2!
    const uint64_t attn_row_bytes =
        (q_cols + q_cols + 512ULL + 1280ULL + 4096ULL) * 2ULL; // 44,544 B/row on four ranks
    b.attn_scratch_bytes = m_mb_u * attn_row_bytes;

    // 5. Dedicated communication staging buffers (zero-alias with concurrent compute!):
    //    - SingleBatch: w2_rs FP32 [M, 5120] (4 bands x [M, 1280]) + BF16 band out [m_sp, 5120]
    //      (wo_a2a and sp_moe_ag alias idle d_q_local_/d_o_local_ when sequential).
    //    - Mode 1 & Mode 2:
    //      * wo_a2a TX+RX double-buffered for A/B: 2 * (m_mb * 2112) B
    //      * sp_moe_ag packed staging (double-buffered A/B): 2 * (m_mb * 5376) B
    //      * w2_rs FP32: [M, 5120] FP32 (A owns [0..M/2) and B owns [M/2..M), SAME as SingleBatch!)
    //      * sub_out_band_bf16: [m_sp, 5120] BF16
    const uint64_t w2_rs_f32_bytes = m_u * static_cast<uint64_t>(kHiddenSize) * 4ULL;
    const uint64_t sub_band_bf16   = m_sp * static_cast<uint64_t>(kHiddenSize) * 2ULL;
    if (split) {
        const uint64_t wo_a2a_stage  = 2ULL * m_mb_u * static_cast<uint64_t>(kSpWoA2aRowBytes);
        const uint64_t moe_ag_stage  = 2ULL * m_mb_u * static_cast<uint64_t>(kSpMoeAgRowBytes);
        b.comm_staging_bytes = wo_a2a_stage + moe_ag_stage + w2_rs_f32_bytes + sub_band_bf16;
    } else {
        b.comm_staging_bytes = w2_rs_f32_bytes + sub_band_bf16;
    }

    // 6. MoE intermediates:
    //    d_moe_act_fp8_ [m_moe * TopK, 576] + scales [m_moe * TopK, 18] + shared_act [M, 576] + CSR meta.
    //    Mode 2 runs MoE on M/2 at a time -> HALVES d_moe_act_fp8_!
    const uint64_t m_moe = (b.mode == PingPongMode::kFullPingPong) ? m_mb_u : m_u;
    const uint64_t moe_act_bytes =
        m_moe * static_cast<uint64_t>(kTopK) * (inter + (inter / 32) + 16);
    const uint64_t shared_act_bytes =
        m_u * (inter + (inter / 32));
    b.moe_inter_bytes = moe_act_bytes + shared_act_bytes;

    // 7. cuBLASLt workspace (16 MiB) + L2-resident swizzled SFA (2 MiB)
    b.cublaslt_ws_bytes = 18ULL * 1024ULL * 1024ULL;

    b.total_bytes = b.h4_and_mhc_bytes + b.x_norm_bytes + b.act_fp8_router_bytes +
                    b.attn_scratch_bytes + b.comm_staging_bytes + b.moe_inter_bytes +
                    b.cublaslt_ws_bytes;

    // Reference baseline: SingleBatch @ M=8192
    if (b.mode == PingPongMode::kSingleBatch && M == 8192) {
        b.baseline_8k_bytes = b.total_bytes;
    } else {
        const auto base8 = estimate_memory_budget(
            PingPongMode::kSingleBatch, 8192, sp_active, worst_rank_free_mib, hard_floor_mib,
            0, false, 0, world);
        b.baseline_8k_bytes = base8.total_bytes;
    }

    const int64_t cur_mib  = static_cast<int64_t>(b.total_mib());
    const int64_t base_mib = static_cast<int64_t>((b.baseline_8k_bytes + (1ULL << 20) - 1ULL) >> 20);
    b.delta_vs_8k_mib = cur_mib - base_mib;
    // The footprint delta is diagnostic, not an outstanding allocation.
    // Defer Mode 4 admission to the runtime's capacity-aware check. Standalone
    // planners without an allocator retain the conservative projection.
    if (b.mode == PingPongMode::kHybrid16kW1W3 && runtime_checks_scratch) {
        b.projected_free_mib = worst_rank_free_mib;
        b.ram_floor_ok = (worst_rank_free_mib >= hard_floor_mib);
        return b;
    }
    // When ping-pong scratch is already pre-allocated for >= m_mb rows (zero
    // new allocation), only require live headroom >= hard_floor_mib.
    if (split && preallocated_scratch_mb >= m_mb) {
        b.projected_free_mib = worst_rank_free_mib;
        b.ram_floor_ok = (worst_rank_free_mib >= hard_floor_mib);
        return b;
    }
    const uint64_t extra_mib = (b.delta_vs_8k_mib > 0) ? static_cast<uint64_t>(b.delta_vs_8k_mib) : 0ULL;
    b.projected_free_mib = (worst_rank_free_mib > extra_mib) ? (worst_rank_free_mib - extra_mib) : 0ULL;
    b.ram_floor_ok = (worst_rank_free_mib >= hard_floor_mib) && (b.projected_free_mib >= hard_floor_mib);
    return b;
}

// ============================================================================
// 3. Policy Selector (Mode Auto-Selection Respecting MoE Physics & RAM Floor)
// ============================================================================

struct ModeSelectionResult {
    PingPongMode         selected_mode = PingPongMode::kSingleBatch;
    MicrobatchSplit      split{};
    PingPongMemoryBudget budget{};
    bool                 downgraded_for_ram = false;
    std::string          reason;
};

inline ModeSelectionResult select_pingpong_mode(const PingPongConfig& cfg) {
    ModeSelectionResult res;
    res.split = compute_microbatch_split(cfg.total_tokens, cfg.sp_active, cfg.min_pingpong_tokens, cfg.world_size);

    auto pick_if_fits = [&](PingPongMode cand) -> bool {
        // Mode 2 has no W2 kernel for the expert width of three ranks (768). Modes 1 and 4 have P24A.
        if (cfg.world_size == 3 && cand == PingPongMode::kFullPingPong) return false;
        MicrobatchSplit cand_split = res.split;
        int32_t mb_ov = 0;
        if (cand == PingPongMode::kHybrid16kW1W3 && cfg.h16_asym_split) {
            const auto asym = compute_h16_asymmetric_split(
                cfg.total_tokens, cfg.sp_active, cfg.min_pingpong_tokens, cfg.h16_ma_tokens,
                kSlotBytesPerRound, cfg.world_size);
            if (asym.valid) {
                const int32_t asym_max_mb = std::max(asym.a_tokens, asym.b_tokens);
                const auto b_asym = estimate_memory_budget(
                    cand, cfg.total_tokens, cfg.sp_active, cfg.worst_rank_free_mib,
                    cfg.hard_ram_floor_mib, asym_max_mb, cfg.runtime_checks_scratch,
                    cfg.preallocated_scratch_mb, cfg.world_size);
                if (b_asym.ram_floor_ok) {
                    res.selected_mode = cand;
                    res.split = asym;
                    res.budget = b_asym;
                    return true;
                }
            }
        }
        const auto b = estimate_memory_budget(
            cand, cfg.total_tokens, cfg.sp_active, cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib,
            mb_ov, cfg.runtime_checks_scratch, cfg.preallocated_scratch_mb, cfg.world_size);
        if (b.ram_floor_ok) {
            res.selected_mode = cand;
            res.split = cand_split;
            res.budget = b;
            return true;
        }
        return false;
    };

    if (!cfg.sp_active || !tp::sp_capable(cfg.world_size) || !res.split.valid) {
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Below ping-pong eligibility (M < min_tokens, non-SP, or unaligned split)";
        return res;
    }

    if (cfg.requested_mode == PingPongMode::kSingleBatch) {
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Explicit SingleBatch requested";
        return res;
    }

    if (cfg.requested_mode == PingPongMode::kHybrid16kW1W3) {
        if (pick_if_fits(PingPongMode::kHybrid16kW1W3)) {
            res.reason = "Explicit Mode 4 (Pass 16A Hybrid Unified W1W3 + Split W2)";
            return res;
        }
        res.downgraded_for_ram = true;
        if (pick_if_fits(PingPongMode::kFullPingPong)) {
            res.reason = "Hybrid 16K exceeded 8192 MiB RAM floor -> downgraded to Mode 2";
            return res;
        }
        if (pick_if_fits(PingPongMode::kAttnPingPongUnifiedMoe)) {
            res.reason = "Hybrid 16K/Mode 2 exceeded 8192 MiB RAM floor -> downgraded to Mode 1";
            return res;
        }
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Hybrid 16K exceeded 8192 MiB RAM floor -> fallback to SingleBatch";
        return res;
    }

    if (cfg.requested_mode == PingPongMode::kFullPingPong) {
        if (pick_if_fits(PingPongMode::kFullPingPong)) {
            res.reason = "Explicit Mode 2 (Full A/B Ping-Pong)";
            return res;
        }
        res.downgraded_for_ram = true;
        if (pick_if_fits(PingPongMode::kAttnPingPongUnifiedMoe)) {
            res.reason = "Mode 2 exceeded 8192 MiB RAM floor -> downgraded to Mode 1";
            return res;
        }
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Mode 2/1 exceeded 8192 MiB RAM floor -> fallback to SingleBatch";
        return res;
    }

    if (cfg.requested_mode == PingPongMode::kAttnPingPongUnifiedMoe) {
        if (pick_if_fits(PingPongMode::kAttnPingPongUnifiedMoe)) {
            res.reason = "Explicit Mode 1 (Attn Ping-Pong + Unified MoE)";
            return res;
        }
        res.downgraded_for_ram = true;
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Mode 1 exceeded 8192 MiB RAM floor -> fallback to SingleBatch";
        return res;
    }

    // kAuto:
    //   - Pass 22A GB10 real-weights receipt:
    //     * M < auto_min_pingpong_tokens (default <= 8192, incl. PF_4K=4165, 6K, PF_8K=8179):
    //       SingleBatch (Mode 0) beats Mode 1 & Mode 4 (-17..-21 ms @ 4K, -10 ms @ 6K, -6..-11 ms @ 8K)
    //       because CQSP-64 deleted wo_a2a and Direct-MR W2 overlaps RS, so splitting Attention
    //       only pays 2x 142.3 MB/L dense weight reads + half-width M_sp GEMMs!
    //     * M >= hybrid_16k_min_tokens (default 8193) with DS41_PREFILL_HYBRID_16K_W1W3=1:
    //       Mode 4 (Unified W1W3 + Split W2) beats Mode 0 & Mode 1 across 10K..16K (-13..-45 ms)!
    //     * M >= 16384 (without hybrid_16k_w1w3): Mode 2 Full A/B Ping-Pong!
    //     * auto_min_pingpong_tokens <= M < 16384 (without hybrid_16k_w1w3): Mode 1!
    if (cfg.total_tokens < cfg.auto_min_pingpong_tokens) {
        res.selected_mode = PingPongMode::kSingleBatch;
        res.budget = estimate_memory_budget(
            PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
            cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        res.reason = "Auto (Pass 22A): M <= 8K -> Mode 0 SingleBatch (1x dense weights + CQSP-64 + Direct-MR W2)";
        return res;
    }
    if (cfg.hybrid_16k_w1w3 && cfg.total_tokens >= cfg.hybrid_16k_min_tokens) {
        if (pick_if_fits(PingPongMode::kHybrid16kW1W3)) {
            res.reason = "Auto (DS41_PREFILL_HYBRID_16K_W1W3=1): M>8K -> Mode 4 Hybrid Unified W1W3 + Split W2";
            return res;
        }
        res.downgraded_for_ram = true;
    }
    if (cfg.total_tokens >= 16384) {
        if (pick_if_fits(PingPongMode::kFullPingPong)) {
            res.reason = "Auto: M>=16K -> Mode 2 Full A/B Ping-Pong (8K+8K L2 sweet spot + ~97% RoCE hidden)";
            return res;
        }
        res.downgraded_for_ram = true;
        if (pick_if_fits(PingPongMode::kAttnPingPongUnifiedMoe)) {
            res.reason = "Auto: M>=16K tight RAM -> Mode 1 Attn Ping-Pong + Unified MoE";
            return res;
        }
    } else {
        if (pick_if_fits(PingPongMode::kAttnPingPongUnifiedMoe)) {
            res.reason = "Auto: M=4K..8K -> Mode 1 Attn Ping-Pong + Unified MoE (1x cold MXFP4 expert read)";
            return res;
        }
        res.downgraded_for_ram = true;
    }

    res.selected_mode = PingPongMode::kSingleBatch;
    res.budget = estimate_memory_budget(
        PingPongMode::kSingleBatch, cfg.total_tokens, cfg.sp_active,
        cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
    res.reason = "Auto: fallback to SingleBatch to honor 8192 MiB RAM floor";
    return res;
}

// Pass 16C: Cluster-wide min(MemAvailable) agreement helper.
// Ensures all W ranks compute the exact identical worst_rank_free_mib before
// selecting Ping-Pong mode (Mode 2 vs Mode 1 vs SingleBatch) or 16K/32K schedules
// so ranks can NEVER diverge on collective schedule!
inline uint64_t agree_cluster_min_free_mib(
    const uint64_t* per_rank_free_mib,
    int32_t world_size
) noexcept {
    if (!per_rank_free_mib || world_size <= 0) return 0ULL;
    uint64_t min_mib = per_rank_free_mib[0];
    for (int32_t r = 1; r < world_size; ++r) {
        if (per_rank_free_mib[r] < min_mib) {
            min_mib = per_rank_free_mib[r];
        }
    }
    return min_mib;
}

inline ModeSelectionResult select_pingpong_mode_agreed(
    PingPongConfig cfg,
    const uint64_t* per_rank_free_mib,
    int32_t world_size
) {
    cfg.worst_rank_free_mib = agree_cluster_min_free_mib(per_rank_free_mib, world_size);
    return select_pingpong_mode(cfg);
}

// ============================================================================
// 4. Dual-Stream DAG Representation & Builder (Single / Mode 1 / Mode 2)
// ============================================================================

struct DagNode {
    int32_t              node_id         = -1;
    int32_t              layer_id        = 0;
    MicrobatchId         mb              = MicrobatchId::kUnified;
    StreamId             stream          = StreamId::kCompute;
    StageKind            stage           = StageKind::kMhcPreQkv;
    int32_t              tokens          = 0;  // Number of tokens processed by this node
    int32_t              token_offset    = 0;  // Start token index within chunk [0, M)
    int32_t              band_id         = -1; // -1 = full / non-banded, 0..3 = W2/RS band
    int32_t              band_cols       = 0;  // Columns processed in W2/RS (1280 or 5120)
    int32_t              active_sms      = kGb10SmCount; // 48 solo, 40 overlapped, 8 comm
    uint64_t             comm_bytes      = 0;  // Exact per-rank RoCE wire bytes (3/4 ring/A2A)
    int32_t              comm_seq_id     = -1; // Strictly monotonic 0,1,2... across ALL kComm nodes
    int32_t              event_record_id = -1; // >=0 if node records a cross-stream CUDA event
    uint32_t             reads_bufs      = kBufNone;
    uint32_t             writes_bufs     = kBufNone;
    std::vector<int32_t> deps;                 // Predecessor node_ids (both intra- & cross-stream)
    std::vector<int32_t> wait_event_ids;       // Cross-stream CUDA events awaited before launch
};

struct DagPlan {
    PingPongConfig       cfg{};
    PingPongMode         mode            = PingPongMode::kSingleBatch;
    MicrobatchSplit      split{};
    PingPongMemoryBudget budget{};
    int32_t              num_events      = 0;
    int32_t              num_comm_ops    = 0;
    uint64_t             total_comm_bytes_per_rank = 0;
    std::vector<DagNode> nodes;
};

namespace detail {

inline uint64_t wire_wo_a2a_bytes(int32_t tokens, int32_t world_size) noexcept {
    if (tokens <= 0 || world_size <= 1) return 0ULL;
    const uint64_t m_sp = static_cast<uint64_t>(tp::sp_stride(tokens, world_size));
    return static_cast<uint64_t>(world_size - 1) * m_sp * static_cast<uint64_t>(kSpWoA2aRowBytes);
}

inline uint64_t wire_sp_moe_ag_bytes(int32_t tokens, int32_t world_size,
                                     int32_t row_bytes = kSpMoeAgRowBytes) noexcept {
    if (tokens <= 0 || world_size <= 1) return 0ULL;
    const uint64_t m_sp = static_cast<uint64_t>(tp::sp_stride(tokens, world_size));
    return static_cast<uint64_t>(world_size - 1) * m_sp * static_cast<uint64_t>(row_bytes);
}

inline uint64_t wire_w2_rs_bytes(int32_t tokens, int32_t cols, int32_t world_size) noexcept {
    if (tokens <= 0 || cols <= 0 || world_size <= 1) return 0ULL;
    const uint64_t m_sp = static_cast<uint64_t>(tp::sp_stride(tokens, world_size));
    return static_cast<uint64_t>(world_size - 1) * m_sp * static_cast<uint64_t>(cols) * 4ULL;
}

inline uint32_t band_buf_bit(int32_t band_id) noexcept {
    switch (band_id) {
        case 0: return kBufMoeOutBand0;
        case 1: return kBufMoeOutBand1;
        case 2: return kBufMoeOutBand2;
        default: return kBufMoeOutBand3;
    }
}

class DagBuilder {
public:
    explicit DagBuilder(DagPlan& plan)
        : plan_(plan),
          sm_full_(plan.cfg.sm_count),
          sm_ovl_(plan.cfg.overlap_compute_sms()),
          sm_comm_(std::max<int32_t>(1, plan.cfg.sm_reserve_comm)) {}

    int32_t add_compute(
        int32_t layer_id,
        MicrobatchId mb,
        StageKind stage,
        int32_t tokens,
        int32_t token_offset,
        uint32_t reads_bufs,
        uint32_t writes_bufs,
        bool may_overlap_comm,
        int32_t band_id = -1,
        int32_t band_cols = 0,
        const std::vector<int32_t>& extra_wait_nodes = {}
    ) {
        DagNode n;
        n.node_id      = static_cast<int32_t>(plan_.nodes.size());
        n.layer_id     = layer_id;
        n.mb           = mb;
        n.stream       = StreamId::kCompute;
        n.stage        = stage;
        n.tokens       = tokens;
        n.token_offset = token_offset;
        n.band_id      = band_id;
        n.band_cols    = band_cols;
        n.active_sms   = may_overlap_comm ? sm_ovl_ : sm_full_;
        n.reads_bufs   = reads_bufs;
        n.writes_bufs  = writes_bufs;
        if (last_compute_ >= 0) {
            n.deps.push_back(last_compute_);
        }
        for (int32_t dep_id : extra_wait_nodes) {
            if (dep_id < 0) continue;
            add_unique_dep(n, dep_id);
        }
        plan_.nodes.push_back(std::move(n));
        last_compute_ = static_cast<int32_t>(plan_.nodes.size()) - 1;
        return last_compute_;
    }

    int32_t add_comm(
        int32_t layer_id,
        MicrobatchId mb,
        StageKind stage,
        int32_t tokens,
        int32_t token_offset,
        uint64_t comm_bytes,
        uint32_t reads_bufs,
        uint32_t writes_bufs,
        int32_t producer_node_id,
        int32_t band_id = -1,
        int32_t band_cols = 0
    ) {
        DagNode n;
        n.node_id      = static_cast<int32_t>(plan_.nodes.size());
        n.layer_id     = layer_id;
        n.mb           = mb;
        n.stream       = StreamId::kComm;
        n.stage        = stage;
        n.tokens       = tokens;
        n.token_offset = token_offset;
        n.band_id      = band_id;
        n.band_cols    = band_cols;
        n.active_sms   = sm_comm_;
        n.comm_bytes   = comm_bytes;
        n.comm_seq_id  = plan_.num_comm_ops++;
        n.reads_bufs   = reads_bufs;
        n.writes_bufs  = writes_bufs;
        plan_.total_comm_bytes_per_rank += comm_bytes;
        // Strict single-stream total ordering of ALL RoCE collectives!
        if (last_comm_ >= 0) {
            n.deps.push_back(last_comm_);
        }
        if (producer_node_id >= 0) {
            add_unique_dep(n, producer_node_id);
        }
        plan_.nodes.push_back(std::move(n));
        last_comm_ = static_cast<int32_t>(plan_.nodes.size()) - 1;
        return last_comm_;
    }

    int32_t last_compute() const noexcept { return last_compute_; }
    int32_t last_comm() const noexcept { return last_comm_; }

private:
    void add_unique_dep(DagNode& consumer, int32_t dep_id) {
        for (int32_t existing : consumer.deps) {
            if (existing == dep_id) return;
        }
        consumer.deps.push_back(dep_id);
        DagNode& prod = plan_.nodes[static_cast<size_t>(dep_id)];
        if (prod.stream != consumer.stream) {
            if (prod.event_record_id < 0) {
                prod.event_record_id = plan_.num_events++;
            }
            consumer.wait_event_ids.push_back(prod.event_record_id);
        }
    }

    DagPlan& plan_;
    int32_t  sm_full_      = kGb10SmCount;
    int32_t  sm_ovl_       = kGb10SmCount - kDefaultSmReserveComm;
    int32_t  sm_comm_      = kDefaultSmReserveComm;
    int32_t  last_compute_ = -1;
    int32_t  last_comm_    = -1;
};

} // namespace detail

inline DagPlan build_pingpong_dag(const PingPongConfig& cfg, PingPongMode forced_mode = PingPongMode::kAuto) {
    DagPlan plan;
    plan.cfg = cfg;
    PingPongConfig eff_cfg = cfg;
    if (forced_mode != PingPongMode::kAuto) {
        eff_cfg.requested_mode = forced_mode;
    }

    const int32_t M = cfg.total_tokens;
    const int32_t H = cfg.hidden_size;
    const int32_t W = cfg.world_size;
    const int32_t bands = std::max<int32_t>(1, std::min<int32_t>(4, cfg.w2_num_bands));
    const int32_t band_cols = H / bands;

    if (forced_mode != PingPongMode::kAuto) {
        plan.mode  = forced_mode;
        plan.split = (forced_mode == PingPongMode::kHybrid16kW1W3 && cfg.h16_asym_split)
            ? compute_h16_asymmetric_split(M, cfg.sp_active, cfg.min_pingpong_tokens, cfg.h16_ma_tokens,
                                           kSlotBytesPerRound, cfg.world_size)
            : compute_microbatch_split(M, cfg.sp_active, cfg.min_pingpong_tokens, cfg.world_size);
        const int32_t mb_ov = plan.split.valid ? std::max(plan.split.a_tokens, plan.split.b_tokens) : 0;
        plan.budget = estimate_memory_budget(
            forced_mode, M, cfg.sp_active, cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, mb_ov, false, 0, cfg.world_size);
        if (forced_mode != PingPongMode::kSingleBatch && !plan.split.valid) {
            plan.mode = PingPongMode::kSingleBatch;
            plan.budget = estimate_memory_budget(PingPongMode::kSingleBatch, M, cfg.sp_active, cfg.worst_rank_free_mib, cfg.hard_ram_floor_mib, 0, false, 0, cfg.world_size);
        }
    } else {
        const auto sel = select_pingpong_mode(eff_cfg);
        plan.mode   = sel.selected_mode;
        plan.split  = sel.split;
        plan.budget = sel.budget;
    }

    detail::DagBuilder b(plan);

    // ------------------------------------------------------------------------
    // Mode 0: Single-Batch Baseline (sequential wo_a2a + sp_moe_ag, 4-band W2 RS)
    // ------------------------------------------------------------------------
    if (plan.mode == PingPongMode::kSingleBatch) {
        for (int32_t li = 0; li < cfg.num_layers; ++li) {
            const int32_t L = cfg.start_layer + li;
            const uint32_t h4_all = kBufH4A | kBufH4B;
            const uint32_t kv_all = kBufKvPoolA | kBufKvPoolB;
            const uint32_t act_all = kBufActFp8A | kBufActFp8B;
            const uint32_t sh_all = kBufSharedActA | kBufSharedActB;
            const uint32_t attn_out_all = kBufAttnOutBf16A | kBufAttnOutBf16B;
            const uint32_t sub_out_all = kBufSubOutBf16A | kBufSubOutBf16B;

            b.add_compute(L, MicrobatchId::kUnified, StageKind::kMhcPreQkv, M, 0,
                          h4_all, kBufAttnScratch, false);
            b.add_compute(L, MicrobatchId::kUnified, StageKind::kKvWrite, M, 0,
                          kBufAttnScratch, kv_all, false);
            const int32_t n_woa = b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kIdxFlashAttnWinCommit, M, 0,
                kBufAttnScratch | kv_all | kBufWinRing, kBufWinRing | kBufWoA2aA, false);
            const int32_t n_a2a = b.add_comm(
                L, MicrobatchId::kUnified, StageKind::kCommWoA2a, M, 0,
                detail::wire_wo_a2a_bytes(M, W), kBufWoA2aA, kBufWoA2aB, n_woa);
            const int32_t n_rtr = b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kWoBMhcPostRouterPack, M, 0,
                kBufWoA2aB | h4_all, h4_all | attn_out_all | kBufMoeAgStageA, false, -1, 0, {n_a2a});
            const int32_t n_ag = b.add_comm(
                L, MicrobatchId::kUnified, StageKind::kCommSpMoeAg, M, 0,
                detail::wire_sp_moe_ag_bytes(M, W, kSingleBatchMoeAgRowBytes), kBufMoeAgStageA, kBufMoeAgStageB, n_rtr);
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kUnpackMoeSharedW1W3, M, 0,
                kBufMoeAgStageB, act_all | sh_all | kBufCsrAndMoeAct, false, -1, 0, {n_ag});
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kRoutedW1W3, M, 0,
                act_all | kBufCsrAndMoeAct, kBufCsrAndMoeAct, false);

            // 4-band overlapped W2 + FP32 RS (Band 0 @ 48 SMs, Bands 1..3 @ 40 SMs)
            std::vector<int32_t> rs_nodes;
            rs_nodes.reserve(static_cast<size_t>(bands));
            for (int32_t bd = 0; bd < bands; ++bd) {
                const uint32_t bbit = detail::band_buf_bit(bd);
                const int32_t n_w2 = b.add_compute(
                    L, MicrobatchId::kUnified, StageKind::kRoutedW2Band, M, 0,
                    sh_all | kBufCsrAndMoeAct, bbit, /*may_overlap_comm=*/(bd > 0), bd, band_cols);
                const int32_t n_rs = b.add_comm(
                    L, MicrobatchId::kUnified, StageKind::kCommW2Rs, M, 0,
                    detail::wire_w2_rs_bytes(M, band_cols, W), bbit, sub_out_all, n_w2, bd, band_cols);
                rs_nodes.push_back(n_rs);
            }
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kStitchMhcPostFfn, M, 0,
                h4_all | sub_out_all, h4_all, false, -1, 0, rs_nodes);
        }
        return plan;
    }

    const int32_t Ma = plan.split.a_tokens;
    const int32_t Mb = plan.split.b_tokens;
    const int32_t OffB = plan.split.b_offset;

    // ------------------------------------------------------------------------
    // Mode 1: Attn-Only A/B Ping-Pong + Unified M-Token MoE (1x Cold Expert Read!)
    //   Per layer L:
    //     1. [if L>0] A: stitch+mHC_post_ffn(L-1) (waits prev Band3_A RS!)
    //        -> A: mHC_pre+QKV -> A: KV_write -> A: Idx+FlashAttn+winCommit+wo_a
    //        (OVERLAPS with prev layer's Band3_B RS!)
    //     2. COMM: A wo_a2a
    //        OVERLAPPED on compute:
    //          [if L>0] B: stitch+mHC_post_ffn(L-1) (waits prev Band3_B RS!)
    //          B: mHC_pre+QKV -> B: KV_write
    //     3. A: wo_b+mHC_post+router+pack (waits A wo_a2a)
    //     4. COMM: A sp_moe_ag
    //        OVERLAPPED on compute:
    //          B: Idx+FlashAttn+winCommit+wo_a (strictly AFTER A KV_write + A winCommit!)
    //     5. COMM: B wo_a2a
    //        OVERLAPPED on compute:
    //          A: unpack_moe_ag + shared_w1w3_A (waits A sp_moe_ag)
    //     6. B: wo_b+mHC_post+router+pack (waits B wo_a2a)
    //     7. COMM: B sp_moe_ag
    //     8. MERGE A+B:
    //          B: unpack_moe_ag + shared_w1w3_B (waits B sp_moe_ag)
    //          U: CSR_pack_unified -> U: routed_w1w3
    //          U: 4-band routed_w2 (Bands 0..2 overlapped with RS 0..2;
    //             Band 3 RS split into Band3_A -> Band3_B so L+1 A overlaps Band3_B!)
    // ------------------------------------------------------------------------
    if (plan.mode == PingPongMode::kAttnPingPongUnifiedMoe) {
        int32_t prev_w2_rs_b3_a = -1;
        int32_t prev_w2_rs_b3_b = -1;
        std::vector<int32_t> prev_w2_rs_b012;

        for (int32_t li = 0; li < cfg.num_layers; ++li) {
            const int32_t L = cfg.start_layer + li;
            const bool has_prev = (li > 0);
            const bool is_last  = (li + 1 == cfg.num_layers);

            // Step 1: Finish previous layer FFN residual for A (waits Band0..2 + Band3_A),
            //         then run A's Attention up to wo_a. Overlaps with prev Band3_B RS during stitch+QKV;
            //         by Idx+FlashAttn, Band3_B RS has already finished so FlashAttn gets full 48 SMs!
            std::vector<int32_t> wait_a_start;
            if (has_prev) {
                wait_a_start = prev_w2_rs_b012;
                wait_a_start.push_back(prev_w2_rs_b3_a);
                b.add_compute(L - 1, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                              kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, wait_a_start);
            }
            b.add_compute(L, MicrobatchId::kA, StageKind::kMhcPreQkv, Ma, 0,
                          kBufH4A, kBufAttnScratch, /*may_overlap_comm=*/has_prev);
            b.add_compute(L, MicrobatchId::kA, StageKind::kKvWrite, Ma, 0,
                          kBufAttnScratch, kBufKvPoolA, /*may_overlap_comm=*/false);
            const int32_t n_a_woa = b.add_compute(
                L, MicrobatchId::kA, StageKind::kIdxFlashAttnWinCommit, Ma, 0,
                kBufAttnScratch | kBufKvPoolA | kBufWinRing, kBufWinRing | kBufWoA2aA,
                /*may_overlap_comm=*/false);

            // Step 2: COMM A wo_a2a overlapped with B's stitch(L-1) + mHC_pre+QKV + KV_write!
            const int32_t n_a_a2a = b.add_comm(
                L, MicrobatchId::kA, StageKind::kCommWoA2a, Ma, 0,
                detail::wire_wo_a2a_bytes(Ma, W), kBufWoA2aA, kBufWoA2aA, n_a_woa);

            if (has_prev) {
                std::vector<int32_t> wait_b_start = prev_w2_rs_b012;
                wait_b_start.push_back(prev_w2_rs_b3_b);
                b.add_compute(L - 1, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                              kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/true, -1, 0, wait_b_start);
            }
            b.add_compute(L, MicrobatchId::kB, StageKind::kMhcPreQkv, Mb, OffB,
                          kBufH4B, kBufAttnScratch, /*may_overlap_comm=*/true);
            b.add_compute(L, MicrobatchId::kB, StageKind::kKvWrite, Mb, OffB,
                          kBufAttnScratch, kBufKvPoolB, /*may_overlap_comm=*/true);

            // Step 3: A wo_b + mHC_post_attn + ffn_norm + router + pack_moe_ag (waits A wo_a2a)
            const int32_t n_a_rtr = b.add_compute(
                L, MicrobatchId::kA, StageKind::kWoBMhcPostRouterPack, Ma, 0,
                kBufWoA2aA | kBufH4A, kBufH4A | kBufAttnOutBf16A | kBufMoeAgStageA,
                /*may_overlap_comm=*/false, -1, 0, {n_a_a2a});

            // Step 4: COMM A sp_moe_ag overlapped with B's Idx + FlashAttn + winCommit + wo_a!
            // (Causal KV invariant: A's KV_write & winCommit completed in Step 1 on stream_compute_!)
            const int32_t n_a_ag = b.add_comm(
                L, MicrobatchId::kA, StageKind::kCommSpMoeAg, Ma, 0,
                detail::wire_sp_moe_ag_bytes(Ma, W), kBufMoeAgStageA, kBufMoeAgStageA, n_a_rtr);

            const int32_t n_b_woa = b.add_compute(
                L, MicrobatchId::kB, StageKind::kIdxFlashAttnWinCommit, Mb, OffB,
                kBufAttnScratch | kBufKvPoolA | kBufKvPoolB | kBufWinRing, kBufWinRing | kBufWoA2aB,
                /*may_overlap_comm=*/true);

            // Step 5: COMM B wo_a2a overlapped with A unpack_moe_ag + shared_w1w3_A!
            const int32_t n_b_a2a = b.add_comm(
                L, MicrobatchId::kB, StageKind::kCommWoA2a, Mb, OffB,
                detail::wire_wo_a2a_bytes(Mb, W), kBufWoA2aB, kBufWoA2aB, n_b_woa);

            b.add_compute(
                L, MicrobatchId::kA, StageKind::kUnpackMoeSharedW1W3, Ma, 0,
                kBufMoeAgStageA, kBufActFp8A | kBufSharedActA,
                /*may_overlap_comm=*/true, -1, 0, {n_a_ag});

            // Step 6: B wo_b + mHC_post_attn + ffn_norm + router + pack_moe_ag (waits B wo_a2a)
            const int32_t n_b_rtr = b.add_compute(
                L, MicrobatchId::kB, StageKind::kWoBMhcPostRouterPack, Mb, OffB,
                kBufWoA2aB | kBufH4B, kBufH4B | kBufAttnOutBf16B | kBufMoeAgStageB,
                /*may_overlap_comm=*/false, -1, 0, {n_b_a2a});

            // Step 7: COMM B sp_moe_ag (serialized on stream_comm_)
            const int32_t n_b_ag = b.add_comm(
                L, MicrobatchId::kB, StageKind::kCommSpMoeAg, Mb, OffB,
                detail::wire_sp_moe_ag_bytes(Mb, W), kBufMoeAgStageB, kBufMoeAgStageB, n_b_rtr);

            // Step 8: MERGE A+B into ONE unified M-token MoE pass (reads 384 MXFP4 experts ONCE!)
            b.add_compute(
                L, MicrobatchId::kB, StageKind::kUnpackMoeSharedW1W3, Mb, OffB,
                kBufMoeAgStageB, kBufActFp8B | kBufSharedActB,
                /*may_overlap_comm=*/false, -1, 0, {n_b_ag});
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kCsrPackUnified, M, 0,
                kBufActFp8A | kBufActFp8B, kBufCsrAndMoeAct, /*may_overlap_comm=*/false);
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kRoutedW1W3, M, 0,
                kBufActFp8A | kBufActFp8B | kBufCsrAndMoeAct, kBufCsrAndMoeAct, /*may_overlap_comm=*/false);

            // Unified 4-band W2 + overlapped RS (Bands 0..2 full, Band 3 split into Band3_A -> Band3_B)
            prev_w2_rs_b012.clear();
            for (int32_t bd = 0; bd < bands; ++bd) {
                const uint32_t bbit = detail::band_buf_bit(bd);
                const int32_t n_w2 = b.add_compute(
                    L, MicrobatchId::kUnified, StageKind::kRoutedW2Band, M, 0,
                    kBufSharedActA | kBufSharedActB | kBufCsrAndMoeAct, bbit,
                    /*may_overlap_comm=*/(bd > 0), bd, band_cols);
                if (bd < bands - 1) {
                    const int32_t n_rs = b.add_comm(
                        L, MicrobatchId::kUnified, StageKind::kCommW2Rs, M, 0,
                        detail::wire_w2_rs_bytes(M, band_cols, W), bbit,
                        kBufSubOutBf16A | kBufSubOutBf16B, n_w2, bd, band_cols);
                    prev_w2_rs_b012.push_back(n_rs);
                } else {
                    // Split Band-3 RS by row half (A then B) so L+1 A overlaps Band3_B RS!
                    prev_w2_rs_b3_a = b.add_comm(
                        L, MicrobatchId::kA, StageKind::kCommW2Rs, Ma, 0,
                        detail::wire_w2_rs_bytes(Ma, band_cols, W), bbit,
                        kBufSubOutBf16A, n_w2, bd, band_cols);
                    prev_w2_rs_b3_b = b.add_comm(
                        L, MicrobatchId::kB, StageKind::kCommW2Rs, Mb, OffB,
                        detail::wire_w2_rs_bytes(Mb, band_cols, W), bbit,
                        kBufSubOutBf16B, n_w2, bd, band_cols);
                }
            }

            if (is_last) {
                std::vector<int32_t> wait_fin_a = prev_w2_rs_b012;
                wait_fin_a.push_back(prev_w2_rs_b3_a);
                b.add_compute(L, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                              kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, wait_fin_a);
                std::vector<int32_t> wait_fin_b = prev_w2_rs_b012;
                wait_fin_b.push_back(prev_w2_rs_b3_b);
                b.add_compute(L, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                              kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/false, -1, 0, wait_fin_b);
            }
        }
        return plan;
    }

    // ------------------------------------------------------------------------
    // Mode 4 (Pass 16A): Hybrid W1W3-vs-W2 Asymmetry Schedule
    //   Attn A -> Attn B -> Partitioned [A|B] CSR -> UNIFIED W1W3 (M, 1x cold
    //   MXFP4 weight read!) -> PARTITIONED W2 A (Ma, 512-col L2 bands) ->
    //   COMM A w2_rs <-> PARTITIONED W2 B (Mb, 512-col L2 bands) ->
    //   COMM B w2_rs <-> (L+1).A Attention!
    // ------------------------------------------------------------------------
    if (plan.mode == PingPongMode::kHybrid16kW1W3) {
        int32_t prev_a_w2_rs = -1;
        int32_t prev_b_w2_rs = -1;

        for (int32_t li = 0; li < cfg.num_layers; ++li) {
            const int32_t L = cfg.start_layer + li;
            const bool has_prev = (li > 0);
            const bool is_last  = (li + 1 == cfg.num_layers);

            if (has_prev) {
                b.add_compute(L - 1, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                              kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, {prev_a_w2_rs});
            }
            b.add_compute(L, MicrobatchId::kA, StageKind::kMhcPreQkv, Ma, 0,
                          kBufH4A, kBufAttnScratch, /*may_overlap_comm=*/has_prev);
            b.add_compute(L, MicrobatchId::kA, StageKind::kKvWrite, Ma, 0,
                          kBufAttnScratch, kBufKvPoolA, /*may_overlap_comm=*/has_prev);
            const int32_t n_a_woa = b.add_compute(
                L, MicrobatchId::kA, StageKind::kIdxFlashAttnWinCommit, Ma, 0,
                kBufAttnScratch | kBufKvPoolA | kBufWinRing, kBufWinRing | kBufWoA2aA,
                /*may_overlap_comm=*/has_prev);

            const int32_t n_a_a2a = b.add_comm(
                L, MicrobatchId::kA, StageKind::kCommWoA2a, Ma, 0,
                detail::wire_wo_a2a_bytes(Ma, W), kBufWoA2aA, kBufWoA2aA, n_a_woa);

            if (has_prev) {
                b.add_compute(L - 1, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                              kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/true, -1, 0, {prev_b_w2_rs});
            }
            b.add_compute(L, MicrobatchId::kB, StageKind::kMhcPreQkv, Mb, OffB,
                          kBufH4B, kBufAttnScratch, /*may_overlap_comm=*/true);
            b.add_compute(L, MicrobatchId::kB, StageKind::kKvWrite, Mb, OffB,
                          kBufAttnScratch, kBufKvPoolB, /*may_overlap_comm=*/true);

            const int32_t n_a_rtr = b.add_compute(
                L, MicrobatchId::kA, StageKind::kWoBMhcPostRouterPack, Ma, 0,
                kBufWoA2aA | kBufH4A, kBufH4A | kBufAttnOutBf16A | kBufMoeAgStageA,
                /*may_overlap_comm=*/false, -1, 0, {n_a_a2a});

            const int32_t n_a_ag = b.add_comm(
                L, MicrobatchId::kA, StageKind::kCommSpMoeAg, Ma, 0,
                detail::wire_sp_moe_ag_bytes(Ma, W), kBufMoeAgStageA, kBufMoeAgStageA, n_a_rtr);

            const int32_t n_b_woa = b.add_compute(
                L, MicrobatchId::kB, StageKind::kIdxFlashAttnWinCommit, Mb, OffB,
                kBufAttnScratch | kBufKvPoolA | kBufKvPoolB | kBufWinRing, kBufWinRing | kBufWoA2aB,
                /*may_overlap_comm=*/true);

            const int32_t n_b_a2a = b.add_comm(
                L, MicrobatchId::kB, StageKind::kCommWoA2a, Mb, OffB,
                detail::wire_wo_a2a_bytes(Mb, W), kBufWoA2aB, kBufWoA2aB, n_b_woa);

            b.add_compute(
                L, MicrobatchId::kA, StageKind::kUnpackMoeSharedW1W3, Ma, 0,
                kBufMoeAgStageA, kBufActFp8A | kBufSharedActA,
                /*may_overlap_comm=*/true, -1, 0, {n_a_ag});

            const int32_t n_b_rtr = b.add_compute(
                L, MicrobatchId::kB, StageKind::kWoBMhcPostRouterPack, Mb, OffB,
                kBufWoA2aB | kBufH4B, kBufH4B | kBufAttnOutBf16B | kBufMoeAgStageB,
                /*may_overlap_comm=*/false, -1, 0, {n_b_a2a});

            const int32_t n_b_ag = b.add_comm(
                L, MicrobatchId::kB, StageKind::kCommSpMoeAg, Mb, OffB,
                detail::wire_sp_moe_ag_bytes(Mb, W), kBufMoeAgStageB, kBufMoeAgStageB, n_b_rtr);

            // Merge A+B for Partitioned [A|B] CSR + UNIFIED 16K W1W3 (1x cold expert read!)
            b.add_compute(
                L, MicrobatchId::kB, StageKind::kUnpackMoeSharedW1W3, Mb, OffB,
                kBufMoeAgStageB, kBufActFp8B | kBufSharedActB,
                /*may_overlap_comm=*/false, -1, 0, {n_b_ag});
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kCsrPackUnified, M, 0,
                kBufActFp8A | kBufActFp8B, kBufCsrAndMoeAct, /*may_overlap_comm=*/false);
            b.add_compute(
                L, MicrobatchId::kUnified, StageKind::kRoutedW1W3, M, 0,
                kBufActFp8A | kBufActFp8B | kBufCsrAndMoeAct, kBufCsrAndMoeAct, /*may_overlap_comm=*/false);

            // Partitioned W2 A (Ma, 512-col L2-resident bands) -> COMM A w2_rs
            const int32_t n_a_w2 = b.add_compute(
                L, MicrobatchId::kA, StageKind::kRoutedW2Band, Ma, 0,
                kBufSharedActA | kBufCsrAndMoeAct, kBufMoeOutA, /*may_overlap_comm=*/false, -1, H);
            prev_a_w2_rs = b.add_comm(
                L, MicrobatchId::kA, StageKind::kCommW2Rs, Ma, 0,
                detail::wire_w2_rs_bytes(Ma, H, W), kBufMoeOutA, kBufSubOutBf16A,
                n_a_w2, -1, H);

            // Partitioned W2 B (Mb, 512-col L2-resident bands, overlapping COMM A w2_rs!) -> COMM B w2_rs
            const int32_t n_b_w2 = b.add_compute(
                L, MicrobatchId::kB, StageKind::kRoutedW2Band, Mb, OffB,
                kBufSharedActB | kBufCsrAndMoeAct, kBufMoeOutB, /*may_overlap_comm=*/true, -1, H);
            prev_b_w2_rs = b.add_comm(
                L, MicrobatchId::kB, StageKind::kCommW2Rs, Mb, OffB,
                detail::wire_w2_rs_bytes(Mb, H, W), kBufMoeOutB, kBufSubOutBf16B,
                n_b_w2, -1, H);

            if (is_last) {
                b.add_compute(L, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                              kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, {prev_a_w2_rs});
                b.add_compute(L, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                              kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/false, -1, 0, {prev_b_w2_rs});
            }
        }
        return plan;
    }

    // ------------------------------------------------------------------------
    // Mode 2: Full A/B Ping-Pong (Attn + MoE + Cross-Layer L -> L+1!)
    //   Hides ~97% of ALL 3 collectives (`wo_a2a`, `sp_moe_ag`, `w2_rs`):
    //     1. A: [if L>0 stitch+mHC_post_ffn(L-1)] + mHC_pre+QKV + KV_write +
    //           Idx+FlashAttn+winCommit+wo_a   [overlaps prev layer B w2_rs!]
    //     2. COMM: A wo_a2a                  <-> B: [if L>0 stitch+mHC_post_ffn(L-1)] + mHC_pre+QKV + KV_write
    //     3. A: wo_b+mHC_post+router+pack    (waits A wo_a2a)
    //     4. COMM: A sp_moe_ag               <-> B: Idx+FlashAttn+winCommit+wo_a
    //     5. COMM: B wo_a2a                  <-> A: unpack_moe+CSR+shared_w1w3 (waits A sp_moe_ag)
    //     6. B: wo_b+mHC_post+router+pack    (waits B wo_a2a)
    //     7. COMM: B sp_moe_ag               <-> A: routed_w1w3 + routed_w2 (into MoeOutA!)
    //     8. COMM: A w2_rs (reads MoeOutA)   <-> B: unpack_moe+CSR+shared_w1w3 + routed_w1w3 + routed_w2 (into MoeOutB!)
    //     9. COMM: B w2_rs (reads MoeOutB)   <-> (L+1).A: stitch+mHC_post_ffn(L) + QKV + KV_write + Idx + FlashAttn + wo_a!
    // ------------------------------------------------------------------------
    int32_t prev_a_w2_rs = -1;
    int32_t prev_b_w2_rs = -1;

    for (int32_t li = 0; li < cfg.num_layers; ++li) {
        const int32_t L = cfg.start_layer + li;
        const bool has_prev = (li > 0);
        const bool is_last  = (li + 1 == cfg.num_layers);

        // Step 1: A(L) Attention (overlaps with prev layer B w2_rs!)
        if (has_prev) {
            b.add_compute(L - 1, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                          kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, {prev_a_w2_rs});
        }
        b.add_compute(L, MicrobatchId::kA, StageKind::kMhcPreQkv, Ma, 0,
                      kBufH4A, kBufAttnScratch, /*may_overlap_comm=*/has_prev);
        b.add_compute(L, MicrobatchId::kA, StageKind::kKvWrite, Ma, 0,
                      kBufAttnScratch, kBufKvPoolA, /*may_overlap_comm=*/has_prev);
        const int32_t n_a_woa = b.add_compute(
            L, MicrobatchId::kA, StageKind::kIdxFlashAttnWinCommit, Ma, 0,
            kBufAttnScratch | kBufKvPoolA | kBufWinRing, kBufWinRing | kBufWoA2aA,
            /*may_overlap_comm=*/has_prev);

        // Step 2: COMM A wo_a2a <-> B(L) stitch(L-1) + mHC_pre+QKV + KV_write
        const int32_t n_a_a2a = b.add_comm(
            L, MicrobatchId::kA, StageKind::kCommWoA2a, Ma, 0,
            detail::wire_wo_a2a_bytes(Ma, W), kBufWoA2aA, kBufWoA2aA, n_a_woa);

        if (has_prev) {
            b.add_compute(L - 1, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                          kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/true, -1, 0, {prev_b_w2_rs});
        }
        b.add_compute(L, MicrobatchId::kB, StageKind::kMhcPreQkv, Mb, OffB,
                      kBufH4B, kBufAttnScratch, /*may_overlap_comm=*/true);
        b.add_compute(L, MicrobatchId::kB, StageKind::kKvWrite, Mb, OffB,
                      kBufAttnScratch, kBufKvPoolB, /*may_overlap_comm=*/true);

        // Step 3: A wo_b + mHC_post + router + pack
        const int32_t n_a_rtr = b.add_compute(
            L, MicrobatchId::kA, StageKind::kWoBMhcPostRouterPack, Ma, 0,
            kBufWoA2aA | kBufH4A, kBufH4A | kBufAttnOutBf16A | kBufMoeAgStageA,
            /*may_overlap_comm=*/false, -1, 0, {n_a_a2a});

        // Step 4: COMM A sp_moe_ag <-> B Idx + FlashAttn + winCommit + wo_a
        const int32_t n_a_ag = b.add_comm(
            L, MicrobatchId::kA, StageKind::kCommSpMoeAg, Ma, 0,
            detail::wire_sp_moe_ag_bytes(Ma, W), kBufMoeAgStageA, kBufMoeAgStageA, n_a_rtr);

        const int32_t n_b_woa = b.add_compute(
            L, MicrobatchId::kB, StageKind::kIdxFlashAttnWinCommit, Mb, OffB,
            kBufAttnScratch | kBufKvPoolA | kBufKvPoolB | kBufWinRing, kBufWinRing | kBufWoA2aB,
            /*may_overlap_comm=*/true);

        // Step 5: COMM B wo_a2a <-> A unpack_moe + CSR + shared_w1w3
        const int32_t n_b_a2a = b.add_comm(
            L, MicrobatchId::kB, StageKind::kCommWoA2a, Mb, OffB,
            detail::wire_wo_a2a_bytes(Mb, W), kBufWoA2aB, kBufWoA2aB, n_b_woa);

        b.add_compute(
            L, MicrobatchId::kA, StageKind::kUnpackMoeSharedW1W3, Ma, 0,
            kBufMoeAgStageA, kBufActFp8A | kBufSharedActA | kBufCsrAndMoeAct,
            /*may_overlap_comm=*/true, -1, 0, {n_a_ag});

        // Step 6: B wo_b + mHC_post + router + pack
        const int32_t n_b_rtr = b.add_compute(
            L, MicrobatchId::kB, StageKind::kWoBMhcPostRouterPack, Mb, OffB,
            kBufWoA2aB | kBufH4B, kBufH4B | kBufAttnOutBf16B | kBufMoeAgStageB,
            /*may_overlap_comm=*/false, -1, 0, {n_b_a2a});

        // Step 7: COMM B sp_moe_ag <-> A routed_w1w3 (non-persistent CTAs expand to 48 SMs once AG ends!),
        //         then A routed_w2 runs uncontested at FULL 48 SMs (into kBufMoeOutA)!
        const int32_t n_b_ag = b.add_comm(
            L, MicrobatchId::kB, StageKind::kCommSpMoeAg, Mb, OffB,
            detail::wire_sp_moe_ag_bytes(Mb, W), kBufMoeAgStageB, kBufMoeAgStageB, n_b_rtr);

        b.add_compute(
            L, MicrobatchId::kA, StageKind::kRoutedW1W3, Ma, 0,
            kBufActFp8A | kBufCsrAndMoeAct, kBufCsrAndMoeAct, /*may_overlap_comm=*/true);
        const int32_t n_a_w2 = b.add_compute(
            L, MicrobatchId::kA, StageKind::kRoutedW2Band, Ma, 0,
            kBufSharedActA | kBufCsrAndMoeAct, kBufMoeOutA, /*may_overlap_comm=*/false, -1, H);

        // Step 8: COMM A w2_rs (reads kBufMoeOutA -> kBufSubOutBf16A)
        //         <-> B unpack_moe + CSR + shared_w1w3 + routed_w1w3 (A w2_rs finishes well before W1W3 ends!),
        //         then B routed_w2 runs uncontested at FULL 48 SMs (into kBufMoeOutB)!
        prev_a_w2_rs = b.add_comm(
            L, MicrobatchId::kA, StageKind::kCommW2Rs, Ma, 0,
            detail::wire_w2_rs_bytes(Ma, H, W), kBufMoeOutA, kBufSubOutBf16A,
            n_a_w2, -1, H);

        b.add_compute(
            L, MicrobatchId::kB, StageKind::kUnpackMoeSharedW1W3, Mb, OffB,
            kBufMoeAgStageB, kBufActFp8B | kBufSharedActB | kBufCsrAndMoeAct,
            /*may_overlap_comm=*/true, -1, 0, {n_b_ag});
        b.add_compute(
            L, MicrobatchId::kB, StageKind::kRoutedW1W3, Mb, OffB,
            kBufActFp8B | kBufCsrAndMoeAct, kBufCsrAndMoeAct, /*may_overlap_comm=*/true);
        const int32_t n_b_w2 = b.add_compute(
            L, MicrobatchId::kB, StageKind::kRoutedW2Band, Mb, OffB,
            kBufSharedActB | kBufCsrAndMoeAct, kBufMoeOutB, /*may_overlap_comm=*/false, -1, H);

        // Step 9: COMM B w2_rs (reads kBufMoeOutB -> kBufSubOutBf16B)
        //         Overlaps with (L+1).A Attention on next iteration!
        prev_b_w2_rs = b.add_comm(
            L, MicrobatchId::kB, StageKind::kCommW2Rs, Mb, OffB,
            detail::wire_w2_rs_bytes(Mb, H, W), kBufMoeOutB, kBufSubOutBf16B,
            n_b_w2, -1, H);

        if (is_last) {
            b.add_compute(L, MicrobatchId::kA, StageKind::kStitchMhcPostFfn, Ma, 0,
                          kBufH4A | kBufSubOutBf16A, kBufH4A, /*may_overlap_comm=*/true, -1, 0, {prev_a_w2_rs});
            b.add_compute(L, MicrobatchId::kB, StageKind::kStitchMhcPostFfn, Mb, OffB,
                          kBufH4B | kBufSubOutBf16B, kBufH4B, /*may_overlap_comm=*/false, -1, 0, {prev_b_w2_rs});
        }
    }

    return plan;
}

// ============================================================================
// 5. Formal DAG Invariant, Causal-KV, RoCE Lockstep & Zero-Hazard Verifier
// ============================================================================

struct DagVerificationReport {
    bool        ok                       = false;
    bool        acyclic_ok               = false;
    bool        causal_kv_ok             = false; // A.KV_write & A.winCommit strictly precede B.Idx+FlashAttn
    bool        qkv_overlap_unlocked     = false; // B.QKV does NOT depend on A.COMM_wo_a2a
    bool        comm_totally_ordered_ok  = false; // ALL RoCE ops strictly chained on stream_comm_
    bool        lockstep_4rank_ok        = false; // Identical comm_seq/stage/layer/bytes across all 4 ranks
    bool        zero_buffer_hazards_ok   = false; // ZERO concurrent RW/WW buffer conflicts
    int32_t     num_nodes                = 0;
    int32_t     num_comm_nodes           = 0;
    int32_t     num_hazards_found        = 0;
    std::string first_error;
};

inline DagVerificationReport verify_dag_invariants(
    const DagPlan& plan,
    const std::array<const DagPlan*, kWorldSize>* rank_plans = nullptr
) {
    DagVerificationReport rep;
    const int32_t N = static_cast<int32_t>(plan.nodes.size());
    rep.num_nodes = N;
    if (N <= 0) {
        rep.first_error = "Empty DAG plan";
        return rep;
    }

    // 1. Acyclicity & Topological Order (Kahn's algorithm + node_id validation)
    std::vector<int32_t> indeg(static_cast<size_t>(N), 0);
    std::vector<std::vector<int32_t>> adj(static_cast<size_t>(N));
    for (int32_t i = 0; i < N; ++i) {
        const auto& nd = plan.nodes[static_cast<size_t>(i)];
        if (nd.node_id != i) {
            rep.first_error = "Non-contiguous node_id";
            return rep;
        }
        for (int32_t d : nd.deps) {
            if (d < 0 || d >= N || d == i) {
                rep.first_error = "Invalid dependency edge";
                return rep;
            }
            adj[static_cast<size_t>(d)].push_back(i);
            indeg[static_cast<size_t>(i)]++;
        }
    }
    std::queue<int32_t> q;
    for (int32_t i = 0; i < N; ++i) {
        if (indeg[static_cast<size_t>(i)] == 0) q.push(i);
    }
    std::vector<int32_t> topo;
    topo.reserve(static_cast<size_t>(N));
    while (!q.empty()) {
        const int32_t u = q.front();
        q.pop();
        topo.push_back(u);
        for (int32_t v : adj[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(v)] == 0) q.push(v);
        }
    }
    rep.acyclic_ok = (static_cast<int32_t>(topo.size()) == N);
    if (!rep.acyclic_ok) {
        rep.first_error = "DAG contains a cycle";
        return rep;
    }

    // Build exact transitive reachability matrix via bitsets (`reach[v]` has bit `u` set iff u ->* v)
    const size_t words = (static_cast<size_t>(N) + 63u) / 64u;
    std::vector<uint64_t> reach(static_cast<size_t>(N) * words, 0ULL);
    auto set_bit = [&](int32_t row, int32_t bit) {
        reach[static_cast<size_t>(row) * words + static_cast<size_t>(bit >> 6)] |= (1ULL << (bit & 63));
    };
    auto has_bit = [&](int32_t row, int32_t bit) -> bool {
        return (reach[static_cast<size_t>(row) * words + static_cast<size_t>(bit >> 6)] & (1ULL << (bit & 63))) != 0ULL;
    };
    for (int32_t u : topo) {
        set_bit(u, u);
        for (int32_t v : adj[static_cast<size_t>(u)]) {
            const size_t ru = static_cast<size_t>(u) * words;
            const size_t rv = static_cast<size_t>(v) * words;
            for (size_t w = 0; w < words; ++w) {
                reach[rv + w] |= reach[ru + w];
            }
        }
    }

    // 2. Causal KV Ordering Proof & QKV Overlap Proof (for split A/B modes)
    rep.causal_kv_ok = true;
    rep.qkv_overlap_unlocked = true;
    if (plan.mode != PingPongMode::kSingleBatch) {
        for (int32_t li = 0; li < plan.cfg.num_layers; ++li) {
            const int32_t L = plan.cfg.start_layer + li;
            int32_t a_kv = -1, a_flash = -1, a_woa2a = -1, b_qkv = -1, b_flash = -1;
            for (int32_t i = 0; i < N; ++i) {
                const auto& nd = plan.nodes[static_cast<size_t>(i)];
                if (nd.layer_id != L) continue;
                if (nd.mb == MicrobatchId::kA && nd.stage == StageKind::kKvWrite)               a_kv = i;
                if (nd.mb == MicrobatchId::kA && nd.stage == StageKind::kIdxFlashAttnWinCommit) a_flash = i;
                if (nd.mb == MicrobatchId::kA && nd.stage == StageKind::kCommWoA2a)             a_woa2a = i;
                if (nd.mb == MicrobatchId::kB && nd.stage == StageKind::kMhcPreQkv)             b_qkv = i;
                if (nd.mb == MicrobatchId::kB && nd.stage == StageKind::kIdxFlashAttnWinCommit) b_flash = i;
            }
            if (a_kv < 0 || a_flash < 0 || a_woa2a < 0 || b_qkv < 0 || b_flash < 0) {
                rep.causal_kv_ok = false;
                rep.first_error = "Missing A/B attention stage in layer " + std::to_string(L);
                break;
            }
            // Proof 1: A.KV_write ->* B.Idx+FlashAttn AND A.Idx+FlashAttn(winCommit) ->* B.Idx+FlashAttn
            if (!has_bit(b_flash, a_kv) || !has_bit(b_flash, a_flash)) {
                rep.causal_kv_ok = false;
                rep.first_error = "Causal KV ordering violated in layer " + std::to_string(L);
                break;
            }
            // Proof 2: B.QKV must NOT wait on A.COMM_wo_a2a (unlocks 100% overlap!)
            if (has_bit(b_qkv, a_woa2a)) {
                rep.qkv_overlap_unlocked = false;
                rep.first_error = "B.QKV erroneously serialized after A.COMM_wo_a2a in layer " + std::to_string(L);
                break;
            }
        }
    }

    // 3. Strict Single-`stream_comm_` Total-Order Proof
    rep.comm_totally_ordered_ok = true;
    std::vector<int32_t> comm_nodes;
    for (int32_t i = 0; i < N; ++i) {
        const auto& nd = plan.nodes[static_cast<size_t>(i)];
        if (is_comm_stage(nd.stage) != (nd.stream == StreamId::kComm)) {
            rep.comm_totally_ordered_ok = false;
            rep.first_error = "Comm stage assigned to non-comm stream (or vice versa)";
            break;
        }
        if (nd.stream == StreamId::kComm) {
            comm_nodes.push_back(i);
        }
    }
    rep.num_comm_nodes = static_cast<int32_t>(comm_nodes.size());
    if (rep.comm_totally_ordered_ok) {
        for (size_t k = 0; k < comm_nodes.size(); ++k) {
            const auto& cur = plan.nodes[static_cast<size_t>(comm_nodes[k])];
            if (cur.comm_seq_id != static_cast<int32_t>(k)) {
                rep.comm_totally_ordered_ok = false;
                rep.first_error = "Non-monotonic comm_seq_id";
                break;
            }
            if (k > 0 && !has_bit(comm_nodes[k], comm_nodes[k - 1])) {
                rep.comm_totally_ordered_ok = false;
                rep.first_error = "Two comm ops are not strictly ordered on stream_comm_";
                break;
            }
        }
    }

    // 4. 4-Rank Lockstep Collective Agreement Proof
    rep.lockstep_4rank_ok = true;
    if (rank_plans != nullptr) {
        for (int r = 1; r < kWorldSize; ++r) {
            const DagPlan* rp = (*rank_plans)[static_cast<size_t>(r)];
            if (rp == nullptr || rp->num_comm_ops != plan.num_comm_ops) {
                rep.lockstep_4rank_ok = false;
                rep.first_error = "Rank comm_ops count mismatch";
                break;
            }
            std::vector<int32_t> r_comm;
            for (const auto& nd : rp->nodes) {
                if (nd.stream == StreamId::kComm) r_comm.push_back(nd.node_id);
            }
            if (r_comm.size() != comm_nodes.size()) {
                rep.lockstep_4rank_ok = false;
                rep.first_error = "Rank comm node list length mismatch";
                break;
            }
            for (size_t k = 0; k < comm_nodes.size(); ++k) {
                const auto& c0 = plan.nodes[static_cast<size_t>(comm_nodes[k])];
                const auto& cr = rp->nodes[static_cast<size_t>(r_comm[k])];
                if (c0.comm_seq_id != cr.comm_seq_id ||
                    c0.stage       != cr.stage ||
                    c0.layer_id    != cr.layer_id ||
                    c0.mb          != cr.mb ||
                    c0.band_id     != cr.band_id ||
                    c0.comm_bytes  != cr.comm_bytes) {
                    rep.lockstep_4rank_ok = false;
                    rep.first_error = "4-rank lockstep collective mismatch at seq " + std::to_string(k);
                    break;
                }
            }
            if (!rep.lockstep_4rank_ok) break;
        }
    }

    // 5. Static Buffer Hazard Proof (ZERO RW/WW conflicts between any unordered node pair)
    rep.zero_buffer_hazards_ok = true;
    for (int32_t i = 0; i < N; ++i) {
        const auto& ni = plan.nodes[static_cast<size_t>(i)];
        for (int32_t j = i + 1; j < N; ++j) {
            // Ordered pairs cannot overlap in time
            if (has_bit(j, i) || has_bit(i, j)) continue;
            const auto& nj = plan.nodes[static_cast<size_t>(j)];
            const uint32_t ww = ni.writes_bufs & nj.writes_bufs;
            const uint32_t rw = (ni.writes_bufs & nj.reads_bufs) | (ni.reads_bufs & nj.writes_bufs);
            if ((ww | rw) != 0u) {
                rep.num_hazards_found++;
                if (rep.zero_buffer_hazards_ok) {
                    rep.zero_buffer_hazards_ok = false;
                    rep.first_error = "Buffer hazard between node " + std::to_string(i) +
                                      " (" + stage_name(ni.stage) + ") and node " + std::to_string(j) +
                                      " (" + stage_name(nj.stage) + ")";
                }
            }
        }
    }

    rep.ok = rep.acyclic_ok && rep.causal_kv_ok && rep.qkv_overlap_unlocked &&
             rep.comm_totally_ordered_ok && rep.lockstep_4rank_ok && rep.zero_buffer_hazards_ok;
    return rep;
}

// ============================================================================
// 6. Stream/Event DAG Orchestrator (CUDA-ready & Host-testable)
// ============================================================================

template <typename OnLaunchFn, typename OnRecordEventFn, typename OnWaitEventFn>
inline bool execute_dag_plan(
    const DagPlan& plan,
    OnLaunchFn&& on_launch,
    OnRecordEventFn&& on_record_event,
    OnWaitEventFn&& on_wait_event
) {
    std::vector<uint8_t> event_recorded(static_cast<size_t>(std::max<int32_t>(1, plan.num_events)), 0u);
    for (const auto& nd : plan.nodes) {
        for (int32_t ev : nd.wait_event_ids) {
            if (ev < 0 || ev >= plan.num_events || event_recorded[static_cast<size_t>(ev)] == 0u) {
                return false; // Fail closed: waited on unrecorded event!
            }
            if (!on_wait_event(nd.stream, ev)) return false;
        }
        if (!on_launch(nd)) return false;
        if (nd.event_record_id >= 0) {
            if (nd.event_record_id >= plan.num_events) return false;
            if (!on_record_event(nd.stream, nd.event_record_id)) return false;
            event_recorded[static_cast<size_t>(nd.event_record_id)] = 1u;
        }
    }
    return true;
}

// ============================================================================
// 7. Calibrated 4-Spark GB10 + 200G RoCE Discrete-Event Timeline Simulator
//    Anchored to live 4-Spark task-5875 X-ray (M=8192, L=20 -> 917.8 ms) and
//    live GB10 silicon receipts (CQSP-64 v2 & Exact 1214 MoE).
// ============================================================================

struct Gb10Calibration {
    // 200G ConnectX-7 RoCE (CRS812 4-Spark)
    double roce_w2_rs_bw_gbs      = kRoceUniBwGBs; // 22.25 GB/s uni pure wire
    double roce_w2_rs_fixed_ms    = 0.086;         // Ring setup/tail per band (1.500 ms/band @ 8K -> 30 ms/20L)
    double roce_moe_ag_eff_gbs    = 11.904;        // Effective 3-hop ring + pack/unpack (3.000 ms @ 8K -> 60 ms/20L)
    double roce_moe_ag_fixed_ms   = 0.250;
    double roce_wo_a2a_eff_gbs    = 17.302;        // Effective A2A + pack/unpack (1.000 ms @ 8K -> 20 ms/20L)
    double roce_wo_a2a_fixed_ms   = 0.250;

    // SM contention model when SM_RESERVE=8 runs compute on 40 SMs vs 48 SMs:
    //   blended slowdown = 1.0 + sm_compute_weight * (sm_full - active_sms) / active_sms
    //   At 40/48 SMs & weight 0.70 -> 1.140x (reflects mixed TC-compute + DRAM-BW saturation on GB10).
    double sm_compute_weight      = 0.70;

    // Per-layer 48-SM compute times calibrated at M = 8192 (sums to 807.8 ms / 20L -> +110 ms comm = 917.8 ms!):
    double mhc_pre_qkv_8k_ms      = 2.866; // + 0.084 avg KV_write = 2.950 ms/L
    double kv_write_src_8k_ms     = 0.560; // Only on KV-source layers {2, 8, 14, 20} (3/20 = 0.084 avg)
    double flash_win_woa_8k_ms    = 5.050; // FlashAttn (3.85) + wo_a (1.20)
    double indexer_src_8k_ms      = 1.667; // Only on Index-source layers {2, 8, 14} (3/20 = 0.250 avg)
    double wob_mhc_router_8k_ms   = 2.700; // wo_b (1.65) + mHC_post_attn + ffn_norm (0.55) + router (0.50)
    double unpack_moe_8k_ms       = 0.200;
    double csr_pack_8k_ms         = 0.450;
    double shared_w1w3_8k_ms      = 0.750;
    double stitch_mhc_ffn_8k_ms   = 0.550;

    // Routed 384-expert MXFP4 MoE (48 SMs, anchored to GB10 live silicon scaling:
    //   4K = 11.728 ms, 8K = 19.074 ms, 16K = 42.521 ms [measured unsplit L2 spill] or 1.770x [L2-clean]):
    //   At 8K: routed_w1w3 = 13.80 ms, routed_w2 (+ shared_w2) = 12.390 ms @ 48 SMs
    //   (-> 13.691 ms with 4-band SM_RESERVE=8 on Bands 1..3 -> exact 917.8 ms total for 20L!).
    double routed_w1w3_8k_ms      = 13.800;
    double routed_w2_8k_ms        = 12.390;
    double moe_cold_weight_frac   = 0.22974; // Exact fit to 11.728 / 19.074 = 0.61487 at 4K!
    bool   model_16k_l2_spill     = false;   // false = Pass 15E L2-clean 16K (1.770x); true = raw 40.9 TF (2.229x)
    double moe_16k_l2_spill_mult  = 1.25928; // 2.22926 / 1.77026 (live GB10 40.9 TF vs 45.6 TF)

    double sm_slowdown(int32_t active_sms, int32_t sm_full) const noexcept {
        if (active_sms <= 0 || active_sms >= sm_full) return 1.0;
        const double ratio = static_cast<double>(sm_full - active_sms) / static_cast<double>(active_sms);
        return 1.0 + sm_compute_weight * ratio;
    }

    double moe_scale_factor(int32_t tokens) const noexcept {
        const double m8 = static_cast<double>(tokens) / 8192.0;
        double f = moe_cold_weight_frac + (1.0 - moe_cold_weight_frac) * m8;
        if (model_16k_l2_spill && tokens > 8192) {
            // Smoothly ramp measured L2-spill penalty from 8192 -> 16384
            const double t = std::min(1.0, static_cast<double>(tokens - 8192) / 8192.0);
            f *= (1.0 + t * (moe_16k_l2_spill_mult - 1.0));
        }
        return f;
    }

    double node_base_48sm_ms(const DagNode& nd, const DagPlan& plan) const noexcept {
        const double m8 = static_cast<double>(nd.tokens) / 8192.0;
        if (nd.stream == StreamId::kComm) {
            const double bytes = static_cast<double>(nd.comm_bytes);
            switch (nd.stage) {
                case StageKind::kCommWoA2a:
                    return roce_wo_a2a_fixed_ms + (bytes / (roce_wo_a2a_eff_gbs * 1e9)) * 1e3;
                case StageKind::kCommSpMoeAg:
                    return roce_moe_ag_fixed_ms + (bytes / (roce_moe_ag_eff_gbs * 1e9)) * 1e3;
                case StageKind::kCommW2Rs:
                    return roce_w2_rs_fixed_ms + (bytes / (roce_w2_rs_bw_gbs * 1e9)) * 1e3;
                default:
                    return 0.0;
            }
        }

        // Compute stages (base 48-SM duration before dynamic or persistent SM contention)
        double base_ms = 0.0;
        switch (nd.stage) {
            case StageKind::kMhcPreQkv:
                base_ms = 0.04 + (mhc_pre_qkv_8k_ms - 0.04) * m8;
                break;
            case StageKind::kKvWrite:
                base_ms = is_kv_source_layer(nd.layer_id)
                              ? (0.02 + (kv_write_src_8k_ms - 0.02) * m8)
                              : 0.0;
                break;
            case StageKind::kIdxFlashAttnWinCommit: {
                const double idx = is_index_source_layer(nd.layer_id)
                                       ? (0.04 + (indexer_src_8k_ms - 0.04) * m8)
                                       : 0.0;
                base_ms = 0.08 + (flash_win_woa_8k_ms - 0.08) * m8 + idx;
                break;
            }
            case StageKind::kWoBMhcPostRouterPack:
                base_ms = 0.06 + (wob_mhc_router_8k_ms - 0.06) * m8;
                break;
            case StageKind::kUnpackMoeSharedW1W3: {
                // In Mode 1, CSR pack is a separate unified node; in Single/Mode 2, CSR is included here.
                const bool includes_csr = (plan.mode != PingPongMode::kAttnPingPongUnifiedMoe &&
                                           plan.mode != PingPongMode::kHybrid16kW1W3);
                const double csr = includes_csr ? (0.03 + (csr_pack_8k_ms - 0.03) * m8) : 0.0;
                base_ms = (0.01 + (unpack_moe_8k_ms - 0.01) * m8) +
                          (0.02 + (shared_w1w3_8k_ms - 0.02) * m8) + csr;
                break;
            }
            case StageKind::kCsrPackUnified:
                base_ms = 0.03 + (csr_pack_8k_ms - 0.03) * m8;
                break;
            case StageKind::kRoutedW1W3:
                base_ms = routed_w1w3_8k_ms * moe_scale_factor(nd.tokens);
                break;
            case StageKind::kRoutedW2Band: {
                const double col_frac = (nd.band_cols > 0)
                                            ? (static_cast<double>(nd.band_cols) / static_cast<double>(plan.cfg.hidden_size))
                                            : 1.0;
                base_ms = routed_w2_8k_ms * moe_scale_factor(nd.tokens) * col_frac;
                break;
            }
            case StageKind::kStitchMhcPostFfn:
                base_ms = 0.02 + (stitch_mhc_ffn_8k_ms - 0.02) * m8;
                break;
            default:
                base_ms = 0.0;
                break;
        }
        return base_ms;
    }

    double node_duration_ms(const DagNode& nd, const DagPlan& plan) const noexcept {
        const double base_ms = node_base_48sm_ms(nd, plan);
        if (nd.stream == StreamId::kComm) return base_ms;
        return base_ms * sm_slowdown(nd.active_sms, plan.cfg.sm_count);
    }
};

struct NodeTiming {
    int32_t node_id  = -1;
    double  start_ms = 0.0;
    double  end_ms   = 0.0;
};

struct TimelineSimResult {
    PingPongMode            mode               = PingPongMode::kSingleBatch;
    int32_t                 total_tokens       = 0;
    int32_t                 num_layers         = 0;
    double                  wall_ms            = 0.0;
    double                  ms_per_layer       = 0.0;
    double                  ms_per_8k_equiv    = 0.0;
    double                  tokens_per_sec     = 0.0;
    double                  compute_busy_ms    = 0.0;
    double                  comm_busy_ms       = 0.0;
    double                  comm_exposed_ms    = 0.0; // Time where comm ran while compute was idle!
    double                  comm_hidden_ms     = 0.0; // Time where comm overlapped with active compute!
    double                  comm_hidden_pct    = 0.0;
    double                  comm_wo_a2a_ms     = 0.0;
    double                  comm_sp_moe_ag_ms  = 0.0;
    double                  comm_w2_rs_ms      = 0.0;
    std::vector<NodeTiming> timings;
};

inline TimelineSimResult simulate_gb10_timeline(
    const DagPlan& plan,
    const Gb10Calibration& cal = Gb10Calibration{}
) {
    TimelineSimResult res;
    res.mode         = plan.mode;
    res.total_tokens = plan.cfg.total_tokens;
    res.num_layers   = plan.cfg.num_layers;

    const size_t N = plan.nodes.size();
    res.timings.resize(N);

    double stream_free[2] = {0.0, 0.0};
    struct Interval { double s; double e; };
    std::vector<Interval> comp_iv;
    std::vector<Interval> comm_iv;
    comp_iv.reserve(N);
    comm_iv.reserve(N);

    for (size_t i = 0; i < N; ++i) {
        const auto& nd = plan.nodes[i];
        const int sid = static_cast<int>(nd.stream);
        double ready = stream_free[sid];
        for (int32_t dep : nd.deps) {
            ready = std::max(ready, res.timings[static_cast<size_t>(dep)].end_ms);
        }
        double dur = 0.0;
        if (nd.stream == StreamId::kComm) {
            dur = cal.node_base_48sm_ms(nd, plan);
        } else {
            const double base_ms = cal.node_base_48sm_ms(nd, plan);
            // Persistent W2 band kernels launched with `<<<40, 512>>>` (active_sms < sm_count) stay
            // capped at `active_sms` for their full band duration; non-persistent tiled compute kernels
            // (QKV, FlashAttn, routed_w1w3, etc.) only contend during the exact interval while
            // `stream_comm_` is concurrently busy, then immediately expand to all 48 SMs!
            if (nd.stage == StageKind::kRoutedW2Band && nd.active_sms < plan.cfg.sm_count) {
                dur = base_ms * cal.sm_slowdown(nd.active_sms, plan.cfg.sm_count);
            } else {
                const double slow = cal.sm_slowdown(plan.cfg.overlap_compute_sms(), plan.cfg.sm_count);
                // Compute how much of [ready, ...] overlaps with already-queued stream_comm_ busy window
                const double comm_rem = std::max(0.0, stream_free[1] - ready);
                if (comm_rem > 0.0 && base_ms > 0.0) {
                    const double work_during_comm = std::min(base_ms, comm_rem / slow);
                    const double t_during_comm    = work_during_comm * slow;
                    const double rem_work         = base_ms - work_during_comm;
                    dur = t_during_comm + rem_work;
                } else {
                    dur = base_ms;
                }
            }
        }
        const double fin = ready + dur;
        stream_free[sid] = fin;
        res.timings[i] = NodeTiming{nd.node_id, ready, fin};
        if (nd.stream == StreamId::kCompute) {
            res.compute_busy_ms += dur;
            if (dur > 0.0) comp_iv.push_back({ready, fin});
        } else {
            res.comm_busy_ms += dur;
            if (dur > 0.0) comm_iv.push_back({ready, fin});
            if (nd.stage == StageKind::kCommWoA2a)        res.comm_wo_a2a_ms    += dur;
            else if (nd.stage == StageKind::kCommSpMoeAg) res.comm_sp_moe_ag_ms += dur;
            else if (nd.stage == StageKind::kCommW2Rs)    res.comm_w2_rs_ms     += dur;
        }
    }

    res.wall_ms = std::max(stream_free[0], stream_free[1]);
    res.ms_per_layer = (res.num_layers > 0) ? (res.wall_ms / static_cast<double>(res.num_layers)) : 0.0;
    res.ms_per_8k_equiv = (res.total_tokens > 0)
                              ? (res.wall_ms * (8192.0 / static_cast<double>(res.total_tokens)))
                              : 0.0;
    res.tokens_per_sec = (res.wall_ms > 0.0)
                             ? (static_cast<double>(res.total_tokens) / (res.wall_ms * 1e-3))
                             : 0.0;

    // Exact interval intersection between sorted compute intervals & sorted comm intervals
    size_t ic = 0, ik = 0;
    double overlap = 0.0;
    while (ic < comp_iv.size() && ik < comm_iv.size()) {
        const double lo = std::max(comp_iv[ic].s, comm_iv[ik].s);
        const double hi = std::min(comp_iv[ic].e, comm_iv[ik].e);
        if (hi > lo) overlap += (hi - lo);
        if (comp_iv[ic].e < comm_iv[ik].e) ++ic;
        else ++ik;
    }
    res.comm_hidden_ms  = overlap;
    res.comm_exposed_ms = std::max(0.0, res.comm_busy_ms - overlap);
    res.comm_hidden_pct = (res.comm_busy_ms > 0.0) ? (100.0 * overlap / res.comm_busy_ms) : 100.0;
    return res;
}

// ============================================================================
// 8. Exact 0-ULP Multi-Layer 4-Rank Toy Reference Parity Engine
//    Executes the ACTUAL `DagPlan` for SingleBatch, Mode 1, and Mode 2 across
//    4 simulated ranks with:
//      - IEEE-754 RNE BF16 rounding
//      - 4-stream mHC Sinkhorn-20 pre/post residual mixing + RMSNorm
//      - Causal SWA win_ring + Causal 2:1 Compressed CSA2 KV Pool + Top-K Indexer
//      - TP4 wo_a -> 4-rank All-to-All -> wo_b -> canonical ((r0+r1)+(r2+r3)) BF16
//      - Top-2 Routed MoE + Shared Expert -> 4-rank Packed MoE AG +
//        4-rank 4-Band FP32 ReduceScatter -> RNE BF16!
// ============================================================================

inline uint16_t float_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_float(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float canonical_sum4_f32(float r0, float r1, float r2, float r3) noexcept {
    return (r0 + r1) + (r2 + r3);
}

struct ToyModelSpec {
    int32_t num_layers  = 4;
    int32_t start_layer = 1; // Includes L2 (KV-source 2:1 + Index-source!) and L1, L3, L4
    int32_t hidden      = 16; // Divisible by 4 (4 bands x 4 cols)
    int32_t hc_mult     = 4;
    int32_t num_heads   = 4;  // 1 head per rank (4 ranks)
    int32_t head_dim    = 8;
    int32_t swa_window  = 4;  // Compact SWA ring (< M/2 so A's winCommit genuinely feeds B!)
    int32_t num_experts = 8;
    int32_t top_k       = 2;
    int32_t inter_rank  = 4;
};

struct ToyLayerWeights {
    std::vector<float> attn_norm;   // [H]
    std::vector<float> ffn_norm;    // [H]
    std::vector<float> wq;          // [num_heads * D, H]
    std::vector<float> wkv;         // [D, H]
    std::vector<float> wo_a;        // [num_heads * D, D] (rank-local projection)
    std::vector<float> wo_b;        // [H, num_heads * D]
    std::vector<float> gate_w;      // [E, H]
    std::vector<float> sh_w1;       // [4 * I_r, H]
    std::vector<float> sh_w3;       // [4 * I_r, H]
    std::vector<float> sh_w2;       // [H, 4 * I_r]
    std::vector<float> exp_w1;      // [E, 4 * I_r, H]
    std::vector<float> exp_w3;      // [E, 4 * I_r, H]
    std::vector<float> exp_w2;      // [E, H, 4 * I_r]
    std::array<float, 4> hc_pre_attn{};
    std::array<float, 4> hc_post_attn{};
    std::array<float, 4> hc_pre_ffn{};
    std::array<float, 4> hc_post_ffn{};
    std::array<float, 16> hc_comb_attn{};
    std::array<float, 16> hc_comb_ffn{};
};

inline ToyLayerWeights make_deterministic_toy_layer(const ToyModelSpec& sp, int32_t layer_id) {
    ToyLayerWeights w;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(layer_id + 17) * 0xBF58476D1CE4E5B9ULL);
    auto next_f = [&](float scale) -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t v = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
        const float u = (static_cast<float>(v) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
        return bf16_to_float(float_to_bf16_rne(u * scale));
    };
    const int32_t H = sp.hidden;
    const int32_t D = sp.head_dim;
    const int32_t NH = sp.num_heads;
    const int32_t I = 4 * sp.inter_rank;
    const int32_t E = sp.num_experts;

    w.attn_norm.resize(static_cast<size_t>(H));
    w.ffn_norm.resize(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) {
        w.attn_norm[static_cast<size_t>(i)] = 1.0f + next_f(0.15f);
        w.ffn_norm[static_cast<size_t>(i)]  = 1.0f + next_f(0.15f);
    }
    auto fill_vec = [&](std::vector<float>& dst, size_t n, float sc) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = next_f(sc);
    };
    fill_vec(w.wq,     static_cast<size_t>(NH * D * H), 0.25f);
    fill_vec(w.wkv,    static_cast<size_t>(D * H),      0.25f);
    fill_vec(w.wo_a,   static_cast<size_t>(NH * D * D), 0.25f);
    fill_vec(w.wo_b,   static_cast<size_t>(H * NH * D), 0.20f);
    fill_vec(w.gate_w, static_cast<size_t>(E * H),      0.30f);
    fill_vec(w.sh_w1,  static_cast<size_t>(I * H),      0.22f);
    fill_vec(w.sh_w3,  static_cast<size_t>(I * H),      0.22f);
    fill_vec(w.sh_w2,  static_cast<size_t>(H * I),      0.22f);
    fill_vec(w.exp_w1, static_cast<size_t>(E * I * H),  0.22f);
    fill_vec(w.exp_w3, static_cast<size_t>(E * I * H),  0.22f);
    fill_vec(w.exp_w2, static_cast<size_t>(E * H * I),  0.22f);

    // Doubly-stochastic Sinkhorn-20 mHC matrices (fixed deterministic per layer)
    auto make_sinkhorn = [&](std::array<float, 16>& mat) {
        for (int i = 0; i < 16; ++i) mat[static_cast<size_t>(i)] = std::exp(next_f(0.5f));
        for (int it = 0; it < kHcSinkhornIters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float s = kHcEps;
                for (int c = 0; c < 4; ++c) s += mat[static_cast<size_t>(r * 4 + c)];
                for (int c = 0; c < 4; ++c) mat[static_cast<size_t>(r * 4 + c)] /= s;
            }
            for (int c = 0; c < 4; ++c) {
                float s = kHcEps;
                for (int r = 0; r < 4; ++r) s += mat[static_cast<size_t>(r * 4 + c)];
                for (int r = 0; r < 4; ++r) mat[static_cast<size_t>(r * 4 + c)] /= s;
            }
        }
    };
    make_sinkhorn(w.hc_comb_attn);
    make_sinkhorn(w.hc_comb_ffn);
    for (int s = 0; s < 4; ++s) {
        w.hc_pre_attn[static_cast<size_t>(s)]  = 0.25f + next_f(0.05f);
        w.hc_post_attn[static_cast<size_t>(s)] = 0.25f + next_f(0.05f);
        w.hc_pre_ffn[static_cast<size_t>(s)]   = 0.25f + next_f(0.05f);
        w.hc_post_ffn[static_cast<size_t>(s)]  = 0.25f + next_f(0.05f);
    }
    return w;
}

struct ToyRunOutput {
    std::vector<uint16_t> h4_final_bf16;       // [M, 4, H] exact BF16 bits
    std::vector<uint16_t> win_ring_final_bf16; // [num_layers, swa_window, D]
    std::vector<uint16_t> comp_kv_final_bf16;  // [num_layers, M/2, D]
    int32_t               comm_ops_executed = 0;
};

// Executes the exact `DagPlan` across 4 simulated TP4/SP4 ranks on a full
// multi-layer causal Attention (SWA win_ring + 2:1 CSA2 comp_kv) + MoE + mHC model.
// If `inject_causal_kv_bug` is true (negative control), microbatch B ignores A's
// KV writes in win_ring and comp_kv, proving the causal dependency is genuinely active!
inline ToyRunOutput run_toy_multilayer_dag(
    const DagPlan& plan,
    const ToyModelSpec& sp,
    const std::vector<ToyLayerWeights>& layers,
    const std::vector<uint16_t>& h4_init_bf16, // [M, 4, H]
    bool inject_causal_kv_bug = false
) {
    const int32_t M  = plan.cfg.total_tokens;
    const int32_t H  = sp.hidden;
    const int32_t D  = sp.head_dim;
    const int32_t E  = sp.num_experts;
    const int32_t K  = sp.top_k;
    const int32_t Ir = sp.inter_rank;
    const int32_t W  = kWorldSize;
    const int32_t M_sp = M / W;

    // 4-rank SP-sharded residual stream h4 (rank r owns contiguous quarter [r*M_sp .. (r+1)*M_sp))
    // For microbatch split A=[0..Ma), B=[Ma..M), each rank owns A_sp = Ma/4 and B_sp = Mb/4.
    std::vector<uint16_t> h4 = h4_init_bf16; // [M, 4, H]

    // Per-layer persistent KV state (SWA win_ring [swa_window, D] + 2:1 compressed comp_kv [M/2, D])
    std::vector<std::vector<uint16_t>> win_ring(
        static_cast<size_t>(sp.num_layers),
        std::vector<uint16_t>(static_cast<size_t>(sp.swa_window * D), 0u));
    std::vector<std::vector<uint16_t>> comp_kv(
        static_cast<size_t>(sp.num_layers),
        std::vector<uint16_t>(static_cast<size_t>((M / 2) * D), 0u));
    std::vector<std::vector<uint8_t>> comp_kv_valid(
        static_cast<size_t>(sp.num_layers),
        std::vector<uint8_t>(static_cast<size_t>(M / 2), 0u));

    // Per-layer / per-microbatch scratch
    std::vector<uint16_t> x_norm_attn(static_cast<size_t>(M * H), 0u);
    std::vector<uint16_t> q_buf(static_cast<size_t>(W * M * D), 0u);      // [rank, M, D]
    std::vector<uint16_t> kv_cur(static_cast<size_t>(M * D), 0u);         // [M, D]
    std::vector<uint16_t> wo_a_tx(static_cast<size_t>(W * M * D), 0u);    // [rank, M, D]
    std::vector<uint16_t> wo_a_rx(static_cast<size_t>(W * M * D), 0u);    // [rank, M, D]
    std::vector<uint16_t> attn_out_bf16(static_cast<size_t>(M * H), 0u);  // [M, H]

    std::vector<uint16_t> x_norm_ffn_local(static_cast<size_t>(M * H), 0u);
    std::vector<int32_t>  eids_local(static_cast<size_t>(M * K), 0);
    std::vector<float>    rw_local(static_cast<size_t>(M * K), 0.0f);

    std::vector<uint16_t> x_norm_ffn_ag(static_cast<size_t>(M * H), 0u);
    std::vector<int32_t>  eids_ag(static_cast<size_t>(M * K), 0);
    std::vector<float>    rw_ag(static_cast<size_t>(M * K), 0.0f);

    std::vector<uint16_t> sh_act(static_cast<size_t>(W * M * Ir), 0u);         // [rank, M, Ir]
    std::vector<uint16_t> exp_act(static_cast<size_t>(W * M * K * Ir), 0u);    // [rank, M, K, Ir]
    std::vector<float>    w2_partial(static_cast<size_t>(W * M * H), 0.0f);    // [rank, M, H]
    std::vector<uint16_t> ffn_out_bf16(static_cast<size_t>(M * H), 0u);        // [M, H]

    auto rmsnorm_row = [&](const float* x, const float* gamma, uint16_t* out_bf16) {
        float ss = 0.0f;
        for (int c = 0; c < H; ++c) ss += x[c] * x[c];
        const float rsqrt = 1.0f / std::sqrt(ss / static_cast<float>(H) + kRmsNormEps);
        for (int c = 0; c < H; ++c) {
            out_bf16[c] = float_to_bf16_rne(x[c] * rsqrt * gamma[c]);
        }
    };

    auto mhc_pre_row = [&](int32_t m, const std::array<float, 4>& pre_w, float* out_f32) {
        for (int c = 0; c < H; ++c) {
            float acc = 0.0f;
            for (int s = 0; s < 4; ++s) {
                acc += pre_w[static_cast<size_t>(s)] *
                       bf16_to_float(h4[static_cast<size_t>((m * 4 + s) * H + c)]);
            }
            out_f32[c] = acc;
        }
    };

    auto mhc_post_row = [&](int32_t m, const uint16_t* sub_bf16,
                            const std::array<float, 4>& post_w,
                            const std::array<float, 16>& comb) {
        float prev[4];
        for (int c = 0; c < H; ++c) {
            for (int s = 0; s < 4; ++s) {
                prev[s] = bf16_to_float(h4[static_cast<size_t>((m * 4 + s) * H + c)]);
            }
            const float sub = bf16_to_float(sub_bf16[c]);
            for (int s = 0; s < 4; ++s) {
                float acc = post_w[static_cast<size_t>(s)] * sub;
                for (int r = 0; r < 4; ++r) {
                    acc += comb[static_cast<size_t>(s * 4 + r)] * prev[r];
                }
                h4[static_cast<size_t>((m * 4 + s) * H + c)] = float_to_bf16_rne(acc);
            }
        }
    };

    int32_t comm_count = 0;

    auto on_launch = [&](const DagNode& nd) -> bool {
        const int32_t li = nd.layer_id - sp.start_layer;
        const auto& lw = layers[static_cast<size_t>(li)];
        const int32_t t0 = nd.token_offset;
        const int32_t t1 = t0 + nd.tokens;

        switch (nd.stage) {
            case StageKind::kMhcPreQkv: {
                std::vector<float> tmp(static_cast<size_t>(H));
                for (int32_t m = t0; m < t1; ++m) {
                    mhc_pre_row(m, lw.hc_pre_attn, tmp.data());
                    rmsnorm_row(tmp.data(), lw.attn_norm.data(), &x_norm_attn[static_cast<size_t>(m * H)]);
                    // Q projection (per rank head) & KV projection
                    for (int r = 0; r < W; ++r) {
                        for (int d = 0; d < D; ++d) {
                            float acc = 0.0f;
                            const float* wrow = &lw.wq[static_cast<size_t>((r * D + d) * H)];
                            for (int c = 0; c < H; ++c) {
                                acc += bf16_to_float(x_norm_attn[static_cast<size_t>(m * H + c)]) * wrow[c];
                            }
                            // Deterministic position-dependent RoPE phase on last 2 dims
                            if (d >= D - 2) {
                                const float ang = 0.1f * static_cast<float>(m + 1);
                                acc *= ((d == D - 2) ? std::cos(ang) : std::sin(ang));
                            }
                            q_buf[static_cast<size_t>((r * M + m) * D + d)] = float_to_bf16_rne(acc);
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        const float* wrow = &lw.wkv[static_cast<size_t>(d * H)];
                        for (int c = 0; c < H; ++c) {
                            acc += bf16_to_float(x_norm_attn[static_cast<size_t>(m * H + c)]) * wrow[c];
                        }
                        kv_cur[static_cast<size_t>(m * D + d)] = float_to_bf16_rne(acc);
                    }
                }
                break;
            }
            case StageKind::kKvWrite: {
                // On KV-source layers (e.g. L=2), 2:1 compress adjacent pairs [2c, 2c+1] into comp_kv[c]
                if (is_kv_source_layer(nd.layer_id)) {
                    for (int32_t m = t0; m + 1 < t1; m += 2) {
                        const int32_t cid = m / 2;
                        for (int d = 0; d < D; ++d) {
                            const float v0 = bf16_to_float(kv_cur[static_cast<size_t>(m * D + d)]);
                            const float v1 = bf16_to_float(kv_cur[static_cast<size_t>((m + 1) * D + d)]);
                            comp_kv[static_cast<size_t>(li)][static_cast<size_t>(cid * D + d)] =
                                float_to_bf16_rne(0.5f * (v0 + v1));
                        }
                        comp_kv_valid[static_cast<size_t>(li)][static_cast<size_t>(cid)] = 1u;
                    }
                }
                break;
            }
            case StageKind::kIdxFlashAttnWinCommit: {
                const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
                const bool use_csa = is_kv_source_layer(nd.layer_id);
                // Causal SWA (win_ring + current microbatch kv_cur) + CSA2 compressed KV attention!
                for (int r = 0; r < W; ++r) {
                    for (int32_t m = t0; m < t1; ++m) {
                        const int32_t swa_lo = std::max<int32_t>(0, m - sp.swa_window + 1);
                        std::vector<float> scores;
                        std::vector<std::array<float, 32>> vals;
                        // 1. SWA causal window keys [swa_lo .. m]
                        for (int32_t kpos = swa_lo; kpos <= m; ++kpos) {
                            const uint16_t* kptr = nullptr;
                            if (kpos >= t0) {
                                kptr = &kv_cur[static_cast<size_t>(kpos * D)];
                            } else {
                                // Strictly reads A's committed win_ring!
                                if (inject_causal_kv_bug && nd.mb == MicrobatchId::kB) {
                                    continue; // Negative control: drop A's committed SWA ring!
                                }
                                kptr = &win_ring[static_cast<size_t>(li)][static_cast<size_t>((kpos % sp.swa_window) * D)];
                            }
                            float dot = 0.0f;
                            std::array<float, 32> v{};
                            for (int d = 0; d < D; ++d) {
                                const float kf = bf16_to_float(kptr[d]);
                                dot += bf16_to_float(q_buf[static_cast<size_t>((r * M + m) * D + d)]) * kf;
                                v[static_cast<size_t>(d)] = kf;
                            }
                            scores.push_back(dot * inv_sqrt_d);
                            vals.push_back(v);
                        }
                        // 2. CSA2 causal compressed KV entries strictly preceding SWA window (if KV-source layer)
                        if (use_csa) {
                            const int32_t max_cid = (m + 1) / 2;
                            for (int32_t cid = 0; cid < max_cid; ++cid) {
                                if (inject_causal_kv_bug && nd.mb == MicrobatchId::kB && (cid * 2 < t0)) {
                                    continue;
                                }
                                if (comp_kv_valid[static_cast<size_t>(li)][static_cast<size_t>(cid)] == 0u) {
                                    return false; // Causal violation detected at runtime!
                                }
                                const uint16_t* kptr = &comp_kv[static_cast<size_t>(li)][static_cast<size_t>(cid * D)];
                                float dot = 0.0f;
                                std::array<float, 32> v{};
                                for (int d = 0; d < D; ++d) {
                                    const float kf = bf16_to_float(kptr[d]);
                                    dot += bf16_to_float(q_buf[static_cast<size_t>((r * M + m) * D + d)]) * kf;
                                    v[static_cast<size_t>(d)] = kf;
                                }
                                scores.push_back(dot * inv_sqrt_d);
                                vals.push_back(v);
                            }
                        }
                        // Exact canonical softmax
                        float mx = -std::numeric_limits<float>::infinity();
                        for (float sc : scores) mx = std::max(mx, sc);
                        float denom = 0.0f;
                        for (float& sc : scores) {
                            sc = std::exp(sc - mx);
                            denom += sc;
                        }
                        std::array<float, 32> o{};
                        for (size_t idx = 0; idx < scores.size(); ++idx) {
                            const float p = scores[idx] / denom;
                            for (int d = 0; d < D; ++d) o[static_cast<size_t>(d)] += p * vals[idx][static_cast<size_t>(d)];
                        }
                        // wo_a rank-local projection -> BF16 packed for All-to-All
                        for (int d_out = 0; d_out < D; ++d_out) {
                            float acc = 0.0f;
                            const float* wrow = &lw.wo_a[static_cast<size_t>((r * D + d_out) * D)];
                            for (int d = 0; d < D; ++d) {
                                acc += bf16_to_float(float_to_bf16_rne(o[static_cast<size_t>(d)])) * wrow[d];
                            }
                            wo_a_tx[static_cast<size_t>((r * M + m) * D + d_out)] = float_to_bf16_rne(acc);
                        }
                    }
                }
                // Commit tail `swa_window` tokens of this microbatch into win_ring AFTER FlashAttn!
                const int32_t commit_lo = std::max<int32_t>(t0, t1 - sp.swa_window);
                for (int32_t m = commit_lo; m < t1; ++m) {
                    uint16_t* dst = &win_ring[static_cast<size_t>(li)][static_cast<size_t>((m % sp.swa_window) * D)];
                    std::memcpy(dst, &kv_cur[static_cast<size_t>(m * D)], static_cast<size_t>(D) * sizeof(uint16_t));
                }
                break;
            }
            case StageKind::kCommWoA2a: {
                ++comm_count;
                // 4-rank Token-Owner All-to-All: routes every rank's wo_a slice for [t0..t1)
                for (int r = 0; r < W; ++r) {
                    std::memcpy(
                        &wo_a_rx[static_cast<size_t>((r * M + t0) * D)],
                        &wo_a_tx[static_cast<size_t>((r * M + t0) * D)],
                        static_cast<size_t>(nd.tokens * D) * sizeof(uint16_t));
                }
                break;
            }
            case StageKind::kWoBMhcPostRouterPack: {
                std::vector<float> tmp(static_cast<size_t>(H));
                for (int32_t m = t0; m < t1; ++m) {
                    // 4x rank partial wo_b + canonical ((r0+r1)+(r2+r3)) FP32 -> RNE BF16
                    for (int c = 0; c < H; ++c) {
                        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int r = 0; r < W; ++r) {
                            const float* wrow = &lw.wo_b[static_cast<size_t>(c * (W * D) + r * D)];
                            float acc = 0.0f;
                            for (int d = 0; d < D; ++d) {
                                acc += bf16_to_float(wo_a_rx[static_cast<size_t>((r * M + m) * D + d)]) * wrow[d];
                            }
                            part[r] = acc;
                        }
                        attn_out_bf16[static_cast<size_t>(m * H + c)] =
                            float_to_bf16_rne(canonical_sum4_f32(part[0], part[1], part[2], part[3]));
                    }
                    // Super-fused mHC post-update (attn) + FFN mHC pre-mix + RMSNorm
                    mhc_post_row(m, &attn_out_bf16[static_cast<size_t>(m * H)], lw.hc_post_attn, lw.hc_comb_attn);
                    mhc_pre_row(m, lw.hc_pre_ffn, tmp.data());
                    rmsnorm_row(tmp.data(), lw.ffn_norm.data(), &x_norm_ffn_local[static_cast<size_t>(m * H)]);
                    // Canonical Top-K Router (deterministic tie-break by lower expert ID)
                    std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(E));
                    for (int32_t e = 0; e < E; ++e) {
                        float dot = 0.0f;
                        const float* wrow = &lw.gate_w[static_cast<size_t>(e * H)];
                        for (int c = 0; c < H; ++c) {
                            dot += bf16_to_float(x_norm_ffn_local[static_cast<size_t>(m * H + c)]) * wrow[c];
                        }
                        const float sig = 1.0f / (1.0f + std::exp(-dot));
                        sc[static_cast<size_t>(e)] = {sig, e};
                    }
                    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });
                    float wsum = 1e-20f;
                    for (int k = 0; k < K; ++k) wsum += sc[static_cast<size_t>(k)].first;
                    for (int k = 0; k < K; ++k) {
                        eids_local[static_cast<size_t>(m * K + k)] = sc[static_cast<size_t>(k)].second;
                        rw_local[static_cast<size_t>(m * K + k)]   = (sc[static_cast<size_t>(k)].first / wsum) * kRoutedScalingFactor;
                    }
                }
                break;
            }
            case StageKind::kCommSpMoeAg: {
                ++comm_count;
                // Packed AllGather of (x_norm_ffn, eids, rw) for [t0..t1)
                std::memcpy(&x_norm_ffn_ag[static_cast<size_t>(t0 * H)],
                            &x_norm_ffn_local[static_cast<size_t>(t0 * H)],
                            static_cast<size_t>(nd.tokens * H) * sizeof(uint16_t));
                std::memcpy(&eids_ag[static_cast<size_t>(t0 * K)],
                            &eids_local[static_cast<size_t>(t0 * K)],
                            static_cast<size_t>(nd.tokens * K) * sizeof(int32_t));
                std::memcpy(&rw_ag[static_cast<size_t>(t0 * K)],
                            &rw_local[static_cast<size_t>(t0 * K)],
                            static_cast<size_t>(nd.tokens * K) * sizeof(float));
                break;
            }
            case StageKind::kUnpackMoeSharedW1W3: {
                // Shared W1+W3+SwiGLU (rank-sharded across 4 ranks, row-independent!)
                for (int r = 0; r < W; ++r) {
                    for (int32_t m = t0; m < t1; ++m) {
                        for (int i = 0; i < Ir; ++i) {
                            const int gi = r * Ir + i;
                            float g = 0.0f, u = 0.0f;
                            const float* w1r = &lw.sh_w1[static_cast<size_t>(gi * H)];
                            const float* w3r = &lw.sh_w3[static_cast<size_t>(gi * H)];
                            for (int c = 0; c < H; ++c) {
                                const float xv = bf16_to_float(x_norm_ffn_ag[static_cast<size_t>(m * H + c)]);
                                g += xv * w1r[c];
                                u += xv * w3r[c];
                            }
                            const float silu = g / (1.0f + std::exp(-g));
                            const float act  = std::max(-kSwiGluLimit, std::min(kSwiGluLimit, silu * u));
                            sh_act[static_cast<size_t>((r * M + m) * Ir + i)] = float_to_bf16_rne(act);
                        }
                    }
                }
                break;
            }
            case StageKind::kCsrPackUnified:
                // Logical CSR bucketing over [0..M) (order-invariant; canonical slot order preserved)
                break;
            case StageKind::kRoutedW1W3: {
                // Routed W1+W3+SwiGLU + exact 1214 `rw * act` BEFORE BF16 quantization!
                for (int r = 0; r < W; ++r) {
                    for (int32_t m = t0; m < t1; ++m) {
                        for (int k = 0; k < K; ++k) {
                            const int32_t eid = eids_ag[static_cast<size_t>(m * K + k)];
                            const float   rw  = rw_ag[static_cast<size_t>(m * K + k)];
                            for (int i = 0; i < Ir; ++i) {
                                const int gi = r * Ir + i;
                                const size_t woff = static_cast<size_t>((eid * (W * Ir) + gi) * H);
                                float g = 0.0f, u = 0.0f;
                                for (int c = 0; c < H; ++c) {
                                    const float xv = bf16_to_float(x_norm_ffn_ag[static_cast<size_t>(m * H + c)]);
                                    g += xv * lw.exp_w1[woff + static_cast<size_t>(c)];
                                    u += xv * lw.exp_w3[woff + static_cast<size_t>(c)];
                                }
                                const float silu = g / (1.0f + std::exp(-g));
                                const float act  = std::max(-kSwiGluLimit, std::min(kSwiGluLimit, silu * u));
                                exp_act[static_cast<size_t>(((r * M + m) * K + k) * Ir + i)] =
                                    float_to_bf16_rne(rw * act);
                            }
                        }
                    }
                }
                break;
            }
            case StageKind::kRoutedW2Band: {
                const int32_t c_lo = (nd.band_id >= 0) ? (nd.band_id * nd.band_cols) : 0;
                const int32_t c_hi = (nd.band_id >= 0) ? (c_lo + nd.band_cols) : H;
                for (int r = 0; r < W; ++r) {
                    for (int32_t m = t0; m < t1; ++m) {
                        for (int32_t c = c_lo; c < c_hi; ++c) {
                            // Shared W2 + canonical slot-ordered (k = 0..K-1) routed W2
                            float acc = 0.0f;
                            const float* sw2 = &lw.sh_w2[static_cast<size_t>(c * (W * Ir) + r * Ir)];
                            for (int i = 0; i < Ir; ++i) {
                                acc += bf16_to_float(sh_act[static_cast<size_t>((r * M + m) * Ir + i)]) * sw2[i];
                            }
                            for (int k = 0; k < K; ++k) {
                                const int32_t eid = eids_ag[static_cast<size_t>(m * K + k)];
                                const float* ew2 = &lw.exp_w2[static_cast<size_t>((eid * H + c) * (W * Ir) + r * Ir)];
                                float k_acc = 0.0f;
                                for (int i = 0; i < Ir; ++i) {
                                    k_acc += bf16_to_float(exp_act[static_cast<size_t>(((r * M + m) * K + k) * Ir + i)]) * ew2[i];
                                }
                                acc += k_acc;
                            }
                            w2_partial[static_cast<size_t>((r * M + m) * H + c)] = acc;
                        }
                    }
                }
                break;
            }
            case StageKind::kCommW2Rs: {
                ++comm_count;
                // 4-rank canonical FP32 ReduceScatter -> RNE BF16 over [t0..t1), [c_lo..c_hi)
                const int32_t c_lo = (nd.band_id >= 0) ? (nd.band_id * nd.band_cols) : 0;
                const int32_t c_hi = (nd.band_id >= 0) ? (c_lo + nd.band_cols) : H;
                for (int32_t m = t0; m < t1; ++m) {
                    for (int32_t c = c_lo; c < c_hi; ++c) {
                        const float s = canonical_sum4_f32(
                            w2_partial[static_cast<size_t>((0 * M + m) * H + c)],
                            w2_partial[static_cast<size_t>((1 * M + m) * H + c)],
                            w2_partial[static_cast<size_t>((2 * M + m) * H + c)],
                            w2_partial[static_cast<size_t>((3 * M + m) * H + c)]);
                        ffn_out_bf16[static_cast<size_t>(m * H + c)] = float_to_bf16_rne(s);
                    }
                }
                break;
            }
            case StageKind::kStitchMhcPostFfn: {
                for (int32_t m = t0; m < t1; ++m) {
                    mhc_post_row(m, &ffn_out_bf16[static_cast<size_t>(m * H)], lw.hc_post_ffn, lw.hc_comb_ffn);
                }
                break;
            }
        }
        (void)M_sp;
        return true;
    };

    auto noop_ev = [](StreamId, int32_t) -> bool { return true; };
    const bool ok = execute_dag_plan(plan, on_launch, noop_ev, noop_ev);

    ToyRunOutput out;
    if (!ok) return out;
    out.h4_final_bf16 = std::move(h4);
    out.win_ring_final_bf16.reserve(static_cast<size_t>(sp.num_layers * sp.swa_window * D));
    for (const auto& wr : win_ring) {
        out.win_ring_final_bf16.insert(out.win_ring_final_bf16.end(), wr.begin(), wr.end());
    }
    out.comp_kv_final_bf16.reserve(static_cast<size_t>(sp.num_layers * (M / 2) * D));
    for (const auto& ck : comp_kv) {
        out.comp_kv_final_bf16.insert(out.comp_kv_final_bf16.end(), ck.begin(), ck.end());
    }
    out.comm_ops_executed = comm_count;
    return out;
}

inline size_t count_bf16_bit_diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) noexcept {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

} // namespace ds41::pingpong
