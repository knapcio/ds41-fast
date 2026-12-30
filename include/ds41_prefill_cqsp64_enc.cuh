#pragma once
// ============================================================================
// include/ds41_prefill_cqsp64_enc.cuh — Encoder-Only (L0..L19)
//   CQSP-64 Token-Owner Attention + Native 528 B MXFP8 kv_win Wire +
//   Local-Pair 2:1 356 B comp_kv (100% Lossless / 0-ULP Exact on GB10 sm_121a)
//
// Four pillars (merges cleanly with Canonical-4 wo_b):
//   1. Encoder-Only (L0..L19) wq_b + wo_a + attn_sink full-64-head replication
//      planner & memory budget check (zero-copy when rank*.ds41 is unsharded;
//      boot AllGather with +1.14 GiB net / fail-closed fallback if pre-sharded).
//   2. Token-Owner CQSP-64 Prefill FlashAttention (64 heads/CTA, Q_PER_CTA=1/2/4
//      SWA-128 tiled loop, 4x less CSA2 288B FP4 KV dequant, deletes wo_a2a 100%,
//      0-ULP bit-exact vs TP4-16 rt_prefill_csa2_flash_attn_opt_kernel).
//   3. Native 528 B MXFP8 kv_win wire (4.45x smaller qkv_ag: 2,352 -> 528 B/row;
//      qr_fp8 stays 100% local, zero AG; direct 528 B SWA load & ring commit).
//   4. Local-Pair 2:1 comp_kv on L2, L8, L14 (11.5x smaller wire: 356 B / 2 tok
//      = 178 B/row; 4x less local compute; direct 288B FP4 + 68B PackedIndexPage).
//
// Host-safe (compiles under clang++ -std=c++17 on macOS); CUDA kernels live
// under `#ifdef __CUDACC__`.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_pack.h"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#ifdef __CUDACC__
#include "ds41_cuda_primitives.cuh"
#include "ds41_csa2_longctx.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#endif

namespace ds41::prefill_cqsp64 {

// ============================================================================
// 1. Architecture & Wire Constants (Host + Device)
// ============================================================================

inline constexpr int kEncCqsp64MaxLayer      = ds41::kNumEncoderLayers; // L0..L19 only!
inline constexpr int kDecCqsp64StartLayer    = ds41::kNumEncoderLayers; // L20..L36 Cyclic-4 CED!
inline constexpr int kDecCqsp64EndLayer      = 37;                      // exclusive (exits before DSpark tap L37)
inline constexpr int kDecCqsp64NumLayers     = kDecCqsp64EndLayer - kDecCqsp64StartLayer; // 17
inline constexpr int kCqsp64HeadsAll         = ds41::kNumHeads;         // 64
inline constexpr int kCqsp64OGroupsAll       = ds41::kOGroups;          // 8
inline constexpr int kCqsp64OMidAllDim       = kCqsp64OGroupsAll * ds41::kOLoraRank; // 8192
inline constexpr int kCqsp64OFlatAllDim      = kCqsp64HeadsAll * ds41::kHeadDim;     // 32768

// Shapes of one layer in a pack with sharded attention (`wo_b` is always whole).
struct AttnShardShape { int wq_b_rows, wq_b_cols, wo_a_rows, wo_a_cols, wo_b_cols, sink_rows; };
// One of four equal shards, which the CQSP-64 weight gather joins. The shapes do not tell the world size: rank 2 of
// three also has 16 heads, and ranks 0 and 1 have 24. Ask TpFeaturePolicy::cqsp64_gather before this.
constexpr bool is_quarter_attn_shard(const AttnShardShape& s) noexcept {
    return s.wo_b_cols == kCqsp64OMidAllDim &&
           s.wq_b_rows == kCqsp64OFlatAllDim / ds41::kWorldSize && s.wq_b_cols == ds41::kQLoraRank &&
           s.wo_a_rows == kCqsp64OMidAllDim / ds41::kWorldSize && s.wo_a_cols == 4096 &&
           s.sink_rows == ds41::kNumHeads / ds41::kWorldSize;
}

// Native 528 B MXFP8 kv_win wire format (16B-aligned: 33 x uint4):
//   [0   .. 512) : 512 B FP8 E4M3 quantized sliding-window KV (16 blocks of 32)
//   [512 .. 528) :  16 B UE8M0 block-32 scales (1 byte per 32 dims)
inline constexpr int kKvWinMxfp8DataBytes    = ds41::kHeadDim;          // 512
inline constexpr int kKvWinMxfp8ScaleBytes   = ds41::kHeadDim / 32;     // 16
inline constexpr int kKvWinMxfp8RowBytes     = kKvWinMxfp8DataBytes + kKvWinMxfp8ScaleBytes; // 528
inline constexpr int kKvWinMxfp8RowU4        = kKvWinMxfp8RowBytes / 16; // 33

// Local-pair 2:1 comp_kv wire format (356 B per 2 tokens = 178 B/row):
//   [0   .. 288) : 288 B CSA2 FP4 KV entry (256 B E2M1 nibbles + 32 B E4M3 block-16 scales)
//   [288 .. 356) :  68 B Index-K FP4 entry ( 64 B E2M1 nibbles +  4 B UE8M0 block-32 scales)
inline constexpr int kCompKvPairFp4Bytes     = ds41::kKvEntryBytes;     // 288
inline constexpr int kCompKvPairIdxKBytes    = ds41::kIndexKeyBytes;    // 68
inline constexpr int kCompKvPairWireBytes    = kCompKvPairFp4Bytes + kCompKvPairIdxKBytes; // 356
inline constexpr int kCompKvPairWireU32      = kCompKvPairWireBytes / 4; // 89
inline constexpr int kCqsp64KvPageTokens     = 64;

// CQSP-64 FlashAttention SMEM budget (<= 101,376 B = 99 KiB GB10 max dynamic SMEM):
//   [0      .. 65536)  : smQ_u4      (64 x 512 BF16, reused as smOut_fp8+smOut_sc in epilogue)
//   [65536  .. 98304)  : smKV_u4     (32 x 512 BF16)
//   [98304  .. 98816)  : smRed       (64 x 2 FP32)
//   [98816  .. 100864) : smP2        (64 x 8 uint32)
//   [100864 .. 101120) : sm_win_ptrs (32 x 8 B)
//   [101120 .. 101152) : sm_wmask    (8 x 4 B)
//   [101152 .. 101184) : sm_win_kind (32 x 1 B: 0=zero, 1=mxfp8_528, 2=bf16)
inline constexpr size_t kCqsp64FlashSmemBytes = 101184u; // <= 101,376 B exact!
// HalfRegQ 2-Stage SMEM budget (<= 101,376 B):
//   [0      .. 32768)  : smKV0    (32 x 512 BF16; also Q_lo staging at query start)
//   [32768  .. 65536)  : smKV1    (32 x 512 BF16; per-HG private 2 KiB float4 smExch in smKV_nxt!)
//   [65536  .. 98304)  : smQ_hi   (64 x 256 BF16: d=256..511; d=0..255 held in 32 Q registers!)
//   [98304  .. 98816)  : smRed    (64 x 2 FP32)
//   [98816  .. 100864) : smP2     (64 x 8 uint32; per-HG 512 B slice reused as 256 B smOut_sc!)
//   [100864 .. 100928) : sm_wmask (2 x 8 uint32)
inline constexpr size_t kCqsp64HalfRegQSmemBytes = 100928u; // <= 101,376 B exact!

// SMs of a GB10. FAST_START expects block b + 48 to follow block b on the same SM.
inline constexpr int kCqsp64AttnSms = 48;

enum class Cqsp64QtiledPlan : int {
    Baseline       = 0,
    HalfRegQP48Swa = 1,
    HalfRegQQ4Csa2 = 2,
};

// `parse_prefill_cqsp64_qtiled_env`, `env_prefill_cqsp64_qtiled_mode`,
// `env_cqsp64_all_chunks`, and `env_cqsp64_swa_bf16_reuse` are defined in
// `ds41_prefill_w2_reuse_policy.hpp` (pure host header, included above).

// Absolute positions select the ring slot. Only in-batch rows are relative
// to the start of this half, even on ranks whose first query is much later.
struct InlineWindow {
    int first, count;
#ifdef __CUDACC__
    __host__ __device__
#endif
    explicit constexpr InlineWindow(int pos) noexcept
        : first(pos >= kSwaWindow ? pos - kSwaWindow + 1 : 0),
          count(pos < 0 ? 0 : pos - first + 1) {}
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr int batch_row(int key, int origin) const noexcept {
        return first + key - origin;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr int ring_row(int key) const noexcept {
        return (first + key) & (kSwaWindow - 1);
    }
};

inline constexpr Cqsp64QtiledPlan select_cqsp64_qtiled_plan(
    int mode,
    int M_sp,
    bool has_csa2,
    bool has_phys_rows,
    bool has_inline_mxfp8,
    int inline_win_p0,
    bool has_batch_win_prev,
    bool has_o_fp8_out,
    bool all_chunks = false
) noexcept {
    if (mode <= 0 || M_sp < 256 || !has_inline_mxfp8 || inline_win_p0 < 0 ||
        has_batch_win_prev || !has_o_fp8_out) {
        return Cqsp64QtiledPlan::Baseline;
    }
    if (!has_csa2) {
        // SWA-only (L0/L1): P48 contiguous query-tiled HalfRegQ beats V0 across M=4K..16K (-0.13..-0.77 ms/L, 1.21-1.40x!)
        return Cqsp64QtiledPlan::HalfRegQP48Swa;
    }
    if (has_phys_rows) {
        if (mode >= 2 || all_chunks) {
            return Cqsp64QtiledPlan::HalfRegQQ4Csa2;
        }
        // Chunk 0 (ctx=0, inline_win_p0==0): Q=4 interleaved HalfRegQ beats V0 at M=8K/16K (-0.10..-0.12 ms/L, 0-ULP!)
        if (inline_win_p0 == 0 && M_sp >= 2048) {
            return Cqsp64QtiledPlan::HalfRegQQ4Csa2;
        }
    }
    return Cqsp64QtiledPlan::Baseline;
}

// ============================================================================
// 2. Env Gate, Replication Memory Accounting & Head-Group Layout Helpers
// ============================================================================

inline bool env_enc_cqsp64_enabled() noexcept {
    const char* v = std::getenv("DS41_ENC_CQSP64");
    if (!v || !*v) return true; // Default ON; pre-sharded packs also need free RAM
    return std::atoi(v) != 0;
}

inline bool parse_dec_cqsp64_flag(const char* v) noexcept {
    if (!v || v[0] == '\0') return true; // Default ON for Cyclic-4 CED L20..L36 (0-ULP exact!)
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline bool env_dec_cqsp64_enabled() noexcept {
    return parse_dec_cqsp64_flag(std::getenv("DS41_DEC_CQSP64"));
}

inline bool env_cqsp64_phys_cache_enabled() noexcept {
    const char* v = std::getenv("DS41_CQSP64_PHYS_CACHE");
    if (!v || !*v) return true; // Default ON (8 MiB scratch, 0-ULP exact!)
    return std::atoi(v) != 0;
}

inline constexpr bool is_encoder_cqsp64_layer(int layer_id) noexcept {
    return (layer_id >= 0) && (layer_id < kEncCqsp64MaxLayer);
}

inline constexpr bool is_decoder_cqsp64_layer(int layer_id) noexcept {
    return (layer_id >= kDecCqsp64StartLayer) && (layer_id < kDecCqsp64EndLayer);
}

// One rank has all 64 heads and every row, so the token-owner kernels compute its encoder chunks without an exchange:
// a block takes a whole row and reads its keys once, not once per 16 heads. They need two inputs more, the pool rows
// of the top-k and the window keys in MXFP8. Up to 1,024 rows run on the batch-invariant decode kernels instead.
inline constexpr int    kOneRankMinRows         = 1025;
inline constexpr size_t kOneRankTopkRowBytes    = static_cast<size_t>(ds41::kIndexTopK) * sizeof(int32_t);
inline constexpr size_t kOneRankScratchRowBytes = kOneRankTopkRowBytes + kKvWinMxfp8RowBytes;

// Before wkv: write the window keys in MXFP8 as well?
inline constexpr bool one_rank_token_owner(
    int heads, int layer_id, int M, int M_q, int inline_win_p0, size_t scratch_row_bytes) noexcept {
    return heads == kCqsp64HeadsAll && is_encoder_cqsp64_layer(layer_id) && M_q == M && M >= kOneRankMinRows &&
           inline_win_p0 >= 0 && scratch_row_bytes >= kOneRankScratchRowBytes;
}

// At the flash attention: does the token-owner kernel compute exactly what p15k would? Whatever is not listed here
// goes to p15k, which finds all of its inputs in every case, because the window keys exist in BF16 too.
//   rope_q_left  handled: wq_b left the RoPE of Q to the attention (DS41_PREFILL_DENSE_PERSIST). The launch passes it on.
//   other_left   not handled: any other step that the q path leaves to the attention kernel. New ones belong here.
//   bf16_out     not handled: the attention itself writes BF16 instead of FP8 and scales for wo_a. The BF16 output of
//                wo_b (DS41_PREFILL_MHC_W1) is not meant, that comes later and reads only what wo_a wrote.
//   p15k         p15k would run now. Without it: decode, the batch-invariant path or DS41_PREFILL_ATTN_OPT=0.
//   split        not handled: several ranks share the rows, they have their own path (use_enc_cqsp64, use_dec_cqsp64).
//   keys_ready   the q path wrote the MXFP8 window keys. one_rank_token_owner() had said no to another number of heads,
//                a decoder layer, trimmed or few rows, several slots or a fork, and a scratch row that is too narrow.
struct OneRankFlashState {
    bool p15k = false, keys_ready = false, split = false, rope_q_left = false, other_left = false, bf16_out = false;
};
inline constexpr bool one_rank_flash_ok(const OneRankFlashState& s) noexcept {
    return s.p15k && s.keys_ready && !s.split && !s.other_left && !s.bf16_out;
}

inline constexpr int decoder_index_consumer_end(int index_source_layer) noexcept {
    if (index_source_layer == 20) return 23;
    if (index_source_layer == 24) return 27;
    if (index_source_layer == 28) return 31;
    if (index_source_layer == 32) return 35;
    if (index_source_layer == 36) return 39;
    return -1;
}

// Returns the last layer in [0..kEncCqsp64MaxLayer-1] that consumes the index
// top-k produced by `index_source_layer` in {2, 8, 14}.
inline constexpr int encoder_index_consumer_end(int index_source_layer) noexcept {
    if (index_source_layer == 2)  return 7;
    if (index_source_layer == 8)  return 13;
    if (index_source_layer == 14) return 19;
    return -1;
}

struct EncCqsp64ReplicationBudget {
    size_t wqb_weight_bytes_per_layer = 0;
    size_t wqb_scale_bytes_per_layer  = 0;
    size_t woa_weight_bytes_per_layer = 0;
    size_t woa_scale_bytes_per_layer  = 0;
    size_t sink_bytes_per_layer       = 0;
    size_t full_bytes_per_layer       = 0;
    size_t net_delta_bytes_per_layer  = 0; // 3/4 of full (peer shards added)
    int    num_sharded_enc_layers     = 0;
    size_t total_alloc_bytes          = 0; // 0 if rank*.ds41 already stores unsharded tensors!
    size_t total_net_delta_bytes      = 0;
    uint64_t need_mib                 = 0;
    bool   fits_ram_floor             = false;
};

inline EncCqsp64ReplicationBudget compute_enc_cqsp64_budget(
    int num_sharded_enc_layers,
    uint64_t avail_ram_mib,
    uint64_t min_free_ram_mib = ds41::kHardMinFreeRamMiB,
    size_t sink_elem_bytes = 4u
) noexcept {
    EncCqsp64ReplicationBudget b{};
    b.wqb_weight_bytes_per_layer = static_cast<size_t>(kCqsp64OFlatAllDim) * ds41::kQLoraRank;              // 41,943,040
    b.wqb_scale_bytes_per_layer  = static_cast<size_t>(kCqsp64OFlatAllDim / 32) * (ds41::kQLoraRank / 32);  //     40,960 (32x32 FP8 block scales!)
    b.woa_weight_bytes_per_layer = static_cast<size_t>(kCqsp64OMidAllDim) * 4096u;                          // 33,554,432
    b.woa_scale_bytes_per_layer  = static_cast<size_t>(kCqsp64OMidAllDim / 32) * (4096u / 32u);             //     32,768 (32x32 FP8 block scales!)
    b.sink_bytes_per_layer       = static_cast<size_t>(kCqsp64HeadsAll) * sink_elem_bytes;                  //        256
    b.full_bytes_per_layer       = b.wqb_weight_bytes_per_layer + b.wqb_scale_bytes_per_layer +
                                   b.woa_weight_bytes_per_layer + b.woa_scale_bytes_per_layer +
                                   b.sink_bytes_per_layer; // 75,571,456 B (72.07 MiB)
    // Net extra RAM compared to pre-sharded TP4-16 (3 peer shards / 4):
    //   56,678,592 B/L x 20 = 1,133,571,840 B = 1.056 GiB (~1.14 GiB incl. alignment/overhead)
    b.net_delta_bytes_per_layer  = (b.full_bytes_per_layer * 3u) / 4u;
    b.num_sharded_enc_layers     = std::max(0, std::min(kEncCqsp64MaxLayer, num_sharded_enc_layers));
    b.total_alloc_bytes          = static_cast<size_t>(b.num_sharded_enc_layers) * b.full_bytes_per_layer;
    b.total_net_delta_bytes      = static_cast<size_t>(b.num_sharded_enc_layers) * b.net_delta_bytes_per_layer;
    b.need_mib                   = (b.total_alloc_bytes + (1ULL << 20) - 1ULL) >> 20;
    b.fits_ram_floor             = (b.total_alloc_bytes == 0u) ||
                                   (avail_ram_mib >= min_free_ram_mib + b.need_mib);
    return b;
}

// Independent memory budget check for Decoder Cyclic-4 CQSP-64 (L20..L36, 17 layers).
// Keeps encoder L0..L19 replication fail-closed and independent so tight RAM never disables L0..L19!
inline EncCqsp64ReplicationBudget compute_dec_cqsp64_budget(
    int num_sharded_dec_layers,
    uint64_t avail_ram_mib,
    uint64_t min_free_ram_mib = ds41::kHardMinFreeRamMiB,
    size_t sink_elem_bytes = 4u
) noexcept {
    EncCqsp64ReplicationBudget b{};
    b.wqb_weight_bytes_per_layer = static_cast<size_t>(kCqsp64OFlatAllDim) * ds41::kQLoraRank;
    b.wqb_scale_bytes_per_layer  = static_cast<size_t>(kCqsp64OFlatAllDim / 32) * (ds41::kQLoraRank / 32);
    b.woa_weight_bytes_per_layer = static_cast<size_t>(kCqsp64OMidAllDim) * 4096u;
    b.woa_scale_bytes_per_layer  = static_cast<size_t>(kCqsp64OMidAllDim / 32) * (4096u / 32u);
    b.sink_bytes_per_layer       = static_cast<size_t>(kCqsp64HeadsAll) * sink_elem_bytes;
    b.full_bytes_per_layer       = b.wqb_weight_bytes_per_layer + b.wqb_scale_bytes_per_layer +
                                   b.woa_weight_bytes_per_layer + b.woa_scale_bytes_per_layer +
                                   b.sink_bytes_per_layer;
    b.net_delta_bytes_per_layer  = (b.full_bytes_per_layer * 3u) / 4u;
    b.num_sharded_enc_layers     = std::max(0, std::min(kDecCqsp64NumLayers, num_sharded_dec_layers));
    b.total_alloc_bytes          = static_cast<size_t>(b.num_sharded_enc_layers) * b.full_bytes_per_layer;
    b.total_net_delta_bytes      = static_cast<size_t>(b.num_sharded_enc_layers) * b.net_delta_bytes_per_layer;
    b.need_mib                   = (b.total_alloc_bytes + (1ULL << 20) - 1ULL) >> 20;
    b.fits_ram_floor             = (b.total_alloc_bytes == 0u) ||
                                   (avail_ram_mib >= min_free_ram_mib + b.need_mib);
    return b;
}

// Verify Decoder Cyclic-4 CQSP-64 scratch fits inside existing buffers with ZERO extra VRAM!
// Specifically checks d_o_local_ holds BOTH contiguous kv_mxfp8_contig [M, 528B] AND kv_ag_all [4, M_sp_stride, 528B].
inline constexpr bool dec_cqsp64_scratch_fits(
    int M, int M_sp_stride, int M_sp_q, int max_M, int world_size
) noexcept {
    if (!ds41::tp::sp_capable(world_size) || M <= 0 || M_sp_stride <= 0 || M_sp_q < 0 || max_M <= 0) return false;
    // Every rank allocates for the widest one, see cqsp64_scratch_fits() below.
    const auto shard = ds41::tp::max_attn_shard(world_size);
    const size_t q_need_elems   = static_cast<size_t>(M_sp_q) * kCqsp64OFlatAllDim;
    const size_t q_cap_elems    = static_cast<size_t>(max_M) * static_cast<size_t>(shard.heads) * ds41::kHeadDim;
    const size_t act_need_bytes = static_cast<size_t>(M_sp_q) * kCqsp64OFlatAllDim;
    const size_t act_cap_bytes  = static_cast<size_t>(max_M) *
                                  static_cast<size_t>(std::max(8192, shard.heads * ds41::kHeadDim));
    const size_t mid_need_bytes = static_cast<size_t>(M_sp_q) * (kCqsp64OMidAllDim + kCqsp64OMidAllDim / 32u);
    const size_t mid_cap_bytes  = static_cast<size_t>(max_M) * static_cast<size_t>(shard.o_mid) * 2u; // bf16
    const size_t kv_contig_bytes = ((static_cast<size_t>(M) * kKvWinMxfp8RowBytes) + 15u) & ~size_t(15u);
    const size_t kv_ag_bytes     = static_cast<size_t>(world_size) * static_cast<size_t>(M_sp_stride) * kKvWinMxfp8RowBytes;
    const size_t o_cap_bytes     = q_cap_elems * 2u; // d_o_local_ bytes
    return (q_need_elems <= q_cap_elems) &&
           (act_need_bytes <= act_cap_bytes) &&
           (mid_need_bytes <= mid_cap_bytes) &&
           (kv_contig_bytes + kv_ag_bytes <= o_cap_bytes);
}

// Verify that CQSP-64 M_sp scratch fits inside existing TP4-16 scratch allocations with ZERO extra VRAM!
inline constexpr bool cqsp64_scratch_fits(
    int M_sp, int M_sp_stride, int max_M, int world_size
) noexcept {
    if (!ds41::tp::sp_capable(world_size) || M_sp < 0 || M_sp_stride <= 0 || max_M <= 0) return false;
    // Every rank allocates for the widest one: 16 heads and 2 o_groups of 4 ranks, 24 and 3 of 3.
    const auto shard = ds41::tp::max_attn_shard(world_size);
    const size_t q_need_elems   = static_cast<size_t>(M_sp) * kCqsp64OFlatAllDim;
    const size_t q_cap_elems    = static_cast<size_t>(max_M) * static_cast<size_t>(shard.heads) * ds41::kHeadDim;
    const size_t act_need_bytes = static_cast<size_t>(M_sp) * kCqsp64OFlatAllDim;
    const size_t act_cap_bytes  = static_cast<size_t>(max_M) *
                                  static_cast<size_t>(std::max(8192, shard.heads * ds41::kHeadDim));
    const size_t mid_need_bytes = static_cast<size_t>(M_sp) * (kCqsp64OMidAllDim + kCqsp64OMidAllDim / 32u);
    const size_t mid_cap_bytes  = static_cast<size_t>(max_M) * static_cast<size_t>(shard.o_mid) * 2u; // bf16
    const size_t kv_ag_bytes    = static_cast<size_t>(world_size) * static_cast<size_t>(M_sp_stride) *
                                  kKvWinMxfp8RowBytes;
    const size_t o_cap_bytes    = q_cap_elems * 2u; // d_o_local_ bytes
    return (q_need_elems <= q_cap_elems) &&
           (act_need_bytes <= act_cap_bytes) &&
           (mid_need_bytes <= mid_cap_bytes) &&
           (kv_ag_bytes <= o_cap_bytes);
}

// Env kill-switch for Generalized Local-Pair 356B comp_kv on arbitrary M / odd M_sp_stride
// (default ON = 1; set 0 to revert to even-M & even-M_sp_stride only).
inline bool env_local_pair_kv_any_m() noexcept {
    const char* v = std::getenv("DS41_LOCAL_PAIR_KV_ANY_M");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Exact 0-ULP Generalized Local-Pair 2:1 356B Plan for ANY M >= 16, even p0,
// supporting BOTH odd M (saves 1-row odd-token carry) AND odd M_sp_stride (exchanges the 2
// straddling boundary rows inside the SAME single AllGather via a <= 4.1 KB trailer!).
struct LocalPairAnyMPlan {
    bool   valid           = false;
    bool   s_odd           = false; // M_sp_stride is odd -> 2 straddling pairs (R0/R1 and R2/R3)
    bool   m_odd           = false; // M is odd -> 1 trailing carry row on Rank 3
    int    M               = 0;
    int    M_sp_stride     = 0;
    int    wg_rows         = 0;
    int    pairs_stride    = 0;     // M_sp_stride / 2 (max local complete pairs per rank)
    int    pairs_total     = 0;     // M / 2 (total compressed pairs emitted)
    int    straddle_pair0  = -1;    // (S - 1) / 2 when s_odd
    int    straddle_pair1  = -1;    // (3*S - 1) / 2 when s_odd
    int    loc_pair_row0[4]{0, 0, 0, 0}; // local row offset of rank r's first complete pair (0 or 1)
    int    pairs_local[4]{0, 0, 0, 0};   // count of complete local pairs owned by rank r
    int    g_pair0[4]{0, 0, 0, 0};       // global pair index of rank r's first complete pair
    int    bdy_local_row[4]{-1, -1, -1, -1}; // local boundary row packed into trailer slot 0 when s_odd
    int    carry_local_row = -1;    // Rank 3's local carry row packed into trailer slot (s_odd ? 1 : 0) when m_odd
    int    extra_raw_rows  = 0;     // 0, 1, or 2
    size_t raw_row_bytes   = 0u;    // 16B-aligned (512 + wg_rows) * sizeof(float)
    size_t trailer_off     = 0u;    // 16B-aligned byte offset of trailer inside each rank's pack_q
    size_t q_bytes         = 0u;    // 16B-aligned bytes per rank in the single AllGather

    static LocalPairAnyMPlan build(
        int M_in,
        int M_sp_stride_in,
        int wg_rows_in,
        size_t ckv_cap_bytes,
        size_t latent_cap_bytes
    ) noexcept {
        LocalPairAnyMPlan p{};
        if (M_in < 16 || M_sp_stride_in < 4 || wg_rows_in <= 0 || wg_rows_in > ds41::kHeadDim) {
            return p;
        }
        // Guarantee Rank 3 owns at least 2 rows when s_odd && m_odd, or at least 1 row otherwise.
        const int m3 = M_in - 3 * M_sp_stride_in;
        if (m3 < 1) return p;
        const bool s_odd = ((M_sp_stride_in & 1) != 0);
        const bool m_odd = ((M_in & 1) != 0);
        if (s_odd && m_odd && m3 < 2) return p;
        if (s_odd && !m_odd && m3 < 1) return p;

        p.M            = M_in;
        p.M_sp_stride  = M_sp_stride_in;
        p.wg_rows      = wg_rows_in;
        p.s_odd        = s_odd;
        p.m_odd        = m_odd;
        p.pairs_stride = M_sp_stride_in / 2;
        p.pairs_total  = M_in / 2;

        const int m_r[4] = {M_sp_stride_in, M_sp_stride_in, M_sp_stride_in, m3};
        if (!s_odd) {
            for (int r = 0; r < 4; ++r) {
                p.loc_pair_row0[r] = 0;
                p.pairs_local[r]   = m_r[r] / 2;
                p.g_pair0[r]       = r * p.pairs_stride;
                p.bdy_local_row[r] = -1;
            }
            p.straddle_pair0 = -1;
            p.straddle_pair1 = -1;
            p.carry_local_row = m_odd ? (m3 - 1) : -1;
        } else {
            // S is odd: R0 has right boundary S-1; R1 has left boundary 0;
            // R2 has right boundary S-1; R3 has left boundary 0 (+ optional carry m3-1 when m_odd).
            p.loc_pair_row0[0] = 0;
            p.pairs_local[0]   = (M_sp_stride_in - 1) / 2;
            p.g_pair0[0]       = 0;
            p.bdy_local_row[0] = M_sp_stride_in - 1;

            p.loc_pair_row0[1] = 1;
            p.pairs_local[1]   = (M_sp_stride_in - 1) / 2;
            p.g_pair0[1]       = (M_sp_stride_in + 1) / 2;
            p.bdy_local_row[1] = 0;

            p.loc_pair_row0[2] = 0;
            p.pairs_local[2]   = (M_sp_stride_in - 1) / 2;
            p.g_pair0[2]       = M_sp_stride_in;
            p.bdy_local_row[2] = M_sp_stride_in - 1;

            p.loc_pair_row0[3] = 1;
            p.pairs_local[3]   = (m3 - 1 - (m_odd ? 1 : 0)) / 2;
            p.g_pair0[3]       = (3 * M_sp_stride_in + 1) / 2;
            p.bdy_local_row[3] = 0;

            p.straddle_pair0   = (M_sp_stride_in - 1) / 2;
            p.straddle_pair1   = (3 * M_sp_stride_in - 1) / 2;
            p.carry_local_row  = m_odd ? (m3 - 1) : -1;
        }

        // Invariant check: complete local pairs + straddle pairs == M / 2
        const int sum_pairs = p.pairs_local[0] + p.pairs_local[1] + p.pairs_local[2] + p.pairs_local[3] +
                              (s_odd ? 2 : 0);
        if (sum_pairs != p.pairs_total) return p;

        p.extra_raw_rows = (s_odd ? 1 : 0) + (m_odd ? 1 : 0);
        p.raw_row_bytes  = ((static_cast<size_t>(ds41::kHeadDim + wg_rows_in) * sizeof(float)) + 15u) & ~size_t(15u);
        p.trailer_off    = ((static_cast<size_t>(p.pairs_stride) * kCompKvPairWireBytes) + 15u) & ~size_t(15u);
        p.q_bytes        = p.trailer_off + static_cast<size_t>(p.extra_raw_rows) * p.raw_row_bytes;

        // Verify zero-alias fits inside d_comp_ckv_ (4 * q_bytes) AND d_comp_latent_ (first half lat_pairs,
        // second half raw_tmp staging of up to 2 raw rows)!
        const size_t lat_first_bytes =
            static_cast<size_t>(4) * static_cast<size_t>(p.pairs_stride) * ds41::kHeadDim * 2u;
        const size_t lat_tmp_bytes =
            static_cast<size_t>(p.extra_raw_rows) * p.raw_row_bytes + 4096u;
        if (4u * p.q_bytes > ckv_cap_bytes) return p;
        if (lat_first_bytes + lat_tmp_bytes > latent_cap_bytes) return p;

        p.valid = true;
        return p;
    }
};

inline bool can_use_local_pair_comp_kv_any_m(
    bool shard_kv,
    int world_size,
    int ratio,
    int M,
    int M_sp_stride,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    bool has_spec_snapshot,
    bool has_active_fork
) noexcept {
    // Four ranks only. The stride of three ranks is even, so they need this for an odd M alone,
    // which only the last chunk of a prompt can have: it gathers the FP32 rows instead.
    if (!shard_kv || world_size != ds41::kWorldSize || ratio != 2) return false;
    if (M < 16 || M_sp_stride < 4 || (3 * M_sp_stride) >= M) return false;
    if (!h_slot_ids || !h_positions || has_spec_snapshot || has_active_fork) return false;
    const int s0 = h_slot_ids[0];
    const int p0 = h_positions[0];
    if (p0 < 0 || (p0 & 1) != 0) return false; // Start position must be even (no incoming carry)
    for (int i = 1; i < M; ++i) {
        if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) return false;
    }
    return true;
}

// Check if local-pair 2:1 comp_kv (356 B wire) is 100% legal and 0-ULP exact for this batch.
inline bool can_use_local_pair_comp_kv(
    bool shard_kv,
    int world_size,
    int ratio,
    int M,
    int M_sp_stride,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    bool has_spec_snapshot,
    bool has_active_fork
) noexcept {
    if (!shard_kv || !ds41::tp::sp_capable(world_size) || ratio != 2) return false;
    if (M < 8 || (M & 1) != 0 || (M_sp_stride & 1) != 0) return false;
    if (!h_slot_ids || !h_positions || has_spec_snapshot || has_active_fork) return false;
    const int s0 = h_slot_ids[0];
    const int p0 = h_positions[0];
    if ((p0 & 1) != 0) return false; // Start position must be even so (2k, 2k+1) never straddle rank bounds!
    for (int i = 1; i < M; ++i) {
        if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) return false;
    }
    return true;
}

// Check if local 1:1 comp_kv (356 B/row wire for L20, ratio == 1) is 100% legal and 0-ULP exact.
inline bool can_use_local_r1_comp_kv(
    bool shard_kv,
    int world_size,
    int ratio,
    int M,
    int M_sp_stride,
    const int32_t* h_slot_ids,
    const int32_t* h_positions,
    bool has_spec_snapshot,
    bool has_active_fork
) noexcept {
    if (!shard_kv || !ds41::tp::sp_capable(world_size) || ratio != 1) return false;
    if (M < 4 || M_sp_stride <= 0 || !h_slot_ids || !h_positions || has_spec_snapshot || has_active_fork) return false;
    const int s0 = h_slot_ids[0];
    const int p0 = h_positions[0];
    if (p0 < 0) return false;
    for (int i = 1; i < M; ++i) {
        if (h_slot_ids[i] != s0 || h_positions[i] != p0 + i) return false;
    }
    return true;
}

// Head-group mapping for CQSP-64 (`8` groups × `8` heads/group = `64` heads,
// `4` canonical wo_b quarters × `2` groups/quarter × `1024` cols = `8192` cols):
inline constexpr int cqsp64_head_to_ogroup(int h) noexcept { return h >> 3; }         // 0..7
inline constexpr int cqsp64_ogroup_to_quarter(int g) noexcept { return g >> 1; }      // 0..3
inline constexpr int cqsp64_quarter_col_offset(int q) noexcept { return q * 2048; }   // 0, 2048, 4096, 6144
inline constexpr int cqsp64_quarter_sc_offset(int q) noexcept { return q * 64; }      // 0, 64, 128, 192

inline constexpr int cqsp64_pick_q_per_cta(int M_sp) noexcept {
    (void)M_sp;
    return 1; // 0 spills, 48+ CTAs saturate all 48 GB10 SMs at M_sp >= 48 (fastest on 4K & 16K!)
}

// ============================================================================
// 3. Host-Side Reference Bit-Exact Helpers (for Mac Unit Tests & Verification)
// ============================================================================

inline uint32_t host_f32_to_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float host_bits_to_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline uint16_t host_f32_to_bf16_rn(float v) noexcept {
    uint32_t u = host_f32_to_bits(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float host_bf16_to_f32(uint16_t b) noexcept {
    return host_bits_to_f32(static_cast<uint32_t>(b) << 16);
}

inline float host_ue8m0_to_float(uint8_t s) noexcept {
    if (s == 255u) return 0.0f;
    if (s == 0u)   return host_bits_to_f32(0x00400000u);
    return host_bits_to_f32(static_cast<uint32_t>(s) << 23);
}

inline float host_ue8m0_to_inv_float(uint8_t s) noexcept {
    const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return host_bits_to_f32(inv_exp << 23);
}

inline uint8_t host_ue8m0_from_amax_fp8(float amax) noexcept {
    const float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t bits = host_f32_to_bits(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

inline uint8_t host_ue8m0_from_amax_fp4(float amax) noexcept {
    const float min_val = 6.0f * host_bits_to_f32(1u << 23);
    const float raw = std::fmax(amax, min_val) * (1.0f / 6.0f);
    const uint32_t bits = host_f32_to_bits(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// Exact IEEE/OCP FP8 E4M3FN decode (matches __nv_fp8_e4m3)
inline float host_fp8_e4m3_to_float(uint8_t b) noexcept {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0u) {
        return sign * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

// Exact IEEE/OCP FP8 E4M3FN encode with RNE tie-to-even (matches __nv_fp8_e4m3)
inline uint8_t host_float_to_fp8_e4m3(float v) noexcept {
    const uint8_t sign = std::signbit(v) ? 0x80u : 0x00u;
    const float a = std::fabs(v);
    if (std::isnan(a)) return static_cast<uint8_t>(sign | 0x7Fu);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    // Exhaustive exact RNE nearest among the 127 non-NaN magnitudes [0..126]
    uint8_t best_code = 0u;
    float best_diff = a;
    for (uint8_t c = 1u; c <= 0x7Eu; ++c) {
        const float cand = host_fp8_e4m3_to_float(c);
        const float diff = std::fabs(a - cand);
        if (diff < best_diff || (diff == best_diff && (c & 1u) == 0u)) {
            best_diff = diff;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

inline uint8_t host_encode_fp4_e2m1_nibble(float scaled) noexcept {
    const float s = std::fmax(-6.0f, std::fmin(6.0f, scaled));
    const uint8_t sign = (s < 0.0f) ? 8u : 0u;
    const float mag = std::fabs(s);
    uint8_t code = 0u;
    if (mag <= 0.25f)      code = 0u;
    else if (mag < 0.75f)  code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag < 1.75f)  code = 3u;
    else if (mag <= 2.5f)  code = 4u;
    else if (mag < 3.5f)   code = 5u;
    else if (mag <= 5.0f)  code = 6u;
    else                   code = 7u;
    return static_cast<uint8_t>(sign | code);
}

inline float host_decode_fp4_e2m1_nibble(uint8_t nib) noexcept {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Host reference: 528 B MXFP8 kv_win pack (from post-RoPE BF16[512])
inline void host_kv_win_pack_528b(
    const uint16_t* bf16_row512,
    uint8_t* out_528
) noexcept {
    for (int blk = 0; blk < 16; ++blk) {
        float amax = 0.0f;
        float vals[32];
        for (int i = 0; i < 32; ++i) {
            vals[i] = host_bf16_to_f32(bf16_row512[blk * 32 + i]);
            amax = std::fmax(amax, std::fabs(vals[i]));
        }
        const uint8_t s = host_ue8m0_from_amax_fp8(amax);
        const float inv_s = host_ue8m0_to_inv_float(s);
        out_528[512 + blk] = s;
        for (int i = 0; i < 32; ++i) {
            const float clamped = std::fmax(-448.0f, std::fmin(448.0f, vals[i] * inv_s));
            out_528[blk * 32 + i] = host_float_to_fp8_e4m3(clamped);
        }
    }
}

// Host reference: 528 B MXFP8 kv_win unpack -> BF16[512]
inline void host_kv_win_unpack_528b(
    const uint8_t* in_528,
    uint16_t* out_bf16_row512
) noexcept {
    for (int blk = 0; blk < 16; ++blk) {
        const float sc = host_ue8m0_to_float(in_528[512 + blk]);
        for (int i = 0; i < 32; ++i) {
            const float q = host_fp8_e4m3_to_float(in_528[blk * 32 + i]);
            out_bf16_row512[blk * 32 + i] = host_f32_to_bf16_rn(q * sc);
        }
    }
}

// Host reference: pack 1 CSA2 pair (post-RoPE lat[512], post-RoPE ik[128]) -> 356 B wire entry
inline void host_comp_kv_pack_356b(
    const float* lat512,
    const float* ik128,
    uint8_t* out_356
) noexcept {
    // [0..288): FP4 block-16 FP8-E4M3 comp_kv
    for (int blk = 0; blk < 32; ++blk) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::fmax(amax, std::fabs(lat512[blk * 16 + i]));
        const float clamped = std::fmax(amax, 6.0f * (1.0f / 512.0f));
        const uint8_t sc_u8 = host_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
        const float sc = host_fp8_e4m3_to_float(sc_u8);
        out_356[256 + blk] = sc_u8;
        for (int i = 0; i < 8; ++i) {
            const uint8_t n0 = host_encode_fp4_e2m1_nibble(lat512[blk * 16 + 2 * i + 0] / sc);
            const uint8_t n1 = host_encode_fp4_e2m1_nibble(lat512[blk * 16 + 2 * i + 1] / sc);
            out_356[blk * 8 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
    // [288..356): FP4 block-32 UE8M0 idx_k
    uint8_t* ik_dst = out_356 + 288;
    for (int blk = 0; blk < 4; ++blk) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(ik128[blk * 32 + i]));
        const uint8_t s = host_ue8m0_from_amax_fp4(amax);
        const float inv_s = host_ue8m0_to_inv_float(s);
        ik_dst[64 + blk] = s;
        for (int i = 0; i < 16; ++i) {
            const uint8_t n0 = host_encode_fp4_e2m1_nibble(ik128[blk * 32 + 2 * i + 0] * inv_s);
            const uint8_t n1 = host_encode_fp4_e2m1_nibble(ik128[blk * 32 + 2 * i + 1] * inv_s);
            ik_dst[blk * 16 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

// Host reference: unpack 356 B wire entry -> BF16 comp_kv[512] + BF16 idx_k[128]
inline void host_comp_kv_unpack_356b(
    const uint8_t* in_356,
    uint16_t* out_comp_bf16_512,
    uint16_t* out_idx_bf16_128
) noexcept {
    for (int blk = 0; blk < 32; ++blk) {
        const float sc = host_fp8_e4m3_to_float(in_356[256 + blk]);
        for (int i = 0; i < 8; ++i) {
            const uint8_t pk = in_356[blk * 8 + i];
            out_comp_bf16_512[blk * 16 + 2 * i + 0] =
                host_f32_to_bf16_rn(host_decode_fp4_e2m1_nibble(pk & 0x0Fu) * sc);
            out_comp_bf16_512[blk * 16 + 2 * i + 1] =
                host_f32_to_bf16_rn(host_decode_fp4_e2m1_nibble(pk >> 4) * sc);
        }
    }
    const uint8_t* ik_src = in_356 + 288;
    for (int blk = 0; blk < 4; ++blk) {
        const float sc = host_ue8m0_to_float(ik_src[64 + blk]);
        for (int i = 0; i < 16; ++i) {
            const uint8_t pk = ik_src[blk * 16 + i];
            out_idx_bf16_128[blk * 32 + 2 * i + 0] =
                host_f32_to_bf16_rn(host_decode_fp4_e2m1_nibble(pk & 0x0Fu) * sc);
            out_idx_bf16_128[blk * 32 + 2 * i + 1] =
                host_f32_to_bf16_rn(host_decode_fp4_e2m1_nibble(pk >> 4) * sc);
        }
    }
}

#ifdef __CUDACC__
// ============================================================================
// 4. Self-Contained Blackwell sm_121a Device Primitives
// ============================================================================

__device__ __forceinline__ float cq_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) {
        return __ldg(static_cast<const float*>(data) + idx);
    }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}

__device__ __forceinline__ float cq_ue8m0_to_float(uint8_t s) { return ds41::prim::ue8m0_to_float(s); }
__device__ __forceinline__ float cq_ue8m0_to_inv_float(uint8_t s) { return ds41::prim::ue8m0_to_inv_float(s); }
__device__ __forceinline__ uint8_t cq_ue8m0_from_amax_fp8(float amax) { return ds41::prim::ue8m0_from_amax_fp8(amax); }
__device__ __forceinline__ uint8_t cq_ue8m0_from_amax_fp4(float amax) { return ds41::prim::ue8m0_from_amax_fp4(amax); }
__device__ __forceinline__ uint8_t cq_float_to_fp8_e4m3(float v) { return ds41::prim::float_to_fp8_e4m3(v); }
__device__ __forceinline__ float cq_fp8_e4m3_to_float(uint8_t b) { return ds41::prim::fp8_e4m3_to_float(b); }

__device__ __forceinline__ float2 cq_fp8x2_e4m3_to_float2(uint16_t packed2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
#else
    return make_float2(
        cq_fp8_e4m3_to_float(static_cast<uint8_t>(packed2 & 0xFFu)),
        cq_fp8_e4m3_to_float(static_cast<uint8_t>(packed2 >> 8)));
#endif
}

__device__ __forceinline__ uint8_t cq_encode_fp4_e2m1_nibble(float scaled) {
#if DS41_HAS_PTX92_DEQUANT
    return ds41::prim::float_to_fp4_e2m1_nibble(scaled);
#else
    const float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    const uint8_t sign = (s < 0.0f) ? 8u : 0u;
    const float mag = fabsf(s);
    uint8_t code;
    if (mag <= 0.25f)      code = 0u;
    else if (mag < 0.75f)  code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag < 1.75f)  code = 3u;
    else if (mag <= 2.5f)  code = 4u;
    else if (mag < 3.5f)   code = 5u;
    else if (mag <= 5.0f)  code = 6u;
    else                   code = 7u;
    return static_cast<uint8_t>(sign | code);
#endif
}

__device__ __forceinline__ float cq_decode_fp4_e2m1_nibble(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint64_t cq_evict_first_pol() { return ds41::prim::evict_first_pol(); }
__device__ __forceinline__ uint64_t cq_evict_last_pol() { return ds41::prim::evict_last_pol(); }
__device__ __forceinline__ void cq_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) { ds41::prim::cp_async_16b_hint(smem_ptr, gmem_ptr, pol); }

__device__ __forceinline__ void cq_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cq_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Hint only: `bytes` (a multiple of 16) from `p` into L2. Never faults and never changes a value.
__device__ __forceinline__ void cq_prefetch_l2_bulk(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
#else
    (void)p; (void)bytes;
#endif
}

__device__ __forceinline__ uint4 cq_ld_u4_pol(const uint4* ptr, uint64_t pol) { return ds41::prim::ld_u4_pol(ptr, pol); }
__device__ __forceinline__ uint2 cq_ld_u2_pol(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }
__device__ __forceinline__ int32_t cq_ld_i32_pol(const int32_t* ptr, uint64_t pol) { return ds41::prim::ld_i32_pol(ptr, pol); }
__device__ __forceinline__ void cq_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }

__device__ __forceinline__ void cq_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void cq_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void cq_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float cq_fast_exp2f(float x) {
    float r;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
#else
    r = exp2f(x);
#endif
    return r;
}

__device__ __forceinline__ void cq_bar_sync_hg4_64(int hg) {
#if defined(__CUDA_ARCH__)
    // Two warps per head group. Keep ID 0 for __syncthreads() and pass
    // IDs 1..4 directly to avoid branching at each pairwise rendezvous.
    asm volatile("barrier.cta.sync %0, 64;" :: "r"(hg + 1) : "memory");
#else
    (void)hg;
#endif
}

__device__ __forceinline__ uint32_t cq_pack_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 pk = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&pk);
}

// Exact 0-ULP FP4+E4M3 -> BF16 SMEM dequant (matches pa_dequant_fp4_to_bf16_smem bit-for-bit!)
template <bool ALLOW_PTX92 = true>
__device__ __forceinline__ void cq_dequant_fp4_to_bf16_smem(
    uint4* smKV_u4, int row, int lane, uint2 raw, uint8_t sc_byte
) {
#if DS41_HAS_PTX92_DEQUANT
    if constexpr (ALLOW_PTX92) {
        const uint16_t sc_u16 = static_cast<uint16_t>(sc_byte);
        uint32_t sc_bf2_lo;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sc_bf2_lo) : "h"(sc_u16));
        const __nv_bfloat162 sc_b2 = __bfloat162bfloat162(
            __low2bfloat16(ds41::prim::u32_to_bf16x2(sc_bf2_lo)));
        uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
        asm(
            "{\n\t"
            ".reg .b8 b0, b1, b2, b3;\n\t"
            "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
            "}"
            : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
            : "r"(raw.x)
        );
        asm(
            "{\n\t"
            ".reg .b8 b0, b1, b2, b3;\n\t"
            "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
            "}"
            : "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
            : "r"(raw.y)
        );
        const __nv_bfloat162 m0 = __hmul2(ds41::prim::u32_to_bf16x2(t0), sc_b2);
        const __nv_bfloat162 m1 = __hmul2(ds41::prim::u32_to_bf16x2(t1), sc_b2);
        const __nv_bfloat162 m2 = __hmul2(ds41::prim::u32_to_bf16x2(t2), sc_b2);
        const __nv_bfloat162 m3 = __hmul2(ds41::prim::u32_to_bf16x2(t3), sc_b2);
        const __nv_bfloat162 m4 = __hmul2(ds41::prim::u32_to_bf16x2(t4), sc_b2);
        const __nv_bfloat162 m5 = __hmul2(ds41::prim::u32_to_bf16x2(t5), sc_b2);
        const __nv_bfloat162 m6 = __hmul2(ds41::prim::u32_to_bf16x2(t6), sc_b2);
        const __nv_bfloat162 m7 = __hmul2(ds41::prim::u32_to_bf16x2(t7), sc_b2);
        const uint4 out0 = make_uint4(
            ds41::prim::bf16x2_to_u32(m0), ds41::prim::bf16x2_to_u32(m1),
            ds41::prim::bf16x2_to_u32(m2), ds41::prim::bf16x2_to_u32(m3));
        const uint4 out1 = make_uint4(
            ds41::prim::bf16x2_to_u32(m4), ds41::prim::bf16x2_to_u32(m5),
            ds41::prim::bf16x2_to_u32(m6), ds41::prim::bf16x2_to_u32(m7));
        const int swz = row & 7;
        smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out0;
        smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out1;
        return;
    }
#endif
    const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc_byte, __NV_E4M3);
    const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
    const uint32_t words[2] = {raw.x, raw.y};
    uint4 out[2];
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t pk = words[w];
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h2 = __hmul2(
                __nv_cvt_fp4x2_to_halfraw2((pk >> (i * 8)) & 0xFFu, __NV_E2M1), sc_h2);
            const float2 vals = __half22float2(h2);
            b2[i] = __floats2bfloat162_rn(vals.x, vals.y);
        }
        out[w] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

// Exact 0-ULP 528 B MXFP8 kv_win -> BF16 SMEM dequant (16 elems/lane = 32 lanes cover 512 dims!)
__device__ __forceinline__ void cq_dequant_mxfp8_528b_to_bf16_smem(
    uint4* smKV_u4, int row, int lane, uint4 q16, uint8_t sc_byte
) {
    const float sc = cq_ue8m0_to_float(sc_byte);
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint4 out[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t w = words[h * 2 + k];
            const float2 f0 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w & 0xFFFFu));
            const float2 f1 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w >> 16));
            b2[k * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
            b2[k * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        }
        out[h] = *reinterpret_cast<const uint4*>(b2);
    }
    const int swz = row & 7;
    smKV_u4[row * 64 + ((lane * 2 + 0) ^ swz)] = out[0];
    smKV_u4[row * 64 + ((lane * 2 + 1) ^ swz)] = out[1];
}

// ============================================================================
// 5. Pillar 3: Native 528 B MXFP8 kv_win Wire Kernels (0-ULP Exact!)
// ============================================================================

// Exact match to `rt_kv_win_norm_rope_fp8qdq_kernel` (`ds41_tp4_runtime.cu:3963-4044`),
// emitting packed 528 B/row (512 B FP8 E4M3 + 16 B UE8M0) directly for 4.45x smaller qkv_ag!
static __global__ void rt_kv_win_norm_rope_mxfp8_emit_kernel(
    const __nv_bfloat16* __restrict__ x_in, // [M, 512]
    const void* __restrict__ w,             // [512]
    uint32_t w_dtype,
    const int32_t* __restrict__ positions,  // [M]
    const float* __restrict__ freqs32,      // [32]
    uint8_t* __restrict__ out_mxfp8,        // [M, 528] (16B aligned per row!)
    __nv_bfloat16* __restrict__ out_bf16,   // [M, 512] (nullable!)
    int M, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads = 8 warps
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* xm = x_in + static_cast<size_t>(m) * ds41::kHeadDim;

    __shared__ __align__(16) __nv_bfloat16 sm_x[ds41::kHeadDim];
    __shared__ __align__(16) uint8_t sm_q[kKvWinMxfp8RowBytes]; // 528 B = 33 x uint4
    __shared__ double sm_sq[2];
    __shared__ float  sm_inv_rms;

    // 1. Load 512 BF16 (64 uint4s -> tid < 64) + exact FP64 sum_sq (warps 0..1 only)
    if (tid < 64) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + tid);
        reinterpret_cast<uint4*>(sm_x)[tid] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        double sq = static_cast<double>(lsq);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) sm_sq[wid] = sq;
    }
    const float nw0 = cq_load_dense_elem(w, w_dtype, tid);
    const float nw1 = cq_load_dense_elem(w, w_dtype, 256 + tid);
    __syncthreads();
    if (tid == 0) {
        const double tot = sm_sq[0] + sm_sq[1];
        sm_inv_rms = static_cast<float>(
            1.0 / sqrt(tot / static_cast<double>(ds41::kHeadDim) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    // 2. Apply RMSNorm in SMEM (2 elems/thread)
    sm_x[tid]       = __float2bfloat16(nw0 * (__bfloat162float(sm_x[tid])       * inv_rms));
    sm_x[256 + tid] = __float2bfloat16(nw1 * (__bfloat162float(sm_x[256 + tid]) * inv_rms));
    __syncthreads();

    // 3. Apply Tail-64 RoPE in SMEM (tid < 32)
    if (tid < 32) {
        const float angle = static_cast<float>(positions[m]) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const int d0 = (ds41::kHeadDim - 64) + 2 * tid;
        const float x0 = __bfloat162float(sm_x[d0]);
        const float x1 = __bfloat162float(sm_x[d0 + 1]);
        sm_x[d0]     = __float2bfloat16(x0 * cs - x1 * sn);
        sm_x[d0 + 1] = __float2bfloat16(x0 * sn + x1 * cs);
    }
    __syncthreads();

    // 4. Block-32 FP8 Quant (16 blocks of 32 -> 2 blocks per warp!) -> sm_q[0..527]
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int kb = it * 8 + wid;
        const int col = kb * 32 + lane;
        const __nv_bfloat16 xb = sm_x[col];
        const float v = __bfloat162float(xb);
        const float amax = ds41::prim::warp_amax_f32_full(v);
        const uint8_t s = cq_ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
        const uint8_t q = ds41::prim::bf16_scale_to_fp8_e4m3_clamped(xb, ds41::prim::ue8m0_to_inv_bf16x2_u32(s));
        sm_q[col] = q;
        if (lane == 0) sm_q[512 + kb] = s;
        if (out_bf16 != nullptr) {
            sm_x[col] = ds41::prim::fp8_e4m3_ue8m0_to_bf16(q, s);
        }
#else
        const float inv_s = cq_ue8m0_to_inv_float(s);
        const uint8_t q = cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
        sm_q[col] = q;
        if (lane == 0) sm_q[512 + kb] = s;
        if (out_bf16 != nullptr) {
            sm_x[col] = __float2bfloat16(cq_fp8_e4m3_to_float(q) * cq_ue8m0_to_float(s));
        }
#endif
    }
    __syncthreads();
    if (tid < kKvWinMxfp8RowU4) {
        reinterpret_cast<uint4*>(out_mxfp8 + static_cast<size_t>(m) * kKvWinMxfp8RowBytes)[tid] =
            reinterpret_cast<const uint4*>(sm_q)[tid];
    }
    if (out_bf16 != nullptr && tid < 64) {
        reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(m) * ds41::kHeadDim)[tid] =
            reinterpret_cast<const uint4*>(sm_x)[tid];
    }
}

// 0-ULP Exact Dequant: [M, 528 B] MXFP8 -> [M, 512] BF16 (used for non-contiguous fallback)
static __global__ void rt_kv_win_mxfp8_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ in_mxfp8, // [M, 528]
    __nv_bfloat16* __restrict__ out_bf16, // [M, 512]
    int M
) {
    // 1 warp (32 lanes) per row -> 8 rows per 256T CTA!
    const int row = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= M) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint8_t* src = in_mxfp8 + static_cast<size_t>(row) * kKvWinMxfp8RowBytes;
    const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const uint8_t sc_byte = __ldg(src + 512 + (lane >> 1));
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint4 out[2];
#if DS41_HAS_PTX92_DEQUANT
    // PTX 9.2 scaled::n2::ue8m0.bf16x2.e4m3x2 (guards sc==255 sentinel: preserves signed zero and NaN classification).
    const uint8_t eff_sc = (sc_byte == 255u) ? 127u : sc_byte;
    const uint16_t sc16 = static_cast<uint16_t>(eff_sc) | (static_cast<uint16_t>(eff_sc) << 8);
    uint32_t b[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = words[i];
        const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(w >> 16);
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;" : "=r"(b[2 * i + 0]) : "h"(lo), "h"(sc16));
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;" : "=r"(b[2 * i + 1]) : "h"(hi), "h"(sc16));
    }
    if (sc_byte == 255u) {
        const uint32_t zero_bf2 = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b[i]) : "r"(zero_bf2));
        }
    }
    out[0] = make_uint4(b[0], b[1], b[2], b[3]);
    out[1] = make_uint4(b[4], b[5], b[6], b[7]);
#else
    const float sc = cq_ue8m0_to_float(sc_byte);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t w = words[h * 2 + k];
            const float2 f0 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w & 0xFFFFu));
            const float2 f1 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w >> 16));
            b2[k * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
            b2[k * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        }
        out[h] = *reinterpret_cast<const uint4*>(b2);
    }
#endif
    uint4* dst = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * ds41::kHeadDim);
    dst[lane * 2 + 0] = out[0];
    dst[lane * 2 + 1] = out[1];
}

// Keep original batch row numbers so neither the window origin nor the
// ring fallback needs rebasing. Caller has already waited for the KV AG.
inline void prepare_swa_bf16(const uint8_t* src, __nv_bfloat16* dst,
                             int first_query, int queries, cudaStream_t stream) {
    const auto span = p37b::swa_span(first_query, queries);
    if (!span.count) return;
    rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(span.count + 7) / 8, 256, 0, stream>>>(
        src + size_t(span.first) * kKvWinMxfp8RowBytes,
        dst + size_t(span.first) * kHeadDim, span.count);
}


// 0-ULP Exact Contiguous Ring Commit directly from 528 B MXFP8 (last min(M, 128) rows only!)
// Avoids ever writing the full [M, 512] BF16 d_kv_win_cur_ buffer in contiguous prefill!
static __global__ void rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel(
    const uint8_t* __restrict__ kv_win_mxfp8, // [M, 528]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    int M, int layer_id, int num_layers
) {
    const int k = static_cast<int>(blockIdx.y); // 0..min(M, 128)-1
    const int cnt = (M < ds41::kSwaWindow) ? M : ds41::kSwaWindow;
    if (k >= cnt) return;
    const int lane = static_cast<int>(threadIdx.x); // 32 threads
    if (lane >= 32) return;
    const int m = (M - cnt) + k;
    const int slot = slot_ids[m];
    const int pos = positions[m];
    const uint8_t* src = kv_win_mxfp8 + static_cast<size_t>(m) * kKvWinMxfp8RowBytes;
    const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float sc = cq_ue8m0_to_float(__ldg(src + 512 + (lane >> 1)));
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint4 out[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t w = words[h * 2 + j];
            const float2 f0 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w & 0xFFFFu));
            const float2 f1 = cq_fp8x2_e4m3_to_float2(static_cast<uint16_t>(w >> 16));
            b2[j * 2 + 0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
            b2[j * 2 + 1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        }
        out[h] = *reinterpret_cast<const uint4*>(b2);
    }
    const size_t ring_idx =
        ((static_cast<size_t>(slot) * num_layers + layer_id) * ds41::kSwaWindow +
         (pos & (ds41::kSwaWindow - 1))) * ds41::kHeadDim;
    uint4* dst = reinterpret_cast<uint4*>(win_ring + ring_idx);
    dst[lane * 2 + 0] = out[0];
    dst[lane * 2 + 1] = out[1];
}

// Wave-4 Opt-In SWA Boundary-Only AllGather Scatter (0-ULP Exact, 16B uint4 copies):
// Scatters the compact W x 128 x 528 B (four ranks: 270,336 B) boundary AllGather output into
// the exact expected row locations of `kv_win_mxfp8` [M_pad, 528]:
//   - rank > 0: preceding rank (rank - 1)'s last 128 valid rows -> [rank * m_sp_stride - 128, rank * m_sp_stride)
//   - all but the last rank: its final 128 valid rows          -> [M - 128, M) (for SWA ring commit)
// Rank R's own local rows [rank * m_sp_stride, rank * m_sp_stride + m_sp) are untouched.
template <int W = 4>
static __global__ void rt_swa_boundary_scatter_mxfp8_kernel(
    const uint8_t* __restrict__ boundary_all, // [W, 128, 528]
    uint8_t* __restrict__ kv_win_mxfp8,       // [M_pad, 528]
    int rank,
    int M,
    int m_sp_stride
) {
    constexpr size_t kBndU4 = static_cast<size_t>(ds41::kSwaWindow) * kKvWinMxfp8RowU4; // 4,224 x 16B = 67,584 B
    const bool copy_prev = (rank > 0);
    const bool copy_tail = (rank < W - 1);
    const size_t total_u4 = (static_cast<size_t>(copy_prev) + static_cast<size_t>(copy_tail)) * kBndU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_u4) return;

    const uint4* src_base = reinterpret_cast<const uint4*>(boundary_all);
    uint4* dst_base = reinterpret_cast<uint4*>(kv_win_mxfp8);

    if (copy_prev && tid < kBndU4) {
        const size_t src_off = static_cast<size_t>(rank - 1) * kBndU4 + tid;
        const size_t dst_row0 = static_cast<size_t>(rank) * static_cast<size_t>(m_sp_stride) -
                                static_cast<size_t>(ds41::kSwaWindow);
        dst_base[dst_row0 * kKvWinMxfp8RowU4 + tid] = __ldg(src_base + src_off);
    } else if (copy_tail) {
        const size_t local_u4 = copy_prev ? (tid - kBndU4) : tid;
        const size_t src_off = static_cast<size_t>(W - 1) * kBndU4 + local_u4;
        const size_t dst_row0 = static_cast<size_t>(M - ds41::kSwaWindow);
        dst_base[dst_row0 * kKvWinMxfp8RowU4 + local_u4] = __ldg(src_base + src_off);
    }
}

inline cudaError_t launch_swa_boundary_scatter_mxfp8(
    const uint8_t* boundary_all,
    uint8_t* kv_win_mxfp8,
    int rank,
    int M,
    int m_sp_stride,
    cudaStream_t stream,
    int world = ds41::kWorldSize
) {
    if (!boundary_all || !kv_win_mxfp8 || (!ds41::tp::sp_capable(world) && world != 2) || rank < 0 || rank >= world ||
        M <= ds41::kSwaWindow || m_sp_stride <= ds41::kSwaWindow ||
        (M - (world - 1) * m_sp_stride) < ds41::kSwaWindow) {
        return cudaErrorInvalidValue;
    }
    constexpr size_t kBndU4 = static_cast<size_t>(ds41::kSwaWindow) * kKvWinMxfp8RowU4;
    const size_t segs = static_cast<size_t>(rank > 0) + static_cast<size_t>(rank < world - 1);
    const size_t total_u4 = segs * kBndU4;
    const unsigned int blocks = static_cast<unsigned int>((total_u4 + 255u) / 256u);
    if (world == 2) {
        rt_swa_boundary_scatter_mxfp8_kernel<2><<<blocks, 256, 0, stream>>>(
            boundary_all, kv_win_mxfp8, rank, M, m_sp_stride);
    } else if (world == 3) {
        rt_swa_boundary_scatter_mxfp8_kernel<3><<<blocks, 256, 0, stream>>>(
            boundary_all, kv_win_mxfp8, rank, M, m_sp_stride);
    } else {
        rt_swa_boundary_scatter_mxfp8_kernel<><<<blocks, 256, 0, stream>>>(
            boundary_all, kv_win_mxfp8, rank, M, m_sp_stride);
    }
    return cudaGetLastError();
}

// ============================================================================
// 6. Pillar 2: Token-Owner CQSP-64 Prefill FlashAttention (0-ULP Exact!)
//    - 256T (8 Warps = 4 head-groups x 2 warps/hg), ALL 64 heads in ONE CTA!
//    - 101,184 B SMEM <= 101,376 B GB10 max dynamic SMEM!
//    - Q_PER_CTA in {1, 2, 4} consecutive queries per CTA keeps SWA-128 528 B
//      MXFP8 window (69 KiB) L1/L2-hot across consecutive queries!
//    - Dequantizes each CSA2 288 B FP4 KV row ONCE for all 64 heads (4x less!).
//    - 100% 0-ULP BIT-EXACT vs TP4-16 `rt_prefill_csa2_flash_attn_opt_kernel`:
//        * Identical dual-accumulator Q@K^T (even dc in sa/sb, odd dc in sc/sd)
//        * Identical 4-quarter row_l tree ((l0 + l1) + (l2 + l3))
//        * Identical ks=0 then ks=1 P@V MMA accumulation order via bar.sync
//        * Identical fused tail-64 inv-RoPE + Block-32 UE8M0 MXFP8 Quant!
// ============================================================================

// Exact inverse-RoPE (sin, cos) of the 32 tail pairs of every row. The table is staged in O_fp8_out itself, where
// the output of the same row overwrites it later, so it takes no extra memory and is never stale:
//   - The V0 kernel stores a row after a CTA-wide barrier that follows its last read: one copy per row.
//   - The HalfRegQ kernel stores each head group after a barrier of that group only: one copy per head group,
//     at the start of the group's own 8 KiB.
__device__ __forceinline__ float2* cq_inv_rope_table(uint8_t* O_fp8_out, size_t head_row) {
    return reinterpret_cast<float2*>(O_fp8_out + head_row * ds41::kHeadDim);
}

__device__ __forceinline__ const float2* cq_inv_rope_row_ptr(
    const float2* inv_rope_tab, uint8_t* O_fp8_out, size_t m, size_t head_row
) {
    return (inv_rope_tab != nullptr)
        ? (inv_rope_tab + m * 32u)
        : cq_inv_rope_table(O_fp8_out, head_row);
}

static __global__ void rt_prefill_cqsp64_inv_rope_table_kernel(
    const int32_t* __restrict__ positions_sp,  // [M_sp]
    const float* __restrict__ freqs32,         // [32]
    uint8_t* __restrict__ O_fp8_out,           // [M_sp, 64 * 512]
    int M_sp, int copies                       // 1 = per row, 4 = per head group
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int m = i >> 5, pair = i & 31;
    if (m >= M_sp) return;
    const float2 sc = ds41::prim::inv_rope_sincos(positions_sp[m], freqs32, pair);
    for (int hg = 0; hg < copies; ++hg) {
        cq_inv_rope_table(O_fp8_out, static_cast<size_t>(m) * kCqsp64HeadsAll + hg * 16)[pair] = sc;
    }
}

// Compact [M_sp, 32] float2 inv-RoPE table builder (256 B/row) reused across all encoder layers
// sharing the same (positions_sp, M_sp, freqs32) without writing into O_fp8_out.
static __global__ void rt_prefill_cqsp64_inv_rope_compact_kernel(
    const int32_t* __restrict__ positions_sp,  // [M_sp]
    const float* __restrict__ freqs32,         // [32]
    float2* __restrict__ inv_rope_tab,         // [M_sp, 32]
    int M_sp
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int m = i >> 5, pair = i & 31;
    if (m >= M_sp) return;
    inv_rope_tab[static_cast<size_t>(m) * 32u + pair] =
        ds41::prim::inv_rope_sincos(positions_sp[m], freqs32, pair);
}

// Forward RoPE of the last 64 columns of all 64 heads of one Q row, in shared memory (ROPE_Q): wq_b then
// leaves without its own. The (sin, cos) pairs are those of the inverse RoPE of the same row, so they come from
// the exact table above instead of a second evaluation. Same rounded BF16 inputs, same operations and same
// rounding as FUSE_ROPE_TAIL64 in ds41_prefill_attn_opt.cuh.
struct CqRopeQ { float2 sc[4]; };
// Call it before the row's first store to O_fp8_out. A plain load: the kernel overwrites O_fp8_out later.
__device__ __forceinline__ CqRopeQ cq_rope_q_load(
    const float2* inv_rope_tab, uint8_t* O_fp8_out, size_t m, size_t head_row, int tid
) {
    const float2* tab = cq_inv_rope_row_ptr(inv_rope_tab, O_fp8_out, m, head_row) + (tid & 7) * 4;
    CqRopeQ f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) f.sc[j] = tab[j];
    return f;
}
// q: 64 rows of ROW_U4 swizzled uint4, the last 8 of a row holding d = 448..511.
// 256 threads, 2 uint4 each; the caller puts a barrier on both sides.
template <int ROW_U4>
__device__ __forceinline__ void cq_rope_q_apply(uint4* q, const CqRopeQ& f, int tid) {
    #pragma unroll
    for (int k = tid; k < 512; k += 256) {
        const int r = k >> 3;
        uint4* p = &q[r * ROW_U4 + ((ROW_U4 - 8 + (k & 7)) ^ (r & 7))];
        *p = ds41::prim::rope_u4(*p, f.sc);
    }
}

// ROPE_Q: Q_sp comes without its RoPE and gets it here (needs inv_rope, whose table it shares).
template <int Q_PER_CTA, bool WRITE_O_BF16 = false, bool USE_PHYS_ROWS = false, bool ROPE_Q = false>
__global__ __launch_bounds__(256, 1) void rt_prefill_csa2_flash_attn_cqsp64_kernel(
    const __nv_bfloat16* __restrict__ Q_sp,         // [M_sp, 64, 512]
    const uint8_t* __restrict__ kv_win_mxfp8,       // [M_full, 528] native MXFP8 (nullable -> use kv_win_cur)
    const __nv_bfloat16* __restrict__ kv_win_cur,   // [M_full, 512] BF16 fallback (nullable if kv_win_mxfp8 set)
    const __nv_bfloat16* __restrict__ win_ring,     // [max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ batch_win_prev_sp,  // [M_sp, 128]
    const uint8_t* __restrict__ comp_kv_fp4_pool,   // [total_pages, 64, 288]
    const int32_t* __restrict__ page_tables,        // [max_slots, 4, max_pages_per_slot]
    const int32_t* __restrict__ comp_topk_sp,       // [M_sp, 512]
    const int32_t* __restrict__ comp_topk_n_sp,     // [M_sp]
    const int32_t* __restrict__ slot_ids_sp,        // [M_sp]
    const int32_t* __restrict__ positions_sp,       // [M_sp]
    const void* __restrict__ attn_sink,             // [64]
    uint32_t sink_dtype,
    bool inv_rope,                                  // fuse inv-RoPE d=448..511, table staged in O_fp8_out
    __nv_bfloat16* __restrict__ O_sp,               // [M_sp, 64, 512] (nullable)
    uint8_t* __restrict__ O_fp8_out,                // [M_sp, 64 * 512] (nullable)
    uint8_t* __restrict__ O_sc_out,                 // [M_sp, 64 * 16]  (nullable)
    float softmax_scale,
    int M_sp, int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    int inline_win_p0 = -1,
    const int32_t* __restrict__ comp_topk_phys_sp = nullptr,
    const float2* __restrict__ inv_rope_tab = nullptr
) {
    const int m0 = static_cast<int>(blockIdx.x) * Q_PER_CTA;
    if (m0 >= M_sp) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;                     // 0..7
    const int t    = lane & 3;                      // 0..3
    const int hg   = wid >> 1;                      // 0..3 (16 heads each)
    const int sw   = wid & 1;                       // 0..1 (2 x 16 K-cols; 2 x 256 D-cols)
    const int h_base = hg * 16;

    const uint64_t ef = cq_evict_first_pol();
    const uint64_t el = cq_evict_last_pol();

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint4*    smQ_u4      = reinterpret_cast<uint4*>(dyn_smem);                  // 65,536 B
    uint4*    smKV_u4     = reinterpret_cast<uint4*>(dyn_smem + 65536);          // 32,768 B
    float*    smRed       = reinterpret_cast<float*>(dyn_smem + 98304);          //    512 B (64x2)
    uint32_t* smP2        = reinterpret_cast<uint32_t*>(dyn_smem + 98816);       //  2,048 B (64x8)
    const uint8_t** sm_win_ptrs = reinterpret_cast<const uint8_t**>(dyn_smem + 100864); // 256 B
    uint32_t* sm_wmask    = reinterpret_cast<uint32_t*>(dyn_smem + 101120);      //     32 B (8x4)
    uint8_t*  sm_win_kind = reinterpret_cast<uint8_t*>(dyn_smem + 101152);       //     32 B

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;
    const float sink_m0 = cq_load_dense_elem(attn_sink, sink_dtype, h_base + g) * kLog2E;
    const float sink_m1 = cq_load_dense_elem(attn_sink, sink_dtype, h_base + g + 8) * kLog2E;

    const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = (lane >> 4);
    const int k_ld_row = sw * 16 + ((lane >> 4) * 8) + (lane & 7), k_ld_swz = k_ld_row & 7, k_ld_c1 = (lane >> 3) & 1;
    const int v_ld_row0 = (lane & 15), v_ld_swz = v_ld_row0 & 7, v_ld_c1 = (lane >> 4);
    const int d_warp_c = sw * 32;
    float* r0p = &smRed[(h_base + g) * 2];
    float* r1p = &smRed[(h_base + g + 8) * 2];

    const int q_end = min(M_sp, m0 + Q_PER_CTA);
    for (int m = m0; m < q_end; ++m) {
        if (m > m0) __syncthreads();

        // 1. Async-load Q_sp[m, 0..63, 0..511] into smQ_u4 (4096 uint4s -> 16/thread)
        const uint4* q_src = reinterpret_cast<const uint4*>(
            Q_sp + static_cast<size_t>(m) * kCqsp64OFlatAllDim);
        #pragma unroll
        for (int u = tid; u < 4096; u += 256) {
            const int r = u >> 6;
            const int c = u & 63;
            cq_cp_async_16b_pol(&smQ_u4[r * 64 + (c ^ (r & 7))], q_src + u, ef);
        }
        cq_cp_async_commit();

        float row_m0 = sink_m0;
        float row_m1 = sink_m1;
        // Exact 4-quarter row_l tracking matching TP4-16 `rt_prefill_csa2_flash_attn_opt_kernel`:
        //   sw==0: row_la = wid0 (init 1.0f), row_lb = wid1 (init 0.0f)
        //   sw==1: row_la = wid2 (init 0.0f), row_lb = wid3 (init 0.0f)
        float row_la0 = (sw == 0) ? 1.0f : 0.0f;
        float row_lb0 = 0.0f;
        float row_la1 = (sw == 0) ? 1.0f : 0.0f;
        float row_lb1 = 0.0f;

        float o0[32], o1[32], o2[32], o3[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

        const int slot = slot_ids_sp[m];
        const int pos  = positions_sp[m];
        CqRopeQ rope;                                // while Q is in flight
        if constexpr (ROPE_Q) {
            rope = cq_rope_q_load(inv_rope_tab, O_fp8_out, static_cast<size_t>(m),
                                  static_cast<size_t>(m) * kCqsp64HeadsAll, tid);
        }
        const int win_start = max(0, pos - ds41::kSwaWindow + 1);
        const int win_len   = pos - win_start + 1;
        const int tk = (ratio > 0 && src_idx >= 0 && comp_kv_fp4_pool != nullptr) ? comp_topk_n_sp[m] : 0;
        const int32_t* prev_row = (batch_win_prev_sp != nullptr)
            ? (batch_win_prev_sp + static_cast<size_t>(m) * ds41::kSwaWindow) : nullptr;
        const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * ds41::kSwaWindow;
        const int32_t* pt = (!USE_PHYS_ROWS && ratio > 0 && src_idx >= 0)
            ? (page_tables + (slot * ds41::kNumKvSources + src_idx) * max_pages_per_slot)
            : nullptr;
        const int32_t* idx_row = (ratio > 0 && src_idx >= 0)
            ? ((USE_PHYS_ROWS ? comp_topk_phys_sp : comp_topk_sp) + static_cast<size_t>(m) * ds41::kIndexTopK)
            : nullptr;

        const int n_swa_tiles = (win_len + 31) >> 5;
        const int n_csa_tiles = (tk + 31) >> 5;
        const int n_tot_tiles = n_swa_tiles + n_csa_tiles;

        // Stage 1 prefetch for CSA2 Top-512 tile 0 (4 entries/warp, lanes 0..3)
        int32_t lane_cidx_next = -1;
        if (tk > 0 && lane < 4) {
            const int ki = wid * 4 + lane;
            if (ki < tk) lane_cidx_next = cq_ld_i32_pol(idx_row + ki, ef);
        }

        auto load_swa_tile = [&](int w0, int cnt, bool need_ptr_sync) {
            if (tid < 32) {
                if (tid < cnt) {
                    const int bm = (prev_row != nullptr)
                        ? cq_ld_i32_pol(prev_row + w0 + tid, ef)
                        : ((win_start + w0 + tid) - inline_win_p0);
                    if (bm >= 0) {
                        if (kv_win_mxfp8 != nullptr) {
                            sm_win_ptrs[tid] = kv_win_mxfp8 + static_cast<size_t>(bm) * kKvWinMxfp8RowBytes;
                            sm_win_kind[tid] = 1u;
                        } else {
                            sm_win_ptrs[tid] = reinterpret_cast<const uint8_t*>(
                                kv_win_cur + static_cast<size_t>(bm) * ds41::kHeadDim);
                            sm_win_kind[tid] = 2u;
                        }
                    } else {
                        sm_win_ptrs[tid] = reinterpret_cast<const uint8_t*>(
                            win_ring + (ring_layer_base + ((win_start + w0 + tid) & (ds41::kSwaWindow - 1))) * ds41::kHeadDim);
                        sm_win_kind[tid] = 2u;
                    }
                } else {
                    sm_win_ptrs[tid] = nullptr;
                    sm_win_kind[tid] = 0u;
                }
            }
            if (need_ptr_sync) __syncthreads();
            const uint8_t k0 = sm_win_kind[wid * 4 + 0];
            const uint8_t k1 = sm_win_kind[wid * 4 + 1];
            const uint8_t k2 = sm_win_kind[wid * 4 + 2];
            const uint8_t k3 = sm_win_kind[wid * 4 + 3];
            if ((k0 & k1 & k2 & k3) == 1u) {
                // Fast path (99.9% of prefill SWA tiles): burst-issue all 4x 16B loads in flight!
                uint4 q16[4];
                uint8_t sc_b[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* kp = sm_win_ptrs[wid * 4 + r];
                    q16[r]  = cq_ld_u4_pol(reinterpret_cast<const uint4*>(kp) + lane, el);
                    sc_b[r] = __ldg(kp + 512 + (lane >> 1));
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    cq_dequant_mxfp8_528b_to_bf16_smem(smKV_u4, wid * 4 + r, lane, q16[r], sc_b[r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int kr = wid * 4 + r;
                    const uint8_t kind = sm_win_kind[kr];
                    if (kind == 1u) {
                        const uint8_t* kp = sm_win_ptrs[kr];
                        const uint4 q16 = cq_ld_u4_pol(reinterpret_cast<const uint4*>(kp) + lane, el);
                        const uint8_t sc_b = __ldg(kp + 512 + (lane >> 1));
                        cq_dequant_mxfp8_528b_to_bf16_smem(smKV_u4, kr, lane, q16, sc_b);
                    } else if (kind == 2u) {
                        const uint4* kp4 = reinterpret_cast<const uint4*>(sm_win_ptrs[kr]);
                        const int swz = kr & 7;
                        smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = cq_ld_u4_pol(kp4 + lane * 2 + 0, el);
                        smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = cq_ld_u4_pol(kp4 + lane * 2 + 1, el);
                    } else {
                        const int swz = kr & 7;
                        smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        };

        // Overlap tile-0 KV load+dequant with Q's 64 KiB cp.async!
        uint2 raw_cur[4];
        uint8_t sc_cur[4];
        uint32_t wmask_cur = 0u;
        if (n_swa_tiles > 0) {
            load_swa_tile(0, min(32, win_len), true);
        } else if (n_csa_tiles > 0) {
            int32_t lane_ro = -1;
            if constexpr (USE_PHYS_ROWS) {
                if (lane < 4) lane_ro = lane_cidx_next;
            } else {
                if (lane < 4 && lane_cidx_next >= 0) {
                    const int pg = __ldg(pt + (lane_cidx_next >> 6));
                    if (pg >= 0) lane_ro = (pg << 6) + (lane_cidx_next & 63);
                }
            }
            uint32_t nm = 0u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int32_t ro = __shfl_sync(0xFFFFFFFFu, lane_ro, r);
                if (ro >= 0) {
                    const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * ds41::kKvEntryBytes;
                    raw_cur[r] = cq_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                    sc_cur[r]  = __ldg(kp + 256 + lane);
                    nm |= (1u << r);
                } else {
                    raw_cur[r] = make_uint2(0u, 0u);
                    sc_cur[r]  = 0u;
                }
            }
            wmask_cur = nm;
            if (lane == 0) sm_wmask[wid] = nm;
            lane_cidx_next = -1;
            if (32 < tk && lane < 4) {
                const int ki = 32 + wid * 4 + lane;
                if (ki < tk) lane_cidx_next = cq_ld_i32_pol(idx_row + ki, ef);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int kr = wid * 4 + r;
                if ((nm >> r) & 1u) {
                    cq_dequant_fp4_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                } else {
                    const int swz = kr & 7;
                    smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        cq_cp_async_wait0();
        __syncthreads();
        if constexpr (ROPE_Q) {
            cq_rope_q_apply<64>(smQ_u4, rope, tid);
            __syncthreads();
        }

        // Unified single-body tile loop over SWA-128 + CSA2 Top-512 (emits TC body ONCE -> 2x smaller SASS!)
        for (int ti = 0; ti < n_tot_tiles; ++ti) {
            const bool is_swa = (ti < n_swa_tiles);
            const int tile_cnt = is_swa
                ? min(32, win_len - (ti << 5))
                : min(32, tk - ((ti - n_swa_tiles) << 5));
            if (ti > 0) {
                if (is_swa) {
                    load_swa_tile(ti << 5, tile_cnt, true);
                } else {
                    const int t0 = (ti - n_swa_tiles) << 5;
                    const uint32_t wm = wmask_cur;
                    if (lane == 0) sm_wmask[wid] = wm;
                    lane_cidx_next = -1;
                    if (t0 + 32 < tk && lane < 4) {
                        const int ki = (t0 + 32) + wid * 4 + lane;
                        if (ki < tk) lane_cidx_next = cq_ld_i32_pol(idx_row + ki, ef);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int kr = wid * 4 + r;
                        if ((wm >> r) & 1u) {
                            cq_dequant_fp4_to_bf16_smem(smKV_u4, kr, lane, raw_cur[r], sc_cur[r]);
                        } else {
                            const int swz = kr & 7;
                            smKV_u4[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                            smKV_u4[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                __syncthreads();
            }

            const uint32_t m16 = is_swa ? 0xFFFFu : (
                (sm_wmask[sw * 4 + 0] & 0xFu) |
                ((sm_wmask[sw * 4 + 1] & 0xFu) << 4) |
                ((sm_wmask[sw * 4 + 2] & 0xFu) << 8) |
                ((sm_wmask[sw * 4 + 3] & 0xFu) << 12));
            const bool do_pf = (ti + 1 >= n_swa_tiles) && (ti + 1 < n_tot_tiles);

            // Stage 2/3 Prefetch:
            //   - When USE_PHYS_ROWS == true: physical row IDs are ALREADY in lane_cidx_next
            //     with ZERO dependent page-table indirection -> issue coalesced 4x 288 B FP4 KV loads
            //     BEFORE Q@K^T so KV DRAM/L2 latency overlaps 100% with Q@K^T + Softmax + P@V!
            //     (GB10 silicon receipt: 242 regs, 0 spills, 6.772 -> 6.433 ms = -0.339 ms/L @ 16K!)
            //   - When USE_PHYS_ROWS == false: resolve 4 page-table entries per warp before Q@K^T.
            int32_t lane_ro = -1;
            if constexpr (USE_PHYS_ROWS) {
                if (do_pf) {
                    uint32_t nm = 0u;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int32_t ro = __shfl_sync(0xFFFFFFFFu, lane_cidx_next, r);
                        if (ro >= 0) {
                            const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * ds41::kKvEntryBytes;
                            raw_cur[r] = cq_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                            sc_cur[r]  = __ldg(kp + 256 + lane);
                            nm |= (1u << r);
                        } else {
                            raw_cur[r] = make_uint2(0u, 0u);
                            sc_cur[r]  = 0u;
                        }
                    }
                    wmask_cur = nm;
                }
            } else {
                if (do_pf && lane < 4 && lane_cidx_next >= 0) {
                    const int pg = __ldg(pt + (lane_cidx_next >> 6));
                    if (pg >= 0) lane_ro = (pg << 6) + (lane_cidx_next & 63);
                }
            }

            // 2. Q[16, 512] @ K[16, 512]^T (m16n16 2x Q-reuse, full-unroll dual accumulators!)
            float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
            float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
            float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            cq_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((0 + q_ld_c1) ^ q_ld_swz)]);
            cq_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((0 + k_ld_c1) ^ k_ld_swz)]);
            #pragma unroll
            for (int dc = 0; dc < 60; dc += 4) {
                uint32_t na0, na1, na2, na3, nb0, nb1, nb2, nb3;
                cq_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((dc + 2 + q_ld_c1) ^ q_ld_swz)]);
                cq_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((dc + 2 + k_ld_c1) ^ k_ld_swz)]);
                cq_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                cq_mma_m16n8k16_bf16(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                cq_ldmatrix_x4(a0, a1, a2, a3, &smQ_u4[q_ld_row * 64 + ((dc + 4 + q_ld_c1) ^ q_ld_swz)]);
                cq_ldmatrix_x4(b0, b1, b2, b3, &smKV_u4[k_ld_row * 64 + ((dc + 4 + k_ld_c1) ^ k_ld_swz)]);
                cq_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, nb0, nb1);
                cq_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, na0, na1, na2, na3, nb2, nb3);
            }
            {
                uint32_t na0, na1, na2, na3, nb0, nb1, nb2, nb3;
                cq_ldmatrix_x4(na0, na1, na2, na3, &smQ_u4[q_ld_row * 64 + ((62 + q_ld_c1) ^ q_ld_swz)]);
                cq_ldmatrix_x4(nb0, nb1, nb2, nb3, &smKV_u4[k_ld_row * 64 + ((62 + k_ld_c1) ^ k_ld_swz)]);
                cq_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                cq_mma_m16n8k16_bf16(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                cq_mma_m16n8k16_bf16(sc0, sc1, sc2, sc3, na0, na1, na2, na3, nb0, nb1);
                cq_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, na0, na1, na2, na3, nb2, nb3);
            }
            sa0 += sc0; sa1 += sc1; sa2 += sc2; sa3 += sc3;
            sb0 += sd0; sb1 += sd1; sb2 += sd2; sb3 += sd3;

            // Stage 3 Prefetch: broadcast 4 row offsets + coalesced 4x 288 B FP4 L2::evict_last loads
            if (!USE_PHYS_ROWS && do_pf) {
                uint32_t nm = 0u;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int32_t ro = __shfl_sync(0xFFFFFFFFu, lane_ro, r);
                    if (ro >= 0) {
                        const uint8_t* kp = comp_kv_fp4_pool + static_cast<size_t>(ro) * ds41::kKvEntryBytes;
                        raw_cur[r] = cq_ld_u2_pol(reinterpret_cast<const uint2*>(kp) + lane, el);
                        sc_cur[r]  = __ldg(kp + 256 + lane);
                        nm |= (1u << r);
                    } else {
                        raw_cur[r] = make_uint2(0u, 0u);
                        sc_cur[r]  = 0u;
                    }
                }
                wmask_cur = nm;
            }

            // 3. Exact 0-ULP Online Softmax (matches TP4-16 `rt_prefill_csa2_flash_attn_opt_kernel`!)
            const int kc_a0 = sw * 16 + t * 2, kc_a1 = kc_a0 + 1;
            const int kc_b0 = sw * 16 + 8 + t * 2, kc_b1 = kc_b0 + 1;
            const bool va0 = (kc_a0 < tile_cnt) && (((m16 >> (t * 2 + 0)) & 1u) != 0u);
            const bool va1 = (kc_a1 < tile_cnt) && (((m16 >> (t * 2 + 1)) & 1u) != 0u);
            const bool vb0 = (kc_b0 < tile_cnt) && (((m16 >> (8 + t * 2 + 0)) & 1u) != 0u);
            const bool vb1 = (kc_b1 < tile_cnt) && (((m16 >> (8 + t * 2 + 1)) & 1u) != 0u);

            const float la00 = va0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
            const float la01 = va1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
            const float la10 = va0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
            const float la11 = va1 ? (sa3 * scale_log2e) : -CUDART_INF_F;
            const float lb00 = vb0 ? (sb0 * scale_log2e) : -CUDART_INF_F;
            const float lb01 = vb1 ? (sb1 * scale_log2e) : -CUDART_INF_F;
            const float lb10 = vb0 ? (sb2 * scale_log2e) : -CUDART_INF_F;
            const float lb11 = vb1 ? (sb3 * scale_log2e) : -CUDART_INF_F;

            float m0_w = fmaxf(fmaxf(la00, la01), fmaxf(lb00, lb01));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 1));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 2));
            float m1_w = fmaxf(fmaxf(la10, la11), fmaxf(lb10, lb11));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 1));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 2));
            if (t == 0) { r0p[sw] = m0_w; r1p[sw] = m1_w; }
            cq_bar_sync_hg4_64(hg);

            const float tm0 = fmaxf(r0p[0], r0p[1]);
            const float tm1 = fmaxf(r1p[0], r1p[1]);
            const float m_new0 = fmaxf(row_m0, tm0);
            const float m_new1 = fmaxf(row_m1, tm1);
            const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : cq_fast_exp2f(row_m0 - m_new0);
            const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : cq_fast_exp2f(row_m1 - m_new1);
            const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
            const bool rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
            row_m0 = m_new0;
            row_m1 = m_new1;

            const float pa0f = va0 ? cq_fast_exp2f(la00 - m_new0) : 0.0f;
            const float pa1f = va1 ? cq_fast_exp2f(la01 - m_new0) : 0.0f;
            const float pa2f = va0 ? cq_fast_exp2f(la10 - m_new1) : 0.0f;
            const float pa3f = va1 ? cq_fast_exp2f(la11 - m_new1) : 0.0f;
            const float pb0f = vb0 ? cq_fast_exp2f(lb00 - m_new0) : 0.0f;
            const float pb1f = vb1 ? cq_fast_exp2f(lb01 - m_new0) : 0.0f;
            const float pb2f = vb0 ? cq_fast_exp2f(lb10 - m_new1) : 0.0f;
            const float pb3f = vb1 ? cq_fast_exp2f(lb11 - m_new1) : 0.0f;

            float lsa0 = pa0f + pa1f;
            lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 1);
            lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 2);
            float lsb0 = pb0f + pb1f;
            lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 1);
            lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 2);
            float lsa1 = pa2f + pa3f;
            lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 1);
            lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 2);
            float lsb1 = pb2f + pb3f;
            lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 1);
            lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 2);
            row_la0 = fmaf(row_la0, al0, lsa0);
            row_lb0 = fmaf(row_lb0, al0, lsb0);
            row_la1 = fmaf(row_la1, al1, lsa1);
            row_lb1 = fmaf(row_lb1, al1, lsb1);

            const uint32_t mp0 = cq_pack_bf16x2_u32(pa0f, pa1f);
            const uint32_t mp1 = cq_pack_bf16x2_u32(pa2f, pa3f);
            const uint32_t mp2 = cq_pack_bf16x2_u32(pb0f, pb1f);
            const uint32_t mp3 = cq_pack_bf16x2_u32(pb2f, pb3f);

            // 4. Exact ks=0 (keys 0..15) THEN ks=1 (keys 16..31) P@V with ONLY 2 named barriers!
            //    sw==1 is the ONLY reader of P(0..15) in smP2, so after its ldmatrix_x4 it writes
            //    P(16..31) after a warp sync. No extra inter-warp barrier is needed.
            if (sw == 0) {
                smP2[(h_base + g) * 8 + 0 + t]     = mp0;
                smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t]     = mp2;
                smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }
            if (rs0) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o0[j] *= al0; o1[j] *= al0; }
            }
            if (rs1) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o2[j] *= al1; o3[j] *= al1; }
            }
            cq_bar_sync_hg4_64(hg);

            uint32_t pa0, pa1, pa2, pa3;
            if (sw == 0) {
                pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
            } else {
                cq_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
                // All lanes must finish reading P[0..15] before reusing its
                // shared storage for P[16..31] with different lane indices.
                __syncwarp();
                smP2[(h_base + g) * 8 + 0 + t]     = mp0;
                smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t]     = mp2;
                smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }

            // 4a. ks=0 (keys 0..15) P@V — BOTH sw=0 and sw=1!
            {
                uint32_t bl0, bl1, br0, br1;
                cq_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_u4[v_ld_row0 * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    uint32_t nbl0, nbl1, nbr0, nbr1;
                    cq_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1,
                        &smKV_u4[v_ld_row0 * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                                         pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                                         pa0, pa1, pa2, pa3, br0, br1);
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma_m16n8k16_bf16(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma_m16n8k16_bf16(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }
            cq_bar_sync_hg4_64(hg);

            if (sw == 1) {
                pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
            } else {
                cq_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
            }

            // 4b. ks=1 (keys 16..31) P@V — BOTH sw=0 and sw=1!
            {
                uint32_t bl0, bl1, br0, br1;
                cq_ldmatrix_x4_trans(bl0, bl1, br0, br1,
                    &smKV_u4[(16 + v_ld_row0) * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    uint32_t nbl0, nbl1, nbr0, nbr1;
                    cq_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1,
                        &smKV_u4[(16 + v_ld_row0) * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0],
                                         pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1],
                                         pa0, pa1, pa2, pa3, br0, br1);
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma_m16n8k16_bf16(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma_m16n8k16_bf16(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }
            if (ti + 1 < n_tot_tiles) __syncthreads();
        }

        // Epilogue: Exact ((l0 + l1) + (l2 + l3)) lsum + fused inv-RoPE (d=448..511) + MXFP8 Quant!
        cq_bar_sync_hg4_64(hg);
        if (t == 0) {
            r0p[sw] = row_la0 + row_lb0;
            r1p[sw] = row_la1 + row_lb1;
        }
        cq_bar_sync_hg4_64(hg);
        const float inv0 = 1.0f / fmaxf(r0p[0] + r0p[1], 1e-20f);
        const float inv1 = 1.0f / fmaxf(r1p[0] + r1p[1], 1e-20f);

        // Ensure all 8 warps finished reading smQ_u4 before overlaying smOut_fp8 onto smQ_u4!
        if (O_fp8_out != nullptr && O_sc_out != nullptr) __syncthreads();

        const int d_warp_base = sw * 256;
        const size_t h_row_base = static_cast<size_t>(m) * kCqsp64HeadsAll;
        const size_t h_r0 = h_row_base + h_base + g;
        const size_t h_r1 = h_row_base + h_base + g + 8;
        const float2* rope_sc = cq_inv_rope_row_ptr(inv_rope_tab, O_fp8_out, static_cast<size_t>(m), h_row_base);
        uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>(smQ_u4); // 32,768 B (64 x 512)
        uint8_t* smOut_sc  = smOut_fp8 + 32768;                  //  1,024 B (64 x 16)

        #pragma unroll
        for (int bh = 0; bh < 8; ++bh) {
            __nv_bfloat162 bf0[4], bf1[4];
#if DS41_HAS_PTX92_DEQUANT
            __nv_bfloat162 amax0_b2 = __float2bfloat162_rn(0.0f);
            __nv_bfloat162 amax1_b2 = __float2bfloat162_rn(0.0f);
#else
            float2 f0[4], f1[4];
            float amax0 = 0.0f, amax1 = 0.0f;
#endif
            const bool do_rope = inv_rope && (sw == 1) && (bh >= 6);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = bh * 4 + k;
                float x0 = o0[j] * inv0, x1 = o1[j] * inv0;
                float y0 = o2[j] * inv1, y1 = o3[j] * inv1;
                if (do_rope) {
                    ds41::prim::inv_rope_pair(rope_sc[(j - 24) * 4 + t], x0, x1, y0, y1);
                }
                bf0[k] = __floats2bfloat162_rn(x0, x1);
                bf1[k] = __floats2bfloat162_rn(y0, y1);
#if DS41_HAS_PTX92_DEQUANT
                amax0_b2 = __hmax2(amax0_b2, __habs2(bf0[k]));
                amax1_b2 = __hmax2(amax1_b2, __habs2(bf1[k]));
#else
                f0[k] = __bfloat1622float2(bf0[k]);
                f1[k] = __bfloat1622float2(bf1[k]);
                amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
                amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
#endif
            }
            if constexpr (WRITE_O_BF16) {
                if (O_sp != nullptr) {
                    __nv_bfloat16* o_r0 = O_sp + h_r0 * ds41::kHeadDim + d_warp_base;
                    __nv_bfloat16* o_r1 = O_sp + h_r1 * ds41::kHeadDim + d_warp_base;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int c0 = (bh * 4 + k) * 8 + t * 2;
                        *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                        *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
                    }
                }
            }
            if (O_fp8_out != nullptr && O_sc_out != nullptr) {
#if DS41_HAS_PTX92_DEQUANT
                const float2 a0_f2 = __bfloat1622float2(amax0_b2);
                const float2 a1_f2 = __bfloat1622float2(amax1_b2);
                float amax0 = fmaxf(a0_f2.x, a0_f2.y);
                float amax1 = fmaxf(a1_f2.x, a1_f2.y);
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint16_t sf01 = ds41::prim::ue8m0x2_from_amax_fp8(amax0, amax1);
                const uint8_t s0_u8 = static_cast<uint8_t>(sf01 & 0xFFu);
                const uint8_t s1_u8 = static_cast<uint8_t>(sf01 >> 8);
                const uint32_t ie0 = (s0_u8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s0_u8));
                const uint32_t ie1 = (s1_u8 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s1_u8));
                const uint32_t inv_bf2_0 = (ie0 << 7) | (ie0 << 23);
                const uint32_t inv_bf2_1 = (ie1 << 7) | (ie1 << 23);
                constexpr uint32_t kMaxE4m3Bf2 = 0x43E043E0u; // {+448.0bf16, +448.0bf16}
                uint8_t* sm_r0 = smOut_fp8 + (h_base + g) * ds41::kHeadDim + d_warp_base;
                uint8_t* sm_r1 = smOut_fp8 + (h_base + g + 8) * ds41::kHeadDim + d_warp_base;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint32_t b0_u32 = ds41::prim::bf16x2_to_u32(bf0[k]);
                    const uint32_t b1_u32 = ds41::prim::bf16x2_to_u32(bf1[k]);
                    uint16_t p0, p1;
                    // min.bf16x2 with +448.0 maps NaN -> +448.0 (0x7E), matching stock fmaxf(-448, fminf(448, NaN)) 0-ULP!
                    asm(
                        "{\n\t"
                        ".reg .b32 y0, y1;\n\t"
                        "mul.rn.bf16x2 y0, %2, %3;\n\t"
                        "mul.rn.bf16x2 y1, %4, %5;\n\t"
                        "min.bf16x2 y0, y0, %6;\n\t"
                        "min.bf16x2 y1, y1, %6;\n\t"
                        "cvt.rn.satfinite.e4m3x2.bf16x2 %0, y0;\n\t"
                        "cvt.rn.satfinite.e4m3x2.bf16x2 %1, y1;\n\t"
                        "}"
                        : "=h"(p0), "=h"(p1)
                        : "r"(b0_u32), "r"(inv_bf2_0), "r"(b1_u32), "r"(inv_bf2_1), "r"(kMaxE4m3Bf2)
                    );
                    std::memcpy(sm_r0 + c0, &p0, sizeof(p0));
                    std::memcpy(sm_r1 + c0, &p1, sizeof(p1));
                }
#else
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint8_t s0_u8 = cq_ue8m0_from_amax_fp8(amax0);
                const uint8_t s1_u8 = cq_ue8m0_from_amax_fp8(amax1);
                const float is0 = cq_ue8m0_to_inv_float(s0_u8);
                const float is1 = cq_ue8m0_to_inv_float(s1_u8);
                uint8_t* sm_r0 = smOut_fp8 + (h_base + g) * ds41::kHeadDim + d_warp_base;
                uint8_t* sm_r1 = smOut_fp8 + (h_base + g + 8) * ds41::kHeadDim + d_warp_base;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint16_t p0 =
                        static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0)))) |
                        (static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                    const uint16_t p1 =
                        static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1)))) |
                        (static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                    *reinterpret_cast<uint16_t*>(sm_r0 + c0) = p0;
                    *reinterpret_cast<uint16_t*>(sm_r1 + c0) = p1;
                }
#endif
                if (t == 0) {
                    smOut_sc[(h_base + g) * 16 + sw * 8 + bh]       = s0_u8;
                    smOut_sc[(h_base + g + 8) * 16 + sw * 8 + bh]   = s1_u8;
                }
            }
        }

        if (O_fp8_out != nullptr && O_sc_out != nullptr) {
            __syncthreads();
            uint4* dst_fp8_u4 = reinterpret_cast<uint4*>(O_fp8_out + h_row_base * ds41::kHeadDim);
            const uint4* src_fp8_u4 = reinterpret_cast<const uint4*>(smOut_fp8);
            #pragma unroll
            for (int u = tid; u < 2048; u += 256) {
                cq_st_u4_pol(dst_fp8_u4 + u, src_fp8_u4[u], ef);
            }
            if (tid < 64) {
                cq_st_u4_pol(
                    reinterpret_cast<uint4*>(O_sc_out + h_row_base * (ds41::kHeadDim >> 5)) + tid,
                    reinterpret_cast<const uint4*>(smOut_sc)[tid], ef);
            }
        }
    }
}

// ============================================================================
// 7. Pillar 4: Local-Pair 2:1 356 B comp_kv Kernels on L2, L8, L14 (0-ULP!)
// ============================================================================

// Step 1: Local 2:1 softmax pooling on consecutive pairs (2k, 2k+1) within rank's M_sp rows!
static __global__ void rt_prefill_csa2_local_pool_2to1_kernel(
    const float* __restrict__ ckv_sp,      // [M_sp, 512]
    const float* __restrict__ csc_sp,      // [M_sp, wg_rows]
    __nv_bfloat16* __restrict__ lat_pairs, // [pairs_local, 512]
    int pairs_local, int wg_rows
) {
    const int p = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs_local || d >= ds41::kHeadDim) return;
    const size_t e_idx = static_cast<size_t>(2 * p);
    const size_t o_idx = static_cast<size_t>(2 * p + 1);
    const int sc_d = (wg_rows == 1) ? 0 : d;
    const float v0 = ckv_sp[e_idx * ds41::kHeadDim + d];
    const float v1 = ckv_sp[o_idx * ds41::kHeadDim + d];
    const float s0 = csc_sp[e_idx * wg_rows + sc_d];
    const float s1 = csc_sp[o_idx * wg_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    lat_pairs[static_cast<size_t>(p) * ds41::kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
}

// Step 2 (after exact rt_rmsnorm_bf16_inplace_kernel on lat_pairs):
// Batched 8-pair idx_wk + idx_k_norm + RoPE + FP4 quant -> 356 B/pair wire buffer!
// Reads idx_wk [128, 512] ONCE per 8 pairs; 100% 0-ULP identical to
// `rt_prefill_csa2_write_compressed_pool_opt_kernel`!
static __global__ void rt_prefill_csa2_pack_356b_local_kernel(
    const __nv_bfloat16* __restrict__ lat_pairs, // [pairs_local, 512] (already comp_normed!)
    const __nv_bfloat16* __restrict__ idx_wk,    // [128, 512] BF16
    const void* __restrict__ idx_k_norm,         // [128]
    uint32_t knorm_dtype,
    const float* __restrict__ freqs32,           // [32]
    uint8_t* __restrict__ out_356,               // [pairs_local, 356]
    int pairs_local, int c_idx_base, float eps,
    int ratio = 2
) {
    constexpr int TM = 8;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int b = static_cast<int>(blockIdx.x);
    const int p0 = b * TM;
    if (p0 >= pairs_local) return;
    const int n_valid = min(TM, pairs_local - p0);

    __shared__ float  sm_lat[TM][ds41::kHeadDim];      // 16 KB
    __shared__ float  sm_ik[TM][ds41::kIndexHeadDim];  //  4 KB
    __shared__ double sm_red[ds41::kIndexHeadDim];     //  1 KB

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < n_valid && tid < 64) {
            const uint4* src = reinterpret_cast<const uint4*>(
                lat_pairs + static_cast<size_t>(p0 + i) * ds41::kHeadDim);
            const uint4 v = __ldg(src + tid);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            sm_lat[i][tid * 8 + 0] = f0.x; sm_lat[i][tid * 8 + 1] = f0.y;
            sm_lat[i][tid * 8 + 2] = f1.x; sm_lat[i][tid * 8 + 3] = f1.y;
            sm_lat[i][tid * 8 + 4] = f2.x; sm_lat[i][tid * 8 + 5] = f2.y;
            sm_lat[i][tid * 8 + 6] = f3.x; sm_lat[i][tid * 8 + 7] = f3.y;
        }
    }
    __syncthreads();

    float dot[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) dot[i] = 0.0f;

    const uint4* w4 = reinterpret_cast<const uint4*>(idx_wk + static_cast<size_t>(tid) * ds41::kHeadDim);
    for (int k = 0; k < ds41::kHeadDim; k += 8) {
        const uint4 wv = __ldg(w4 + (k >> 3));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            float d = dot[i];
            d = fmaf(sm_lat[i][k + 0], f0.x, fmaf(sm_lat[i][k + 1], f0.y, d));
            d = fmaf(sm_lat[i][k + 2], f1.x, fmaf(sm_lat[i][k + 3], f1.y, d));
            d = fmaf(sm_lat[i][k + 4], f2.x, fmaf(sm_lat[i][k + 5], f2.y, d));
            d = fmaf(sm_lat[i][k + 6], f3.x, fmaf(sm_lat[i][k + 7], f3.y, d));
            dot[i] = d;
        }
    }

    const float nw = cq_load_dense_elem(idx_k_norm, knorm_dtype, tid);
    for (int i = 0; i < n_valid; ++i) {
        const float bf = __bfloat162float(__float2bfloat16(dot[i]));
        sm_ik[i][tid] = bf;
        sm_red[tid] = static_cast<double>(bf) * static_cast<double>(bf);
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sm_red[tid] += sm_red[tid + s];
            __syncthreads();
        }
        const float inv_rms = static_cast<float>(
            1.0 / sqrt(sm_red[0] / static_cast<double>(ds41::kIndexHeadDim) + static_cast<double>(eps)));
        sm_ik[i][tid] = __bfloat162float(__float2bfloat16(nw * (bf * inv_rms)));
        __syncthreads();

        // Exact RoPE at rope_pos = (c_idx_base + p0 + i) * ratio
        if (tid < 32) {
            const int rope_pos = (c_idx_base + p0 + i) * ratio;
            const float angle = static_cast<float>(rope_pos) * freqs32[tid];
            const float cs = cosf(angle);
            const float sn = sinf(angle);
            const float lx0 = sm_lat[i][ds41::kHeadDim - 64 + 2 * tid];
            const float lx1 = sm_lat[i][ds41::kHeadDim - 64 + 2 * tid + 1];
            sm_lat[i][ds41::kHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(lx0 * cs - lx1 * sn));
            sm_lat[i][ds41::kHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(lx0 * sn + lx1 * cs));
            const float kx0 = sm_ik[i][ds41::kIndexHeadDim - 64 + 2 * tid];
            const float kx1 = sm_ik[i][ds41::kIndexHeadDim - 64 + 2 * tid + 1];
            sm_ik[i][ds41::kIndexHeadDim - 64 + 2 * tid]     = __bfloat162float(__float2bfloat16(kx0 * cs - kx1 * sn));
            sm_ik[i][ds41::kIndexHeadDim - 64 + 2 * tid + 1] = __bfloat162float(__float2bfloat16(kx0 * sn + kx1 * cs));
        }
        __syncthreads();

        uint8_t* dst = out_356 + static_cast<size_t>(p0 + i) * kCompKvPairWireBytes;

        // Pack [0..288): FP4 block-16 FP8-E4M3 comp_kv (128 threads x 4 passes = 512 dims)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int d = pass * 128 + tid;
            const float v = sm_lat[i][d];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float clamped = fmaxf(amax, 6.0f * (1.0f / 512.0f));
            const uint8_t sc_u8 = cq_float_to_fp8_e4m3(clamped * (1.0f / 6.0f));
            const float sc = cq_fp8_e4m3_to_float(sc_u8);
#if DS41_HAS_PTX92_DEQUANT
            // Keep FP32 v / sc (no BF16 underflow drift!); pair adjacent lanes into 1 packed e2m1x2.f32!
            const float scaled_v = v / sc;
            const float scaled_odd = __shfl_xor_sync(0xFFFFFFFFu, scaled_v, 1);
            if ((tid & 1) == 0) {
                dst[d >> 1] = ds41::prim::float2_to_fp4_e2m1x2(scaled_v, scaled_odd);
            }
#else
            const uint32_t nib = static_cast<uint32_t>(cq_encode_fp4_e2m1_nibble(v / sc));
            const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
            if ((tid & 1) == 0) {
                dst[d >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
            }
#endif
            if ((tid & 15) == 0) {
                dst[256 + (d >> 4)] = sc_u8;
            }
        }

        // Pack [288..356): FP4 block-32 UE8M0 idx_k (128 threads = 4 warps of 32)
        {
            const float v = sm_ik[i][tid];
            const float amax = ds41::prim::warp_amax_f32_full(v);
            const uint8_t s = cq_ue8m0_from_amax_fp4(amax);
            uint8_t* ik_dst = dst + kCompKvPairFp4Bytes;
#if DS41_HAS_PTX92_DEQUANT
            const float scaled_v = v * cq_ue8m0_to_inv_float(s);
            const float scaled_odd = __shfl_xor_sync(0xFFFFFFFFu, scaled_v, 1);
            if ((tid & 1) == 0) {
                ik_dst[tid >> 1] = ds41::prim::float2_to_fp4_e2m1x2(scaled_v, scaled_odd);
            }
#else
            const uint32_t nib = static_cast<uint32_t>(cq_encode_fp4_e2m1_nibble(v * cq_ue8m0_to_inv_float(s)));
            const uint32_t nib_odd = __shfl_xor_sync(0xFFFFFFFFu, nib, 1);
            if ((tid & 1) == 0) {
                ik_dst[tid >> 1] = static_cast<uint8_t>(nib | (nib_odd << 4));
            }
#endif
            if ((tid & 31) == 0) {
                ik_dst[64 + (tid >> 5)] = s;
            }
        }
    }
}

// Step 3 (after 356 B/pair AllGather across 4 ranks):
// Scatter all M/2 pairs into paged comp_kv_fp4_pool (288 B), comp_kv_pool (BF16),
// idx_k_packed_pool (68 B), and idx_k_pool (BF16)!
static __global__ void rt_prefill_csa2_scatter_356b_to_pools_kernel(
    const uint8_t* __restrict__ in_356_all,                   // [n_pairs_total, 356]
    const int32_t* __restrict__ page_tables,                  // [max_slots, 4, max_pages_per_slot]
    __nv_bfloat16* __restrict__ comp_kv_pool,                 // [total_pages, 64, 512]
    uint8_t* __restrict__ comp_kv_fp4_pool,                   // [total_pages, 64, 288] (nullable)
    __nv_bfloat16* __restrict__ idx_k_pool,                   // [total_pages, 64, 128]
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed,// [total_pages] (nullable)
    int slot, int src_idx, int c_start, int n_pairs_total, int max_pages_per_slot
) {
    // 1 warp (32 lanes) per compressed pair -> 8 pairs per 256T CTA!
    const int p = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    if (p >= n_pairs_total) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const int c_idx = c_start + p;
    const int page_i = c_idx / kCqsp64KvPageTokens;
    const int page_off = c_idx - page_i * kCqsp64KvPageTokens;
    const int phys_page = page_tables[(slot * ds41::kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    if (phys_page < 0) return;

    const uint8_t* src = in_356_all + static_cast<size_t>(p) * kCompKvPairWireBytes;

    // 1. Copy 288 B comp_kv_fp4 + dequant to comp_kv_pool BF16 (32 lanes x 16 dims = 512 dims!)
    const uint8_t sc_u8 = __ldg(src + 256 + lane);
    const float sc = cq_fp8_e4m3_to_float(sc_u8);
    uint8_t pk8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pk8[i] = __ldg(src + lane * 8 + i);

    if (comp_kv_fp4_pool != nullptr) {
        uint8_t* fp4_dst = comp_kv_fp4_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kKvEntryBytes;
        #pragma unroll
        for (int i = 0; i < 8; ++i) fp4_dst[lane * 8 + i] = pk8[i];
        fp4_dst[256 + lane] = sc_u8;
    }
    if (comp_kv_pool != nullptr) {
        __nv_bfloat16* bf_dst = comp_kv_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kHeadDim + lane * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q0 = cq_decode_fp4_e2m1_nibble(pk8[i] & 0x0Fu);
            const float q1 = cq_decode_fp4_e2m1_nibble(pk8[i] >> 4);
            *reinterpret_cast<__nv_bfloat162*>(bf_dst + 2 * i) = __floats2bfloat162_rn(q0 * sc, q1 * sc);
        }
    }

    // 2. Copy 68 B idx_k_packed + dequant to idx_k_pool BF16 (32 lanes x 4 dims = 128 dims!)
    const uint8_t* ik_src = src + kCompKvPairFp4Bytes;
    const uint8_t ik_pk0 = __ldg(ik_src + lane * 2 + 0);
    const uint8_t ik_pk1 = __ldg(ik_src + lane * 2 + 1);
    const uint8_t ik_s   = __ldg(ik_src + 64 + (lane >> 3));
    const float ik_sc    = cq_ue8m0_to_float(ik_s);

    if (idx_k_packed != nullptr) {
        idx_k_packed[phys_page].values[page_off][lane * 2 + 0] = ik_pk0;
        idx_k_packed[phys_page].values[page_off][lane * 2 + 1] = ik_pk1;
        if ((lane & 7) == 0) {
            idx_k_packed[phys_page].scales[page_off][lane >> 3] = ik_s;
        }
    }
    if (idx_k_pool != nullptr) {
        __nv_bfloat16* ik_dst = idx_k_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kIndexHeadDim + lane * 4;
        *reinterpret_cast<__nv_bfloat162*>(ik_dst + 0) = __floats2bfloat162_rn(
            cq_decode_fp4_e2m1_nibble(ik_pk0 & 0x0Fu) * ik_sc,
            cq_decode_fp4_e2m1_nibble(ik_pk0 >> 4) * ik_sc);
        *reinterpret_cast<__nv_bfloat162*>(ik_dst + 2) = __floats2bfloat162_rn(
            cq_decode_fp4_e2m1_nibble(ik_pk1 & 0x0Fu) * ik_sc,
            cq_decode_fp4_e2m1_nibble(ik_pk1 >> 4) * ik_sc);
    }
}

// ============================================================================
// 7b. Query-Tiled HalfRegQ 2-Stage CQSP-64 FlashAttention (0-ULP!)
//     - Keeps Q_lo (d=0..255) in 32 registers + Q_hi (d=256..511) in 32 KiB smQ_hi,
//       freeing 32 KiB SMEM for TRUE 2-stage double-buffered smKV[2] (1 sync/tile!).
//     - Zero-byte per-HG float4 smExch overlaid inside each HG's private 8 KiB slice
//       of smKV_nxt; per-HG smOut_sc overlaid inside each HG's private 512 B slice
//       of smP2 (ZERO pre-epilogue CTA __syncthreads()!).
//     - Q_PER_CTA == 0: contiguous 48-SM persistent query-tiling (SWA-only L0/L1 ->
//       1.951 ms vs 2.723 ms = 1.40x faster at M=16384, within 0.23 ms of DRAM floor!).
//     - Q_PER_CTA == 4, INTERLEAVE_MODE == 1: interleaved FP4 dequant inside P@V
//       (Chunk 0 ctx=0 -> 6.023 ms vs 6.144 ms at M=16384, 2.851 vs 2.951 ms at M=8192).
//     - 100% 0-ULP BIT-EXACT vs rt_prefill_csa2_flash_attn_cqsp64_kernel (0 byte diffs!).
// ============================================================================
template <bool ALLOW_PTX92 = true>
__device__ __forceinline__ void cq_deq_csa_row_halfregq(
    uint4* dst_kv, int kr, int lane, uint2 raw, uint8_t sc, bool valid
) {
    if (valid) {
        cq_dequant_fp4_to_bf16_smem<ALLOW_PTX92>(dst_kv, kr, lane, raw, sc);
    } else {
        const int swz = kr & 7;
        dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
        dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
    }
}

// FAST_START (DS41_PREFILL_FA_FAST_START) moves two waits out of the query start. Only staging
// changes: key order, masks, MMA operands, the softmax recurrence and the epilogue are the same.
//   - KV tile 0 is loaded into smKV1 while Q is still in flight to smKV0 and smQ_hi. Every later
//     tile, and the output staging, then uses the other buffer than without FAST_START.
//   - The Q this SM needs next (64 KiB) is prefetched into L2: the next query of this CTA, or for
//     the last one the first query of the block that is expected to follow on the SM.
// ROPE_Q (DS41_PREFILL_DENSE_PERSIST) applies forward RoPE to smQ_hi in place using the exact table.
template <int Q_PER_CTA, int INTERLEAVE_MODE, bool WRITE_O_BF16 = false, bool FAST_START = false, bool ROPE_Q = false>
__global__ __launch_bounds__(256, 1) void rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel(
    const __nv_bfloat16* __restrict__ Q_sp,
    const uint8_t* __restrict__ kv_win_mxfp8,
    const __nv_bfloat16* __restrict__ win_ring,
    const uint8_t* __restrict__ comp_kv_fp4_pool,
    const int32_t* __restrict__ comp_topk_phys_sp,
    const int32_t* __restrict__ comp_topk_n_sp,
    const int32_t* __restrict__ slot_ids_sp,
    const int32_t* __restrict__ positions_sp,
    const void* __restrict__ attn_sink,
    uint32_t sink_dtype,
    bool inv_rope,
    __nv_bfloat16* __restrict__ O_sp,
    uint8_t* __restrict__ O_fp8_out,
    uint8_t* __restrict__ O_sc_out,
    float softmax_scale,
    int M_sp, int layer_id, int num_layers, int src_idx, int ratio,
    int inline_win_p0,
    const __nv_bfloat16* __restrict__ swa_bf16 = nullptr,
    const float2* __restrict__ inv_rope_tab = nullptr
) {
    const int bid = static_cast<int>(blockIdx.x);
    const int nblk = static_cast<int>(gridDim.x);
    const int m0 = (Q_PER_CTA == 0)
        ? static_cast<int>((static_cast<int64_t>(bid) * M_sp) / nblk)
        : (bid * Q_PER_CTA);
    const int m_end = (Q_PER_CTA == 0)
        ? static_cast<int>((static_cast<int64_t>(bid + 1) * M_sp) / nblk)
        : min(M_sp, m0 + Q_PER_CTA);
    if (m0 >= m_end) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hg   = wid >> 1, sw   = wid & 1, h_base = hg * 16;
    const uint64_t ef = cq_evict_first_pol();

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint4*    smKV0    = reinterpret_cast<uint4*>(dyn_smem);             // 32,768 B
    uint4*    smKV1    = reinterpret_cast<uint4*>(dyn_smem + 32768);     // 32,768 B
    uint4*    smQ_hi   = reinterpret_cast<uint4*>(dyn_smem + 65536);     // 32,768 B
    float*    smRed    = reinterpret_cast<float*>(dyn_smem + 98304);     //    512 B
    uint32_t* smP2     = reinterpret_cast<uint32_t*>(dyn_smem + 98816);  //  2,048 B (4 x 512 B per HG)
    uint32_t* sm_wmask = reinterpret_cast<uint32_t*>(dyn_smem + 100864); //     64 B

    constexpr float kLog2E = 1.44269504088896340736f;
    const float scale_log2e = softmax_scale * kLog2E;
    const float sink0 = cq_load_dense_elem(attn_sink, sink_dtype, h_base + g) * kLog2E;
    const float sink1 = cq_load_dense_elem(attn_sink, sink_dtype, h_base + g + 8) * kLog2E;

    const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = (lane >> 4);
    const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_r1 = 16 + k_ld_r0;
    const int k_ld_swz0 = k_ld_r0 & 7;
    const int k_ld_c1 = (lane >> 3) & 1;
    const int v_ld_row0 = (lane & 15), v_ld_swz = v_ld_row0 & 7, v_ld_c1 = (lane >> 4);
    const int d_warp_c = sw * 32;
    float* r0p = &smRed[(h_base + g) * 2];
    float* r1p = &smRed[(h_base + g + 8) * 2];

    #pragma unroll 1
    for (int m = m0; m < m_end; ++m) {
        if (m > m0) __syncthreads();

        const uint4* q_src = reinterpret_cast<const uint4*>(Q_sp + static_cast<size_t>(m) * kCqsp64OFlatAllDim);
        #pragma unroll
        for (int u = tid; u < 2048; u += 256) {
            const int r = u >> 5, c = u & 31, swz = r & 7;
            cq_cp_async_16b_pol(&smKV0[r * 32 + (c ^ swz)], q_src + r * 64 + c, ef);
            cq_cp_async_16b_pol(&smQ_hi[r * 32 + (c ^ swz)], q_src + r * 64 + 32 + c, ef);
        }
        cq_cp_async_commit();
        if constexpr (FAST_START) {
            const int next = (Q_PER_CTA == 0 || m + 1 < m_end) ? m + 1 : m0 + kCqsp64AttnSms * Q_PER_CTA;
            if (tid == 255 && next < (Q_PER_CTA == 0 ? m_end : M_sp)) {
                cq_prefetch_l2_bulk(q_src + static_cast<size_t>(next - m) * 4096, 65536u);
            }
        }

        float row_m0 = sink0, row_m1 = sink1;
        float row_la0 = (sw == 0) ? 1.0f : 0.0f, row_lb0 = 0.0f;
        float row_la1 = (sw == 0) ? 1.0f : 0.0f, row_lb1 = 0.0f;

        const int slot = slot_ids_sp[m], pos = positions_sp[m];
        CqRopeQ rope;                                // while Q is in flight; this head group's copy of the table
        if constexpr (ROPE_Q) {
            rope = cq_rope_q_load(inv_rope_tab, O_fp8_out, static_cast<size_t>(m),
                                  static_cast<size_t>(m) * kCqsp64HeadsAll + h_base, tid);
        }
        const InlineWindow window(pos);
        const int win_len = window.count;
        const int tk = (ratio > 0 && src_idx >= 0 && comp_kv_fp4_pool != nullptr && comp_topk_phys_sp != nullptr)
            ? comp_topk_n_sp[m] : 0;
        const size_t ring_layer_base = (static_cast<size_t>(slot) * num_layers + layer_id) * ds41::kSwaWindow;
        const int32_t* idx_row = (tk > 0) ? (comp_topk_phys_sp + static_cast<size_t>(m) * ds41::kIndexTopK) : nullptr;
        const int n_swa_tiles = (win_len + 31) >> 5;
        const int n_csa_tiles = (tk + 31) >> 5;
        const int n_tot_tiles = n_swa_tiles + n_csa_tiles;

        int32_t lane_cidx = -1;
        if (tk > 0 && lane < 4) {
            const int ki = wid * 4 + lane;
            if (ki < tk) lane_cidx = cq_ld_i32_pol(idx_row + ki, ef);
        }

        if constexpr (!FAST_START) {
            cq_cp_async_wait0();
            __syncthreads();
            if constexpr (ROPE_Q) cq_rope_q_apply<32>(smQ_hi, rope, tid);   // first read after the barrier below
        }
        uint32_t q0[8], q1[8], q2[8], q3[8];
        if constexpr (!FAST_START) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int dc = k * 4 + sw * 2;
                cq_ldmatrix_x4(q0[k], q1[k], q2[k], q3[k], &smKV0[q_ld_row * 32 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            }
            __syncthreads();
        }

        float o0[32], o1[32], o2[32], o3[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

        auto load_swa_to_buf = [&](uint4* dst_kv, int w0, int cnt) {
            const int base_bm = window.batch_row(w0 + wid * 4, inline_win_p0);
            if (!swa_bf16 && wid * 4 + 3 < cnt && base_bm >= 0) {
                const uint8_t* kp0 = kv_win_mxfp8 + static_cast<size_t>(base_bm + 0) * kKvWinMxfp8RowBytes;
                const uint8_t* kp1 = kv_win_mxfp8 + static_cast<size_t>(base_bm + 1) * kKvWinMxfp8RowBytes;
                const uint8_t* kp2 = kv_win_mxfp8 + static_cast<size_t>(base_bm + 2) * kKvWinMxfp8RowBytes;
                const uint8_t* kp3 = kv_win_mxfp8 + static_cast<size_t>(base_bm + 3) * kKvWinMxfp8RowBytes;
                uint4 b0 = __ldg(reinterpret_cast<const uint4*>(kp0) + lane); uint8_t s0 = __ldg(kp0 + 512 + (lane >> 1));
                uint4 b1 = __ldg(reinterpret_cast<const uint4*>(kp1) + lane); uint8_t s1 = __ldg(kp1 + 512 + (lane >> 1));
                uint4 b2 = __ldg(reinterpret_cast<const uint4*>(kp2) + lane); uint8_t s2 = __ldg(kp2 + 512 + (lane >> 1));
                uint4 b3 = __ldg(reinterpret_cast<const uint4*>(kp3) + lane); uint8_t s3 = __ldg(kp3 + 512 + (lane >> 1));
                cq_dequant_mxfp8_528b_to_bf16_smem(dst_kv, wid * 4 + 0, lane, b0, s0);
                cq_dequant_mxfp8_528b_to_bf16_smem(dst_kv, wid * 4 + 1, lane, b1, s1);
                cq_dequant_mxfp8_528b_to_bf16_smem(dst_kv, wid * 4 + 2, lane, b2, s2);
                cq_dequant_mxfp8_528b_to_bf16_smem(dst_kv, wid * 4 + 3, lane, b3, s3);
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int kr = wid * 4 + r;
                    if (kr < cnt) {
                        const int bm = base_bm + r;
                        if (bm >= 0 && !swa_bf16) {
                            const uint8_t* kp = kv_win_mxfp8 + static_cast<size_t>(bm) * kKvWinMxfp8RowBytes;
                            cq_dequant_mxfp8_528b_to_bf16_smem(dst_kv, kr, lane, __ldg(reinterpret_cast<const uint4*>(kp) + lane), __ldg(kp + 512 + (lane >> 1)));
                        } else {
                            const auto* row = bm >= 0 ? swa_bf16 + size_t(bm) * kHeadDim
                                : win_ring + (ring_layer_base + window.ring_row(w0 + kr)) * kHeadDim;
                            const uint4* kp4 = reinterpret_cast<const uint4*>(row);
                            const int swz = kr & 7;
                            dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = __ldg(kp4 + lane * 2 + 0);
                            dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = __ldg(kp4 + lane * 2 + 1);
                        }
                    } else {
                        const int swz = kr & 7;
                        dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                        dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        };

        uint2 raw0 = make_uint2(0u, 0u), raw1 = make_uint2(0u, 0u), raw2 = make_uint2(0u, 0u), raw3 = make_uint2(0u, 0u);
        uint8_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u;
        uint32_t wmask_cur = 0u;

        auto pf_csa_from_lane = [&](int next_t0_after) {
            uint32_t nm = 0u;
            const int32_t r0 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 0);
            const int32_t r1 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 1);
            const int32_t r2 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 2);
            const int32_t r3 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 3);
            if (r0 >= 0) { const uint8_t* p = comp_kv_fp4_pool + static_cast<size_t>(r0) * ds41::kKvEntryBytes; raw0 = __ldg(reinterpret_cast<const uint2*>(p) + lane); sc0 = __ldg(p + 256 + lane); nm |= 1u; }
            if (r1 >= 0) { const uint8_t* p = comp_kv_fp4_pool + static_cast<size_t>(r1) * ds41::kKvEntryBytes; raw1 = __ldg(reinterpret_cast<const uint2*>(p) + lane); sc1 = __ldg(p + 256 + lane); nm |= 2u; }
            if (r2 >= 0) { const uint8_t* p = comp_kv_fp4_pool + static_cast<size_t>(r2) * ds41::kKvEntryBytes; raw2 = __ldg(reinterpret_cast<const uint2*>(p) + lane); sc2 = __ldg(p + 256 + lane); nm |= 4u; }
            if (r3 >= 0) { const uint8_t* p = comp_kv_fp4_pool + static_cast<size_t>(r3) * ds41::kKvEntryBytes; raw3 = __ldg(reinterpret_cast<const uint2*>(p) + lane); sc3 = __ldg(p + 256 + lane); nm |= 8u; }
            wmask_cur = nm;
            lane_cidx = -1;
            if (next_t0_after < tk && lane < 4) {
                const int ki = next_t0_after + wid * 4 + lane;
                if (ki < tk) lane_cidx = cq_ld_i32_pol(idx_row + ki, ef);
            }
        };

        if (n_swa_tiles > 0) {
            load_swa_to_buf(FAST_START ? smKV1 : smKV0, 0, min(32, win_len));
        } else if (n_csa_tiles > 0) {
            pf_csa_from_lane(32);
            if (lane == 0) sm_wmask[FAST_START ? 8 + wid : wid] = wmask_cur;
            cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(FAST_START ? smKV1 : smKV0, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
            cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(FAST_START ? smKV1 : smKV0, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
            cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(FAST_START ? smKV1 : smKV0, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
            cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(FAST_START ? smKV1 : smKV0, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
        }
        if constexpr (!FAST_START) {
            __syncthreads();
        } else {
            cq_cp_async_wait0();
            __syncthreads(); // publishes Q, tile 0 and its row mask
            if constexpr (ROPE_Q) cq_rope_q_apply<32>(smQ_hi, rope, tid);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int dc = k * 4 + sw * 2;
                cq_ldmatrix_x4(q0[k], q1[k], q2[k], q3[k], &smKV0[q_ld_row * 32 + ((dc + q_ld_c1) ^ q_ld_swz)]);
            }
            if constexpr (ROPE_Q) {
                __syncthreads(); // publishes rotated smQ_hi across all head groups and releases smKV0
            } else {
                // smKV0 now becomes the exchange and next-tile buffer. A head group writes only its own
                // 8 KiB of it, which hold the Q_lo rows that its own two warps have just read.
                cq_bar_sync_hg4_64(hg);
            }
        }

        #pragma unroll 1
        for (int ti = 0; ti < n_tot_tiles; ++ti) {
            const int cur_st = FAST_START ? (ti + 1) & 1 : ti & 1;
            const int nxt_st = cur_st ^ 1;
            uint4* smKV_cur = cur_st ? smKV1 : smKV0;
            uint4* smKV_nxt = nxt_st ? smKV1 : smKV0;

            const bool is_swa = (ti < n_swa_tiles);
            const int tile_cnt = is_swa ? min(32, win_len - (ti << 5)) : min(32, tk - ((ti - n_swa_tiles) << 5));
            const uint32_t* wm_cur_ptr = sm_wmask + cur_st * 8;
            const uint32_t m16 = is_swa ? 0xFFFFu : (
                (wm_cur_ptr[sw * 4 + 0] & 0xFu) | ((wm_cur_ptr[sw * 4 + 1] & 0xFu) << 4) |
                ((wm_cur_ptr[sw * 4 + 2] & 0xFu) << 8) | ((wm_cur_ptr[sw * 4 + 3] & 0xFu) << 12));

            const bool has_next = (ti + 1 < n_tot_tiles);
            const bool next_is_swa = (ti + 1 < n_swa_tiles);

            if (has_next && !next_is_swa) {
                const int next_csa_t0 = (ti + 1 - n_swa_tiles) << 5;
                pf_csa_from_lane(next_csa_t0 + 32);
                if (lane == 0) sm_wmask[nxt_st * 8 + wid] = wmask_cur;
            }

            float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
            float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
            float sc_0 = 0.0f, sc_1 = 0.0f, sc_2 = 0.0f, sc_3 = 0.0f;
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            {
                uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
                cq_ldmatrix_x4(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int dck = k * 4 + sw * 2;
                    cq_ldmatrix_x4(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, q0[k], q1[k], q2[k], q3[k], b0, b1);
                    cq_mma_m16n8k16_bf16(sb0, sb1, sb2, sb3, q0[k], q1[k], q2[k], q3[k], b2, b3);
                    cq_ldmatrix_x4(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma_m16n8k16_bf16(sc_0, sc_1, sc_2, sc_3, q0[k], q1[k], q2[k], q3[k], b4, b5);
                    cq_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, q0[k], q1[k], q2[k], q3[k], b6, b7);
                }
                uint32_t a0, a1, a2, a3;
                cq_ldmatrix_x4(a0, a1, a2, a3, &smQ_hi[q_ld_row * 32 + ((sw * 2 + q_ld_c1) ^ q_ld_swz)]);
                #pragma unroll
                for (int k = 0; k < 7; ++k) {
                    const int dc_hi = k * 4 + sw * 2;
                    const int dck = 32 + dc_hi;
                    cq_ldmatrix_x4(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                    cq_mma_m16n8k16_bf16(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                    cq_ldmatrix_x4(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
                    cq_mma_m16n8k16_bf16(sc_0, sc_1, sc_2, sc_3, a0, a1, a2, a3, b4, b5);
                    cq_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
                    cq_ldmatrix_x4(a0, a1, a2, a3, &smQ_hi[q_ld_row * 32 + ((dc_hi + 4 + q_ld_c1) ^ q_ld_swz)]);
                }
                cq_ldmatrix_x4(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((60 + sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
                cq_mma_m16n8k16_bf16(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
                cq_mma_m16n8k16_bf16(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
                cq_mma_m16n8k16_bf16(sc_0, sc_1, sc_2, sc_3, a0, a1, a2, a3, b4, b5);
                cq_mma_m16n8k16_bf16(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
            }

            float4* hg_ex = reinterpret_cast<float4*>(smKV_nxt) + hg * 512;
            float4* ex_my   = hg_ex + sw * 64;
            float4* ex_peer = hg_ex + (1 - sw) * 64;
            if (sw == 0) { ex_my[lane] = make_float4(sc_0, sc_1, sc_2, sc_3); ex_my[32 + lane] = make_float4(sd0, sd1, sd2, sd3); }
            else         { ex_my[lane] = make_float4(sa0, sa1, sa2, sa3);     ex_my[32 + lane] = make_float4(sb0, sb1, sb2, sb3); }
            cq_bar_sync_hg4_64(hg);
            const float4 p0 = ex_peer[lane], p1 = ex_peer[32 + lane];
            if (sw == 0) { sa0 += p0.x; sa1 += p0.y; sa2 += p0.z; sa3 += p0.w; sb0 += p1.x; sb1 += p1.y; sb2 += p1.z; sb3 += p1.w; }
            else         { sa0 = p0.x + sc_0; sa1 = p0.y + sc_1; sa2 = p0.z + sc_2; sa3 = p0.w + sc_3; sb0 = p1.x + sd0; sb1 = p1.y + sd1; sb2 = p1.z + sd2; sb3 = p1.w + sd3; }

            const int kc_a0 = sw * 16 + t * 2, kc_a1 = kc_a0 + 1, kc_b0 = sw * 16 + 8 + t * 2, kc_b1 = kc_b0 + 1;
            const bool va0 = (kc_a0 < tile_cnt) && (((m16 >> (t * 2 + 0)) & 1u) != 0u);
            const bool va1 = (kc_a1 < tile_cnt) && (((m16 >> (t * 2 + 1)) & 1u) != 0u);
            const bool vb0 = (kc_b0 < tile_cnt) && (((m16 >> (8 + t * 2 + 0)) & 1u) != 0u);
            const bool vb1 = (kc_b1 < tile_cnt) && (((m16 >> (8 + t * 2 + 1)) & 1u) != 0u);

            const float la00 = va0 ? (sa0 * scale_log2e) : -CUDART_INF_F;
            const float la01 = va1 ? (sa1 * scale_log2e) : -CUDART_INF_F;
            const float la10 = va0 ? (sa2 * scale_log2e) : -CUDART_INF_F;
            const float la11 = va1 ? (sa3 * scale_log2e) : -CUDART_INF_F;
            const float lb00 = vb0 ? (sb0 * scale_log2e) : -CUDART_INF_F;
            const float lb01 = vb1 ? (sb1 * scale_log2e) : -CUDART_INF_F;
            const float lb10 = vb0 ? (sb2 * scale_log2e) : -CUDART_INF_F;
            const float lb11 = vb1 ? (sb3 * scale_log2e) : -CUDART_INF_F;

            float m0_w = fmaxf(fmaxf(la00, la01), fmaxf(lb00, lb01));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 1));
            m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 2));
            float m1_w = fmaxf(fmaxf(la10, la11), fmaxf(lb10, lb11));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 1));
            m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 2));
            if (t == 0) { r0p[sw] = m0_w; r1p[sw] = m1_w; }
            cq_bar_sync_hg4_64(hg);

            const float m_new0 = fmaxf(row_m0, fmaxf(r0p[0], r0p[1]));
            const float m_new1 = fmaxf(row_m1, fmaxf(r1p[0], r1p[1]));
            const float al0 = (row_m0 == -CUDART_INF_F || m_new0 == -CUDART_INF_F) ? 0.0f : cq_fast_exp2f(row_m0 - m_new0);
            const float al1 = (row_m1 == -CUDART_INF_F || m_new1 == -CUDART_INF_F) ? 0.0f : cq_fast_exp2f(row_m1 - m_new1);
            const bool rs0 = __any_sync(0xFFFFFFFFu, m_new0 != row_m0), rs1 = __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
            row_m0 = m_new0; row_m1 = m_new1;

            const float pa0f = va0 ? cq_fast_exp2f(la00 - m_new0) : 0.0f;
            const float pa1f = va1 ? cq_fast_exp2f(la01 - m_new0) : 0.0f;
            const float pa2f = va0 ? cq_fast_exp2f(la10 - m_new1) : 0.0f;
            const float pa3f = va1 ? cq_fast_exp2f(la11 - m_new1) : 0.0f;
            const float pb0f = vb0 ? cq_fast_exp2f(lb00 - m_new0) : 0.0f;
            const float pb1f = vb1 ? cq_fast_exp2f(lb01 - m_new0) : 0.0f;
            const float pb2f = vb0 ? cq_fast_exp2f(lb10 - m_new1) : 0.0f;
            const float pb3f = vb1 ? cq_fast_exp2f(lb11 - m_new1) : 0.0f;

            float lsa0 = pa0f + pa1f; lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 1); lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 2);
            float lsb0 = pb0f + pb1f; lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 1); lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 2);
            float lsa1 = pa2f + pa3f; lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 1); lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 2);
            float lsb1 = pb2f + pb3f; lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 1); lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 2);
            row_la0 = fmaf(row_la0, al0, lsa0); row_lb0 = fmaf(row_lb0, al0, lsb0);
            row_la1 = fmaf(row_la1, al1, lsa1); row_lb1 = fmaf(row_lb1, al1, lsb1);

            const uint32_t mp0 = cq_pack_bf16x2_u32(pa0f, pa1f), mp1 = cq_pack_bf16x2_u32(pa2f, pa3f);
            const uint32_t mp2 = cq_pack_bf16x2_u32(pb0f, pb1f), mp3 = cq_pack_bf16x2_u32(pb2f, pb3f);

            if (sw == 0) {
                smP2[(h_base + g) * 8 + 0 + t] = mp0; smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t] = mp2; smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }
            if (rs0) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o0[j] *= al0; o1[j] *= al0; }
            }
            if (rs1) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) { o2[j] *= al1; o3[j] *= al1; }
            }
            cq_bar_sync_hg4_64(hg);

            uint32_t pa0, pa1, pa2, pa3;
            if (sw == 0) { pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3; }
            else {
                cq_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
                // All lanes must finish reading P[0..15] before reusing its
                // shared storage for P[16..31] with different lane indices.
                __syncwarp();
                smP2[(h_base + g) * 8 + 0 + t] = mp0; smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
                smP2[(h_base + g) * 8 + 4 + t] = mp2; smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
            }

            {
                uint32_t bl0, bl1, br0, br1;
                cq_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    uint32_t nbl0, nbl1, nbr0, nbr1;
                    cq_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                    if constexpr (INTERLEAVE_MODE == 1) {
                        if (has_next && !next_is_swa) {
                            if (j2 == 3)  cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
                            if (j2 == 11) cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
                        }
                    }
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma_m16n8k16_bf16(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma_m16n8k16_bf16(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }
            cq_bar_sync_hg4_64(hg);

            if (sw == 1) { pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3; }
            else cq_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);

            {
                uint32_t bl0, bl1, br0, br1;
                cq_ldmatrix_x4_trans(bl0, bl1, br0, br1, &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
                #pragma unroll
                for (int j2 = 0; j2 < 15; ++j2) {
                    uint32_t nbl0, nbl1, nbr0, nbr1;
                    cq_ldmatrix_x4_trans(nbl0, nbl1, nbr0, nbr1, &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
                    cq_mma_m16n8k16_bf16(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
                    if constexpr (INTERLEAVE_MODE == 1) {
                        if (has_next && !next_is_swa) {
                            if (j2 == 3)  cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
                            if (j2 == 11) cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
                        }
                    }
                    bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
                }
                cq_mma_m16n8k16_bf16(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
                cq_mma_m16n8k16_bf16(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
            }

            if (has_next) {
                if (next_is_swa) {
                    const int nw0 = (ti + 1) << 5;
                    load_swa_to_buf(smKV_nxt, nw0, min(32, win_len - nw0));
                } else if constexpr (INTERLEAVE_MODE == 0) {
                    cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
                    cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
                    cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
                    cq_deq_csa_row_halfregq<(Q_PER_CTA != 0)>(smKV_nxt, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
                }
                __syncthreads();
            }
        }

        // Exact 0-ULP Epilogue: per-HG smOut_fp8 in free smKV_nxt, per-HG smOut_sc in smP2[h_base * 8] (512 B/HG)!
        cq_bar_sync_hg4_64(hg);
        if (t == 0) { r0p[sw] = row_la0 + row_lb0; r1p[sw] = row_la1 + row_lb1; }
        cq_bar_sync_hg4_64(hg);
        const float inv0 = 1.0f / fmaxf(r0p[0] + r0p[1], 1e-20f);
        const float inv1 = 1.0f / fmaxf(r1p[0] + r1p[1], 1e-20f);

        uint8_t* smOut_fp8 = reinterpret_cast<uint8_t*>((((FAST_START ? n_tot_tiles + 1 : n_tot_tiles) & 1) ? smKV1 : smKV0));
        uint8_t* smOut_sc_hg = reinterpret_cast<uint8_t*>(&smP2[h_base * 8]);
        const int d_warp_base = sw * 256;
        const size_t h_row_base = static_cast<size_t>(m) * 64u;
        const size_t h_r0 = h_row_base + static_cast<size_t>(h_base + g);
        const size_t h_r1 = h_row_base + static_cast<size_t>(h_base + g + 8);
        const float2* rope_sc = cq_inv_rope_row_ptr(inv_rope_tab, O_fp8_out, static_cast<size_t>(m), h_row_base + h_base);
        #pragma unroll
        for (int bh = 0; bh < 8; ++bh) {
            __nv_bfloat162 bf0[4], bf1[4];
#if DS41_HAS_PTX92_DEQUANT
            // Keep SWA-128 HalfRegP48 (Q_PER_CTA == 0) on the exact stock epilogue & scalar UE8M0 path.
            constexpr bool kUsePtx92Epi = (Q_PER_CTA != 0);
#else
            constexpr bool kUsePtx92Epi = false;
#endif
            if constexpr (kUsePtx92Epi) {
#if DS41_HAS_PTX92_DEQUANT
                __nv_bfloat162 amax0_b2 = __float2bfloat162_rn(0.0f);
                __nv_bfloat162 amax1_b2 = __float2bfloat162_rn(0.0f);
                const bool do_rope = inv_rope && (sw == 1) && (bh >= 6);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = bh * 4 + k;
                    float x0 = o0[j] * inv0, x1 = o1[j] * inv0, y0 = o2[j] * inv1, y1 = o3[j] * inv1;
                    if (do_rope) {
                        ds41::prim::inv_rope_pair(rope_sc[(j - 24) * 4 + t], x0, x1, y0, y1);
                    }
                    bf0[k] = __floats2bfloat162_rn(x0, x1);
                    bf1[k] = __floats2bfloat162_rn(y0, y1);
                    amax0_b2 = __hmax2(amax0_b2, __habs2(bf0[k]));
                    amax1_b2 = __hmax2(amax1_b2, __habs2(bf1[k]));
                }
                if constexpr (WRITE_O_BF16) {
                    if (O_sp != nullptr) {
                        __nv_bfloat16* o_r0 = O_sp + h_r0 * ds41::kHeadDim + d_warp_base;
                        __nv_bfloat16* o_r1 = O_sp + h_r1 * ds41::kHeadDim + d_warp_base;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int c0 = (bh * 4 + k) * 8 + t * 2;
                            o_r0[c0]     = __low2bfloat16(bf0[k]);
                            o_r0[c0 + 1] = __high2bfloat16(bf0[k]);
                            o_r1[c0]     = __low2bfloat16(bf1[k]);
                            o_r1[c0 + 1] = __high2bfloat16(bf1[k]);
                        }
                    }
                }
                const float2 a0_f2 = __bfloat1622float2(amax0_b2);
                const float2 a1_f2 = __bfloat1622float2(amax1_b2);
                float amax0 = fmaxf(a0_f2.x, a0_f2.y);
                float amax1 = fmaxf(a1_f2.x, a1_f2.y);
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint16_t sf01 = ds41::prim::ue8m0x2_from_amax_fp8(amax0, amax1);
                const uint8_t s0 = static_cast<uint8_t>(sf01 & 0xFFu);
                const uint8_t s1 = static_cast<uint8_t>(sf01 >> 8);
                const uint32_t ie0 = (s0 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s0));
                const uint32_t ie1 = (s1 >= 254u) ? 1u : (254u - static_cast<uint32_t>(s1));
                const uint32_t inv_bf2_0 = (ie0 << 7) | (ie0 << 23);
                const uint32_t inv_bf2_1 = (ie1 << 7) | (ie1 << 23);
                constexpr uint32_t kMaxE4m3Bf2 = 0x43E043E0u; // {+448.0bf16, +448.0bf16}
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    const uint32_t b0_u32 = ds41::prim::bf16x2_to_u32(bf0[k]);
                    const uint32_t b1_u32 = ds41::prim::bf16x2_to_u32(bf1[k]);
                    uint16_t p0, p1;
                    asm(
                        "{\n\t"
                        ".reg .b32 y0, y1;\n\t"
                        "mul.rn.bf16x2 y0, %2, %3;\n\t"
                        "mul.rn.bf16x2 y1, %4, %5;\n\t"
                        "min.bf16x2 y0, y0, %6;\n\t"
                        "min.bf16x2 y1, y1, %6;\n\t"
                        "cvt.rn.satfinite.e4m3x2.bf16x2 %0, y0;\n\t"
                        "cvt.rn.satfinite.e4m3x2.bf16x2 %1, y1;\n\t"
                        "}"
                        : "=h"(p0), "=h"(p1)
                        : "r"(b0_u32), "r"(inv_bf2_0), "r"(b1_u32), "r"(inv_bf2_1), "r"(kMaxE4m3Bf2)
                    );
                    std::memcpy(smOut_fp8 + (h_base + g) * 512 + d_warp_base + c0, &p0, sizeof(p0));
                    std::memcpy(smOut_fp8 + (h_base + g + 8) * 512 + d_warp_base + c0, &p1, sizeof(p1));
                }
                if (t == 0) { smOut_sc_hg[g * 16 + sw * 8 + bh] = s0; smOut_sc_hg[(g + 8) * 16 + sw * 8 + bh] = s1; }
#endif
            } else {
                float2 f0[4], f1[4];
                float amax0 = 0.0f, amax1 = 0.0f;
                const bool do_rope = inv_rope && (sw == 1) && (bh >= 6);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = bh * 4 + k;
                    float x0 = o0[j] * inv0, x1 = o1[j] * inv0, y0 = o2[j] * inv1, y1 = o3[j] * inv1;
                    if (do_rope) {
                        ds41::prim::inv_rope_pair(rope_sc[(j - 24) * 4 + t], x0, x1, y0, y1);
                    }
                    bf0[k] = __floats2bfloat162_rn(x0, x1);
                    bf1[k] = __floats2bfloat162_rn(y0, y1);
                    f0[k] = __bfloat1622float2(bf0[k]);
                    f1[k] = __bfloat1622float2(bf1[k]);
                    amax0 = fmaxf(amax0, fmaxf(fabsf(f0[k].x), fabsf(f0[k].y)));
                    amax1 = fmaxf(amax1, fmaxf(fabsf(f1[k].x), fabsf(f1[k].y)));
                }
                if constexpr (WRITE_O_BF16) {
                    if (O_sp != nullptr) {
                        __nv_bfloat16* o_r0 = O_sp + h_r0 * ds41::kHeadDim + d_warp_base;
                        __nv_bfloat16* o_r1 = O_sp + h_r1 * ds41::kHeadDim + d_warp_base;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int c0 = (bh * 4 + k) * 8 + t * 2;
                            *reinterpret_cast<__nv_bfloat162*>(o_r0 + c0) = bf0[k];
                            *reinterpret_cast<__nv_bfloat162*>(o_r1 + c0) = bf1[k];
                        }
                    }
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint8_t s0 = ds41::prim::ue8m0_from_amax_fp8_stock(amax0);
                const uint8_t s1 = ds41::prim::ue8m0_from_amax_fp8_stock(amax1);
                const float is0 = cq_ue8m0_to_inv_float(s0), is1 = cq_ue8m0_to_inv_float(s1);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = (bh * 4 + k) * 8 + t * 2;
                    *reinterpret_cast<uint16_t*>(smOut_fp8 + (h_base + g) * 512 + d_warp_base + c0) =
                        static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].x * is0)))) |
                        (static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f0[k].y * is0)))) << 8);
                    *reinterpret_cast<uint16_t*>(smOut_fp8 + (h_base + g + 8) * 512 + d_warp_base + c0) =
                        static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].x * is1)))) |
                        (static_cast<uint16_t>(cq_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f1[k].y * is1)))) << 8);
                }
                if (t == 0) { smOut_sc_hg[g * 16 + sw * 8 + bh] = s0; smOut_sc_hg[(g + 8) * 16 + sw * 8 + bh] = s1; }
            }
        }
        cq_bar_sync_hg4_64(hg);
        const int hg_tid = sw * 32 + lane;
        uint4* dst_fp8 = reinterpret_cast<uint4*>(O_fp8_out + (h_row_base + h_base) * 512);
        const uint4* src_fp8 = reinterpret_cast<const uint4*>(smOut_fp8 + h_base * 512);
        #pragma unroll
        for (int u = hg_tid; u < 512; u += 64) cq_st_u4_pol(dst_fp8 + u, src_fp8[u], ef);
        if (hg_tid < 16) {
            cq_st_u4_pol(reinterpret_cast<uint4*>(O_sc_out + (h_row_base + h_base) * 16) + hg_tid,
                         reinterpret_cast<const uint4*>(smOut_sc_hg)[hg_tid], ef);
        }
    }
}

// ============================================================================
// 7c. Generalized Local-Pair 2:1 356B Kernels for Arbitrary M &
//     Odd M_sp_stride (0-ULP Bit-Exact!)
// ============================================================================

// Step 1 (Any-M): Local 2:1 softmax pooling starting at `row_off` (0 or 1).
static __global__ void rt_prefill_csa2_local_pool_2to1_off_kernel(
    const float* __restrict__ ckv_sp,
    const float* __restrict__ csc_sp,
    __nv_bfloat16* __restrict__ lat_pairs,
    int row_off, int pairs_local, int wg_rows
) {
    const int p = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= pairs_local || d >= ds41::kHeadDim) return;
    const size_t e_idx = static_cast<size_t>(row_off + 2 * p);
    const size_t o_idx = static_cast<size_t>(row_off + 2 * p + 1);
    const int sc_d = (wg_rows == 1) ? 0 : d;
    const float v0 = ckv_sp[e_idx * ds41::kHeadDim + d];
    const float v1 = ckv_sp[o_idx * ds41::kHeadDim + d];
    const float s0 = csc_sp[e_idx * wg_rows + sc_d];
    const float s1 = csc_sp[o_idx * wg_rows + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    lat_pairs[static_cast<size_t>(p) * ds41::kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
}

// Pack 1 raw FP32 (ckv[512], cscore[wg_rows]) row into a staging buffer (16B aligned).
static __global__ void rt_prefill_csa2_pack_raw_row_kernel(
    const float* __restrict__ ckv_sp,
    const float* __restrict__ csc_sp,
    float* __restrict__ dst_raw_row,
    int local_row, int wg_rows
) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (local_row < 0) {
        if (d < ds41::kHeadDim + wg_rows) dst_raw_row[d] = 0.0f;
        return;
    }
    if (d < ds41::kHeadDim) {
        dst_raw_row[d] = ckv_sp[static_cast<size_t>(local_row) * ds41::kHeadDim + d];
    } else if (d < ds41::kHeadDim + wg_rows) {
        dst_raw_row[d] = csc_sp[static_cast<size_t>(local_row) * wg_rows + (d - ds41::kHeadDim)];
    }
}

// Step 3a (Any-M): Scatter one rank's complete local pairs from `pack_all + r * q_bytes`
// into paged pools at `c_start + g_pair0_r + lp` (identical math to scatter_356b_to_pools!).
static __global__ void rt_prefill_csa2_scatter_356b_any_m_kernel(
    const uint8_t* __restrict__ pack_all,
    const int32_t* __restrict__ page_tables,
    __nv_bfloat16* __restrict__ comp_kv_pool,
    uint8_t* __restrict__ comp_kv_fp4_pool,
    __nv_bfloat16* __restrict__ idx_k_pool,
    ds41::longctx::PackedIndexPage* __restrict__ idx_k_packed,
    int slot, int src_idx, int c_start, int max_pages_per_slot,
    size_t q_bytes,
    int pairs_r0, int pairs_r1, int pairs_r2, int pairs_r3,
    int g0_r0, int g0_r1, int g0_r2, int g0_r3
) {
    const int p_lin = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane  = static_cast<int>(threadIdx.x) & 31;

    int r = 0, lp = 0, g_pair = 0;
    const int c0 = pairs_r0;
    const int c1 = c0 + pairs_r1;
    const int c2 = c1 + pairs_r2;
    const int c3 = c2 + pairs_r3;
    if (p_lin >= c3) return;
    if (p_lin < c0)      { r = 0; lp = p_lin;      g_pair = g0_r0 + lp; }
    else if (p_lin < c1) { r = 1; lp = p_lin - c0; g_pair = g0_r1 + lp; }
    else if (p_lin < c2) { r = 2; lp = p_lin - c1; g_pair = g0_r2 + lp; }
    else                 { r = 3; lp = p_lin - c2; g_pair = g0_r3 + lp; }

    const int c_idx    = c_start + g_pair;
    const int page_i   = c_idx / kCqsp64KvPageTokens;
    const int page_off = c_idx - page_i * kCqsp64KvPageTokens;
    const int phys_page = page_tables[(slot * ds41::kNumKvSources + src_idx) * max_pages_per_slot + page_i];
    if (phys_page < 0) return;

    const uint8_t* src = pack_all + static_cast<size_t>(r) * q_bytes + static_cast<size_t>(lp) * kCompKvPairWireBytes;

    const uint8_t sc_u8 = __ldg(src + 256 + lane);
    const float sc = cq_fp8_e4m3_to_float(sc_u8);
    uint8_t pk8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pk8[i] = __ldg(src + lane * 8 + i);

    if (comp_kv_fp4_pool != nullptr) {
        uint8_t* fp4_dst = comp_kv_fp4_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kKvEntryBytes;
        #pragma unroll
        for (int i = 0; i < 8; ++i) fp4_dst[lane * 8 + i] = pk8[i];
        fp4_dst[256 + lane] = sc_u8;
    }
    if (comp_kv_pool != nullptr) {
        __nv_bfloat16* bf_dst = comp_kv_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kHeadDim + lane * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q0 = cq_decode_fp4_e2m1_nibble(pk8[i] & 0x0Fu);
            const float q1 = cq_decode_fp4_e2m1_nibble(pk8[i] >> 4);
            *reinterpret_cast<__nv_bfloat162*>(bf_dst + 2 * i) = __floats2bfloat162_rn(q0 * sc, q1 * sc);
        }
    }

    const uint8_t* ik_src = src + kCompKvPairFp4Bytes;
    const uint8_t ik_pk0 = __ldg(ik_src + lane * 2 + 0);
    const uint8_t ik_pk1 = __ldg(ik_src + lane * 2 + 1);
    const uint8_t ik_s   = __ldg(ik_src + 64 + (lane >> 3));
    const float ik_sc    = cq_ue8m0_to_float(ik_s);

    if (idx_k_packed != nullptr) {
        idx_k_packed[phys_page].values[page_off][lane * 2 + 0] = ik_pk0;
        idx_k_packed[phys_page].values[page_off][lane * 2 + 1] = ik_pk1;
        if ((lane & 7) == 0) {
            idx_k_packed[phys_page].scales[page_off][lane >> 3] = ik_s;
        }
    }
    if (idx_k_pool != nullptr) {
        __nv_bfloat16* ik_dst = idx_k_pool +
            (static_cast<size_t>(phys_page) * kCqsp64KvPageTokens + page_off) * ds41::kIndexHeadDim + lane * 4;
        *reinterpret_cast<__nv_bfloat162*>(ik_dst + 0) = __floats2bfloat162_rn(
            cq_decode_fp4_e2m1_nibble(ik_pk0 & 0x0Fu) * ik_sc,
            cq_decode_fp4_e2m1_nibble(ik_pk0 >> 4) * ik_sc);
        *reinterpret_cast<__nv_bfloat162*>(ik_dst + 2) = __floats2bfloat162_rn(
            cq_decode_fp4_e2m1_nibble(ik_pk1 & 0x0Fu) * ik_sc,
            cq_decode_fp4_e2m1_nibble(ik_pk1 >> 4) * ik_sc);
    }
}

// Step 3b (Any-M, s_odd == 1): Pool the 2 straddling boundary pairs (R0/R1 and R2/R3)
// from trailer slot 0 into `lat_straddle[2, 512]` BF16!
static __global__ void rt_prefill_csa2_pool_straddle2_kernel(
    const uint8_t* __restrict__ pack_all,
    size_t q_bytes, size_t trailer_off,
    __nv_bfloat16* __restrict__ lat_straddle, // [2, 512]
    int wg_rows
) {
    const int sp = static_cast<int>(blockIdx.y); // 0 => (R0, R1), 1 => (R2, R3)
    const int d  = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp >= 2 || d >= ds41::kHeadDim) return;
    const int r_even = sp * 2;
    const int r_odd  = sp * 2 + 1;
    const float* raw_e = reinterpret_cast<const float*>(pack_all + static_cast<size_t>(r_even) * q_bytes + trailer_off);
    const float* raw_o = reinterpret_cast<const float*>(pack_all + static_cast<size_t>(r_odd) * q_bytes + trailer_off);
    const int sc_d = (wg_rows == 1) ? 0 : d;
    const float v0 = raw_e[d];
    const float v1 = raw_o[d];
    const float s0 = raw_e[ds41::kHeadDim + sc_d];
    const float s1 = raw_o[ds41::kHeadDim + sc_d];
    const float mx = fmaxf(s0, s1);
    const float e0 = expf(s0 - mx);
    const float e1 = expf(s1 - mx);
    const float inv = 1.0f / (e0 + e1);
    lat_straddle[static_cast<size_t>(sp) * ds41::kHeadDim + d] = __float2bfloat16((v0 * e0 + v1 * e1) * inv);
}

// Step 3c (Any-M, m_odd == 1): Save Rank 3's trailing unmatched even token carry into kv_pool!
static __global__ void rt_prefill_csa2_save_trailer_carry_kernel(
    const float* __restrict__ raw_carry_row,
    float* __restrict__ carry_ckv,
    float* __restrict__ carry_cscore,
    int32_t* __restrict__ carry_pos,
    int slot, int src_idx, int wg_rows, int carry_token_pos
) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= ds41::kHeadDim) return;
    const size_t cbase = (static_cast<size_t>(slot) * 3u + static_cast<size_t>(src_idx)) * ds41::kHeadDim;
    carry_ckv[cbase + d] = raw_carry_row[d];
    if (d < wg_rows) {
        carry_cscore[cbase + d] = raw_carry_row[ds41::kHeadDim + d];
    }
    if (d == 0) {
        carry_pos[slot * 3 + src_idx] = carry_token_pos;
    }
}

// ============================================================================
// 8. Clean Host Launchers for Runtime & Tests
// ============================================================================

inline cudaError_t init_cqsp64_kernel_attributes() {
    auto set_smem = [](auto fn, size_t bytes) -> cudaError_t {
        return cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(bytes));
    };
    cudaError_t err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, false, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<2, false, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<4, false, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, true, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<2, true, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<4, true, false>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, false, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<2, false, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<4, false, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, true, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<2, true, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<4, true, true>, kCqsp64FlashSmemBytes);
    if (err != cudaSuccess) return err;
    // HalfRegQ 2-stage kernels
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, false>, kCqsp64HalfRegQSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, true>, kCqsp64HalfRegQSmemBytes);
    if (err != cudaSuccess) return err;
    err = set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, false>, kCqsp64HalfRegQSmemBytes);
    if (err != cudaSuccess) return err;
    return set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, true>, kCqsp64HalfRegQSmemBytes);
}
// The ROPE_Q kernels are loaded only when DS41_PREFILL_DENSE_PERSIST uses them. One row per block in the first
// kernel, as cqsp64_pick_q_per_cta() chooses.
inline cudaError_t init_cqsp64_rope_q_kernel_attributes() {
    cudaError_t err = cudaSuccess;
    const auto set_smem = [&](auto fn, size_t bytes) {
        if (err == cudaSuccess)
            err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    };
    set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, false, false, true>, kCqsp64FlashSmemBytes);
    set_smem(rt_prefill_csa2_flash_attn_cqsp64_kernel<1, false, true, true>, kCqsp64FlashSmemBytes);
    set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, false, false, true>, kCqsp64HalfRegQSmemBytes);
    set_smem(rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, false, false, true>, kCqsp64HalfRegQSmemBytes);
    return err;
}

// DS41_PREFILL_FA_FAST_START: the same two plans on the FAST_START kernels. Nothing here runs, or is
// loaded, while the flag is 0.
struct Cqsp64HalfRegQArgs {
    const __nv_bfloat16* Q_sp;
    const uint8_t* kv_win_mxfp8;
    const __nv_bfloat16* win_ring;
    const uint8_t* comp_kv_fp4_pool;
    const int32_t *comp_topk_phys_sp, *comp_topk_n_sp, *slot_ids_sp, *positions_sp;
    const void* attn_sink;
    uint32_t sink_dtype;
    bool inv_rope;
    __nv_bfloat16* O_sp;
    uint8_t *O_fp8_out, *O_sc_out;
    float softmax_scale;
    int M_sp, layer_id, num_layers, src_idx, ratio, inline_win_p0;
    const __nv_bfloat16* swa_bf16;
    const float2* inv_rope_tab;
};

template <int Q_PER_CTA, bool WRITE_O_BF16, bool ROPE_Q = false>
inline cudaError_t launch_cqsp64_halfregq_fast_start(const Cqsp64HalfRegQArgs& a, cudaStream_t stream) {
    static const cudaError_t attr = cudaFuncSetAttribute(
        rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<Q_PER_CTA, 1, WRITE_O_BF16, true, ROPE_Q>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kCqsp64HalfRegQSmemBytes));
    if (attr != cudaSuccess) return attr;
    const int blocks = Q_PER_CTA == 0 ? std::min(kCqsp64AttnSms, a.M_sp)
                                      : (a.M_sp + Q_PER_CTA - 1) / std::max(1, Q_PER_CTA);
    rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<Q_PER_CTA, 1, WRITE_O_BF16, true, ROPE_Q>
        <<<blocks, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
            a.Q_sp, a.kv_win_mxfp8, a.win_ring, a.comp_kv_fp4_pool, a.comp_topk_phys_sp, a.comp_topk_n_sp,
            a.slot_ids_sp, a.positions_sp, a.attn_sink, a.sink_dtype, a.inv_rope,
            a.O_sp, a.O_fp8_out, a.O_sc_out, a.softmax_scale,
            a.M_sp, a.layer_id, a.num_layers, a.src_idx, a.ratio, a.inline_win_p0, a.swa_bf16, a.inv_rope_tab);
    return cudaGetLastError();
}

inline cudaError_t launch_prefill_csa2_flash_attn_cqsp64(
    const __nv_bfloat16* Q_sp,
    const uint8_t* kv_win_mxfp8,
    const __nv_bfloat16* kv_win_cur,
    const __nv_bfloat16* win_ring,
    const int32_t* batch_win_prev_sp,
    const uint8_t* comp_kv_fp4_pool,
    const int32_t* page_tables,
    const int32_t* comp_topk_sp,
    const int32_t* comp_topk_n_sp,
    const int32_t* slot_ids_sp,
    const int32_t* positions_sp,
    const void* attn_sink,
    uint32_t sink_dtype,
    const float* freqs32,
    __nv_bfloat16* O_sp,
    uint8_t* O_fp8_out,
    uint8_t* O_sc_out,
    float softmax_scale,
    int M_sp, int layer_id, int num_layers, int src_idx, int ratio, int max_pages_per_slot,
    cudaStream_t stream,
    int q_per_cta_override = 0,
    int inline_win_p0 = -1,
    const int32_t* comp_topk_phys_sp = nullptr,
    int qtiled_mode_override = -999,
    const __nv_bfloat16* swa_bf16 = nullptr,
    bool rope_q = false,                             // Q_sp has no forward RoPE yet: apply it here (FP8 output only)
    int fast_start_override = -1,
    const float2* inv_rope_tab = nullptr             // optional prebuilt [M_sp, 32] float2 table (reused across layers)
) {
    if (M_sp <= 0) return cudaSuccess;
    if (rope_q && (freqs32 == nullptr || O_sp != nullptr || q_per_cta_override > 1)) return cudaErrorInvalidValue;
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaError_t err = init_cqsp64_kernel_attributes();
        if (err != cudaSuccess) return err;
        s_attr_set = true;
    }
    if (rope_q) {
        static const cudaError_t s_rope_attr = init_cqsp64_rope_q_kernel_attributes();
        if (s_rope_attr != cudaSuccess) return s_rope_attr;
    }
    const bool write_o = (O_sp != nullptr);
    const bool has_csa2 = (ratio > 0) && (src_idx >= 0) && (comp_kv_fp4_pool != nullptr);
    const bool use_phys = has_csa2 && (comp_topk_phys_sp != nullptr);
    const int qt_mode = (qtiled_mode_override == -999) ? env_prefill_cqsp64_qtiled_mode() : qtiled_mode_override;
    const Cqsp64QtiledPlan qt_plan = (q_per_cta_override != 0)
        ? Cqsp64QtiledPlan::Baseline
        : select_cqsp64_qtiled_plan(
              qt_mode, M_sp, has_csa2, use_phys,
              kv_win_mxfp8 != nullptr, inline_win_p0,
              batch_win_prev_sp != nullptr,
              O_fp8_out != nullptr && O_sc_out != nullptr, env_cqsp64_all_chunks());
    const bool inv_rope = (freqs32 != nullptr);
    const float2* eff_inv_rope_tab = inv_rope ? inv_rope_tab : nullptr;
    if (inv_rope && eff_inv_rope_tab == nullptr) {
        if (O_fp8_out == nullptr || O_sc_out == nullptr) return cudaErrorInvalidValue; // no room for the table
        rt_prefill_cqsp64_inv_rope_table_kernel<<<(M_sp + 7) / 8, 256, 0, stream>>>(
            positions_sp, freqs32, O_fp8_out, M_sp, qt_plan == Cqsp64QtiledPlan::Baseline ? 1 : 4);
    }
    const int fast_start = fast_start_override >= 0 ? fast_start_override : env_prefill_fa_fast_start();
    const bool csa = qt_plan == Cqsp64QtiledPlan::HalfRegQQ4Csa2;
    if (layer_id < kEncCqsp64MaxLayer && qt_plan != Cqsp64QtiledPlan::Baseline && prefill_fa_fast_start_applies(fast_start, csa)) {
        const Cqsp64HalfRegQArgs a{
            Q_sp, kv_win_mxfp8, win_ring, csa ? comp_kv_fp4_pool : nullptr, csa ? comp_topk_phys_sp : nullptr,
            comp_topk_n_sp, slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope, O_sp, O_fp8_out, O_sc_out,
            softmax_scale, M_sp, layer_id, num_layers, csa ? src_idx : -1, csa ? ratio : 0, inline_win_p0,
            swa_bf16, eff_inv_rope_tab};
        if (!csa) {
            if (rope_q) return launch_cqsp64_halfregq_fast_start<0, false, true>(a, stream);
            return write_o ? launch_cqsp64_halfregq_fast_start<0, true>(a, stream)
                           : launch_cqsp64_halfregq_fast_start<0, false>(a, stream);
        }
        if (fast_start == 3) {
            if (rope_q) return launch_cqsp64_halfregq_fast_start<1, false, true>(a, stream);
            return write_o ? launch_cqsp64_halfregq_fast_start<1, true>(a, stream)
                           : launch_cqsp64_halfregq_fast_start<1, false>(a, stream);
        }
        if (rope_q) return launch_cqsp64_halfregq_fast_start<4, false, true>(a, stream);
        return write_o ? launch_cqsp64_halfregq_fast_start<4, true>(a, stream)
                       : launch_cqsp64_halfregq_fast_start<4, false>(a, stream);
    }
    if (qt_plan == Cqsp64QtiledPlan::HalfRegQP48Swa) {
        const dim3 grid(std::min(48, M_sp));
        if (write_o) {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, true><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, nullptr, nullptr, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                O_sp, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, -1, 0, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        } else if (rope_q) {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, false, false, true><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, nullptr, nullptr, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, -1, 0, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        } else {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<0, 1, false><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, nullptr, nullptr, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, -1, 0, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        }
        return cudaGetLastError();
    }
    if (qt_plan == Cqsp64QtiledPlan::HalfRegQQ4Csa2) {
        const dim3 grid((M_sp + 3) / 4);
        if (write_o) {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, true><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, comp_kv_fp4_pool, comp_topk_phys_sp, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                O_sp, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        } else if (rope_q) {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, false, false, true><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, comp_kv_fp4_pool, comp_topk_phys_sp, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        } else {
            rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel<4, 1, false><<<grid, 256, kCqsp64HalfRegQSmemBytes, stream>>>(
                Q_sp, kv_win_mxfp8, win_ring, comp_kv_fp4_pool, comp_topk_phys_sp, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, inline_win_p0, swa_bf16, eff_inv_rope_tab);
        }
        return cudaGetLastError();
    }
    const int qpc = (q_per_cta_override == 1 || q_per_cta_override == 2 || q_per_cta_override == 4)
        ? q_per_cta_override
        : cqsp64_pick_q_per_cta(M_sp);
    auto dispatch = [&](auto q_tag, auto wo_tag, auto rope_tag) {
        constexpr int QPC = decltype(q_tag)::value;
        constexpr bool WO = decltype(wo_tag)::value;
        constexpr bool RQ = decltype(rope_tag)::value;
        const dim3 grid((M_sp + QPC - 1) / QPC);
        if (use_phys) {
            rt_prefill_csa2_flash_attn_cqsp64_kernel<QPC, WO, true, RQ><<<grid, 256, kCqsp64FlashSmemBytes, stream>>>(
                Q_sp, swa_bf16 ? nullptr : kv_win_mxfp8, swa_bf16 ? swa_bf16 : kv_win_cur, win_ring, batch_win_prev_sp,
                comp_kv_fp4_pool, page_tables, comp_topk_sp, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                WO ? O_sp : nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                inline_win_p0, comp_topk_phys_sp, eff_inv_rope_tab);
        } else {
            rt_prefill_csa2_flash_attn_cqsp64_kernel<QPC, WO, false, RQ><<<grid, 256, kCqsp64FlashSmemBytes, stream>>>(
                Q_sp, swa_bf16 ? nullptr : kv_win_mxfp8, swa_bf16 ? swa_bf16 : kv_win_cur, win_ring, batch_win_prev_sp,
                comp_kv_fp4_pool, page_tables, comp_topk_sp, comp_topk_n_sp,
                slot_ids_sp, positions_sp, attn_sink, sink_dtype, inv_rope,
                WO ? O_sp : nullptr, O_fp8_out, O_sc_out, softmax_scale,
                M_sp, layer_id, num_layers, src_idx, ratio, max_pages_per_slot,
                inline_win_p0, nullptr, eff_inv_rope_tab);
        }
    };
    const std::false_type no{};
    const std::true_type yes{};
    if (qpc == 4) {
        if (write_o) dispatch(std::integral_constant<int, 4>{}, yes, no);
        else         dispatch(std::integral_constant<int, 4>{}, no, no);
    } else if (qpc == 2) {
        if (write_o) dispatch(std::integral_constant<int, 2>{}, yes, no);
        else         dispatch(std::integral_constant<int, 2>{}, no, no);
    } else {
        if (rope_q)       dispatch(std::integral_constant<int, 1>{}, no, yes);
        else if (write_o) dispatch(std::integral_constant<int, 1>{}, yes, no);
        else              dispatch(std::integral_constant<int, 1>{}, no, no);
    }
    return cudaGetLastError();
}

// Vectorized 16B Cyclic-4 Unpack for 528 B/row (33 x uint4) Native MXFP8 kv_win:
//   src_buckets [W, stride_c4, 528 B] -> dst_contig [M_active, 528 B] (0-ULP exact, ~6 us @ M=2541!)
template <int W = 4>
static __global__ void rt_cyclic4_unpack_kv_mxfp8_kernel(
    const uint8_t* __restrict__ src_buckets,
    uint8_t* __restrict__ dst_contig,
    int trim_off,
    int M_active,
    int stride_c4
) {
    const size_t tot_u4 = static_cast<size_t>(M_active) * kKvWinMxfp8RowU4;
    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src4   = reinterpret_cast<const uint4*>(src_buckets);
    uint4* dst4         = reinterpret_cast<uint4*>(dst_contig);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t g     = idx / kKvWinMxfp8RowU4;
        const size_t u     = idx - g * kKvWinMxfp8RowU4;
        const int m        = trim_off + static_cast<int>(g);
        const int r        = ds41::tp::CyclicRows<W>::owner(m);
        const int ls_r     = ds41::tp::CyclicRows<W>::first(trim_off, r);
        const int slot     = ds41::tp::CyclicRows<W>::slot(m) - ls_r;
        const size_t srow  = static_cast<size_t>(r) * static_cast<size_t>(stride_c4) + static_cast<size_t>(slot);
        dst4[idx] = src4[srow * kKvWinMxfp8RowU4 + u];
    }
}

#endif // __CUDACC__

} // namespace ds41::prefill_cqsp64
