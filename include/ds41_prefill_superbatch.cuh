#pragma once
// ============================================================================
// include/ds41_prefill_superbatch.cuh — Pass 15E Lossless 0-ULP Prefill
//   Superbatch, L2-Resident ROW_SPLIT=4096, cuBLASLt FP32-out & M=8192/16384
//   Warmup, 16K Layer-Major MoE Superbatch Planner, and CED Cyclic-4 SP
//   Gather-Free Trim Helpers (Blackwell GB10 sm_121a)
//
// Clean-room header in `namespace ds41::prefill_sb`. Safe to include both from
// standalone CUDA harnesses/benchmarks and from `src/ds41_tp4_runtime.cu`
// without symbol collisions with `include/ds41_prefill_opt.cuh`.
//
// Key lossless (0-ULP) optimizations:
//   1. L2-Resident `ROW_SPLIT=4096` Dense MXFP8 & BF16 Prefill Wrappers
//      (`launch_prefill_rowsplit_mxfp8`, `launch_prefill_rowsplit_bf16`):
//        At M >= 8192 and K >= 5120 (`wq_a+wkv`, `shared_w1w3`), the MXFP8
//        activation `[8192, 5120]` is 42 MB > GB10's 24 MiB L2, causing DRAM
//        re-reads per N-tile. Zero-copy row-slicing into `4096`-row blocks
//        (21 MB L2-resident; 2048-row blocks for BF16 inputs) restores full L2
//        residency with 0-ULP bit-exactness (independent rows, fixed K-order).
//   2. `cuBLASLt` `FP32-out` (`wo_b`, `shared_w2`) & `M=8192/16384` Warmup:
//        Extends non-split-K (`SPLITK_NUM == 1`) VEC32_UE8M0 cuBLASLt dispatch
//        to `out_bf16 == false` (FP32 output) and adds `8192, 16384` to the
//        prewarm table (`{256, 512, 1024, 2048, 4096, 8192, 16384}`).
//   3. 16K Layer-Major MoE Superbatch Planner (`SuperbatchPlan16K`):
//        Plans `M=16384` chunking when `P >= 16384` and scratch fits above the
//        8192 MiB hard RAM floor — reading 384 cold MXFP4 experts ONCE per 16K
//        tokens instead of per 8K (halving MoE weight-BW!).
//   4. CED Cyclic-4 SP Indexer & Gather-Free Trim (`ced_cyclic4_owner(m)=m&3`):
//        Eliminates all 5 `exit_sp_gather_h4` AllGathers (~319 MiB dead rows
//        on PF_4K) across L20..L39 by keeping rank ownership invariant under
//        arbitrary prefix trims: every CED trim becomes a 0-byte local pointer
//        advance (`0.00 ms`) with guaranteed ±1-row 4-rank load balance!
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#endif

namespace ds41::prefill_sb {

// ============================================================================
// 0. Compile-time / Environment Configuration
// ============================================================================

inline constexpr int kDefaultRowSplitMxfp8   = 4096; // 4096 x 5120 x 1B = 20.97 MB <= 24 MiB L2
inline constexpr int kDefaultRowSplitBf16    = 2048; // 2048 x 5120 x 2B = 20.97 MB <= 24 MiB L2
inline constexpr int kDefaultRowSplitMinK    = 5120; // K >= 5120 spills L2 at M >= 8192
inline constexpr int kDefaultRowSplitMinM    = 8192; // Only split when M >= 8192
inline constexpr int kSuperbatchChunk16K     = 16384;
inline constexpr int kStandardChunk8K        = 8192;
inline constexpr int kScaleTileRows          = 128;  // cuBLASLt 128x4 swizzle tile height

// Canonical prewarm M-table including M=8192 and M=16384
inline constexpr int kWarmMs[] = {256, 512, 1024, 2048, 4096, 8192, 16384};
inline constexpr size_t kNumWarmMs = sizeof(kWarmMs) / sizeof(kWarmMs[0]);

enum class RowSplitPolicy : uint8_t {
    kGb10CublasLtAuto = 0, // Calibrated on GB10 sm_121a cuBLASLt: zero regressions, +3-26% on L2-spilling shapes
    kForceMinK        = 1, // Force row-split on all M >= min_m && K >= min_k (classic b12x / explicit A/B)
    kForceAllM        = 2, // Force row-split on all M >= min_m regardless of K (for parity testing)
};

struct RowSplitConfig {
    int  row_split_mxfp8 = kDefaultRowSplitMxfp8; // 0 = disabled; must be multiple of 128
    int  row_split_bf16  = kDefaultRowSplitBf16;  // 0 = disabled; must be multiple of 128
    int  min_k           = kDefaultRowSplitMinK;
    int  min_m           = kDefaultRowSplitMinM;
    bool enable_fp32_out = true;                  // Allow cuBLASLt FP32-out (wo_b, shared_w2)
    bool allow_k32_align = true;                  // Allow K % 32 == 0 (e.g. shared_w2 K=576)
    RowSplitPolicy policy = RowSplitPolicy::kGb10CublasLtAuto;

    static RowSplitConfig from_env() noexcept {
        RowSplitConfig cfg;
        if (const char* e = std::getenv("DS41_PREFILL_GEMM_ROW_SPLIT")) {
            if (e[0] != '\0') {
                int v = std::atoi(e);
                cfg.row_split_mxfp8 = (v > 0 && (v % kScaleTileRows) == 0) ? v : 0;
            }
        }
        if (const char* e = std::getenv("DS41_PREFILL_BF16_ROW_SPLIT")) {
            if (e[0] != '\0') {
                int v = std::atoi(e);
                cfg.row_split_bf16 = (v > 0 && (v % kScaleTileRows) == 0) ? v : 0;
            }
        }
        if (const char* e = std::getenv("DS41_PREFILL_GEMM_ROW_SPLIT_MIN_K")) {
            if (e[0] != '\0') cfg.min_k = std::max(128, std::atoi(e));
        }
        if (const char* e = std::getenv("DS41_PREFILL_GEMM_ROW_SPLIT_MIN_M")) {
            if (e[0] != '\0') cfg.min_m = std::max(256, std::atoi(e));
        }
        if (const char* e = std::getenv("DS41_PREFILL_CUBLASLT_FP32")) {
            if (e[0] != '\0') cfg.enable_fp32_out = (std::atoi(e) != 0);
        }
        if (const char* e = std::getenv("DS41_PREFILL_ROW_SPLIT_FORCE")) {
            if (e[0] != '\0' && std::atoi(e) != 0) cfg.policy = RowSplitPolicy::kForceMinK;
        }
        return cfg;
    }
};

inline const RowSplitConfig& frozen_rowsplit_config() noexcept {
    static const RowSplitConfig s_cfg = RowSplitConfig::from_env();
    return s_cfg;
}

// Pure host helper: decide whether to row-split an (M, N, K) GEMM and return slice size (or M if unsplit).
inline constexpr int select_row_split_size(
    int M, int K, int row_split, int min_m, int min_k,
    int N = 0, bool out_bf16 = true, RowSplitPolicy policy = RowSplitPolicy::kForceMinK,
    size_t cublaslt_version = 0
) noexcept {
    if (row_split <= 0 || (row_split % kScaleTileRows) != 0) return M;
    if (M < min_m || M <= row_split) return M;
    if (policy == RowSplitPolicy::kForceAllM) {
        return row_split;
    }
    if (policy == RowSplitPolicy::kForceMinK) {
        return (K >= min_k) ? row_split : M;
    }
    if (cublaslt_version >= 131100u) {
        // Calibrated on GB10 sm_121a, CUDA 13.5 libcublasLt.so.13.11.0.59 (0-ULP vs 13.1.1.3):
        //   - idx_wq_b (4096x1280) and shared_w2 (5120x576 FP32-out) are faster UNSPLIT
        //     on 13.11.0.59 (1.066 vs 1.242 ms and 1.767 vs 1.901 ms @ 16K).
        //   - shared_w1w3 (1152x5120) and wq_a+wkv (1792x5120) win from 4096-row split at
        //     M=8192 (0.596 vs 0.741 ms and 0.880 vs 0.931 ms) while M>=16384 is faster unsplit.
        if (M < 16384 && out_bf16 && K >= min_k && N > 0 && N <= 1792) return row_split;
        return M;
    }
    // kGb10CublasLtAuto (measured on NVIDIA GB10 sm_121a, CUDA 13.0 libcublasLt.so.13.1.1.3):
    //   - shared_w1w3 (N=1152, K=5120): +3.2% @ 8K, +5.6% @ 16K (21 MB L2 + 6.00 full waves)
    //   - idx_wq_b    (N=4096, K=1280): +20.2% @ 8K, +26.3% @ 16K (eliminates L2 output thrash)
    //   - shared_w2   (N=5120, K<=640, FP32-out): +2.5% @ 8K, +5.4% @ 16K
    //   - wq_a+wkv (1792x5120 -> 183 TF), wo_b (5120x2048 -> 119 TF), wq_b (8192x1280 -> 147 TF)
    //     are kept unsplit because cuBLASLt's persistent CTA swizzle already maximizes wave fill!
    if (K >= min_k && N > 0 && N <= 1152) return row_split;
    if (out_bf16 && N == 4096 && K == 1280) return row_split;
    if (!out_bf16 && N >= 5120 && K <= 640) return row_split;
    return M;
}

// Compute byte offset into a 128x4-swizzled UE8M0 scale buffer for a tile-aligned row start `r0`.
// Requires `(r0 % 128) == 0` and `(K % 32) == 0`.
inline constexpr size_t swizzled_sfa_byte_offset(int r0, int K) noexcept {
    const int k_blks  = K >> 5;
    const int k_tiles = (k_blks + 3) >> 2;
    return static_cast<size_t>(r0 >> 7) * static_cast<size_t>(k_tiles) * 512u;
}

// Startup-frozen cuBLASLt availability, runtime library version, and row-split policy
// folded into StartupAgreement so heterogeneous cluster ranks fail closed before prefill.
struct CublasLtStartupState {
    uint8_t  requested        = 0u;
    uint8_t  available        = 0u;
    uint8_t  enable_fp32_out  = 1u;
    uint8_t  policy           = static_cast<uint8_t>(RowSplitPolicy::kGb10CublasLtAuto);
    uint8_t  allow_k32_align  = 1u;
    uint32_t cublaslt_version = 0u;
    int32_t  row_split_mxfp8  = kDefaultRowSplitMxfp8;
    int32_t  row_split_bf16   = kDefaultRowSplitBf16;
    int32_t  min_m            = kDefaultRowSplitMinM;
    int32_t  min_k            = kDefaultRowSplitMinK;
};

inline constexpr uint64_t fold_cublaslt_startup_agreement(
    uint64_t binary_digest_u64, const CublasLtStartupState& s
) noexcept {
    uint64_t h = binary_digest_u64;
    auto mix = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    constexpr uint64_t kTag = 0x434C545342563031ULL; // "CLTSBV01"
    mix(kTag);
    const uint64_t flags_ver =
        (static_cast<uint64_t>(s.available ? 1u : 0u) << 0) |
        (static_cast<uint64_t>(s.enable_fp32_out ? 1u : 0u) << 1) |
        (static_cast<uint64_t>(s.allow_k32_align ? 1u : 0u) << 2) |
        (static_cast<uint64_t>(s.requested ? 1u : 0u) << 3) |
        (static_cast<uint64_t>(s.policy) << 8) |
        (static_cast<uint64_t>(s.cublaslt_version) << 32);
    mix(flags_ver);
    mix((static_cast<uint64_t>(static_cast<uint32_t>(s.row_split_mxfp8)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(s.row_split_bf16)));
    mix((static_cast<uint64_t>(static_cast<uint32_t>(s.min_m)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(s.min_k)));
    return h;
}

// ============================================================================
// 1. 16K Layer-Major MoE Superbatch Planner & Exact Scratch Budget Verifier
// ============================================================================

struct ScratchBudgetBytes {
    uint64_t h4_bytes          = 0; // [M_owned, 4, 5120] BF16 (1/4 in SP!)
    uint64_t x_norm_bytes      = 0; // [M_owned, 5120] BF16
    uint64_t act_fp8_bytes     = 0; // [M, 5120] FP8 + [M, 160] UE8M0
    uint64_t attn_sub_bytes    = 0; // Sub-sliced [M_attn_sub, 8192] BF16 + o_mid + kv_win
    uint64_t moe_band_bytes    = 0; // 4-band SP RS [M, 1280] FP32 + routing metadata
    uint64_t cublaslt_ws_bytes = 0; // cuBLASLt workspace + L2-sliced SFA buffer
    uint64_t total_bytes       = 0;

    uint64_t total_mib() const noexcept {
        return (total_bytes + (1ULL << 20) - 1ULL) >> 20;
    }
};

struct SuperbatchChunk {
    int32_t offset      = 0; // Token offset within prompt
    int32_t tokens      = 0; // Number of tokens in this chunk
    int32_t dense_slice = 0; // L2-resident dense K>=5120 row-split size (<= 4096)
    int32_t attn_slice  = 0; // Bounded attention / indexer sub-slice (<= 8192)
    bool    is_final    = false;
    bool    ced_early_stop_after_l20 = false; // True when remaining tokens after chunk >= 2560
};

struct SuperbatchPlan16K {
    int32_t prompt_total_len       = 0;
    int32_t prefix_len             = 0;
    int32_t selected_chunk_tokens  = 0; // 16384 if eligible & RAM fits, else 8192 (or smaller tail)
    bool    used_16k_superbatch    = false;
    bool    ram_floor_ok           = true;
    ScratchBudgetBytes scratch_16k{};
    ScratchBudgetBytes scratch_8k{};
    uint64_t extra_ram_mib_vs_8k   = 0;
    double   moe_weight_gb_saved   = 0.0; // Cold routed-expert DRAM reads avoided per rank
    std::vector<SuperbatchChunk> chunks;

    // Exact per-rank scratch bytes for chunk size `M` with attention sub-slicing `M_attn_sub`.
    static ScratchBudgetBytes estimate_scratch_bytes(
        int32_t M,
        bool sp_active = true,
        int32_t attn_sub_cap = 4096
    ) noexcept {
        ScratchBudgetBytes b;
        if (M <= 0) return b;
        const uint64_t m_u = static_cast<uint64_t>(M);
        const uint64_t m_sp = sp_active ? static_cast<uint64_t>((M + 3) / 4) : m_u;
        const uint64_t m_attn = static_cast<uint64_t>(std::min(M, attn_sub_cap));

        // Residual stream h4 & pre_mix (sharded 4-way under Cyclic-4 SP!)
        b.h4_bytes     = m_sp * kHcMult * kHiddenSize * 2ULL + m_sp * kHcMult * 4ULL;
        b.x_norm_bytes = m_sp * kHiddenSize * 2ULL;
        // Full-chunk MXFP8 activation + scales for MoE all-gather
        b.act_fp8_bytes = m_u * static_cast<uint64_t>(kHiddenSize + (kHiddenSize / 32));
        // Attention sub-slice: q_local [m_attn, 8192] BF16 + o_mid [m_attn, 2048] FP8 + attn_out [m_attn, 5120] FP32
        b.attn_sub_bytes = m_attn * (8192ULL * 2ULL + 2048ULL * 2ULL + 5120ULL * 4ULL + 512ULL * 2ULL);
        // 4-band SP MoE W2 ReduceScatter band [M, 1280] FP32 + eids/rw/gather_idx (Top-6)
        b.moe_band_bytes = m_u * 1280ULL * 4ULL + m_u * static_cast<uint64_t>(kTopK) * 12ULL;
        // cuBLASLt workspace (16 MiB) + L2-resident 4096-row swizzled SFA (< 1 MiB)
        b.cublaslt_ws_bytes = 16ULL * 1024ULL * 1024ULL + 2ULL * 1024ULL * 1024ULL;

        b.total_bytes = b.h4_bytes + b.x_norm_bytes + b.act_fp8_bytes +
                        b.attn_sub_bytes + b.moe_band_bytes + b.cublaslt_ws_bytes;
        return b;
    }

    // Exact cold routed-expert weight bytes read per layer per rank (384 MXFP4 experts, I_rank=576, H=5120):
    //   W1 + W3 + W2 nibbles = 3 * 576 * 2560 = 4,423,680 B
    //   UE8M0 scales (raw)   = 3 * 576 *  160 =   276,480 B (or ~69,120 B with 2-bit hybrid scales)
    //   Total per expert     = 4,700,160 B raw (~4.482 MiB); x384 = 1,804,861,440 B (~1.681 GiB/layer/rank)
    static constexpr double moe_layer_weight_gb(bool hybrid_scales = true) noexcept {
        const double nibbles_per_exp = 3.0 * static_cast<double>(kMoeInterPerRank) * (static_cast<double>(kHiddenSize) * 0.5);
        const double scales_per_exp  = 3.0 * static_cast<double>(kMoeInterPerRank) * (static_cast<double>(kHiddenSize) / 32.0) *
                                       (hybrid_scales ? 0.25 : 1.0);
        return (nibbles_per_exp + scales_per_exp) * static_cast<double>(kNumRoutedExperts) * 1e-9;
    }

    // Build a deterministic, rank-invariant chunk schedule for [prefix_len, prompt_total_len).
    static SuperbatchPlan16K build(
        int32_t prompt_total_len,
        int32_t prefix_len,
        uint64_t worst_rank_free_mib,
        uint64_t hard_floor_mib = kHardMinFreeRamMiB,
        bool sp_active = true,
        bool allow_16k = true,
        int32_t page_align = 64
    ) {
        SuperbatchPlan16K plan;
        plan.prompt_total_len = prompt_total_len;
        plan.prefix_len = std::max<int32_t>(0, std::min(prefix_len, prompt_total_len));
        const int32_t rem = prompt_total_len - plan.prefix_len;
        if (rem <= 0) return plan;

        plan.scratch_16k = estimate_scratch_bytes(kSuperbatchChunk16K, sp_active, 4096);
        plan.scratch_8k  = estimate_scratch_bytes(kStandardChunk8K, sp_active, 4096);
        const uint64_t m16 = plan.scratch_16k.total_mib();
        const uint64_t m8  = plan.scratch_8k.total_mib();
        plan.extra_ram_mib_vs_8k = (m16 > m8) ? (m16 - m8) : 0ULL;

        const bool fits_16k =
            (worst_rank_free_mib >= hard_floor_mib + plan.extra_ram_mib_vs_8k);
        plan.ram_floor_ok = (worst_rank_free_mib >= hard_floor_mib);

        // Eligible for 16K superbatch iff remaining >= 16384 AND extra scratch stays above hard RAM floor
        if (allow_16k && rem >= kSuperbatchChunk16K && fits_16k) {
            plan.selected_chunk_tokens = kSuperbatchChunk16K;
            plan.used_16k_superbatch = true;
        } else {
            plan.selected_chunk_tokens = kStandardChunk8K;
            plan.used_16k_superbatch = false;
        }

        // Align chunk size to even / page_align for CSA2 2:1 compressor carry cleanliness
        const int32_t align = std::max<int32_t>(2, page_align);
        const int32_t chunk_cap = (plan.selected_chunk_tokens / align) * align;

        int32_t pos = plan.prefix_len;
        int32_t num_16k_chunks = 0;
        int32_t nonfinal_16k_chunks = 0;
        while (pos < prompt_total_len) {
            const int32_t left = prompt_total_len - pos;
            const int32_t take = std::min(chunk_cap, left);
            const int32_t after = left - take;
            SuperbatchChunk c;
            c.offset = pos;
            c.tokens = take;
            c.dense_slice = select_row_split_size(
                take, kHiddenSize, kDefaultRowSplitMxfp8, kDefaultRowSplitMinM, kDefaultRowSplitMinK);
            c.attn_slice = std::min(take, 4096);
            c.is_final = (after == 0);
            // CED L20 early-stop: layers 20..39 need only last 2560 tokens of prompt
            c.ced_early_stop_after_l20 = (after >= 2560);
            plan.chunks.push_back(c);
            if (take == kSuperbatchChunk16K) {
                ++num_16k_chunks;
                if (c.ced_early_stop_after_l20) ++nonfinal_16k_chunks;
            }
            pos += take;
        }

        // Each 16K chunk replaces two 8K chunks -> saves 1 full pass over 384 cold experts per active layer!
        // Non-final CED chunks run L0..L19 (20 layers); final / tail-overlapping chunks run L0..L39 (up to 40 layers).
        const int32_t final_16k = num_16k_chunks - nonfinal_16k_chunks;
        const double saved_layer_passes =
            static_cast<double>(nonfinal_16k_chunks) * static_cast<double>(kNumEncoderLayers) +
            static_cast<double>(final_16k) * static_cast<double>(kNumLayers);
        plan.moe_weight_gb_saved = saved_layer_passes * moe_layer_weight_gb(true);
        return plan;
    }
};

// ============================================================================
// 2. CED Cyclic-4 SP Indexer & Gather-Free Trim Helpers
//    `owner(m) = m & 3`, `local_slot(m) = m >> 2`
//
// Why this preserves 0-ULP equivalence:
//   - Under contiguous-block SP (`rank = m / ceil(M/4)`), trimming leading
//     dead rows `[0, trim_off)` skewed remaining rows onto rank 3 and forced
//     5x `exit_sp_gather_h4` AllGathers (~319 MiB dead rows on PF_4K!).
//   - Under Cyclic-4 SP, global row `m` is PERMANENTLY owned by `rank = m & 3`
//     at local index `l = m >> 2`. For ANY surviving suffix `[trim_off, M)`:
//       l_start(trim_off, rank) = (trim_off + 3 - rank) >> 2
//       l_end(M, rank)          = (M + 3 - rank) >> 2
//       local_count             = max(0, l_end - l_start)
//   - Every CED trim at L20..L39 is a 0-BYTE POINTER ADVANCE (`0.00 ms`!),
//     with zero RoCE bytes and guaranteed +/-1-row balance across all 4 ranks!
// ============================================================================

inline constexpr int ced_cyclic4_owner(int global_row) noexcept {
    return global_row & 3;
}

inline constexpr int ced_cyclic4_local_slot(int global_row) noexcept {
    return global_row >> 2;
}

inline constexpr int ced_cyclic4_global_row(int rank, int local_slot) noexcept {
    return (local_slot << 2) | (rank & 3);
}

inline constexpr int ced_cyclic4_l_start(int trim_off, int rank) noexcept {
    return (trim_off <= 0) ? 0 : ((trim_off + 3 - (rank & 3)) >> 2);
}

inline constexpr int ced_cyclic4_l_end(int M_total, int rank) noexcept {
    return (M_total <= 0) ? 0 : ((M_total + 3 - (rank & 3)) >> 2);
}

inline constexpr int ced_cyclic4_count(int trim_off, int M_total, int rank) noexcept {
    const int s = ced_cyclic4_l_start(trim_off, rank);
    const int e = ced_cyclic4_l_end(M_total, rank);
    return (e > s) ? (e - s) : 0;
}

inline constexpr int ced_cyclic4_stride(int active_M) noexcept {
    return (active_M <= 0) ? 0 : ((active_M + 3) >> 2);
}

// Local offset within the CURRENT trimmed view [trim_off, M) for global row `m >= trim_off`.
inline constexpr int ced_cyclic4_active_slot(int global_row, int trim_off) noexcept {
    const int r = ced_cyclic4_owner(global_row);
    return ced_cyclic4_local_slot(global_row) - ced_cyclic4_l_start(trim_off, r);
}

// Gather-free pointer-advance view for a single TP4 rank's Cyclic-4 SP residual buffers.
struct CedCyclic4View {
    int rank     = 0;
    int M_total  = 0;
    int trim_off = 0; // Global prefix trimmed so far [0, trim_off)

    int l_start() const noexcept { return ced_cyclic4_l_start(trim_off, rank); }
    int l_end()   const noexcept { return ced_cyclic4_l_end(M_total, rank); }
    int local_rows() const noexcept { return ced_cyclic4_count(trim_off, M_total, rank); }
    int active_global_rows() const noexcept { return (M_total > trim_off) ? (M_total - trim_off) : 0; }
    int ag_stride() const noexcept { return ced_cyclic4_stride(active_global_rows()); }

    // Advance trim boundary from `trim_off` -> `new_trim_off` in O(1), 0 bytes copied, 0 collectives!
    // Returns local row pointer advance delta for this rank.
    int advance_trim(int new_trim_off) noexcept {
        if (new_trim_off <= trim_off) return 0;
        const int clamped = (new_trim_off > M_total) ? M_total : new_trim_off;
        const int old_ls = ced_cyclic4_l_start(trim_off, rank);
        const int new_ls = ced_cyclic4_l_start(clamped, rank);
        trim_off = clamped;
        return new_ls - old_ls;
    }

    // Typed pointer helper: returns rank's current local buffer pointer at `trim_off` (0-byte offset!).
    template <typename T>
    T* slice_ptr(T* rank_base, size_t elems_per_row) const noexcept {
        return rank_base + static_cast<size_t>(l_start()) * elems_per_row;
    }

    template <typename T>
    const T* slice_ptr(const T* rank_base, size_t elems_per_row) const noexcept {
        return rank_base + static_cast<size_t>(l_start()) * elems_per_row;
    }
};

// ============================================================================
// 3. CUDA Kernels & cuBLASLt ROW_SPLIT=4096 + FP32-out Engine (GPU only)
// ============================================================================
#if defined(__CUDACC__)

// Pack global active rows `g in [0, M_active)` (representing global row `m = trim_off + g`)
// into 4 contiguous Cyclic-4 rank buckets `[4, stride, row_elems]` prior to ReduceScatter.
// Row `m` goes to bucket `r = m & 3`, slot `(m >> 2) - l_start(trim_off, r)`.
template <typename T>
__global__ void rt_cyclic4_pack_rows_kernel(
    const T* __restrict__ src_global, // [M_active, row_elems]
    T* __restrict__ dst_buckets,      // [4, stride, row_elems]
    int trim_off,
    int M_active,
    int stride,
    int row_elems
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= M_active) return;
    const int m = trim_off + g;
    const int r = m & 3;
    const int l_start_r = (trim_off <= 0) ? 0 : ((trim_off + 3 - r) >> 2);
    const int slot = (m >> 2) - l_start_r;
    const size_t src_row = static_cast<size_t>(g) * static_cast<size_t>(row_elems);
    const size_t dst_row = (static_cast<size_t>(r) * static_cast<size_t>(stride) +
                            static_cast<size_t>(slot)) * static_cast<size_t>(row_elems);
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col < row_elems) {
        dst_buckets[dst_row + col] = src_global[src_row + col];
    }
}

// Unpack 4 Cyclic-4 rank buckets `[4, stride, row_elems]` (produced by AllGather)
// back into global contiguous row order `[M_active, row_elems]` for `m = trim_off + g`.
template <typename T>
__global__ void rt_cyclic4_unpack_rows_kernel(
    const T* __restrict__ src_buckets, // [4, stride, row_elems]
    T* __restrict__ dst_global,        // [M_active, row_elems]
    int trim_off,
    int M_active,
    int stride,
    int row_elems
) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= M_active) return;
    const int m = trim_off + g;
    const int r = m & 3;
    const int l_start_r = (trim_off <= 0) ? 0 : ((trim_off + 3 - r) >> 2);
    const int slot = (m >> 2) - l_start_r;
    const size_t src_row = (static_cast<size_t>(r) * static_cast<size_t>(stride) +
                            static_cast<size_t>(slot)) * static_cast<size_t>(row_elems);
    const size_t dst_row = static_cast<size_t>(g) * static_cast<size_t>(row_elems);
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (col < row_elems) {
        dst_global[dst_row + col] = src_buckets[src_row + col];
    }
}

template <typename T>
inline void launch_cyclic4_pack_rows(
    const T* d_src_global,
    T* d_dst_buckets,
    int trim_off,
    int M_active,
    int row_elems,
    cudaStream_t stream
) {
    if (M_active <= 0 || row_elems <= 0) return;
    const int stride = ced_cyclic4_stride(M_active);
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((row_elems + 255) / 256), static_cast<unsigned int>(M_active));
    rt_cyclic4_pack_rows_kernel<T><<<grid, block, 0, stream>>>(
        d_src_global, d_dst_buckets, trim_off, M_active, stride, row_elems);
}

template <typename T>
inline void launch_cyclic4_unpack_rows(
    const T* d_src_buckets,
    T* d_dst_global,
    int trim_off,
    int M_active,
    int row_elems,
    cudaStream_t stream
) {
    if (M_active <= 0 || row_elems <= 0) return;
    const int stride = ced_cyclic4_stride(M_active);
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((row_elems + 255) / 256), static_cast<unsigned int>(M_active));
    rt_cyclic4_unpack_rows_kernel<T><<<grid, block, 0, stream>>>(
        d_src_buckets, d_dst_global, trim_off, M_active, stride, row_elems);
}

// Swizzle row-major activation scale [M, k_blks] -> cuBLASLt 128x4 scale tiles
__global__ void sb_swizzle_sfa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int M, int k_blks, int m_pad, int k_tiles
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = m_pad * k_tiles;
    if (idx >= total) return;
    const int r = idx / k_tiles;
    const int kt = idx - r * k_tiles;
    uint32_t v = 0x7F7F7F7Fu;
    if (r < M) {
        const int kb0 = kt * 4;
        if (kb0 + 4 <= k_blks) {
            const uint8_t* p = src + static_cast<size_t>(r) * k_blks + kb0;
            if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                v = __ldg(reinterpret_cast<const uint32_t*>(p));
            } else {
                v = static_cast<uint32_t>(__ldg(p + 0))
                  | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                  | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                  | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
            }
        } else {
            uint32_t b0 = (kb0 + 0 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 0) : 127u;
            uint32_t b1 = (kb0 + 1 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 1) : 127u;
            uint32_t b2 = (kb0 + 2 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 2) : 127u;
            uint32_t b3 = (kb0 + 3 < k_blks) ? __ldg(src + static_cast<size_t>(r) * k_blks + kb0 + 3) : 127u;
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    const int r_tile  = r >> 7;
    const int inner_r = r & 127;
    const int sub     = inner_r >> 5;
    const int row32   = inner_r & 31;
    const size_t dst_off = (static_cast<size_t>(r_tile) * k_tiles + kt) * 512u + row32 * 16 + sub * 4;
    *reinterpret_cast<uint32_t*>(dst + dst_off) = v;
}

// Swizzle block-32x32 weight scale [N/32, k_blks] -> cuBLASLt 128x4 scale tiles
__global__ void sb_swizzle_sfb_blk32_kernel(
    const uint8_t* __restrict__ src_blk32,
    uint8_t* __restrict__ dst,
    int N, int k_blks, int n_pad, int k_tiles
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n_pad * k_tiles;
    if (idx >= total) return;
    const int r = idx / k_tiles;
    const int kt = idx - r * k_tiles;
    uint32_t v = 0x7F7F7F7Fu;
    if (r < N) {
        const int nb = r >> 5;
        const int kb0 = kt * 4;
        if (kb0 + 4 <= k_blks) {
            const uint8_t* p = src_blk32 + static_cast<size_t>(nb) * k_blks + kb0;
            if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                v = __ldg(reinterpret_cast<const uint32_t*>(p));
            } else {
                v = static_cast<uint32_t>(__ldg(p + 0))
                  | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                  | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
                  | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
            }
        } else {
            uint32_t b0 = (kb0 + 0 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 0) : 127u;
            uint32_t b1 = (kb0 + 1 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 1) : 127u;
            uint32_t b2 = (kb0 + 2 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 2) : 127u;
            uint32_t b3 = (kb0 + 3 < k_blks) ? __ldg(src_blk32 + static_cast<size_t>(nb) * k_blks + kb0 + 3) : 127u;
            v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    const int r_tile  = r >> 7;
    const int inner_r = r & 127;
    const int sub     = inner_r >> 5;
    const int row32   = inner_r & 31;
    const size_t dst_off = (static_cast<size_t>(r_tile) * k_tiles + kt) * 512u + row32 * 16 + sub * 4;
    *reinterpret_cast<uint32_t*>(dst + dst_off) = v;
}

#if defined(__linux__)

struct SuperbatchCublasLtState {
    using fn_create_t       = cublasStatus_t (*)(cublasLtHandle_t*);
    using fn_destroy_t      = cublasStatus_t (*)(cublasLtHandle_t);
    using fn_desc_create_t  = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
    using fn_desc_destroy_t = cublasStatus_t (*)(cublasLtMatmulDesc_t);
    using fn_desc_set_t     = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
    using fn_lay_create_t   = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
    using fn_lay_destroy_t  = cublasStatus_t (*)(cublasLtMatrixLayout_t);
    using fn_pref_create_t  = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
    using fn_pref_destroy_t = cublasStatus_t (*)(cublasLtMatmulPreference_t);
    using fn_pref_set_t     = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
    using fn_heur_t         = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                                 cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                 cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
    using fn_cfg_get_t      = cublasStatus_t (*)(const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t,
                                                 void*, size_t, size_t*);
    using fn_matmul_t       = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*,
                                                 const void*, cublasLtMatrixLayout_t,
                                                 const void*, cublasLtMatrixLayout_t, const void*,
                                                 const void*, cublasLtMatrixLayout_t,
                                                 void*, cublasLtMatrixLayout_t,
                                                 const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

    void* dl = nullptr;
    cublasLtHandle_t handle = nullptr;
    size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL;

    fn_create_t       p_create       = nullptr;
    fn_destroy_t      p_destroy      = nullptr;
    fn_desc_create_t  p_desc_create  = nullptr;
    fn_desc_destroy_t p_desc_destroy = nullptr;
    fn_desc_set_t     p_desc_set     = nullptr;
    fn_lay_create_t   p_lay_create   = nullptr;
    fn_lay_destroy_t  p_lay_destroy  = nullptr;
    fn_pref_create_t  p_pref_create  = nullptr;
    fn_pref_destroy_t p_pref_destroy = nullptr;
    fn_pref_set_t     p_pref_set     = nullptr;
    fn_heur_t         p_heur         = nullptr;
    fn_cfg_get_t      p_cfg_get      = nullptr;
    using fn_get_version_t = size_t (*)();
    fn_get_version_t  p_get_version  = nullptr;
    fn_matmul_t       p_matmul       = nullptr;
    size_t            cublaslt_version = 0;

    struct SfbKey {
        const uint8_t* ptr;
        int n;
        int k;
        bool operator==(const SfbKey& o) const { return ptr == o.ptr && n == o.n && k == o.k; }
    };
    struct SfbHash {
        size_t operator()(const SfbKey& k) const {
            size_t h = reinterpret_cast<uintptr_t>(k.ptr);
            h ^= static_cast<size_t>(k.n) * 0x9E3779B97F4A7C15ULL;
            h ^= static_cast<size_t>(k.k) * 0xBF58476D1CE4E5B9ULL;
            return h;
        }
    };
    struct AlgoKey {
        int m, n, k, out_bf16, in_bf16;
        bool operator==(const AlgoKey& o) const {
            return m == o.m && n == o.n && k == o.k && out_bf16 == o.out_bf16 && in_bf16 == o.in_bf16;
        }
    };
    struct AlgoHash {
        size_t operator()(const AlgoKey& k) const {
            return (static_cast<size_t>(k.m) << 32) ^ (static_cast<size_t>(k.n) << 16) ^
                   (static_cast<size_t>(k.k) << 2) ^ (static_cast<size_t>(k.out_bf16) << 1) ^
                   static_cast<size_t>(k.in_bf16);
        }
    };
    struct CachedPlan {
        bool valid = false;
        int  algo_id = -1;
        int  tile_id = -1;
        cublasLtMatmulAlgo_t   algo{};
        cublasLtMatmulDesc_t   desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr;
        cublasLtMatrixLayout_t layB = nullptr;
        cublasLtMatrixLayout_t layC = nullptr;
    };
    struct StreamCtx {
        void* workspace = nullptr;
        uint8_t* sfa_buf = nullptr;
        size_t sfa_cap = 0;
        std::unordered_map<AlgoKey, CachedPlan, AlgoHash> plan_cache;
        std::unordered_map<SfbKey, uint8_t*, SfbHash> sfb_cache;
    };

    struct SfbStageGuard {
        cudaStream_t stream = nullptr;
        std::vector<std::pair<SfbKey, uint8_t*>> staged;
        bool committed = false;
        explicit SfbStageGuard(cudaStream_t s) noexcept : stream(s) {}
        SfbStageGuard(const SfbStageGuard&) = delete;
        SfbStageGuard& operator=(const SfbStageGuard&) = delete;
        cudaError_t rollback_sync() noexcept {
            cudaError_t serr = cudaSuccess;
            if (!committed && !staged.empty()) {
                serr = cudaStreamSynchronize(stream);
                if (serr == cudaSuccess) {
                    for (auto& kv : staged) {
                        if (kv.second) (void)cudaFree(kv.second);
                    }
                }
                // Quarantine staged allocations if stream sync failed so in-flight GPU work
                // can never touch freed memory.
                staged.clear();
            }
            committed = true;
            return serr;
        }
        ~SfbStageGuard() noexcept {
            (void)rollback_sync();
        }
        void commit(std::unordered_map<SfbKey, uint8_t*, SfbHash>& dst_cache) {
            auto merged = dst_cache;
            merged.reserve(merged.size() + staged.size());
            for (auto& kv : staged) {
                merged.emplace(kv.first, kv.second);
            }
            dst_cache.swap(merged);
            staged.clear();
            committed = true;
        }
    };

    std::mutex mu;
    bool init_attempted = false;
    bool ready = false;
    std::unordered_map<cudaStream_t, StreamCtx> stream_ctx;

    bool try_open_candidate(const char* path) {
        void* cand_dl = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (!cand_dl) return false;
        auto c_create       = reinterpret_cast<fn_create_t>(dlsym(cand_dl, "cublasLtCreate"));
        auto c_destroy      = reinterpret_cast<fn_destroy_t>(dlsym(cand_dl, "cublasLtDestroy"));
        auto c_desc_create  = reinterpret_cast<fn_desc_create_t>(dlsym(cand_dl, "cublasLtMatmulDescCreate"));
        auto c_desc_destroy = reinterpret_cast<fn_desc_destroy_t>(dlsym(cand_dl, "cublasLtMatmulDescDestroy"));
        auto c_desc_set     = reinterpret_cast<fn_desc_set_t>(dlsym(cand_dl, "cublasLtMatmulDescSetAttribute"));
        auto c_lay_create   = reinterpret_cast<fn_lay_create_t>(dlsym(cand_dl, "cublasLtMatrixLayoutCreate"));
        auto c_lay_destroy  = reinterpret_cast<fn_lay_destroy_t>(dlsym(cand_dl, "cublasLtMatrixLayoutDestroy"));
        auto c_pref_create  = reinterpret_cast<fn_pref_create_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceCreate"));
        auto c_pref_destroy = reinterpret_cast<fn_pref_destroy_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceDestroy"));
        auto c_pref_set     = reinterpret_cast<fn_pref_set_t>(dlsym(cand_dl, "cublasLtMatmulPreferenceSetAttribute"));
        auto c_heur         = reinterpret_cast<fn_heur_t>(dlsym(cand_dl, "cublasLtMatmulAlgoGetHeuristic"));
        auto c_cfg_get      = reinterpret_cast<fn_cfg_get_t>(dlsym(cand_dl, "cublasLtMatmulAlgoConfigGetAttribute"));
        auto c_get_version  = reinterpret_cast<fn_get_version_t>(dlsym(cand_dl, "cublasLtGetVersion"));
        auto c_matmul       = reinterpret_cast<fn_matmul_t>(dlsym(cand_dl, "cublasLtMatmul"));
        if (!c_create || !c_destroy || !c_desc_create || !c_desc_destroy || !c_desc_set ||
            !c_lay_create || !c_lay_destroy || !c_pref_create || !c_pref_destroy ||
            !c_pref_set || !c_heur || !c_cfg_get || !c_get_version || !c_matmul) {
            dlclose(cand_dl);
            return false;
        }
        const size_t cand_ver = c_get_version();
        if (cand_ver == 0u || cand_ver > static_cast<size_t>(UINT32_MAX)) {
            dlclose(cand_dl);
            return false;
        }
        cublasLtHandle_t cand_handle = nullptr;
        if (c_create(&cand_handle) != CUBLAS_STATUS_SUCCESS || !cand_handle) {
            dlclose(cand_dl);
            return false;
        }
        dl             = cand_dl;
        handle         = cand_handle;
        p_create       = c_create;
        p_destroy      = c_destroy;
        p_desc_create  = c_desc_create;
        p_desc_destroy = c_desc_destroy;
        p_desc_set     = c_desc_set;
        p_lay_create   = c_lay_create;
        p_lay_destroy  = c_lay_destroy;
        p_pref_create  = c_pref_create;
        p_pref_destroy = c_pref_destroy;
        p_pref_set     = c_pref_set;
        p_heur         = c_heur;
        p_cfg_get      = c_cfg_get;
        p_get_version  = c_get_version;
        p_matmul       = c_matmul;
        cublaslt_version = cand_ver;
        ready = true;
        return true;
    }

    bool ensure_init() {
        if (init_attempted) return ready;
        init_attempted = true;
        if (const char* lib_dir = std::getenv("DS41_CUDA_LIB_DIR"); lib_dir && lib_dir[0] != '\0') {
            std::string dir(lib_dir);
            while (!dir.empty() && dir.back() == '/') dir.pop_back();
            const std::string cands[2] = {dir + "/libcublasLt.so.13", dir + "/libcublasLt.so"};
            for (const auto& p : cands) {
                if (try_open_candidate(p.c_str())) return true;
            }
            return false; // Strict pin: never silently fall back to system libraries when DS41_CUDA_LIB_DIR is set
        }
        const char* names[] = {
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "libcublasLt.so.12",
            "libcublasLt.so"
        };
        for (const char* nm : names) {
            if (try_open_candidate(nm)) return true;
        }
        return false;
    }

    void destroy_plan(CachedPlan& p) {
        if (p.layA && p_lay_destroy) p_lay_destroy(p.layA);
        if (p.layB && p_lay_destroy) p_lay_destroy(p.layB);
        if (p.layC && p_lay_destroy) p_lay_destroy(p.layC);
        if (p.desc && p_desc_destroy) p_desc_destroy(p.desc);
        p = CachedPlan{};
    }

    bool bind_mxfp8_scales(StreamCtx& ctx, const AlgoKey& key, CachedPlan* plan,
                           const uint8_t* a_scale, const uint8_t* b_scale) {
        if (!plan || !plan->valid || !plan->desc) return false;
        if (p_desc_set(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)) == CUBLAS_STATUS_SUCCESS &&
            p_desc_set(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)) == CUBLAS_STATUS_SUCCESS) {
            return true;
        }
        destroy_plan(*plan);
        ctx.plan_cache.erase(key);
        return false;
    }

    StreamCtx* get_stream_ctx(cudaStream_t stream, bool allow_alloc = true) {
        if (!allow_alloc) {
            auto it = stream_ctx.find(stream);
            if (it == stream_ctx.end() || !it->second.workspace) return nullptr;
            return &it->second;
        }
        auto& ctx = stream_ctx[stream];
        if (!ctx.workspace) {
            if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
            const cudaError_t merr = cudaMalloc(&ctx.workspace, workspace_bytes);
            if (merr != cudaSuccess) {
                if (merr == cudaErrorMemoryAllocation &&
                    cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                    (void)cudaGetLastError();
                }
                ctx.workspace = nullptr;
                return nullptr;
            }
        }
        return &ctx;
    }

    bool ensure_sfa_buf(StreamCtx& ctx, size_t bytes, bool allow_alloc = true) {
        if (bytes <= ctx.sfa_cap && ctx.sfa_buf != nullptr) return true;
        if (!allow_alloc) return false;
        if (cudaPeekAtLastError() != cudaSuccess) return false;
        if (ctx.sfa_buf) {
            const cudaError_t ferr = cudaFree(ctx.sfa_buf);
            ctx.sfa_buf = nullptr;
            ctx.sfa_cap = 0;
            if (ferr != cudaSuccess) return false;
        }
        const cudaError_t merr = cudaMalloc(&ctx.sfa_buf, bytes);
        if (merr != cudaSuccess) {
            if (merr == cudaErrorMemoryAllocation &&
                cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            }
            ctx.sfa_buf = nullptr;
            return false;
        }
        ctx.sfa_cap = bytes;
        return true;
    }

    uint8_t* stage_or_find_sfb_async(
        StreamCtx& ctx, const uint8_t* src_blk32, int N, int K, cudaStream_t stream,
        SfbStageGuard& guard
    ) {
        SfbKey key{src_blk32, N, K};
        auto it = ctx.sfb_cache.find(key);
        if (it != ctx.sfb_cache.end()) return it->second;
        for (const auto& kv : guard.staged) {
            if (kv.first == key) return kv.second;
        }
        if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
        guard.staged.reserve(guard.staged.size() + 1u);
        const int k_blks  = K >> 5;
        const int n_pad   = ((N + 127) / 128) * 128;
        const int k_tiles = (k_blks + 3) / 4;
        const size_t bytes = static_cast<size_t>(n_pad) * static_cast<size_t>(k_tiles) * 4u;
        uint8_t* dst = nullptr;
        const cudaError_t merr = cudaMalloc(&dst, bytes);
        if (merr != cudaSuccess) {
            if (merr == cudaErrorMemoryAllocation &&
                cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            }
            return nullptr;
        }
        const int total = n_pad * k_tiles;
        sb_swizzle_sfb_blk32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            src_blk32, dst, N, k_blks, n_pad, k_tiles);
        guard.staged.emplace_back(key, dst);
        if (cudaPeekAtLastError() != cudaSuccess) {
            return nullptr;
        }
        return dst;
    }

    uint8_t* get_or_swizzle_sfb(
        StreamCtx& ctx, const uint8_t* src_blk32, int N, int K, cudaStream_t stream,
        cudaError_t* fatal_err_out = nullptr,
        bool allow_alloc = true
    ) {
        if (fatal_err_out) *fatal_err_out = cudaSuccess;
        SfbKey key{src_blk32, N, K};
        auto it = ctx.sfb_cache.find(key);
        if (it != ctx.sfb_cache.end()) return it->second;
        // Live runtime calls pass allow_alloc=false so an uncached SFB cleanly falls back
        // to the zero-alloc custom MMA kernel instead of invoking cudaMalloc behind an
        // in-flight distributed collective.
        if (!allow_alloc) return nullptr;
        // Live path: NEVER call cudaStreamSynchronize(stream) here (must never block ahead of
        // outer runtime abort_transport on distributed collectives). ctx.sfb_cache is strictly
        // per-stream, so subsequent cuBLASLt launches on `stream` are stream-ordered after
        // the swizzle kernel without any host sync!
        SfbStageGuard guard(stream);
        uint8_t* dst = stage_or_find_sfb_async(ctx, src_blk32, N, K, stream, guard);
        if (!dst) {
            if (!guard.staged.empty()) {
                // Swizzle kernel launch failed after allocation: quarantine staged buffer without
                // synchronizing and propagate exact fatal error to outer runtime guard!
                const cudaError_t perr = cudaPeekAtLastError();
                guard.staged.clear();
                guard.committed = true;
                if (fatal_err_out) {
                    *fatal_err_out = (perr != cudaSuccess) ? perr : cudaErrorLaunchFailure;
                }
            } else {
                const cudaError_t perr = cudaPeekAtLastError();
                if (perr != cudaSuccess && fatal_err_out) *fatal_err_out = perr;
            }
            return nullptr;
        }
        try {
            guard.commit(ctx.sfb_cache);
        } catch (...) {
            // Host OOM while inserting into per-stream map: quarantine staged GPU buffer
            // without synchronizing and propagate fatal error.
            guard.staged.clear();
            guard.committed = true;
            if (fatal_err_out) *fatal_err_out = cudaErrorMemoryAllocation;
            return nullptr;
        }
        return dst;
    }

    CachedPlan* get_or_build_mxfp8_plan(
        StreamCtx& ctx, int M, int N, int K, bool out_bf16,
        const uint8_t* sfb_sw, const uint8_t* sfa_sw
    ) {
        AlgoKey key{M, N, K, out_bf16 ? 1 : 0, 0};
        auto it = ctx.plan_cache.find(key);
        if (it != ctx.plan_cache.end()) return &it->second;

        CachedPlan plan;
        if (p_desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layA, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layB, CUDA_R_8F_E4M3, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            const bool desc_ok =
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfb_sw, sizeof(sfb_sw)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfa_sw, sizeof(sfa_sw)) == CUBLAS_STATUS_SUCCESS;

            cublasLtMatmulPreference_t pref = nullptr;
            if (desc_ok && p_pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
                if (p_pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)) ==
                    CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t res[16];
                    int nres = 0;
                    if (p_heur(handle, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC,
                               pref, 16, res, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                            uint32_t sk = 0u;
                            size_t ret = 0;
                            if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &ret) ==
                                    CUBLAS_STATUS_SUCCESS &&
                                ret == sizeof(sk) && sk == 1u) {
                                plan.algo = res[i].algo;
                                int32_t aid = -1;
                                uint32_t tid = 0u;
                                size_t aret = 0, tret = 0;
                                if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &aret) ==
                                        CUBLAS_STATUS_SUCCESS &&
                                    aret == sizeof(aid)) {
                                    plan.algo_id = aid;
                                }
                                if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &tret) ==
                                        CUBLAS_STATUS_SUCCESS &&
                                    tret == sizeof(tid)) {
                                    plan.tile_id = static_cast<int32_t>(tid);
                                }
                                plan.valid = true;
                                break;
                            }
                        }
                    }
                }
                p_pref_destroy(pref);
            }
        }
        if (!plan.valid) {
            destroy_plan(plan);
            return nullptr;
        }
        auto ins = ctx.plan_cache.emplace(key, plan);
        return &ins.first->second;
    }

    CachedPlan* get_or_build_bf16_plan(StreamCtx& ctx, int M, int N, int K, bool out_bf16) {
        AlgoKey key{M, N, K, out_bf16 ? 1 : 0, 1};
        auto it = ctx.plan_cache.find(key);
        if (it != ctx.plan_cache.end()) return &it->second;

        CachedPlan plan;
        if (p_desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layA, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layB, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            p_lay_create(&plan.layC, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            const bool desc_ok =
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                p_desc_set(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS;

            cublasLtMatmulPreference_t pref = nullptr;
            if (desc_ok && p_pref_create(&pref) == CUBLAS_STATUS_SUCCESS) {
                if (p_pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes)) ==
                    CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulHeuristicResult_t res[16];
                    int nres = 0;
                    if (p_heur(handle, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC,
                               pref, 16, res, &nres) == CUBLAS_STATUS_SUCCESS) {
                        for (int i = 0; i < nres; ++i) {
                            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                            uint32_t sk = 0u;
                            size_t ret = 0;
                            if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &ret) ==
                                    CUBLAS_STATUS_SUCCESS &&
                                ret == sizeof(sk) && sk == 1u) {
                                plan.algo = res[i].algo;
                                int32_t aid = -1;
                                uint32_t tid = 0u;
                                size_t aret = 0, tret = 0;
                                if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &aid, sizeof(aid), &aret) ==
                                        CUBLAS_STATUS_SUCCESS &&
                                    aret == sizeof(aid)) {
                                    plan.algo_id = aid;
                                }
                                if (p_cfg_get(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof(tid), &tret) ==
                                        CUBLAS_STATUS_SUCCESS &&
                                    tret == sizeof(tid)) {
                                    plan.tile_id = static_cast<int32_t>(tid);
                                }
                                plan.valid = true;
                                break;
                            }
                        }
                    }
                }
                p_pref_destroy(pref);
            }
        }
        if (!plan.valid) {
            destroy_plan(plan);
            return nullptr;
        }
        auto ins = ctx.plan_cache.emplace(key, plan);
        return &ins.first->second;
    }

    void clear_stream(cudaStream_t stream) {
        auto it = stream_ctx.find(stream);
        if (it != stream_ctx.end()) {
            for (auto& kv : it->second.plan_cache) {
                if (kv.second.layA && p_lay_destroy) p_lay_destroy(kv.second.layA);
                if (kv.second.layB && p_lay_destroy) p_lay_destroy(kv.second.layB);
                if (kv.second.layC && p_lay_destroy) p_lay_destroy(kv.second.layC);
                if (kv.second.desc && p_desc_destroy) p_desc_destroy(kv.second.desc);
            }
            for (auto& kv : it->second.sfb_cache) {
                if (kv.second) (void)cudaFree(kv.second);
            }
            it->second.sfb_cache.clear();
            if (it->second.sfa_buf) (void)cudaFree(it->second.sfa_buf);
            if (it->second.workspace) (void)cudaFree(it->second.workspace);
            stream_ctx.erase(it);
        }
        if (stream_ctx.empty()) {
            if (handle && p_destroy) {
                (void)p_destroy(handle);
                handle = nullptr;
            }
            if (dl) {
                dlclose(dl);
                dl = nullptr;
            }
            p_create = nullptr; p_destroy = nullptr;
            p_desc_create = nullptr; p_desc_destroy = nullptr; p_desc_set = nullptr;
            p_lay_create = nullptr; p_lay_destroy = nullptr;
            p_pref_create = nullptr; p_pref_destroy = nullptr; p_pref_set = nullptr;
            p_heur = nullptr; p_cfg_get = nullptr; p_get_version = nullptr; p_matmul = nullptr;
            cublaslt_version = 0u;
            init_attempted = false;
            ready = false;
        }
    }
};

inline SuperbatchCublasLtState& sb_cublaslt_state() {
    static SuperbatchCublasLtState st;
    return st;
}

inline CublasLtStartupState probe_cublaslt_startup_state(
    bool cublaslt_enabled, const RowSplitConfig& cfg
) {
    CublasLtStartupState out{};
    out.requested       = cublaslt_enabled ? 1u : 0u;
    out.enable_fp32_out = cfg.enable_fp32_out ? 1u : 0u;
    out.policy          = static_cast<uint8_t>(cfg.policy);
    out.allow_k32_align = cfg.allow_k32_align ? 1u : 0u;
    out.row_split_mxfp8 = cfg.row_split_mxfp8;
    out.row_split_bf16  = cfg.row_split_bf16;
    out.min_m           = cfg.min_m;
    out.min_k           = cfg.min_k;
    if (cublaslt_enabled) {
        auto& st = sb_cublaslt_state();
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.ensure_init()) {
            out.available        = 1u;
            out.cublaslt_version = static_cast<uint32_t>(st.cublaslt_version);
        }
    }
    return out;
}

struct WarmShapeEntry {
    const uint8_t* w_weight = nullptr;
    const uint8_t* w_scale  = nullptr;
    int  N         = 0;
    int  K         = 0;
    int  w_row_off = 0;
    bool out_bf16  = true; // true for wq_a/wkv/wq_b/shared_w1w3, false (FP32-out) for wo_b/shared_w2!
};

// Prewarm cuBLASLt heuristics & cubins across M in {256, 512, 1024, 2048, 4096, 8192, 16384}
// for BOTH BF16-out and FP32-out (`wo_b`, `shared_w2`) shapes!
inline cudaError_t prewarm_superbatch_cublaslt(
    const WarmShapeEntry* entries,
    size_t num_entries,
    const uint8_t* d_dummy_act_fp8,
    const uint8_t* d_dummy_act_scale,
    void* d_dummy_out,
    int max_M,
    cudaStream_t stream,
    bool* warmed_all_out = nullptr
) {
    if (warmed_all_out) *warmed_all_out = false;
    if (max_M < 129 || !d_dummy_act_fp8 || !d_dummy_act_scale || !d_dummy_out) return cudaSuccess;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess) return cap_err;
    if (cap_st == cudaStreamCaptureStatusInvalidated) return cudaErrorStreamCaptureInvalidated;
    if (cap_st != cudaStreamCaptureStatusNone) return cudaSuccess;
    auto& st = sb_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_init()) return cudaSuccess;
    auto* ctx = st.get_stream_ctx(stream);
    if (!ctx) return cudaPeekAtLastError();

    // Pre-size sfa_buf for max_M x K=5120 so zero allocations occur during live prefill
    {
        const int m_pad = ((max_M + 127) / 128) * 128;
        const int k_tiles = ((5120 >> 5) + 3) / 4;
        if (!st.ensure_sfa_buf(*ctx, static_cast<size_t>(m_pad) * static_cast<size_t>(k_tiles) * 4u)) {
            return cudaPeekAtLastError();
        }
    }

    struct UniqShape { int n, k; bool out_bf16; const uint8_t* sfb; };
    std::vector<UniqShape> uniq;
    SuperbatchCublasLtState::SfbStageGuard guard(stream);
    guard.staged.reserve(num_entries);
    if (const cudaError_t pending = cudaPeekAtLastError(); pending != cudaSuccess) return pending;
    for (size_t i = 0; i < num_entries; ++i) {
        const auto& e = entries[i];
        if (!e.w_weight || !e.w_scale || (e.N & 15) != 0 || (e.K & 31) != 0 || (e.w_row_off & 31) != 0) {
            continue;
        }
        const int k_blks = e.K >> 5;
        const uint8_t* w_sc_ptr = e.w_scale + static_cast<size_t>(e.w_row_off >> 5) * k_blks;
        uint8_t* sfb_sw = st.stage_or_find_sfb_async(*ctx, w_sc_ptr, e.N, e.K, stream, guard);
        if (!sfb_sw) {
            const cudaError_t perr = cudaPeekAtLastError();
            const cudaError_t rerr = guard.rollback_sync();
            return (perr != cudaSuccess) ? perr : rerr;
        }
        bool seen = false;
        for (const auto& u : uniq) {
            if (u.n == e.N && u.k == e.K && u.out_bf16 == e.out_bf16) { seen = true; break; }
        }
        if (!seen) uniq.push_back({e.N, e.K, e.out_bf16, sfb_sw});
    }

    if (ctx->sfa_buf) {
        for (const auto& u : uniq) {
            for (size_t wi = 0; wi < kNumWarmMs; ++wi) {
                const int wm = kWarmMs[wi];
                if (wm > max_M) continue;
                (void)st.get_or_build_mxfp8_plan(*ctx, wm, u.n, u.k, u.out_bf16, u.sfb, ctx->sfa_buf);
            }
        }
    }
    const cudaError_t serr = cudaStreamSynchronize(stream);
    if (serr != cudaSuccess) {
        // Fence failed: quarantine staged buffers without freeing and propagate error!
        guard.staged.clear();
        guard.committed = true;
        return serr;
    }
    guard.commit(ctx->sfb_cache);
    if (warmed_all_out) *warmed_all_out = true;
    return cudaSuccess;
}

// Execute a single unsplit cuBLASLt VEC32_UE8M0 MXFP8 GEMM (supports BOTH BF16-out & FP32-out!)
inline bool launch_prefill_cublaslt_mxfp8_single(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const uint8_t* w_weight,
    const uint8_t* w_scale,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off,
    cudaStream_t stream,
    bool act_scale_already_swizzled = false,
    bool* fatal_out = nullptr,
    cudaError_t* fatal_err_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    if (fatal_err_out) *fatal_err_out = cudaSuccess;
    if (M < 129 || (N & 15) != 0 || (K & 31) != 0 || (w_row_off & 31) != 0) return false;
    if (!d_act_fp8 || !d_act_scale || !w_weight || !w_scale || !d_out) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    auto& st = sb_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (allow_alloc) {
        if (!st.ensure_init()) return false;
    } else if (!st.ready) {
        return false;
    }
    auto* ctx = st.get_stream_ctx(stream, allow_alloc);
    if (!ctx) return false;

    const int k_blks  = K >> 5;
    const int m_pad   = ((M + 127) / 128) * 128;
    const int k_tiles = (k_blks + 3) / 4;

    const uint8_t* sfa_ptr = d_act_scale;
    if (!act_scale_already_swizzled) {
        const size_t sfa_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(k_tiles) * 4u;
        if (!st.ensure_sfa_buf(*ctx, sfa_bytes, allow_alloc)) return false;
        const int tot_a = m_pad * k_tiles;
        if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = perr;
            return false;
        }
        sb_swizzle_sfa_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(
            d_act_scale, ctx->sfa_buf, M, k_blks, m_pad, k_tiles);
        if (const cudaError_t lerr = cudaPeekAtLastError(); lerr != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = lerr;
            return false;
        }
        sfa_ptr = ctx->sfa_buf;
    }

    const uint8_t* w_ptr    = w_weight + static_cast<size_t>(w_row_off) * static_cast<size_t>(K);
    const uint8_t* w_sc_ptr = w_scale + static_cast<size_t>(w_row_off >> 5) * static_cast<size_t>(k_blks);
    cudaError_t sfb_err = cudaSuccess;
    uint8_t* sfb_sw = st.get_or_swizzle_sfb(*ctx, w_sc_ptr, N, K, stream, &sfb_err, allow_alloc);
    if (!sfb_sw) {
        if (sfb_err != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = sfb_err;
        }
        return false;
    }

    auto* plan = st.get_or_build_mxfp8_plan(*ctx, M, N, K, out_bf16, sfb_sw, sfa_ptr);
    if (!plan || !plan->valid) return false;

    const SuperbatchCublasLtState::AlgoKey pkey{M, N, K, out_bf16 ? 1 : 0, 0};
    if (!st.bind_mxfp8_scales(*ctx, pkey, plan, sfb_sw, sfa_ptr)) return false;

    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cst = st.p_matmul(
        st.handle, plan->desc,
        &alpha, w_ptr, plan->layA, d_act_fp8, plan->layB,
        &beta, d_out, plan->layC, d_out, plan->layC,
        &plan->algo, ctx->workspace, st.workspace_bytes, stream);
    if (cst == CUBLAS_STATUS_EXECUTION_FAILED || cst == CUBLAS_STATUS_INTERNAL_ERROR) {
        if (fatal_out) *fatal_out = true;
    }
    return (cst == CUBLAS_STATUS_SUCCESS);
}

// L2-Resident `ROW_SPLIT=4096` Dense MXFP8 Prefill Wrapper (`0-ULP` bit-exact!).
// Splits eligible `M >= cfg.min_m` GEMMs into `ceil(M / row_split)` zero-copy
// pointer-offset launches of `row_split` rows (`4096 * 5120 = 21 MB <= 24 MiB L2`)
// writing directly into `d_out`, with a single upfront 128x4 SFA swizzle!
// Also enables `cuBLASLt FP32-out` (`out_bf16 == false`, e.g. `wo_b`, `shared_w2`)!
inline bool launch_prefill_rowsplit_mxfp8(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const uint8_t* w_weight,
    const uint8_t* w_scale,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off,
    cudaStream_t stream,
    const RowSplitConfig& cfg = frozen_rowsplit_config(),
    bool act_scale_already_swizzled = false,
    bool* fatal_out = nullptr,
    cudaError_t* fatal_err_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    if (fatal_err_out) *fatal_err_out = cudaSuccess;
    if (!out_bf16 && !cfg.enable_fp32_out) return false;
    if (!cfg.allow_k32_align && (K & 127) != 0) return false;
    if (M < 129 || (N & 15) != 0 || (K & 31) != 0 || (w_row_off & 31) != 0) return false;
    if (!d_act_fp8 || !d_act_scale || !w_weight || !w_scale || !d_out) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    // Acquire lock ONCE after capture/arg validation: resolve version, swizzle SFA once, dispatch!
    auto& st = sb_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (allow_alloc) {
        if (!st.ensure_init()) return false;
    } else if (!st.ready) {
        return false;
    }
    auto* ctx = st.get_stream_ctx(stream, allow_alloc);
    if (!ctx) return false;

    const int slice_rows = select_row_split_size(
        M, K, cfg.row_split_mxfp8, cfg.min_m, cfg.min_k, N, out_bf16, cfg.policy, st.cublaslt_version);

    const int k_blks  = K >> 5;
    const int m_pad   = ((M + 127) / 128) * 128;
    const int k_tiles = (k_blks + 3) / 4;

    const uint8_t* sfa_sw_base = d_act_scale;
    if (!act_scale_already_swizzled) {
        const size_t sfa_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(k_tiles) * 4u;
        if (!st.ensure_sfa_buf(*ctx, sfa_bytes, allow_alloc)) return false;
        const int tot_a = m_pad * k_tiles;
        if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = perr;
            return false;
        }
        sb_swizzle_sfa_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(
            d_act_scale, ctx->sfa_buf, M, k_blks, m_pad, k_tiles);
        if (const cudaError_t lerr = cudaPeekAtLastError(); lerr != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = lerr;
            return false;
        }
        sfa_sw_base = ctx->sfa_buf;
    }

    const uint8_t* w_ptr    = w_weight + static_cast<size_t>(w_row_off) * static_cast<size_t>(K);
    const uint8_t* w_sc_ptr = w_scale + static_cast<size_t>(w_row_off >> 5) * static_cast<size_t>(k_blks);
    cudaError_t sfb_err = cudaSuccess;
    uint8_t* sfb_sw = st.get_or_swizzle_sfb(*ctx, w_sc_ptr, N, K, stream, &sfb_err, allow_alloc);
    if (!sfb_sw) {
        if (sfb_err != cudaSuccess) {
            if (fatal_out) *fatal_out = true;
            if (fatal_err_out) *fatal_err_out = sfb_err;
        }
        return false;
    }

    const size_t out_elem_bytes = out_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    uint8_t* out_bytes = static_cast<uint8_t*>(d_out);
    const float alpha = 1.0f, beta = 0.0f;

    const int step = (slice_rows >= M) ? M : slice_rows;
    for (int r0 = 0; r0 < M; r0 += step) {
        const int cur_m = std::min(step, M - r0);
        const uint8_t* a_slice  = d_act_fp8 + static_cast<size_t>(r0) * static_cast<size_t>(K);
        const uint8_t* sc_slice = sfa_sw_base + swizzled_sfa_byte_offset(r0, K);
        void* c_slice = out_bytes + static_cast<size_t>(r0) * static_cast<size_t>(N) * out_elem_bytes;

        auto* plan = st.get_or_build_mxfp8_plan(*ctx, cur_m, N, K, out_bf16, sfb_sw, sc_slice);
        const SuperbatchCublasLtState::AlgoKey pkey{cur_m, N, K, out_bf16 ? 1 : 0, 0};
        if (!st.bind_mxfp8_scales(*ctx, pkey, plan, sfb_sw, sc_slice)) return false;

        cublasStatus_t cst = st.p_matmul(
            st.handle, plan->desc,
            &alpha, w_ptr, plan->layA, a_slice, plan->layB,
            &beta, c_slice, plan->layC, c_slice, plan->layC,
            &plan->algo, ctx->workspace, st.workspace_bytes, stream);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            if (cst == CUBLAS_STATUS_EXECUTION_FAILED || cst == CUBLAS_STATUS_INTERNAL_ERROR) {
                if (fatal_out) *fatal_out = true;
            }
            return false;
        }
    }
    return true;
}

// Single unsplit cuBLASLt BF16 GEMM (supports BF16-out & FP32-out)
inline bool launch_prefill_cublaslt_bf16_single(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    void* d_y,
    bool out_bf16,
    int M, int N, int K,
    float scale_out,
    cudaStream_t stream,
    bool* fatal_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    if (M < 129 || N < 64 || (K & 31) != 0 || (N & 15) != 0) return false;
    if (!d_x || !d_w || !d_y) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    auto& st = sb_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (allow_alloc) {
        if (!st.ensure_init()) return false;
    } else if (!st.ready) {
        return false;
    }
    auto* ctx = st.get_stream_ctx(stream, allow_alloc);
    if (!ctx) return false;

    auto* plan = st.get_or_build_bf16_plan(*ctx, M, N, K, out_bf16);
    if (!plan || !plan->valid) return false;

    const float alpha = scale_out, beta = 0.0f;
    cublasStatus_t cst = st.p_matmul(
        st.handle, plan->desc,
        &alpha, d_w, plan->layA, d_x, plan->layB,
        &beta, d_y, plan->layC, d_y, plan->layC,
        &plan->algo, ctx->workspace, st.workspace_bytes, stream);
    if (cst == CUBLAS_STATUS_EXECUTION_FAILED || cst == CUBLAS_STATUS_INTERNAL_ERROR) {
        if (fatal_out) *fatal_out = true;
    }
    return (cst == CUBLAS_STATUS_SUCCESS);
}

// L2-Resident ROW_SPLIT Dense BF16 Prefill Wrapper (`0-ULP` bit-exact!).
// Default `row_split_bf16 = 2048` (`2048 * 5120 * 2B = 21 MB <= 24 MiB L2`).
inline bool launch_prefill_rowsplit_bf16(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    void* d_y,
    bool out_bf16,
    int M, int N, int K,
    float scale_out,
    cudaStream_t stream,
    const RowSplitConfig& cfg = frozen_rowsplit_config(),
    bool* fatal_out = nullptr,
    bool allow_alloc = true
) {
    if (fatal_out) *fatal_out = false;
    // On GB10 cuBLASLt, unsplit BF16 GEMMs (`comp_wkv`, `router`) are >= 1.00x faster than
    // 2048-row splitting; split only when caller explicitly selects kForceMinK / kForceAllM.
    const int slice_rows = (cfg.policy == RowSplitPolicy::kGb10CublasLtAuto)
        ? M
        : select_row_split_size(M, K, cfg.row_split_bf16, cfg.min_m, cfg.min_k, N, out_bf16, cfg.policy);
    if (slice_rows >= M) {
        return launch_prefill_cublaslt_bf16_single(d_x, d_w, d_y, out_bf16, M, N, K, scale_out, stream, fatal_out, allow_alloc);
    }

    const size_t out_elem_bytes = out_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    uint8_t* y_bytes = static_cast<uint8_t*>(d_y);
    for (int r0 = 0; r0 < M; r0 += slice_rows) {
        const int cur_m = std::min(slice_rows, M - r0);
        const __nv_bfloat16* x_slice = d_x + static_cast<size_t>(r0) * static_cast<size_t>(K);
        void* y_slice = y_bytes + static_cast<size_t>(r0) * static_cast<size_t>(N) * out_elem_bytes;
        if (!launch_prefill_cublaslt_bf16_single(x_slice, d_w, y_slice, out_bf16, cur_m, N, K, scale_out, stream, fatal_out, allow_alloc)) {
            return false;
        }
    }
    return true;
}

inline void clear_superbatch_cublaslt_stream(cudaStream_t stream) {
    auto& st = sb_cublaslt_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.clear_stream(stream);
}

#endif // defined(__linux__)
#endif // defined(__CUDACC__)

} // namespace ds41::prefill_sb
