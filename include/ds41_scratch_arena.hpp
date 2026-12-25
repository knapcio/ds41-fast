#pragma once

// ============================================================================
// include/ds41_scratch_arena.hpp — Typed Two-Pass Prefill Scratch Arena
//   (`DS41_PF_SCRATCH`, default 0; 0-ULP Bit-Exact, CUDA-Graph Safe)
//
// Aliases large runtime scratch buffers with strictly disjoint lifetimes into
// one 256-byte-aligned backing allocation created once in Ds41Tp4Runtime::init()
// (fixed pointers for the entire runtime lifetime, so CUDA Graphs and TMA
// descriptors see identical pointer stability as separate allocations).
//
// Disjoint phases (verified across Single-Batch, Ping-Pong Mode 1/2/Hybrid16k,
// CQSP-64, Decode + CUDA Graph, DSpark, Prefill Slice, Early Work, GLP, Vision):
//   Phase 1   (Attention base):      d_q_local_, d_o_local_, d_o_mid_local_,
//                                    d_qr_, d_kv_win_cur_
//   Phase 2a1 (Compressed KV write): d_comp_ckv_, d_comp_cscore_, d_comp_latent_
//   Phase 2a2 (Indexer + lctx):      d_iq_, d_iq_packed_, d_iw_,
//                                    d_lctx_ord_scores_, d_lctx_blk_max_
//   Phase 2b  (Flash split-K):       d_flash_split_o_, d_flash_split_ml_
//   Phase 3   (Engram KV proj):      d_engram_kv_
//   Phase 4   (MoE):                 base: d_shared_gate_, d_shared_act_
//                                    seq-shared: d_shared_out_ || d_shared_up_
//                                    seq-routed: d_moe_pair_out_ || d_moe_out_band_
//
// Buffers intentionally kept OUTSIDE the arena (22 buffers aliased inside arena,
// ~992 MiB/rank net saved = ~3.88 GiB across TP4 at max_batch_tokens=16384):
//   - Paired-32K swappable MoE activation slabs: d_moe_act_fp8_, d_moe_act_sc_
//     (independently cudaMalloc/cudaFree'd so paired-32K can upgrade to 2x slabs
//     without freeing interior arena pointers).
//   - Persistent/cross-phase state: d_h4_a/b_, d_sub_out*, d_x_norm_, d_act_fp8/scale_,
//     d_comp_topk*, d_cand_blocks*, d_c4_*, d_batch_win_prev_, d_router_*.
//   - Cross-layer Cyclic-4 CQSP-64 retained local top-k: dedicated d_c4_local_topk_ /
//     d_c4_local_topk_n_ (~8 MiB at 16K) allocated outside the arena when DS41_PF_SCRATCH=1,
//     because d_o_local_ aliases Phase 4 MoE across layers.
//   - Ping-pong Stage-4 cross-microbatch live buffers: d_shared_act_fp8/sc_
//     (written by mbA before mbB runs run_mb_wob_mhc_router_pack).
//   - Pre-staged decode Engram inputs: d_engram_rows_, d_engram_rows_l14_
//     (populated before layer 0, read at layer 1/14).
//   - Async HFD consumer buffer: d_logits_local_ (read on s_aux_ after verify).
//   - Self-zeroing radix histograms/counters: d_lctx_hist0/1_, d_lctx_out/piv_cnt_.
// ============================================================================

#include "ds41_config.h"
#include "ds41_kv_layout.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace ds41::scratch_arena {

inline constexpr size_t kAlign = 256u;
inline constexpr size_t kPackedIndexQueryBytes = 2176u; // sizeof(ds41::longctx::PackedIndexQuery)
inline constexpr size_t kEngramChunkCap = 2304u;        // ds41::engram_dedup_p24d::kMaxEngramDedupChunk
inline constexpr size_t kEngramKvOutDim = static_cast<size_t>(kHcMult + 1) * static_cast<size_t>(kHiddenSize);

inline constexpr bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) {
        out = 0u;
        return false;
    }
    out = a * b;
    return true;
}

inline constexpr bool checked_add(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max() - a)) {
        out = 0u;
        return false;
    }
    out = a + b;
    return true;
}

inline constexpr bool checked_align_up(size_t bytes, size_t& out) noexcept {
    if (bytes > (std::numeric_limits<size_t>::max() - (kAlign - 1u))) {
        out = 0u;
        return false;
    }
    out = (bytes + (kAlign - 1u)) & ~(kAlign - 1u);
    return true;
}

inline constexpr bool kDefaultPfScratch = true;

inline constexpr bool pf_scratch_value_recognised(const char* raw) noexcept {
    return ds41::bool_value_recognised(raw);
}

inline constexpr bool parse_pf_scratch_env(const char* raw, bool default_val = kDefaultPfScratch) noexcept {
    return ds41::parse_bool_with_default(raw, default_val);
}

inline bool env_pf_scratch() noexcept {
    return parse_pf_scratch_env(std::getenv("DS41_PF_SCRATCH"));
}

// Mix DS41_PF_SCRATCH independently into the cluster startup agreement digest.
// Leaves the digest bit-identical to shipped v0.8.0 when disabled (0), and
// distinguishes enabled (1) without XOR-cancellation risk.
inline constexpr uint64_t mix_startup_digest(uint64_t h, bool enabled) noexcept {
    if (!enabled) return h;
    return (h ^ 0x5C8A7C4A7F4A7C15ULL) * 1099511628211ULL;
}

struct ScratchArena {
    bool     measuring = true;
    bool     failed    = false;
    size_t   cursor    = 0u;
    size_t   peak      = 0u;
    size_t   separate  = 0u;
    uint8_t* base      = nullptr;
    std::vector<std::pair<size_t, size_t>>* spans = nullptr; // offset and bytes of every buffer, in binding order

    size_t mark() const noexcept { return cursor; }

    bool reset(size_t pos) noexcept {
        if (failed || pos > peak) {
            failed = true;
            return false;
        }
        cursor = pos;
        return true;
    }

    bool advance_to(size_t pos) noexcept {
        if (failed || pos > peak) {
            failed = true;
            return false;
        }
        cursor = pos;
        return true;
    }

    bool begin_bind(uint8_t* backing) noexcept {
        if (failed) return false;
        if (backing != nullptr && (reinterpret_cast<uintptr_t>(backing) & (kAlign - 1u)) != 0u) {
            failed = true;
            return false;
        }
        measuring = false;
        cursor = 0u;
        base = backing;
        return true;
    }

    template <class T, class FallbackAlloc>
    bool bind(T*& ptr, size_t count, const char* tag, FallbackAlloc&& fallback) {
        if (failed) return false;
        size_t raw_bytes = 0u;
        size_t aligned   = 0u;
        if (!checked_mul(count, sizeof(T), raw_bytes) ||
            !checked_align_up(raw_bytes, aligned)) {
            failed = true;
            return false;
        }
        if (measuring) {
            size_t next_sep = 0u;
            size_t next_cur = 0u;
            if (!checked_add(separate, aligned, next_sep) ||
                !checked_add(cursor, aligned, next_cur)) {
                failed = true;
                return false;
            }
            if (spans) spans->emplace_back(cursor, aligned);
            separate = next_sep;
            cursor   = next_cur;
            if (cursor > peak) peak = cursor;
            return true;
        }
        if (base != nullptr) {
            if (cursor > peak || aligned > (peak - cursor)) {
                failed = true;
                return false;
            }
            ptr = reinterpret_cast<T*>(base + cursor);
            cursor += aligned;
            return true;
        }
        if (!fallback(&ptr, raw_bytes, tag)) {
            failed = true;
            return false;
        }
        return true;
    }

    size_t saved_bytes() const noexcept {
        return (separate > peak) ? (separate - peak) : 0u;
    }
};

struct RuntimeScratchDims {
    size_t max_m                = 0u;
    size_t max_m_pad4           = 0u;
    size_t max_pairs            = 0u;
    size_t o_local_rows         = 0u; // o_local_rows() below
    size_t hidden_size          = 0u;
    size_t heads_local          = 0u;
    size_t head_dim             = 0u;
    size_t q_lora_rank          = 0u;
    size_t o_mid_local_dim      = 0u;
    size_t idx_heads            = 0u;
    size_t idx_head_dim         = 0u;
    size_t lctx_max_m           = 0u;
    size_t lctx_max_c_len       = 0u;
    size_t cand_block_size      = 0u;
    size_t flash_split_rows     = 0u;
    size_t eng_chunk            = 0u;
    size_t eng_kv_out_dim       = 0u;
    size_t inter_rank           = 0u;
    size_t shared_inter_max     = 0u;
    size_t moe_pair_out_rows    = 0u;
};

template <class Bf16T, class PackedIqT>
struct RuntimeScratchPtrs {
    // Phase 1: Attention base
    Bf16T*     q_local       = nullptr;
    Bf16T*     o_local       = nullptr;
    Bf16T*     o_mid_local   = nullptr;
    Bf16T*     qr            = nullptr;
    Bf16T*     kv_win_cur    = nullptr;
    // Phase 2a1: Compressed KV write
    float*     comp_ckv      = nullptr;
    float*     comp_cscore   = nullptr;
    Bf16T*     comp_latent   = nullptr;
    // Phase 2a2: Indexer + long-context score/block-max scratch
    Bf16T*     iq            = nullptr;
    PackedIqT* iq_packed     = nullptr;
    float*     iw            = nullptr;
    uint32_t*  lctx_ord      = nullptr;
    uint32_t*  lctx_blk_max  = nullptr;
    // Phase 2b: FlashAttn split-K scratch
    float*     flash_split_o  = nullptr;
    float*     flash_split_ml = nullptr;
    // Phase 3: Engram KV projection output
    Bf16T*     engram_kv     = nullptr;
    // Phase 4: MoE (base + sequential shared union + disjoint routed union)
    // Note: d_moe_act_fp8_ and d_moe_act_sc_ are intentionally excluded from the
    // arena so paired-32K (28b) can transactionally swap them to 2x slabs via cudaFree.
    float*     shared_gate   = nullptr;
    Bf16T*     shared_act    = nullptr;
    float*     shared_out    = nullptr;
    float*     shared_up     = nullptr;
    float*     moe_pair_out  = nullptr;
    float*     moe_out_band  = nullptr;
};

// Single source of truth for the 4-phase runtime scratch arena layout.
// Used identically in Ds41Tp4Runtime::init(), RAM-floor sizing, and host unit tests.
template <class Bf16T, class PackedIqT, class FallbackAlloc>
bool bind_runtime_scratch_arena(
    ScratchArena& arena,
    const RuntimeScratchDims& d,
    RuntimeScratchPtrs<Bf16T, PackedIqT>& p,
    FallbackAlloc&& fallback
) {
    if (d.cand_block_size == 0u) {
        arena.failed = true;
        return false;
    }
    auto mul2 = [&](size_t a, size_t b, size_t& out) -> bool {
        if (!checked_mul(a, b, out)) {
            arena.failed = true;
            return false;
        }
        return true;
    };
    auto mul3 = [&](size_t a, size_t b, size_t c, size_t& out) -> bool {
        size_t ab = 0u;
        return mul2(a, b, ab) && mul2(ab, c, out);
    };
    auto bind2 = [&](auto*& ptr, size_t a, size_t b, const char* tag) -> bool {
        size_t n = 0u;
        return mul2(a, b, n) && arena.bind(ptr, n, tag, fallback);
    };
    auto bind3 = [&](auto*& ptr, size_t a, size_t b, size_t c, const char* tag) -> bool {
        size_t n = 0u;
        return mul3(a, b, c, n) && arena.bind(ptr, n, tag, fallback);
    };

    // Phase 1 (Attention base): live across KV write, Indexer, FlashAttn, WO-A.
    if (!bind3(p.q_local, d.max_m_pad4, d.heads_local, d.head_dim, "d_q_local") ||
        !bind3(p.o_local, d.o_local_rows, d.heads_local, d.head_dim, "d_o_local") ||
        !bind2(p.o_mid_local, d.max_m_pad4, d.o_mid_local_dim, "d_o_mid_local") ||
        !bind2(p.qr, d.max_m_pad4, d.q_lora_rank, "d_qr") ||
        !bind2(p.kv_win_cur, d.max_m_pad4, d.head_dim, "d_kv_win_cur")) {
        return false;
    }
    const size_t attn_mark = arena.mark();

    // Phase 2a1 (Compressed KV write): joins comm_stream_ before Indexer starts.
    if (!bind2(p.comp_ckv, d.max_m_pad4, d.head_dim, "d_comp_ckv") ||
        !bind2(p.comp_cscore, d.max_m_pad4, d.head_dim, "d_comp_cscore") ||
        !bind2(p.comp_latent, d.max_m_pad4, d.head_dim, "d_comp_latent")) {
        return false;
    }

    // Phase 2a2 (Indexer + long-context scores/block-max): runs after CompKV, before FlashAttn.
    if (!arena.reset(attn_mark)) return false;
    if (!bind3(p.iq, d.max_m_pad4, d.idx_heads, d.idx_head_dim, "d_iq") ||
        !arena.bind(p.iq_packed, d.max_m, "d_iq_packed", fallback) ||
        !bind2(p.iw, d.max_m, d.idx_heads, "d_iw") ||
        !bind2(p.lctx_ord, d.lctx_max_m, d.lctx_max_c_len, "d_lctx_ord_scores") ||
        !bind2(p.lctx_blk_max, d.lctx_max_m, d.lctx_max_c_len / d.cand_block_size, "d_lctx_blk_max")) {
        return false;
    }

    // Phase 2b (FlashAttn split-K): runs after Indexer finishes writing topk/cand blocks.
    if (!arena.reset(attn_mark)) return false;
    if (!bind3(p.flash_split_o, d.flash_split_rows, d.heads_local, d.head_dim, "d_flash_split_o") ||
        !bind3(p.flash_split_ml, d.flash_split_rows, d.heads_local, 2u, "d_flash_split_ml")) {
        return false;
    }

    // Phase 3 (Engram KV projection): runs at L1/L14 entry before Attention or MoE.
    if (!arena.reset(0u)) return false;
    if (!bind2(p.engram_kv, d.eng_chunk, d.eng_kv_out_dim, "d_engram_kv")) {
        return false;
    }

    // Phase 4 (MoE): runs after Attention joins; shared on s_aux_ may overlap routed on stream_.
    if (!arena.reset(0u)) return false;
    if (!bind2(p.shared_gate, d.max_m, d.shared_inter_max, "d_shared_gate") ||
        !bind2(p.shared_act, d.max_m, d.shared_inter_max, "d_shared_act")) {
        return false;
    }

    // Phase 4-shared-seq: shared_w3 -> d_shared_up_ -> swiglu completes before shared_w2 writes d_shared_out_.
    const size_t sh_mark = arena.mark();
    if (!bind2(p.shared_out, d.max_m_pad4, d.hidden_size, "d_shared_out")) return false;
    const size_t sh_end_a = arena.mark();
    if (!arena.reset(sh_mark)) return false;
    if (!bind2(p.shared_up, d.max_m, d.shared_inter_max, "d_shared_up")) return false;
    const size_t sh_end_b = arena.mark();
    if (!arena.advance_to(std::max(sh_end_a, sh_end_b))) return false;

    // Phase 4-routed-seq: d_moe_out_band_ (CSR hist / prefill W2) never overlaps d_moe_pair_out_ (decode W2).
    const size_t rt_mark = arena.mark();
    if (!bind2(p.moe_pair_out, d.moe_pair_out_rows, d.hidden_size, "d_moe_pair_out")) return false;
    const size_t rt_end_a = arena.mark();
    if (!arena.reset(rt_mark)) return false;
    if (!bind2(p.moe_out_band, d.max_m, 1024u, "d_moe_out_band")) return false;
    const size_t rt_end_b = arena.mark();
    if (!arena.advance_to(std::max(rt_end_a, rt_end_b))) return false;

    return true;
}

// DS41_SCRATCH_FIT (on): one rank sizes d_o_local_ and the pair rows for the passes it has. 0 gives both a full chunk.
// With expert offload it also leaves out Engram buffers that no pass uses (engram_p32k_dbuf::offload_spare_mib()).
inline bool env_scratch_fit() noexcept {
    return ds41::parse_bool_with_default(std::getenv("DS41_SCRATCH_FIT"), true);
}

// Rows of d_o_local_. Two to four ranks put the token window, the exchange and the DSpark taps of a whole chunk into it.
// One rank does not: a chunk writes its attention output straight to MXFP8, and what is left is the output of up to 23
// rows, the drafter with a block per slot, and the input that the mHC kernel of a prefill layer hands to its own CTAs
// (15 MiB, 96 CTAs of 16 rows).
inline constexpr size_t kOLocalFitRows = 256u; // 16 MiB with 64 heads
inline constexpr size_t o_local_rows(size_t max_m_pad4, size_t max_slots, int world_size, bool fit) noexcept {
    const size_t draft = max_slots * static_cast<size_t>(kv_layout::kMaxSpecK + 1);
    const size_t need  = ((draft > kOLocalFitRows ? draft : kOLocalFitRows) + 3u) / 4u * 4u;
    return world_size == 1 && fit && need < max_m_pad4 ? need : max_m_pad4;
}

// Canonical runtime scratch geometry matching Ds41Tp4Runtime::init() for any valid world size
// (TP1..TP4) and bound weight dimensions. Attention buffers fit the widest rank.
inline RuntimeScratchDims make_runtime_scratch_dims(
    size_t max_batch_tokens,
    size_t max_slots = 64u,
    size_t max_model_len = static_cast<size_t>(kMaxCtx),
    size_t world_size = static_cast<size_t>(kWorldSize),
    size_t inter_rank = 0u,
    size_t shared_inter_max = static_cast<size_t>(kMoeInterSize),
    size_t hidden_size = static_cast<size_t>(kHiddenSize),
    bool fit = true
) noexcept {
    // Fail-safe conservatively to W=1 if an unexpected world size is passed.
    const size_t W = (world_size >= 1u && world_size <= 4u) ? world_size : 1u;
    const tp::AttnShard attn = tp::max_attn_shard(static_cast<int>(W));
    const size_t eff_inter = (inter_rank > 0u) ? inter_rank : (static_cast<size_t>(kMoeInterSize) / W);
    const size_t eff_shared = std::max<size_t>(shared_inter_max, static_cast<size_t>(kMoeInterSize));

    RuntimeScratchDims d{};
    const size_t max_m = static_cast<size_t>(tp::sp_alloc_rows(static_cast<int64_t>(max_batch_tokens), static_cast<int>(W)));
    const size_t max_m_pad4 = ((max_m + 3u) / 4u) * 4u;
    const size_t lctx_c = (max_model_len + 63u) & ~size_t(63u);
    size_t lctx_m = (lctx_c > 131072u) ? 16u : 32u;
    if (lctx_m > max_m) lctx_m = max_m;

    d.max_m             = max_m;
    d.max_m_pad4        = max_m_pad4;
    d.max_pairs         = max_m * static_cast<size_t>(kTopK);
    d.o_local_rows      = o_local_rows(max_m_pad4, max_slots, static_cast<int>(W), fit);
    d.hidden_size       = hidden_size;
    d.heads_local       = static_cast<size_t>(attn.heads);
    d.head_dim          = static_cast<size_t>(kHeadDim);
    d.q_lora_rank       = static_cast<size_t>(kQLoraRank);
    d.o_mid_local_dim   = static_cast<size_t>(attn.o_mid);
    d.idx_heads         = static_cast<size_t>(kIndexHeads);
    d.idx_head_dim      = static_cast<size_t>(kIndexHeadDim);
    d.lctx_max_m        = lctx_m;
    d.lctx_max_c_len    = lctx_c;
    d.cand_block_size   = static_cast<size_t>(kCandidateBlockSize);
    d.flash_split_rows  = std::max<size_t>(512u, std::min<size_t>(max_m, 384u) * 3u);
    d.eng_chunk         = std::min<size_t>(max_m, kEngramChunkCap);
    d.eng_kv_out_dim    = kEngramKvOutDim;
    d.inter_rank        = eff_inter;
    d.shared_inter_max  = eff_shared;
    d.moe_pair_out_rows = moe_w2::pair_out_rows(static_cast<int>(eff_inter), max_m, max_slots, hidden_size, fit);
    return d;
}

inline RuntimeScratchDims make_tp4_scratch_dims(
    size_t max_batch_tokens,
    size_t max_slots = 64u,
    size_t max_model_len = static_cast<size_t>(kMaxCtx),
    size_t inter_rank = static_cast<size_t>(kMoeInterPerRank),
    size_t shared_inter_max = static_cast<size_t>(kMoeInterSize),
    size_t hidden_size = static_cast<size_t>(kHiddenSize)
) noexcept {
    return make_runtime_scratch_dims(
        max_batch_tokens, max_slots, max_model_len, static_cast<size_t>(kWorldSize),
        inter_rank, shared_inter_max, hidden_size);
}

// Dedicated persistent storage for cross-layer Cyclic-4 CQSP-64 local top-k
// allocated outside the arena when DS41_PF_SCRATCH=1 (~8.02 MiB at 16K on four ranks).
// Holds one rank's rows, so three ranks need a third of the chunk.
inline constexpr size_t c4_local_topk_bytes(size_t max_m, int world_size = kWorldSize) noexcept {
    const size_t c4_sp_cap = static_cast<size_t>(
        tp::sp_stride(static_cast<int64_t>(max_m), tp::sp_layout_world(world_size)));
    return c4_sp_cap * (static_cast<size_t>(kIndexTopK) + 1u) * sizeof(int32_t);
}

} // namespace ds41::scratch_arena
