#pragma once
#include "ds41_c1_decode.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_tp2_cold_shield.hpp"

namespace ds41::p17g {

// ============================================================================
// Part 1: Low-M Decode Attention Head-Split Policy (`1x16`, `2x8`, `4x4`)
//
// Each attention head in `lctx_csa2_flash_decode_cqsp_splitk_kernel` is 100%
// mathematically independent. Splitting H_local=16 heads per TP4 rank into
// 2x8 (HEADS_PER_CTA=8) or 4x4 (HEADS_PER_CTA=4) multiplies CTA parallelism
// across GB10's 48 SMs at low M (M <= 12) while preserving 0-ULP bit-exact
// per-head accumulation order and BINV=1 invariance with ZERO extra VRAM.
// ============================================================================

enum class HeadSplitMode : uint8_t {
    Auto   = 0u, // Empirically optimal GB10 dispatch (default)
    Force16 = 1u, // 1x16 (legacy 16 heads/CTA)
    Force8  = 2u, // 2x8  (8 heads/CTA)
    Force4  = 3u, // 4x4  (4 heads/CTA)
};

inline HeadSplitMode parse_head_split_mode_str(const char* s) noexcept {
    if (!s || s[0] == '\0') return HeadSplitMode::Auto;
    // Trim leading whitespace
    while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) ++s;
    if (*s == '\0') return HeadSplitMode::Auto;

    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a && std::isspace(static_cast<unsigned char>(*a))) ++a;
        return (*a == '\0' && *b == '\0');
    };

    if (ieq(s, "auto")) return HeadSplitMode::Auto;
    if (ieq(s, "16") || ieq(s, "1x16") || ieq(s, "1") || ieq(s, "off") || ieq(s, "0")) {
        return HeadSplitMode::Force16;
    }
    if (ieq(s, "8") || ieq(s, "2x8") || ieq(s, "2")) {
        return HeadSplitMode::Force8;
    }
    if (ieq(s, "4") || ieq(s, "4x4")) {
        return HeadSplitMode::Force4;
    }
    return HeadSplitMode::Auto;
}

inline HeadSplitMode parse_head_split_env() noexcept {
    return parse_head_split_mode_str(std::getenv("DS41_DECODE_ATTN_HEAD_SPLIT"));
}

// 24 local heads (ranks 0 and 1 of three nodes) as two 16-head CTAs per split: [0,16) and [8,24), the
// second one storing its upper eight heads only. KV loads per row: 2x of one 16-head CTA, against 3x
// with 8-head CTAs, which cost about as much each.
inline constexpr bool decode_attn_tail_window(int H_local) noexcept { return H_local == 24; }

// Returns HEADS_PER_CTA in {4, 8, 16}.
// `H_local` must be a multiple of 8 for split-K CQSP decode attention.
// Guaranteed:
//   - M > 12 -> always 16 (unless explicitly forced via Force8 / Force4, or H_local == 24)
//   - Always divides H_local evenly (H_local % ret == 0), except 16 for 24 heads (decode_attn_tail_window)
//   - Only changes head ownership, never the number of softmax partials.
inline constexpr int select_decode_attn_heads_per_cta(
    int M,
    int H_local,
    int num_splits,
    int ratio,
    int max_pos,
    HeadSplitMode mode = HeadSplitMode::Auto
) noexcept {
    if (H_local <= 0 || (H_local & 7) != 0) return 16;
    if ((H_local & 15) != 0) {
        // 24 heads: 16-head CTAs (tail window) from 8 rows, once they fill the 48 SMs (8 rows at three
        // splits). Below that more, smaller CTAs: 6x4 while it fits one wave (96 CTAs) at low M, else 3x8.
        // Not calibrated on hardware yet; DS41_DECODE_ATTN_HEAD_SPLIT=8 keeps the 8-head CTAs.
        const bool tail = decode_attn_tail_window(H_local);
        const int64_t row_splits = int64_t(num_splits > 0 ? num_splits : 1) * M;
        if (mode == HeadSplitMode::Force4) return 4;
        if (mode == HeadSplitMode::Force16) return tail ? 16 : 8;
        if (mode == HeadSplitMode::Force8) return 8;
        if (M >= 1 && M <= 4 && row_splits * (H_local / 4) <= 96) return 4;
        return (tail && M >= 8 && row_splits * 2 >= 48) ? 16 : 8;
    }
    if (mode == HeadSplitMode::Force16) return 16;
    if (mode == HeadSplitMode::Force8)  return 8;
    if (mode == HeadSplitMode::Force4)  return 4;

    // Auto policy calibrated against quiet GB10 (48 SMs x 2 CTAs/SM = 96 CTA wave) cold-L2 sweeps:
    //   - NEVER exceed 1 wave (96 CTAs): 4x4 requires base_ctas <= 24; 2x8 requires base_ctas <= 36.
    //   - SWA (ratio == 0, <= 128 BF16 entries): 2x8 wins at splits=1 M=1 & M=12; 4x4 wins/ties elsewhere.
    //   - CSA2 (ratio > 0, SWA-128 + up to 512 FP4 entries):
    //       * M <= 4 (base_ctas <= 24): 4x4 wins across ALL ctx=256..65536 (-0.081..-0.168 ms/step)!
    //       * M = 5..12 (base_ctas <= 36): 2x8 wins across ctx=2K..64K for BOTH BINV=1 & Fast
    //         (-0.042..-0.122 ms/step) with ZERO regressions (avoids 4-way L2 scatter thrash & >96 CTA cliff)!
    if (M <= 0 || M > 12) return 16;
    const int eff_splits = (num_splits > 0) ? num_splits : 1;
    const int64_t base_ctas = int64_t(eff_splits) * (H_local / 16) * M;

    if (ratio == 0) {
        if (eff_splits == 1 && (M == 1 || M > 8)) return 8;
        if (base_ctas <= 24) return 4;
        if (base_ctas <= 48) return 8;
        return 16;
    }

    // At M=6, two head groups x three splits only expose 36 CTAs to
    // 48 SMs. Four groups expose 72 and still fit two CTAs/SM. The BINV
    // caller buckets positions below 16K as 64, so this is a scheduling
    // hint only. Never infer a bound on valid KV rows from max_pos.
    if (H_local == 16 && ratio > 0 && num_splits == 3 && M >= 5 &&
        base_ctas * 2 < 48 && max_pos >= 0 && max_pos < 512) return 4;
    if (M <= 4 && base_ctas <= 24) return 4;
    if (base_ctas <= 36) return 8;
    return 16;
}

// Dynamic SMEM byte size required by lctx_csa2_flash_decode_cqsp_splitk_kernel<USE_P_HI_LO, HEADS_PER_CTA>:
//   - HEADS_PER_CTA == 16: 16,384 (smQ) + 32,768 (smKV) + 1,024 (overlaid smP/smRed/sm_win_ptrs) = 50,176 B (exact 49 KiB, 2 CTAs/SM)
//   - HEADS_PER_CTA ==  8:  8,192 (smQ) + 32,768 (smKV) + 512 (smP) + 128 (smRed) + 256 (sm_win_ptrs) = 41,856 B (disjoint, 2 CTAs/SM)
//   - HEADS_PER_CTA ==  4:  4,096 (smQ) + 32,768 (smKV) + 512 (smP) + 128 (smRed) + 256 (sm_win_ptrs) = 37,760 B (disjoint, 2 CTAs/SM)
inline constexpr size_t decode_attn_smem_bytes(int heads_per_cta) noexcept {
    if (heads_per_cta == 8) return 41856u;
    if (heads_per_cta == 4) return 37760u;
    return 50176u;
}

// ============================================================================
// Part 2: F=2 Zero-Copy Historical SWA Ring Mapping Helpers
//
// Eliminates the 2 x 5 MiB = 10 MiB D2D SWA ring copy in `prepare_fork_slots`!
// Every fork slot `fork_slot[f]` maps `slot_swa_src[fork_slot[f]] = src_slot`
// so historical SWA reads (`bm < 0`, strictly positions `< base_pos`) read
// directly from `src_slot`'s unmodified ring, while `rt_kv_win_ring_commit_kernel`
// writes ONLY the sibling's single new token `(pos_s & 127)` to `fork_slot[f]`.
// On commit (`finish_fork_slots` with `winner_idx >= 0`), `rt_fork_commit_win_ring_kernel`
// copies ONLY that single winning entry `(pos_s & 127)` to `src_slot`.
// ============================================================================

inline void init_slot_swa_src(int32_t* slot_swa_src, int max_slots) noexcept {
    if (!slot_swa_src || max_slots <= 0) return;
    for (int s = 0; s < max_slots; ++s) {
        slot_swa_src[s] = static_cast<int32_t>(s);
    }
}

inline void apply_fork_slot_swa_src(
    int32_t* slot_swa_src,
    int max_slots,
    int src_slot,
    int num_forks,
    const int* fork_slots
) noexcept {
    if (!slot_swa_src || !fork_slots || src_slot < 0 || src_slot >= max_slots) return;
    for (int f = 0; f < num_forks; ++f) {
        const int fs = fork_slots[f];
        if (fs >= 0 && fs < max_slots) {
            slot_swa_src[fs] = static_cast<int32_t>(src_slot);
        }
    }
}

inline void clear_fork_slot_swa_src(
    int32_t* slot_swa_src,
    int max_slots,
    int num_forks,
    const int* fork_slots
) noexcept {
    if (!slot_swa_src || !fork_slots) return;
    for (int f = 0; f < num_forks; ++f) {
        const int fs = fork_slots[f];
        if (fs >= 0 && fs < max_slots) {
            slot_swa_src[fs] = static_cast<int32_t>(fs);
        }
    }
}

inline constexpr int resolve_swa_read_slot(
    int slot,
    const int32_t* slot_swa_src
) noexcept {
    return (slot_swa_src != nullptr) ? static_cast<int>(slot_swa_src[slot]) : slot;
}

// ============================================================================
// Part 3: Contiguous Pinned Decode Metadata Slab (M <= kDecodeGraphMaxM)
//
// Packs ALL per-step decode H2D metadata arrays into ONE contiguous 64B-aligned
// pinned-host / fixed-device slab so `forward_tokens` replaces up to 11 small
// `cudaMemcpyAsync` calls (including the stack-pageable `ForkMetaDev` copy!)
// with ONE single async DMA of `decode_meta_slab_copy_bytes(M)` bytes
// including the window prefix for the current number of rows.
//
// Every field lives at a fixed offset -> 100% CUDA-Graph pointer-invariant!
// ============================================================================

struct alignas(64) DecodeMetaForkPod {
    int32_t num_forks;
    int32_t src_slot;
    int32_t base_pos;
    int32_t fork_slot[c1::TreeBudget::max_forks];
    int32_t j_star[c1::TreeBudget::max_forks];
    int32_t _pad[5];      // pad to 64 B so subsequent fields stay 64B aligned
};
static_assert(sizeof(DecodeMetaForkPod) == 64u, "DecodeMetaForkPod must be 64 bytes");

struct alignas(64) DecodeMetaSlab {
    static constexpr int kMaxM = ds41::runtime::kDecodeGraphMaxM;
    static_assert((kMaxM * static_cast<int>(sizeof(int32_t))) % 64 == 0,
                  "kMaxM * 4 must be 64-byte aligned");

    int32_t           slot_ids[kMaxM];
    int32_t           positions[kMaxM];
    int32_t           token_ids[kMaxM];
    int32_t           tap_slot_dst[kMaxM];
    int32_t           comp_pair_even[kMaxM];
    int32_t           comp_save_even[kMaxM];
    DecodeMetaForkPod fork_meta;
    uint64_t          sample_seeds[kMaxM];
    uint64_t          sample_pos[kMaxM];
    float             sample_temps[kMaxM];
    ds41::runtime::LctxQueryGroups csa2_groups[ds41::runtime::kLctxMaxTiles]; // DS41_CSA2_SHARED_BIGM
    uint64_t          run_key; // DS41_OFFLOAD_ROUTER_PRED_LEARN: router_pred::RunKey of this pass, 0 = no correction
    // DS41_IDX_SPLIT: this rank's requests for the history search. Positions are 0 on the rows of
    // other ranks, the groups hold only our rows, and idx_rows lists them in packet order (-1 = none).
    alignas(64) int32_t idx_positions[kMaxM];
    alignas(64) ds41::runtime::LctxQueryGroups idx_groups[ds41::runtime::kLctxMaxTiles];
    alignas(64) int32_t idx_rows[kMaxM];
    alignas(64) ds41::cold_shield::Rows cold_shield; // DS41_TP2_COLD_SHIELD; the GPU lowers `live` during the pass
    alignas(64) int32_t batch_win_prev[kMaxM * ds41::kSwaWindow];
};

static_assert(offsetof(DecodeMetaSlab, slot_ids)       % 64u == 0u, "slot_ids 64B align");
static_assert(offsetof(DecodeMetaSlab, positions)      % 64u == 0u, "positions 64B align");
static_assert(offsetof(DecodeMetaSlab, token_ids)      % 64u == 0u, "token_ids 64B align");
static_assert(offsetof(DecodeMetaSlab, tap_slot_dst)   % 64u == 0u, "tap_slot_dst 64B align");
static_assert(offsetof(DecodeMetaSlab, comp_pair_even) % 64u == 0u, "comp_pair_even 64B align");
static_assert(offsetof(DecodeMetaSlab, comp_save_even) % 64u == 0u, "comp_save_even 64B align");
static_assert(offsetof(DecodeMetaSlab, fork_meta)      % 64u == 0u, "fork_meta 64B align");
static_assert(offsetof(DecodeMetaSlab, sample_seeds)   % 64u == 0u, "sample_seeds 64B align");
static_assert(offsetof(DecodeMetaSlab, sample_pos)     % 64u == 0u, "sample_pos 64B align");
static_assert(offsetof(DecodeMetaSlab, sample_temps)   % 64u == 0u, "sample_temps 64B align");
static_assert(offsetof(DecodeMetaSlab, csa2_groups)    % 64u == 0u, "csa2_groups 64B align");
static_assert(offsetof(DecodeMetaSlab, idx_positions)  % 64u == 0u, "idx_positions 64B align");
static_assert(offsetof(DecodeMetaSlab, idx_groups)     % 64u == 0u, "idx_groups 64B align");
static_assert(offsetof(DecodeMetaSlab, idx_rows)       % 64u == 0u, "idx_rows 64B align");
static_assert(offsetof(DecodeMetaSlab, cold_shield)    % 64u == 0u, "cold_shield 64B align");
static_assert(offsetof(DecodeMetaSlab, batch_win_prev) % 64u == 0u, "batch_win_prev 64B align");

inline constexpr size_t decode_meta_slab_copy_bytes(int M, bool include_win_prev = true) noexcept {
    if (!include_win_prev || M <= 0) {
        return offsetof(DecodeMetaSlab, batch_win_prev);
    }
    const int clamped_m = (M > DecodeMetaSlab::kMaxM) ? DecodeMetaSlab::kMaxM : M;
    return offsetof(DecodeMetaSlab, batch_win_prev) +
           static_cast<size_t>(clamped_m) * static_cast<size_t>(ds41::kSwaWindow) * sizeof(int32_t);
}

} // namespace ds41::p17g
