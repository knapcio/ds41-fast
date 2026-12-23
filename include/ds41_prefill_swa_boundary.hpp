#pragma once
// ============================================================================
// include/ds41_prefill_swa_boundary.hpp — Wave-4 Opt-In Sliding-Window
//   Boundary-Only AllGather Policy & Geometry (`DS41_PREFILL_SWA_BOUNDARY_AG`)
//
// In Encoder L0..L19 CQSP-64 Ping-Pong prefill, each rank R in {0,1,2,3} owns
// a contiguous query interval [a_R, b_R) of microbatch `mb` (`Ma` or `Mb` rows).
// For contiguous single-slot microbatches without active forks:
//   - Rank R's FlashAttention SWA-128 window only reads current-microbatch KV
//     rows in [max(0, a_R - 127), b_R) (preceding positions come from win_ring).
//   - Every rank's SWA ring commit (`rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel`)
//     only reads the final 128 valid rows [m - 128, m) of the microbatch.
//   - Therefore each rank keeps its own [a_R, b_R) locally and AllGathers ONLY
//     the last 128 valid rows of each rank (67,584 B/rank instead of up to
//     1,081,344 B/rank at m = 8192: exact 93.75% wire payload reduction!).
//   - After the 4x67,584 B = 270,336 B compact AllGather lands in the unused
//     tail of `mb.qkv_ag_buf`, each rank scatters:
//       * rank > 0: rank (R - 1)'s 128 boundary rows -> [a_R - 128, a_R)
//       * rank < 3: rank 3's final 128 valid rows   -> [m - 128, m)
//   - Compressed CSA2 and index-key exchange stay 100% unchanged.
//   - Small, irregular, multi-slot, non-contiguous, forked, or unagreed layouts
//     fail closed to stock full SWA KV AllGather.
//
// Host-safe (compiles under clang++ -std=c++17 on macOS and nvcc sm_121a).
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::prefill_swa_boundary {

inline constexpr int    kBoundaryRows         = ds41::kSwaWindow; // 128
inline constexpr int    kKvRowBytes           = ds41::kHeadDim + (ds41::kHeadDim / 32); // 528 B MXFP8
inline constexpr int    kKvRowU4              = kKvRowBytes / 16; // 33 x uint4
inline constexpr size_t kBoundaryQuarterBytes = static_cast<size_t>(kBoundaryRows) * kKvRowBytes; // 67,584 B
inline constexpr size_t boundary_all_bytes(int world) noexcept { return static_cast<size_t>(world) * kBoundaryQuarterBytes; }
inline constexpr size_t kBoundaryAllBytes     = boundary_all_bytes(ds41::kWorldSize); // 270,336 B

static_assert(kBoundaryRows == 128, "SWA window must be 128");
static_assert(kKvRowBytes == 528, "CQSP64 MXFP8 KV row must be 528 B");
static_assert((kKvRowBytes % 16) == 0, "CQSP64 MXFP8 KV row must be 16B aligned");
static_assert(kBoundaryQuarterBytes == 67584u, "Boundary quarter must be 67,584 B");
static_assert(kBoundaryAllBytes == 270336u, "Boundary AllGather buffer must be 270,336 B");

// High bits of the existing 64-bit ping-pong cluster-agreement word (bits 0..54
// are used by W2 dual-MB / CDFP16 schedules; bits 62..63 are unused and remain
// 0 when DS41_PREFILL_SWA_BOUNDARY_AG=0).
inline constexpr uint64_t kAgreeBitA     = uint64_t{1} << 62;
inline constexpr uint64_t kAgreeBitB     = uint64_t{1} << 63;
inline constexpr uint64_t kAgreeBitsMask = kAgreeBitA | kAgreeBitB;

inline constexpr bool kDefaultSwaBoundaryAg = true;

inline constexpr bool parse_env_flag(const char* v, bool default_val = kDefaultSwaBoundaryAg) noexcept {
    return ds41::parse_bool_with_default(v, default_val);
}

inline bool env_enabled() noexcept {
    return parse_env_flag(std::getenv("DS41_PREFILL_SWA_BOUNDARY_AG"));
}

// Fold into StartupAgreement binary_digest_u64 ONLY when enabled so default=0
// keeps the exact v0.8.0 wire digest and mixed-env clusters fail closed at boot.
inline constexpr uint64_t fold_startup_agreement(uint64_t binary_digest_u64, bool enabled) noexcept {
    if (!enabled) return binary_digest_u64;
    constexpr uint64_t kTag = 0x5357414257343031ULL; // "SWABW401"
    uint64_t h = binary_digest_u64 ^ kTag;
    h *= 1099511628211ULL;
    return h;
}

// Verify contiguous single-slot non-forked microbatch layout.
inline bool is_contiguous_single_slot(
    const int32_t* slot_ids,
    const int32_t* positions,
    int m,
    bool has_active_fork
) noexcept {
    if (has_active_fork || !slot_ids || !positions || m <= 0) return false;
    const int32_t s0 = slot_ids[0];
    const int32_t p0 = positions[0];
    if (s0 < 0 || p0 < 0) return false;
    for (int i = 1; i < m; ++i) {
        if (slot_ids[i] != s0 || positions[i] != p0 + i) return false;
    }
    return true;
}

struct MicrobatchPlan {
    bool   valid            = false;
    int    m                = 0;
    int    m_sp_stride      = 0;
    int    m_pad            = 0;
    int    rank_row0[4]     = {0, 0, 0, 0};
    int    rank_valid[4]    = {0, 0, 0, 0};
    int    rank_tail0[4]    = {0, 0, 0, 0};
    size_t kv_view_bytes    = 0;
    size_t scratch_off      = 0;
    size_t quarter_bytes    = 0;
    size_t full_ag_bytes    = 0;
};

// Plan boundary-only SWA KV AllGather for one encoder CQSP-64 ping-pong microbatch.
// Fails closed (`valid == false`) on disabled flag, non-opt ring commit, multi-slot,
// non-contiguous, forked, neither 3 nor 4 ranks, small/irregular rank ownership (any rank < 128
// valid rows or m_sp_stride <= 128), or insufficient tail capacity in `qkv_ag_buf`.
inline constexpr MicrobatchPlan plan_microbatch(
    bool enabled,
    bool prefill_opt_enabled,
    bool contiguous_single_slot,
    int world_size,
    int m,
    size_t qkv_buf_cap_bytes
) noexcept {
    MicrobatchPlan p{};
    if (!enabled || !prefill_opt_enabled || !contiguous_single_slot ||
        !ds41::tp::sp_capable(world_size) || m <= kBoundaryRows) {
        return p;
    }
    const int s = static_cast<int>(ds41::tp::sp_stride(m, world_size));
    const int last = world_size - 1;
    if (s <= kBoundaryRows) {
        return p; // Boundary AG would not strictly beat full AG (<= 128 rows/rank).
    }
    const int m_pad = world_size * s;
    for (int r = 0; r < world_size; ++r) {
        const int r0 = r * s;
        const int rem = m - r0;
        const int v = (rem <= 0) ? 0 : ((rem < s) ? rem : s);
        if (v < kBoundaryRows) {
            return MicrobatchPlan{}; // Rank r (typically the last one on small odd m) owns < 128 valid rows.
        }
        p.rank_row0[r]  = r0;
        p.rank_valid[r] = v;
        p.rank_tail0[r] = r0 + v - kBoundaryRows;
    }
    // Invariant check: the last rank's final 128 valid rows MUST equal [m - 128, m),
    // and MUST NOT overlap the local intervals of the other ranks.
    if (p.rank_tail0[last] != m - kBoundaryRows || p.rank_tail0[last] < last * s) {
        return MicrobatchPlan{};
    }
    const size_t kv_view_bytes = static_cast<size_t>(m_pad) * kKvRowBytes;
    const size_t scratch_off   = kv_view_bytes; // 64B-aligned on four ranks (4*528 == 2112), 32B on three.
    if ((scratch_off & 15u) != 0u || qkv_buf_cap_bytes < scratch_off + boundary_all_bytes(world_size)) {
        return MicrobatchPlan{};
    }
    p.valid         = true;
    p.m             = m;
    p.m_sp_stride   = s;
    p.m_pad         = m_pad;
    p.kv_view_bytes = kv_view_bytes;
    p.scratch_off   = scratch_off;
    p.quarter_bytes = kBoundaryQuarterBytes;
    p.full_ag_bytes = static_cast<size_t>(s) * kKvRowBytes;
    return p;
}

// Resolve cluster-wide ping-pong agreement word across all `world_size` ranks.
// - `pp_ok`: true iff all ranks succeeded allocation and agreed on `base_wire` (bits 0..61).
// - `swa_boundary_a` / `swa_boundary_b`: true iff `pp_ok` AND every rank voted 1 on the
//   corresponding bit. Disagreement on a boundary bit cleanly falls back to stock full SWA
//   KV AG WITHOUT forcing ping-pong back to SingleBatch!
struct ClusterAgreementResult {
    bool pp_ok              = false;
    bool swa_boundary_a     = false;
    bool swa_boundary_b     = false;
    bool transport_mismatch = false; // Incompatible non-zero transport/split geometry across ranks
    bool collective_failed  = false; // Host agreement collective itself failed
};

// Encode SingleBatch W2 Direct-MR fallback transport geometry into a 62-bit non-zero
// word so ranks falling back to SingleBatch are verified to agree on band count/size.
inline constexpr uint64_t encode_single_batch_w2_wire(
    int M,
    bool sp_w2_overlap_enabled,
    bool dmr_valid,
    int dmr_bands,
    uint64_t dmr_q_elems,
    int staged_sp_bands = 4
) noexcept {
    if (M <= 0) return 0ULL;
    auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= (h >> 30);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27);
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    };
    uint64_t h = 0x5342573257495245ULL; // "SBW2WIRE"
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(M)));
    h = mix(h, (sp_w2_overlap_enabled ? 1ULL : 0ULL) |
               (dmr_valid ? 2ULL : 0ULL) |
               (static_cast<uint64_t>(static_cast<uint32_t>(dmr_bands)) << 2) |
               (static_cast<uint64_t>(static_cast<uint32_t>(staged_sp_bands)) << 16));
    h = mix(h, dmr_q_elems);
    const uint64_t masked = (h & ~kAgreeBitsMask) | 1ULL;
    return (masked == 1ULL) ? 3ULL : masked;
}

// Encode ordinary split W2 transport & half-band geometry into a 62-bit non-zero
// cluster-agreement word (bit 0 = 1, bits 62..63 = 0) so ranks disagreeing on
// effective half-band plans, Direct-MR transport, decoupled TX, or ring depth
// never silently enter incompatible collectives.
inline constexpr uint64_t encode_ordinary_split_w2_wire(
    int ma,
    int mb,
    int selected_mode,
    bool wire_a_valid,
    int wire_a_bands,
    uint64_t wire_a_q_elems,
    bool wire_b_valid,
    int wire_b_bands,
    uint64_t wire_b_q_elems,
    bool decoupled_tx,
    int decoupled_mode,
    uint32_t ring_slots,
    bool joint_staged,
    int m1_staged_bands = 0,
    bool m2_use_p13c_a = false,
    bool m2_use_p13c_b = false
) noexcept {
    if (ma <= 0 || mb <= 0 || selected_mode < 0 || selected_mode > 15) return 0ULL;
    auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= (h >> 30);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27);
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    };
    uint64_t h = 0x573253504C495431ULL; // "W2SPLIT1"
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(ma)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(mb)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(selected_mode)));
    h = mix(h, (wire_a_valid ? 1ULL : 0ULL) | (static_cast<uint64_t>(static_cast<uint32_t>(wire_a_bands)) << 1));
    h = mix(h, wire_a_q_elems);
    h = mix(h, (wire_b_valid ? 1ULL : 0ULL) | (static_cast<uint64_t>(static_cast<uint32_t>(wire_b_bands)) << 1));
    h = mix(h, wire_b_q_elems);
    h = mix(h, (decoupled_tx ? 1ULL : 0ULL) |
               (static_cast<uint64_t>(static_cast<uint32_t>(decoupled_mode) & 0xFFu) << 1) |
               (static_cast<uint64_t>(ring_slots & 0xFFu) << 9) |
               (joint_staged ? (1ULL << 17) : 0ULL) |
               (static_cast<uint64_t>(static_cast<uint32_t>(m1_staged_bands) & 0xFFu) << 18) |
               (m2_use_p13c_a ? (1ULL << 26) : 0ULL) |
               (m2_use_p13c_b ? (1ULL << 27) : 0ULL));
    // Clear bits 62..63 (reserved for SWA boundary votes) and force bit 0 = 1 (non-zero, distinct from 1ULL sentinel).
    const uint64_t masked = (h & ~kAgreeBitsMask) | 1ULL;
    return (masked == 1ULL) ? 3ULL : masked;
}

// Close fallback split-agreement collision when neither CDFP16 nor W2 dual-MB
// reuse supplied an explicit geometry word (where `pp_reuse.agreement(ma, mb)`
// returns constant `1`). Encodes `(ma, mb, selected_mode)` into bits 8..45
// while leaving bits 62..63 free for per-half boundary eligibility votes.
// Returns `base_wire` unchanged when boundary exchange is disabled or an
// explicit W2 geometry wire word is already present.
inline constexpr uint64_t encode_fallback_split_wire(
    uint64_t base_wire,
    bool swa_boundary_enabled,
    bool has_explicit_w2_wire,
    int ma,
    int mb,
    int selected_mode
) noexcept {
    if (!swa_boundary_enabled || has_explicit_w2_wire) return base_wire;
    if (ma <= 0 || mb <= 0 || ma > 32767 || mb > 32767 || selected_mode < 0 || selected_mode > 15) {
        return 0ULL;
    }
    return 1ULL |
           (static_cast<uint64_t>(ma) << 8) |
           (static_cast<uint64_t>(mb) << 23) |
           (static_cast<uint64_t>(selected_mode) << 42);
}

inline constexpr uint64_t pack_cluster_agreement_word(
    bool local_ok,
    uint64_t base_wire,
    bool want_swa_boundary_a,
    bool want_swa_boundary_b
) noexcept {
    if (!local_ok || base_wire == 0ULL || (base_wire & kAgreeBitsMask) != 0ULL) {
        return 0ULL;
    }
    return base_wire |
           (want_swa_boundary_a ? kAgreeBitA : 0ULL) |
           (want_swa_boundary_b ? kAgreeBitB : 0ULL);
}

inline constexpr ClusterAgreementResult resolve_cluster_agreement(
    const uint64_t* all_words,
    int world_size,
    uint64_t base_wire
) noexcept {
    ClusterAgreementResult out{};
    if (!all_words || world_size <= 0 || (base_wire & kAgreeBitsMask) != 0ULL) {
        return out;
    }
    const uint64_t base_mask = ~kAgreeBitsMask;
    bool any_zero = (base_wire == 0ULL);
    uint64_t first_nonzero = base_wire;
    bool any_mismatch = false;
    bool all_a = true;
    bool all_b = true;
    for (int r = 0; r < world_size; ++r) {
        const uint64_t w = all_words[r];
        if (w == 0ULL) {
            any_zero = true;
            continue;
        }
        const uint64_t wb = (w & base_mask);
        if (wb == 0ULL) {
            any_mismatch = true;
            continue;
        }
        if (first_nonzero == 0ULL) {
            first_nonzero = wb;
        } else if (wb != first_nonzero) {
            any_mismatch = true;
        }
        if ((w & kAgreeBitA) == 0ULL) all_a = false;
        if ((w & kAgreeBitB) == 0ULL) all_b = false;
    }
    // Check non-zero transport disagreement BEFORE any_zero so a single decline
    // never masks mismatched W2 geometry across participating ranks.
    if (any_mismatch) {
        out.transport_mismatch = true;
        return out;
    }
    if (any_zero) {
        return out; // Clean common fallback (at least one rank declined ping-pong).
    }
    out.pp_ok          = true;
    out.swa_boundary_a = all_a;
    out.swa_boundary_b = all_b;
    return out;
}

inline constexpr ClusterAgreementResult resolve_prefill_transport_agreement(
    const uint64_t* all_pp_words,
    const uint64_t* all_sb_words,
    int world_size,
    uint64_t local_pp_base,
    uint64_t local_sb_wire
) noexcept {
    ClusterAgreementResult out{};
    if (!all_pp_words || !all_sb_words || world_size <= 0 || local_sb_wire == 0ULL) {
        out.collective_failed = true;
        return out;
    }
    // Unconditionally verify SingleBatch fallback W2 transport agreement across all ranks.
    for (int r = 0; r < world_size; ++r) {
        if (all_sb_words[r] == 0ULL || all_sb_words[r] != local_sb_wire) {
            out.transport_mismatch = true;
            return out;
        }
    }
    return resolve_cluster_agreement(all_pp_words, world_size, local_pp_base);
}

// Exact classification of whether microbatch row `row` in [0, m_pad) MUST be
// populated on `rank` in {0..3} under boundary-only SWA KV AllGather:
//   1. Own local interval:      [a_r, b_r)
//   2. Preceding rank boundary: [a_r - 128, a_r)    (only when rank > 0)
//   3. Final ring-commit tail:  [m - 128, m)        (all ranks; already in own for the last rank)
// Every other row in [0, m_pad) is omitted and may be poisoned with NaN/0x7F!
inline constexpr bool is_row_required_for_rank(
    int rank,
    int row,
    int m,
    int m_sp_stride,
    int world = ds41::kWorldSize
) noexcept {
    if (rank < 0 || rank >= world || m <= kBoundaryRows || m_sp_stride <= 0) {
        return false;
    }
    const int a = rank * m_sp_stride;
    const int rem = m - a;
    const int valid = (rem <= 0) ? 0 : ((rem < m_sp_stride) ? rem : m_sp_stride);
    const int b = a + valid;
    const bool in_own  = (row >= a && row < b);
    const bool in_prev = (rank > 0) && (row >= a - kBoundaryRows && row < a);
    const bool in_tail = (row >= m - kBoundaryRows && row < m);
    return in_own || in_prev || in_tail;
}

} // namespace ds41::prefill_swa_boundary
