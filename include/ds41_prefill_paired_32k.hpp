#pragma once
// ============================================================================
// include/ds41_prefill_paired_32k.hpp — TP4 Paired 32K W1/W3 Prefill Policy,
//   Transactional Extra Scratch Verifier, Hardened Cluster Vote Evaluator,
//   4-Way Packed AG Resolver, Persistent Diagnostics & 4-Way CSR Reference
//   (`DS41_PREFILL_PAIRED_32K_W1W3`, default OFF, 0-ULP Exact)
//
// Clean-room C++17 header-only library (`namespace ds41::paired_32k`).
// Zero CUDA runtime dependency required for host compilation & verification.
//
// Architecture:
//   1. Stock TP4 & stock 16,384-token chunk boundaries (0.00 ms overhead on <=16K).
//   2. Causal A1 -> B1 -> A2 -> B2 attention/KV/index/SWA/GLP across L0..L19.
//   3. ONE joint 4-way CSR + ONE joint 32K P24D/P43A W1/W3 pass reading the 384
//      cold MXFP4 experts ONCE across both chunks (-21..32 ms per 16K rows).
//   4. Per-chunk W2 (ResW2 / Dual P24A / Split DMR / Staged RS) & L20 handoff.
//   5. Streamed 2x16K Engram through EXISTING 4096-row x 24-head pinned buffers:
//      0.00 MiB extra pinned Engram slab growth (true kEngramRowsPerLayer=24).
//      Total steady extra memory per rank = 167.77 MiB device + 0.69 MiB host
//      = 168.46 MiB (169 MiB ceil, well below 190 MiB target and 200 MiB cap).
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::paired_32k {

#ifdef __CUDACC__
#define DS41_P32K_HD __host__ __device__ __forceinline__
#else
#define DS41_P32K_HD inline
#endif

// ============================================================================
// 0. Constants, Env Gate & Cluster Agreement Tags
// ============================================================================

inline constexpr int32_t  kFullChunkTokens          = 16384;
inline constexpr int32_t  kMinSecondChunkTokens     = ds41::pingpong::kHybrid16kMinTokens; // 8193
inline constexpr int32_t  kMaxPairedTokens          = 2 * kFullChunkTokens;                // 32768
inline constexpr int32_t  kEngramHeadsPerLayer      = 24; // Exact DS-4.1 kEngramRowsPerLayer (3 n-grams x 8 heads)
inline constexpr uint64_t kHardMinFreeRamMiB           = 3072ULL; // Hard free RAM floor: >= 3,072 MiB/rank
inline constexpr uint64_t kMaxExtraScratchBudgetMiB    = 200ULL;  // Hard upper bound on steady extra scratch per rank (W=4/W=3)
inline constexpr uint64_t kMaxExtraScratchBudgetTp2MiB = 280ULL;  // Hard upper bound at W=2 (inter_rank=1152 -> ~250-269 MiB steady)

inline constexpr uint64_t max_extra_scratch_budget_mib(int32_t world) noexcept {
    return world == 2 ? kMaxExtraScratchBudgetTp2MiB : kMaxExtraScratchBudgetMiB;
}
inline constexpr uint64_t kStartupProtoTag          = 0x5033324B00000003ULL; // "P32K" v3 (FNV-1a vote + agreed decoupled W2 TX plan)
inline constexpr uint64_t kBootAgreeTag             = 0x5033324B424F4F54ULL; // "P32KBOOT" (never 0)
inline constexpr uint64_t kStepAgreeSeed            = 0x5033324B53544550ULL; // "P32KSTEP" (never 0)

inline constexpr bool kDefaultPaired32k = true;

inline constexpr bool parse_paired_32k_env(const char* raw, bool default_val = kDefaultPaired32k) noexcept {
    return ds41::parse_bool_with_default(raw, default_val);
}

inline bool env_paired_32k_enabled() noexcept {
    return parse_paired_32k_env(std::getenv("DS41_PREFILL_PAIRED_32K_W1W3"));
}

// Independent paired-path kill switch for FlashOverlap Decoupled W2 TX inside
// paired 32K (defaults ON when DS41_W2_DECOUPLED_TX != 0; set =0 to force coupled W2 in 28b).
inline bool env_paired_32k_w2_decoupled_tx_allowed() noexcept {
    return ds41::parse_bool_with_default(std::getenv("DS41_P32K_W2_DECOUPLED_TX"), true);
}

// Part A: Unblocked Cross-Chunk Mode-2 W2 inside Paired 32K (default ON = 1, set =0 to roll back).
// Eliminates the 20 per-layer C0->C1 Mode-2 RoCE drains by giving C0 and C1 disjoint
// quarter-packed local-Q slices inside d_sub_out_ (0 extra VRAM!) and running C0+C1
// as one continuous decoupled TX transaction when both chunks are decoupled-eligible.
inline constexpr bool kDefaultPaired32kUnblockedC1 = true;

inline constexpr bool parse_unblocked_c1_env(
    const char* raw, bool default_val = kDefaultPaired32kUnblockedC1
) noexcept {
    return ds41::parse_bool_with_default(raw, default_val);
}

inline bool env_paired_32k_unblocked_c1() noexcept {
    return parse_unblocked_c1_env(std::getenv("DS41_PREFILL_28B_UNBLOCKED_C1"));
}

// Startup agreement digest fold for DS41_PREFILL_28B_UNBLOCKED_C1.
// Always produces distinct digests for unblocked_c1=false vs unblocked_c1=true so
// mismatched ranks fail closed at startup.
inline constexpr uint64_t mix_28b_unblocked_c1_startup_digest(
    uint64_t h,
    bool unblocked_c1
) noexcept {
    if (!unblocked_c1) return h;
    constexpr uint64_t kTag = (0x50323842ULL << 32) | 1ULL; // "P28B" | unblocked_c1
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (kTag >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// 1. Exact Per-Rank Extra Scratch Budget & Transactional Peak Calculator
// ============================================================================

struct Paired32kScratchBytes {
    size_t moe_ag_bytes          = 0; // Chunk 1 A2+B2 packed MoE AG [sp_pad_rows(max_m), 5376]
    size_t moe_act_fp8_extra     = 0; // Grow d_moe_act_fp8_ from 1x -> 2x max_pairs
    size_t moe_act_sc_extra      = 0; // Grow d_moe_act_sc_ from 1x -> 2x max_pairs
    size_t csr_extra             = 0; // Grow d_expert_rows_/d_pair_rw_/d_pair_slot_ + 3x385 split boundaries
    size_t shared_act_extra      = 0; // Chunk 1 encoder shared W1W3 output + scales (uses encoder-only shared_inter!)
    size_t mhc_state_extra       = 0; // Chunk 1 pre_mix_a/b, hc_post, hc_comb
    size_t idx_topk_extra        = 0; // Chunk 1 rank-local shard of topk + topk_n
    size_t idx_phys_extra        = 0; // Chunk 1 rank-local shard of the CQSP-64 physical page cache
    size_t meta_extra            = 0; // Chunk 1 device slot_ids, token_ids, positions
    size_t engram_host_extra     = 0; // Streamed Chunk 1 host token/pos/toks4 vectors (0 extra pinned 24-head slabs!)
    size_t transient_swap_bytes  = 0; // Old 1x buffers held live during transactional boot allocation until vote commits
    size_t  total_device_bytes    = 0;
    size_t  total_with_host_bytes = 0;
    int32_t world_size            = kWorldSize;

    static constexpr uint64_t bytes_to_ceil_mib(size_t b) noexcept {
        return (static_cast<uint64_t>(b) + (1ULL << 20) - 1ULL) >> 20;
    }

    uint64_t total_device_mib() const noexcept { return bytes_to_ceil_mib(total_device_bytes); }
    uint64_t total_mib() const noexcept { return bytes_to_ceil_mib(total_with_host_bytes); }
    uint64_t transient_swap_mib() const noexcept { return bytes_to_ceil_mib(transient_swap_bytes); }
    uint64_t boot_peak_mib() const noexcept {
        return bytes_to_ceil_mib(total_with_host_bytes + transient_swap_bytes);
    }
    uint64_t hard_cap_mib() const noexcept {
        return max_extra_scratch_budget_mib(world_size);
    }

    bool within_hard_cap() const noexcept {
        return total_with_host_bytes > 0 && total_mib() <= hard_cap_mib();
    }

    // Fail-closed: agreed_min_free_mib == 0 (transport failure or unknown) ALWAYS rejects!
    // Boot admission checks boot_peak_mib() (including transient 1x->2x transactional overlap).
    bool fits_ram_floor(uint64_t agreed_min_free_mib, uint64_t configured_floor_mib,
                        bool include_transient_swap = false) const noexcept {
        if (agreed_min_free_mib == 0ULL || !within_hard_cap()) return false;
        const uint64_t eff_floor = std::max<uint64_t>(kHardMinFreeRamMiB, configured_floor_mib);
        const uint64_t need_mib  = include_transient_swap ? boot_peak_mib() : total_mib();
        return agreed_min_free_mib >= eff_floor + need_mib;
    }
};

// Exact padded row count matching `d_pre_mix_a_` in `22_init_lifecycle.cuh` so
// O(1) L20 pointer swap (`d_pre_mix_a_ <-> d_p32k_pre_mix_a_`) never under-allocates
// on non-cyclic tail gather (`DS41_CED_CYCLIC4_SP=0`) for TP3 or TP4.
inline constexpr size_t pre_mix_a_alloc_rows(int32_t max_batch_tokens, int32_t world) noexcept {
    const int64_t alloc = tp::sp_alloc_rows(max_batch_tokens, tp::sp_layout_world(world));
    return static_cast<size_t>(((alloc + 3) / 4) * 4);
}

inline Paired32kScratchBytes compute_scratch_bytes(
    int32_t max_batch_tokens     = kFullChunkTokens,
    int32_t inter_rank           = kMoeInterPerRank,
    int32_t enc_shared_inter_max = kMoeInterPerRank,
    int32_t world                = kWorldSize
) noexcept {
    Paired32kScratchBytes s{};
    if (max_batch_tokens <= 0 || inter_rank <= 0 || enc_shared_inter_max <= 0) return s;

    const size_t max_m      = static_cast<size_t>(max_batch_tokens);
    const size_t max_m_pad  = static_cast<size_t>(tp::sp_pad_rows(max_batch_tokens, tp::sp_layout_world(world)));
    const size_t pm_a_rows  = pre_mix_a_alloc_rows(max_batch_tokens, world);
    const size_t max_m_sp   = static_cast<size_t>(tp::sp_stride(max_batch_tokens, tp::sp_layout_world(world)));
    const size_t max_pairs  = max_m * static_cast<size_t>(kTopK);
    const size_t i_rank     = static_cast<size_t>(inter_rank);
    const size_t i_sh       = static_cast<size_t>(enc_shared_inter_max);

    const size_t old_act_fp8 = max_pairs * i_rank;
    const size_t old_act_sc  = max_pairs * (i_rank / 32u);
    const size_t old_csr_arr = max_pairs * (sizeof(int32_t) + sizeof(float) + sizeof(uint8_t));

    s.moe_ag_bytes      = max_m_pad * static_cast<size_t>(ds41::pingpong::kSpMoeAgRowBytes);
    s.moe_act_fp8_extra = old_act_fp8;
    s.moe_act_sc_extra  = old_act_sc;
    s.csr_extra         = old_csr_arr + 3u * static_cast<size_t>(kNumRoutedExperts + 1) * sizeof(int32_t);
    s.shared_act_extra  = max_m * (i_sh + (i_sh / 32u));
    s.mhc_state_extra   = pm_a_rows * static_cast<size_t>(kHcMult) * sizeof(float)
                        + max_m * static_cast<size_t>(kHcMult + kHcMult + 16) * sizeof(float);
    s.idx_topk_extra    = max_m_sp * static_cast<size_t>(kIndexTopK) * sizeof(int32_t)
                        + max_m_sp * sizeof(int32_t);
    s.idx_phys_extra    = max_m_sp * static_cast<size_t>(kIndexTopK) * sizeof(int32_t);
    s.meta_extra        = max_m * 3u * sizeof(int32_t);
    // Streamed 2x16K Engram reuses existing 4096-row x 24-head (kEngramHeadsPerLayer) pinned slabs
    // (0 extra pinned slab bytes for both raw 264B and BF16 modes!), only storing Chunk 1's host
    // metadata vectors (slots + tokens + positions + 4-gram toks4 = 44 B/tok = 0.69 MiB @ 16K).
    s.engram_host_extra = max_m * (3u * sizeof(int32_t) + 4u * sizeof(int64_t));
    // Transactional 1x -> 2x swap keeps the old 1x activation + CSR buffers live until all ranks agree.
    s.transient_swap_bytes = old_act_fp8 + old_act_sc + old_csr_arr;

    s.total_device_bytes = s.moe_ag_bytes + s.moe_act_fp8_extra + s.moe_act_sc_extra +
                           s.csr_extra + s.shared_act_extra + s.mhc_state_extra +
                           s.idx_topk_extra + s.idx_phys_extra + s.meta_extra;
    s.total_with_host_bytes = s.total_device_bytes + s.engram_host_extra;
    s.world_size            = world;
    return s;
}

// ============================================================================
// 2. Hardened Cluster Vote Evaluator (0ULL Can NEVER Authorize!)
// ============================================================================

struct ClusterVoteResult {
    bool        accepted     = false;
    bool        transport_ok = true;
    const char* reason       = "rejected";
};

inline ClusterVoteResult evaluate_cluster_vote(
    const uint64_t* received,
    int32_t         world_size,
    bool            local_ok,
    uint64_t        local_tag,
    bool            transport_ok
) noexcept {
    if (!transport_ok) {
        return {false, false, "transport_fault"};
    }
    if (!local_ok) {
        return {false, true, "local_rejected"};
    }
    if (local_tag == 0ULL) {
        return {false, true, "zero_tag_forbidden"};
    }
    if (world_size <= 1) {
        return {true, true, "ok"};
    }
    if (!received) {
        return {false, false, "missing_recv_buf"};
    }
    for (int32_t r = 0; r < world_size; ++r) {
        if (received[r] == 0ULL) {
            return {false, true, "peer_rejected"};
        }
        if (received[r] != local_tag) {
            return {false, true, "geometry_mismatch"};
        }
    }
    return {true, true, "ok"};
}

// ============================================================================
// 3. Persistent Per-Forward Diagnostics & Counters (Never Clobbered by L20 Handoff)
// ============================================================================

enum class W2Variant : uint8_t {
    kNone         = 0,
    kResW2        = 1,
    kDualP24a     = 2,
    kSplitP24aDmr = 3,
    kSplitP16bDmr = 4,
    kStagedRs     = 5,
};

enum class L20Disposition : uint8_t {
    kNone               = 0,
    kBothEarlyExit      = 1,
    kChunk1Handoff      = 2,
    kFallbackSequential = 3,
    kFaulted            = 4,
};

struct Paired32kDiag {
    uint64_t       paired_invocations    = 0; // Calls that actually executed the paired L0..L19 encoder
    uint64_t       joint_w1w3_passes     = 0; // Joint 32K W1/W3 layers executed (20 per pair)
    uint64_t       fallback_invocations  = 0; // Calls to forward_tokens_paired_32k that fell back to stock 16K
    uint64_t       unblocked_c1_layers   = 0; // Encoder layers that ran C0->C1 without Mode-2 drain
    uint64_t       decoupled_tx_bands_c0    = 0; // Decoupled W2 TX bands executed for Chunk 0 inside L0..L19
    uint64_t       decoupled_tx_bands_c1    = 0; // Decoupled W2 TX bands executed for Chunk 1 inside L0..L19
    uint64_t       decoupled_early_rx_waits = 0; // Mode-1 pre-W2 RX reuse fences across ring-slot wraparound
    uint64_t       decoupled_late_rx_waits  = 0; // Mode-2 post-W2/pre-signal RX reuse fences across wraparound
    W2Variant      last_w2_variant_c0   = W2Variant::kNone;
    W2Variant      last_w2_variant_c1   = W2Variant::kNone;
    L20Disposition last_l20_disp        = L20Disposition::kNone;
    const char*    last_fallback_reason = "none";
    int32_t        last_m1              = 0;
    int32_t        last_m2              = 0;

    void reset() noexcept { *this = Paired32kDiag{}; }
};

// ============================================================================
// 4. Eligibility Planner (Strict Fail-Closed Guards, Stock 16K Boundaries)
// ============================================================================

struct Paired32kPlanInput {
    bool    feature_enabled       = false;
    bool    cluster_agreed_ready  = false;
    int32_t world_size            = kWorldSize;
    bool    sp_prefill_enabled    = true;
    int32_t max_prefill_chunk     = kFullChunkTokens;
    int32_t resident_decoders     = 0;
    bool    slice_active          = false;
    bool    has_vision_chunk0     = false;
    bool    has_vision_chunk1     = false;
    bool    is_resume_first_chunk = false;
    int32_t prefill_done          = 0;
    int32_t prompt_len            = 0;
    int32_t first_chunk_planned   = 0;
    int32_t pingpong_min_rows     = ds41::pingpong::kAutoPingPongMinTokens;
    int32_t hybrid_min_rows       = kMinSecondChunkTokens;
    bool    ced_prefill_enabled   = true;
    bool    cdfp16_enabled        = false;
    bool    mode4_allowed         = true; // false if user forced SingleBatch / Mode 1 / Mode 2
    bool    batch_prefill_multi   = false;
    bool    other_prefill_queued  = false; // true when another prefill request is waiting in the queue
};

struct Paired32kPlan {
    bool        eligible        = false;
    int32_t     chunk0_tokens   = 0;
    int32_t     chunk1_tokens   = 0;
    int32_t     total_tokens    = 0;
    bool        chunk1_is_final = false;
    const char* reject_reason   = "ineligible";
};

inline Paired32kPlan plan_paired_32k(const Paired32kPlanInput& in) noexcept {
    Paired32kPlan out{};
    if (!in.feature_enabled)       { out.reject_reason = "flag_off"; return out; }
    if (!in.cluster_agreed_ready)  { out.reject_reason = "scratch_not_ready"; return out; }
    if (!ds41::tp::tp_feature_policy(in.world_size).split_prefill) { out.reject_reason = "world_size"; return out; }
    if (!in.sp_prefill_enabled)    { out.reject_reason = "sp_prefill_off"; return out; }
    if (in.max_prefill_chunk != kFullChunkTokens) { out.reject_reason = "chunk_not_16k"; return out; }
    if (in.resident_decoders != 0) { out.reject_reason = "decoders_active"; return out; }
    if (in.other_prefill_queued)   { out.reject_reason = "prefill_queue_nonempty"; return out; }
    if (in.slice_active)           { out.reject_reason = "slice_active"; return out; }
    if (in.batch_prefill_multi)    { out.reject_reason = "batched_multi_req"; return out; }
    if (in.is_resume_first_chunk)  { out.reject_reason = "resume_first_chunk"; return out; }
    if (!in.ced_prefill_enabled)   { out.reject_reason = "ced_off"; return out; }
    if (in.cdfp16_enabled)         { out.reject_reason = "cdfp16_on"; return out; }
    if (!in.mode4_allowed)         { out.reject_reason = "mode4_disallowed"; return out; }
    if (in.prefill_done < 0 || (in.prefill_done % kFullChunkTokens) != 0) {
        out.reject_reason = "unaligned_chunk_boundary";
        return out;
    }
    if (in.first_chunk_planned != kFullChunkTokens) {
        out.reject_reason = "chunk0_not_full_16k";
        return out;
    }
    if (in.prompt_len <= in.prefill_done + kFullChunkTokens) {
        out.reject_reason = "single_chunk_only";
        return out;
    }
    const int32_t rem_after_c0 = in.prompt_len - (in.prefill_done + kFullChunkTokens);
    const int32_t c1 = std::min<int32_t>(rem_after_c0, kFullChunkTokens);
    const int32_t min_c1 = std::max<int32_t>(
        kMinSecondChunkTokens,
        std::max<int32_t>(in.hybrid_min_rows, in.pingpong_min_rows));
    if (c1 < min_c1) {
        out.reject_reason = "chunk1_below_min_rows";
        return out;
    }
    if (in.has_vision_chunk0 || in.has_vision_chunk1) {
        out.reject_reason = "vision_chunk";
        return out;
    }

    out.eligible        = true;
    out.chunk0_tokens   = kFullChunkTokens;
    out.chunk1_tokens   = c1;
    out.total_tokens    = kFullChunkTokens + c1;
    out.chunk1_is_final = (in.prefill_done + out.total_tokens >= in.prompt_len);
    out.reject_reason   = "ok";
    return out;
}

// ============================================================================
// 5. 4-Way Packed MoE AllGather Row Resolver (A1 | B1 | A2 | B2)
// ============================================================================

struct AgSplit4 {
    const uint8_t* ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    int32_t        off[3] = {0, 0, 0}; // Ma1, M1, M1 + Ma2
    int32_t        stride = 0;         // Packed row stride (5376 B)

    DS41_P32K_HD const uint8_t* resolve(int32_t rid) const noexcept {
        if (rid < off[0]) return ptr[0] + static_cast<size_t>(rid) * static_cast<size_t>(stride);
        if (rid < off[1]) return ptr[1] + static_cast<size_t>(rid - off[0]) * static_cast<size_t>(stride);
        if (rid < off[2]) return ptr[2] + static_cast<size_t>(rid - off[1]) * static_cast<size_t>(stride);
        return ptr[3] + static_cast<size_t>(rid - off[2]) * static_cast<size_t>(stride);
    }
};

// ============================================================================
// 6. 4-Way Engram Split Geometry Validator (Also Used for Streamed 2x16K Checks)
// ============================================================================

struct Paired32kEngramSplit {
    int32_t m1  = 0;
    int32_t ma1 = 0;
    int32_t m2  = 0;
    int32_t ma2 = 0;
    int32_t world = kWorldSize;

    constexpr bool valid() const noexcept {
        const int32_t align = tp::sp_half_align(world);
        return tp::sp_capable(world) && m1 == kFullChunkTokens &&
               ma1 > 0 && ma1 < m1 && (ma1 % align) == 0 &&
               m2 >= kMinSecondChunkTokens && m2 <= kFullChunkTokens &&
               ma2 > 0 && ma2 < m2 && (ma2 % align) == 0;
    }

    constexpr int32_t total_tokens() const noexcept { return m1 + m2; }
    constexpr int32_t mb1() const noexcept { return m1 - ma1; }
    constexpr int32_t mb2() const noexcept { return m2 - ma2; }
    // Rows per rank. The A halves divide evenly. The last rank of a B half can have fewer rows than its
    // stride: 7168 rows are 2390, 2390 and 2388 on three ranks.
    constexpr int32_t ma1_sp() const noexcept { return stride(ma1); }
    constexpr int32_t mb1_sp_stride() const noexcept { return stride(mb1()); }
    constexpr int32_t ma2_sp() const noexcept { return stride(ma2); }
    constexpr int32_t mb2_sp_stride() const noexcept { return stride(mb2()); }

    constexpr int32_t mb1_sp_for_rank(int32_t rank) const noexcept { return rows_of(mb1(), rank); }
    constexpr int32_t mb2_sp_for_rank(int32_t rank) const noexcept { return rows_of(mb2(), rank); }

    // End of the rank's rows in a buffer where every half starts at the sum of the strides before it.
    constexpr int32_t sp_rows_for_rank(int32_t rank) const noexcept {
        return ma1_sp() + mb1_sp_stride() + ma2_sp() + mb2_sp_for_rank(rank);
    }

    constexpr void map_tok(uint32_t tok_m, uint32_t& q_out, uint32_t& local_m_out) const noexcept {
        const uint32_t u_ma1 = static_cast<uint32_t>(ma1);
        const uint32_t u_m1  = static_cast<uint32_t>(m1);
        const uint32_t u_a2e = static_cast<uint32_t>(m1 + ma2);
        const uint32_t s_a1  = static_cast<uint32_t>(ma1_sp());
        const uint32_t s_b1  = static_cast<uint32_t>(mb1_sp_stride());
        const uint32_t s_a2  = static_cast<uint32_t>(ma2_sp());
        const uint32_t s_b2  = static_cast<uint32_t>(mb2_sp_stride());
        if (tok_m < u_ma1) {
            q_out = tok_m / s_a1;
            local_m_out = tok_m - q_out * s_a1;
        } else if (tok_m < u_m1) {
            const uint32_t tb = tok_m - u_ma1;
            q_out = tb / s_b1;
            local_m_out = s_a1 + (tb - q_out * s_b1);
        } else if (tok_m < u_a2e) {
            const uint32_t ta2 = tok_m - u_m1;
            q_out = ta2 / s_a2;
            local_m_out = (s_a1 + s_b1) + (ta2 - q_out * s_a2);
        } else {
            const uint32_t tb2 = tok_m - u_a2e;
            q_out = tb2 / s_b2;
            local_m_out = (s_a1 + s_b1 + s_a2) + (tb2 - q_out * s_b2);
        }
    }

    struct FetchSlice {
        int32_t eff_sp_row_off      = 0;
        int32_t eff_sp_rows         = 0;
        size_t  sparse_buf_row_base = 0;
    };

    constexpr FetchSlice fetch_slice(int32_t m0, int32_t mc, int32_t rank) const noexcept {
        if (m0 + mc <= ma1) {
            return {rank * ma1_sp(), ma1_sp(), 0u};
        }
        if (m0 >= ma1 && m0 + mc <= m1) {
            return {ma1 + rank * mb1_sp_stride(), mb1_sp_for_rank(rank), static_cast<size_t>(ma1_sp())};
        }
        if (m0 >= m1 && m0 + mc <= m1 + ma2) {
            return {m1 + rank * ma2_sp(), ma2_sp(), static_cast<size_t>(ma1_sp() + mb1_sp_stride())};
        }
        return {m1 + ma2 + rank * mb2_sp_stride(), mb2_sp_for_rank(rank),
                static_cast<size_t>(ma1_sp() + mb1_sp_stride() + ma2_sp())};
    }

private:
    constexpr int32_t stride(int32_t rows) const noexcept {
        return static_cast<int32_t>(tp::sp_stride(rows, tp::sp_layout_world(world)));
    }
    constexpr int32_t rows_of(int32_t rows, int32_t rank) const noexcept {
        const int32_t s = stride(rows), rem = rows - rank * s;
        return rem <= 0 ? 0 : (rem < s ? rem : s);
    }
};

// ============================================================================
// 6b. Monotonic Per-Layer Prefetch Generation Allocator (P0-5 Deadlock Guard)
// ============================================================================
// Every joint (L1+L14) AND single-layer (Chunk 1 L1 or L14 relaunch) publication draws from
// ONE strictly monotonic counter so no two consecutive publications can EVER reuse a generation.

struct MonotonicLayerGen {
    uint64_t next_seq    = 0ULL;
    uint64_t layer[2]    = {0ULL, 0ULL};

    constexpr void reset() noexcept {
        next_seq = 0ULL;
        layer[0] = 0ULL;
        layer[1] = 0ULL;
    }

    constexpr uint64_t publish_both() noexcept {
        const uint64_t g = ++next_seq;
        layer[0] = g;
        layer[1] = g;
        return g;
    }

    constexpr uint64_t publish_layer(int li) noexcept {
        const uint64_t g = ++next_seq;
        if (li == 0 || li == 1) layer[li] = g;
        return g;
    }
};

// ============================================================================
// 6c. Wire Engram Lookahead Consistency Validator (P1-5)
// ============================================================================

inline constexpr bool validate_lookahead_hdr(
    int32_t slot_id,
    int32_t pos0,
    int32_t next_m,
    uint32_t next_pp_ab,
    int32_t next_pp_ma,
    uint32_t reserved,
    int32_t max_slots,
    int32_t max_prefill_batch,
    int32_t max_ctx,
    bool is_paired_32k,
    uint32_t fwd_flags,
    int32_t cur_slot0,
    int32_t cur_pos0,
    int32_t cur_m,
    uint32_t prompt_total_len,
    int32_t world = kWorldSize
) noexcept {
    if (reserved != 0u) return false;
    if (slot_id < 0 || slot_id >= max_slots) return false;
    if (pos0 < 0 || next_m <= 0 || next_m > max_prefill_batch) return false;
    if (static_cast<int64_t>(pos0) + static_cast<int64_t>(next_m) > static_cast<int64_t>(max_ctx)) {
        return false;
    }
    if (next_pp_ab > 1u) return false;
    if (next_pp_ab != 0u) {
        if (next_pp_ma <= 0 || next_pp_ma >= next_m || (next_pp_ma % tp::sp_half_align(world)) != 0) return false;
    } else {
        if (next_pp_ma != 0) return false;
    }
    if (is_paired_32k) {
        // Paired-32K lookahead always prefetches the immediately following chunk of the SAME slot
        // on a non-final pair (skip_lm_head bit 4u set) within prompt_total_len.
        if ((fwd_flags & 4u) == 0u) return false;
        if (slot_id != cur_slot0) return false;
        if (static_cast<int64_t>(pos0) != static_cast<int64_t>(cur_pos0) + static_cast<int64_t>(cur_m)) {
            return false;
        }
        if (prompt_total_len != 0u &&
            static_cast<uint64_t>(pos0) + static_cast<uint64_t>(next_m) > static_cast<uint64_t>(prompt_total_len)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 7. Cluster Step Agreement Digest (All Ranks Must Agree on Exact Geometry)
// ============================================================================

// Disjoint quarter-packed local-Q row-slice layout inside d_sub_out_ for
// Direct-MR W2 across A1, B1, A2, B2 (0 extra VRAM!).
// Each half writes at most q_rows * H floats, so all 4 halves combined use
// (ma1_sp + mb1_sp + ma2_sp + mb2_sp) * H <= 8192 * H floats (<= 160 MiB < 320 MiB).
// Three ranks: 10924 rows of the same 16384-row buffer.
struct Paired32kLocalQLayout {
    bool   valid      = false;
    size_t a1_row_off = 0u;
    size_t b1_row_off = 0u;
    size_t a2_row_off = 0u;
    size_t b2_row_off = 0u;
    size_t total_rows = 0u;
};

inline constexpr Paired32kLocalQLayout plan_disjoint_local_q_layout(
    int32_t ma1, int32_t mb1, int32_t ma2, int32_t mb2, int32_t max_sub_out_rows, int32_t world = kWorldSize
) noexcept {
    Paired32kLocalQLayout out{};
    if (ma1 <= 0 || mb1 <= 0 || ma2 <= 0 || mb2 <= 0 || max_sub_out_rows <= 0) return out;
    const int ranks = tp::sp_layout_world(world);
    const size_t s_a1 = static_cast<size_t>(tp::sp_stride(ma1, ranks));
    const size_t s_b1 = static_cast<size_t>(tp::sp_stride(mb1, ranks));
    const size_t s_a2 = static_cast<size_t>(tp::sp_stride(ma2, ranks));
    const size_t s_b2 = static_cast<size_t>(tp::sp_stride(mb2, ranks));
    const size_t tot  = s_a1 + s_b1 + s_a2 + s_b2;
    if (tot > static_cast<size_t>(max_sub_out_rows)) return out;
    out.valid      = true;
    out.a1_row_off = 0u;
    out.b1_row_off = s_a1;
    out.a2_row_off = s_a1 + s_b1;
    out.b2_row_off = s_a1 + s_b1 + s_a2;
    out.total_rows = tot;
    return out;
}

inline constexpr bool chunk_dmr_eligible(bool wire_a_valid, bool wire_b_valid) noexcept {
    return wire_a_valid && wire_b_valid;
}

// Quarter-packed disjoint local-Q offsets in d_sub_out_ are ONLY enabled when every W2 half
// across both chunks uses Direct-MR (never Staged RS, which writes full-chunk mb.sub_out_f32).
inline constexpr bool can_use_disjoint_local_q(
    bool unblocked_c1_req, bool layout_valid, bool c0_dmr_ok, bool c1_dmr_ok
) noexcept {
    return unblocked_c1_req && layout_valid && c0_dmr_ok && c1_dmr_ok;
}

struct Paired32kChunkTransportPlan {
    bool     resw2            = false;
    bool     use_decoupled_tx = false;
    int      decoupled_mode   = 0;
    uint32_t ring_slots       = 0u;
    ds41::prefill_p16b::W2DirectMrBandPlan wire_a{};
    ds41::prefill_p16b::W2DirectMrBandPlan wire_b{};
};

inline constexpr uint64_t pack_w2_half_transport(
    bool dmr_valid, int32_t num_bands, int32_t q_rows, uint32_t pad_mask, bool resw2
) noexcept {
    return (static_cast<uint64_t>(dmr_valid ? 1u : 0u)) |
           (static_cast<uint64_t>(resw2 ? 1u : 0u) << 1) |
           (static_cast<uint64_t>(static_cast<uint32_t>(num_bands) & 0xFFu) << 8) |
           (static_cast<uint64_t>(pad_mask & 0xFFu) << 16) |
           (static_cast<uint64_t>(static_cast<uint32_t>(q_rows)) << 32);
}

inline constexpr uint64_t fold_u64_fnv1a(uint64_t h, uint64_t v) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (v >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

inline constexpr uint64_t step_agreement_tag(
    int32_t ma1, int32_t mb1, int32_t ma2, int32_t mb2,
    uint64_t w2_agree1, uint64_t w2_agree2,
    uint64_t w2_fallback1 = 0ULL, uint64_t w2_fallback2 = 0ULL,
    uint64_t extra_agree = 0ULL
) noexcept {
    uint64_t h = fold_u64_fnv1a(14695981039346656037ULL, kStepAgreeSeed);
    h = fold_u64_fnv1a(h, (static_cast<uint64_t>(static_cast<uint32_t>(ma1)) << 32) | static_cast<uint32_t>(mb1));
    h = fold_u64_fnv1a(h, (static_cast<uint64_t>(static_cast<uint32_t>(ma2)) << 32) | static_cast<uint32_t>(mb2));
    h = fold_u64_fnv1a(h, w2_agree1);
    h = fold_u64_fnv1a(h, w2_agree2);
    h = fold_u64_fnv1a(h, w2_fallback1);
    h = fold_u64_fnv1a(h, w2_fallback2);
    h = fold_u64_fnv1a(h, extra_agree);
    return h == 0ULL ? 1ULL : h;
}

// ============================================================================
// 8. Pure Host 4-Way CSR Reference Model (Verifies Kernel Block Partitioning)
// ============================================================================

struct Csr4RefResult {
    int32_t              num_active = 0;
    std::vector<int32_t> active_exp;  // [384]
    std::vector<int32_t> offs;        // [385]
    std::vector<int32_t> b1;          // [385]
    std::vector<int32_t> a2;          // [385]
    std::vector<int32_t> b2;          // [385]
    std::vector<int32_t> expert_rows; // [total_pairs]
    std::vector<float>   pair_rw;     // [total_pairs]
    std::vector<uint8_t> pair_slot;   // [total_pairs]
};

inline Csr4RefResult build_csr4_reference(
    const int32_t* eids_a1, const float* rw_a1, int32_t ma1,
    const int32_t* eids_b1, const float* rw_b1, int32_t mb1,
    const int32_t* eids_a2, const float* rw_a2, int32_t ma2,
    const int32_t* eids_b2, const float* rw_b2, int32_t mb2,
    int32_t csr_blocks = 48
) {
    constexpr int32_t E = kNumRoutedExperts;
    const std::array<const int32_t*, 4> eids = {eids_a1, eids_b1, eids_a2, eids_b2};
    const std::array<const float*, 4>   rws  = {rw_a1, rw_b1, rw_a2, rw_b2};
    const std::array<int32_t, 4>        ms   = {ma1, mb1, ma2, mb2};
    const std::array<int32_t, 4>        offs_tok = {0, ma1, ma1 + mb1, ma1 + mb1 + ma2};

    std::array<std::vector<int32_t>, 4> blk_cnt;
    for (int h = 0; h < 4; ++h) {
        blk_cnt[h].assign(static_cast<size_t>(csr_blocks) * static_cast<size_t>(E), 0);
        const int32_t np = ms[h] * kTopK;
        const int32_t chunk = (np + csr_blocks - 1) / csr_blocks;
        for (int32_t b = 0; b < csr_blocks; ++b) {
            const int32_t lo = b * chunk;
            const int32_t hi = std::min(np, lo + chunk);
            for (int32_t i = lo; i < hi; ++i) {
                const int32_t e = eids[h][i];
                if (e >= 0 && e < E) blk_cnt[h][static_cast<size_t>(b) * E + e]++;
            }
        }
    }

    Csr4RefResult out{};
    out.active_exp.assign(E, 0);
    out.offs.assign(E + 1, 0);
    out.b1.assign(E + 1, 0);
    out.a2.assign(E + 1, 0);
    out.b2.assign(E + 1, 0);

    std::array<std::vector<int32_t>, 4> blk_cur = blk_cnt;
    int32_t row_cursor = 0;
    int32_t act_cursor = 0;
    for (int32_t e = 0; e < E; ++e) {
        std::array<int32_t, 4> t = {0, 0, 0, 0};
        for (int32_t b = 0; b < csr_blocks; ++b) {
            for (int h = 0; h < 4; ++h) t[h] += blk_cnt[h][static_cast<size_t>(b) * E + e];
        }
        const int32_t cnt = t[0] + t[1] + t[2] + t[3];
        if (cnt > 0) {
            out.active_exp[act_cursor] = e;
            out.offs[act_cursor] = row_cursor;
            out.b1[act_cursor]   = row_cursor + t[0];
            out.a2[act_cursor]   = row_cursor + t[0] + t[1];
            out.b2[act_cursor]   = row_cursor + t[0] + t[1] + t[2];
            ++act_cursor;
        }
        int32_t cur[4] = {row_cursor, row_cursor + t[0], row_cursor + t[0] + t[1], row_cursor + t[0] + t[1] + t[2]};
        for (int32_t b = 0; b < csr_blocks; ++b) {
            for (int h = 0; h < 4; ++h) {
                const int32_t c = blk_cnt[h][static_cast<size_t>(b) * E + e];
                blk_cur[h][static_cast<size_t>(b) * E + e] = cur[h];
                cur[h] += c;
            }
        }
        row_cursor += cnt;
    }
    out.num_active = act_cursor;
    for (int32_t i = act_cursor; i <= E; ++i) {
        if (i < E) out.active_exp[i] = 0;
        out.offs[i] = out.b1[i] = out.a2[i] = out.b2[i] = row_cursor;
    }

    out.expert_rows.assign(static_cast<size_t>(row_cursor), -1);
    out.pair_rw.assign(static_cast<size_t>(row_cursor), 0.0f);
    out.pair_slot.assign(static_cast<size_t>(row_cursor), 0u);

    for (int h = 0; h < 4; ++h) {
        const int32_t np = ms[h] * kTopK;
        const int32_t chunk = (np + csr_blocks - 1) / csr_blocks;
        for (int32_t b = 0; b < csr_blocks; ++b) {
            const int32_t lo = b * chunk;
            const int32_t hi = std::min(np, lo + chunk);
            for (int32_t i = lo; i < hi; ++i) {
                const int32_t tok = i / kTopK;
                const int32_t slot = i - tok * kTopK;
                const int32_t e = eids[h][i];
                if (e >= 0 && e < E) {
                    const int32_t dst = blk_cur[h][static_cast<size_t>(b) * E + e]++;
                    out.expert_rows[dst] = offs_tok[h] + tok;
                    out.pair_rw[dst]     = rws[h][i];
                    out.pair_slot[dst]   = static_cast<uint8_t>(slot);
                }
            }
        }
    }
    return out;
}

#undef DS41_P32K_HD

} // namespace ds41::paired_32k
