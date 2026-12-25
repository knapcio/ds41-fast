#ifndef DS41_MHC_SHARDED_HPP
#define DS41_MHC_SHARDED_HPP

// ============================================================================
// Rank-sharded attention mHC projection: host/device layout, exact 3-group
// quarter math, policy, and startup agreement digest (0-ULP, BINV=1).
//
// Each rank r in {0..3} owns ten contiguous K-splits [10r, 10r+10) of the
// 40-split BINV=1 FP32 hc_attn_fn projection (0.49 MB/layer vs 1.97 MB, 4x
// less DRAM, zero rank skew). Within each rank's 10 splits, the splits compress
// into exactly 3 FP32 partial sums per output column (24 x 3 = 72 FP32 = 288 B/row)
// matching `dev_mhc_split_sinkhorn_warp16<40, true>`'s exact "ten ordered sums
// of four" tree:
//   - Rank 0 (splits  0.. 9): g0=(s0+s1)+(s2+s3), g1=(s4+s5)+(s6+s7), g2L=(s8+s9)
//   - Rank 1 (splits 10..19): g2R=(s10+s11),      g3=(s12+s13)+(s14+s15), g4=(s16+s17)+(s18+s19)
//   - Rank 2 (splits 20..29): g5=(s20+s21)+(s22+s23), g6=(s24+s25)+(s26+s27), g7L=(s28+s29)
//   - Rank 3 (splits 30..39): g7R=(s30+s31),      g8=(s32+s33)+(s34+s35), g9=(s36+s37)+(s38+s39)
//
// The 288 B/row partials ride behind the Direct-MR QKV AllGather using a shared
// 86-CTA wave barrier (56 QKV + 30 mHC). The receiver reconstructs g2 = g2L + g2R
// and g7 = g7L + g7R and accumulates g0..g9 in ascending order before multiplying
// by rsqrt and running Sinkhorn. Every addition and parenthesization is
// bit-identical to the unsharded 40-split kernel (0-ULP on all 4 ranks).
//
// Inspired by rank-sharded mHC in MiaAI-Lab/ds41f-4xgx10-switchless (MIT),
// adapted here to preserve ds41-fast's exact BINV=1 3xBF16 split40 numerics
// and Direct-MR wave-synchronized transport.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define DS41_MHC_SHARD_HD __host__ __device__
#else
#define DS41_MHC_SHARD_HD
#endif

namespace ds41::mhc_sharded {

inline constexpr int    kSplits              = 40;
inline constexpr int    kCols                = 24; // 4 pre + 4 post + 16 comb
inline constexpr int    kOutBlocks           = 3;  // 8 outputs per block
inline constexpr int    kSplitCols           = 128; // hidden columns per split (2 x 64)
inline constexpr int    kSplitsPerRank       = kSplits / ds41::kWorldSize; // 10
inline constexpr int    kGroupsPerRank       = 3;  // 2 full 4-split groups + 1 half 2-split group
inline constexpr int    kPayloadFloatsPerRow = kGroupsPerRank * kCols; // 72 FP32
inline constexpr size_t kPayloadBytesPerRow  = static_cast<size_t>(kPayloadFloatsPerRow) * sizeof(float); // 288 B
inline constexpr size_t kPayloadU16PerRow    = kPayloadBytesPerRow / sizeof(uint16_t); // 144 u16
inline constexpr int    kMaxRows             = 8;  // paired split40 path (BINV, M <= 8)
inline constexpr int    kShardGridX          = kOutBlocks;     // 3
inline constexpr int    kShardGridZ          = kSplitsPerRank; // 10
inline constexpr int    kShardCtas           = kShardGridX * kShardGridZ; // 30
inline constexpr int    kGroupCtrs           = kOutBlocks * kGroupsPerRank; // 9
inline constexpr size_t kGroupCtrAllocBytes  = 128u; // cache-line aligned

static_assert(kSplits == ds41::kWorldSize * kSplitsPerRank, "40 splits divide evenly across 4 ranks");
static_assert(kSplits * kSplitCols == ds41::kHiddenSize, "40 x 128 columns cover H per stream");
static_assert(kPayloadBytesPerRow == 288u, "72 FP32 group partials = 288 B/row/rank");
static_assert((kPayloadBytesPerRow & 31u) == 0u, "288 B/row is 32-byte aligned for every M and rank");
static_assert(kShardCtas == 30, "3 output blocks x 10 splits = 30 CTAs/rank");
static_assert(kGroupCtrs * sizeof(uint32_t) <= kGroupCtrAllocBytes, "9 group counters fit in 128 B");

DS41_MHC_SHARD_HD inline constexpr int rank_split_begin(int rank) noexcept {
    return rank * kSplitsPerRank;
}

DS41_MHC_SHARD_HD inline constexpr int rank_group_for_local_split(int rank, int local_sk) noexcept {
    if ((rank & 1) == 0) {
        return (local_sk < 4) ? 0 : ((local_sk < 8) ? 1 : 2);
    }
    return (local_sk < 2) ? 0 : ((local_sk < 6) ? 1 : 2);
}

DS41_MHC_SHARD_HD inline constexpr int rank_group_local_begin(int rank, int grp) noexcept {
    if ((rank & 1) == 0) {
        return (grp == 0) ? 0 : ((grp == 1) ? 4 : 8);
    }
    return (grp == 0) ? 0 : ((grp == 1) ? 2 : 6);
}

DS41_MHC_SHARD_HD inline constexpr int rank_group_split_count(int rank, int grp) noexcept {
    if ((rank & 1) == 0) {
        return (grp < 2) ? 4 : 2;
    }
    return (grp == 0) ? 2 : 4;
}

// Local staging layout inside d_mhc_split_scratch_: [row, col, local_sk]
template <int SPLITS = kSplitsPerRank>
DS41_MHC_SHARD_HD inline constexpr size_t local_stage_index(int row, int col, int local_sk) noexcept {
    return (static_cast<size_t>(row) * kCols + static_cast<size_t>(col)) * SPLITS +
           static_cast<size_t>(local_sk);
}

// Per-rank wire payload layout: [row, grp, col] (24 contiguous floats per group -> coalesced writes/reads)
template <int GROUPS = kGroupsPerRank>
DS41_MHC_SHARD_HD inline constexpr size_t payload_index(int row, int grp, int col) noexcept {
    return (static_cast<size_t>(row) * GROUPS + static_cast<size_t>(grp)) * kCols +
           static_cast<size_t>(col);
}

// Which K-splits a rank computes and how they fall into its partial sums. One sender kernel body
// serves both shapes below.
struct FourRankShape {
    static constexpr int kSplitsLocal = kSplitsPerRank;
    static constexpr int kGroups      = kGroupsPerRank;
    DS41_MHC_SHARD_HD static constexpr int split_begin(int rank) noexcept { return rank_split_begin(rank); }
    DS41_MHC_SHARD_HD static constexpr int group_of(int rank, int local_sk) noexcept { return rank_group_for_local_split(rank, local_sk); }
    DS41_MHC_SHARD_HD static constexpr int group_begin(int rank, int grp) noexcept { return rank_group_local_begin(rank, grp); }
    DS41_MHC_SHARD_HD static constexpr int group_splits(int rank, int grp) noexcept { return rank_group_split_count(rank, grp); }
};

// --- Three ranks (DS41_TP3_RANK2_BALANCE=1) ----------------------------------------------------------
// Forty splits do not divide by three, so each rank takes whole sums of four splits: 3, 3 and 4 of the
// ten. Rank 2 takes the fourth because it has 8 attention heads less to compute. No sum is cut, so the
// receiver only adds the ten values in ascending order, as the unsharded kernel does.
inline constexpr int kSums        = kSplits / 4; // 10
inline constexpr int kTp3MaxSums  = 4;
inline constexpr int kTp2Sums     = 5; // two ranks: 20 splits/rank = 5 whole sums of 4 (zero cut groups)
DS41_MHC_SHARD_HD inline constexpr int tp3_sums(int rank) noexcept { return rank == 2 ? kTp3MaxSums : 3; }
DS41_MHC_SHARD_HD inline constexpr int tp3_first_sum(int rank) noexcept { return 3 * rank; }
DS41_MHC_SHARD_HD inline constexpr int tp2_first_sum(int rank) noexcept { return kTp2Sums * rank; }

template <int SUMS>
struct WholeSumShape {
    static_assert(SUMS == 3 || SUMS == kTp3MaxSums || SUMS == kTp2Sums);
    static constexpr int kSplitsLocal = 4 * SUMS;
    static constexpr int kGroups      = SUMS;
    DS41_MHC_SHARD_HD static constexpr int split_begin(int rank) noexcept {
        if constexpr (SUMS == kTp2Sums) return 4 * tp2_first_sum(rank);
        else return 4 * tp3_first_sum(rank);
    }
    DS41_MHC_SHARD_HD static constexpr int group_of(int, int local_sk) noexcept { return local_sk >> 2; }
    DS41_MHC_SHARD_HD static constexpr int group_begin(int, int grp) noexcept { return 4 * grp; }
    DS41_MHC_SHARD_HD static constexpr int group_splits(int, int) noexcept { return 4; }
};

// Two ranks: 640 wq_a + 256 wkv = 896 BF16/row, followed by 5 x 24 FP32 = 480 B/row (240 u16).
DS41_MHC_SHARD_HD inline constexpr int tp2_qkv_cols() noexcept {
    return static_cast<int>(ds41::tp::q_lora_range(0, 2).size() + ds41::tp::kv_latent_range(0, 2).size());
}
DS41_MHC_SHARD_HD inline constexpr size_t tp2_payload_byte_off(int rows) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(tp2_qkv_cols()) * sizeof(uint16_t);
}
inline constexpr size_t kTp2PayloadBytesPerRow = static_cast<size_t>(kTp2Sums) * kCols * sizeof(float); // 480 B
inline constexpr size_t kTp2SlotU16PerRow =
    static_cast<size_t>(tp2_qkv_cols()) + static_cast<size_t>(kTp2Sums) * kCols * 2u; // 1136 u16
static_assert(tp2_first_sum(1) + kTp2Sums == kSums, "two ranks cover the ten sums");
static_assert(kTp2PayloadBytesPerRow == 480u && (kTp2PayloadBytesPerRow & 31u) == 0u, "480 B/row is 32B aligned");
static_assert(kOutBlocks * kTp2Sums * sizeof(uint32_t) <= kGroupCtrAllocBytes, "15 group counters fit in 128 B");

// The sums travel behind the sender's own QKV columns (640, 576 and 576 BF16 per row). All ranks send slots
// of one size, set by rank 0, so the fourth sum of rank 2 costs nothing on the wire.
DS41_MHC_SHARD_HD inline constexpr int tp3_qkv_cols(int rank) noexcept {
    return static_cast<int>(ds41::tp::q_lora_range(rank, 3).size() + ds41::tp::kv_latent_range(rank, 3).size());
}
DS41_MHC_SHARD_HD inline constexpr size_t tp3_payload_byte_off(int rank, int rows) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(tp3_qkv_cols(rank)) * sizeof(uint16_t);
}
inline constexpr size_t tp3_used_u16_per_row(int rank) noexcept {
    return static_cast<size_t>(tp3_qkv_cols(rank)) + static_cast<size_t>(tp3_sums(rank)) * kCols * 2u;
}
inline constexpr size_t kTp3SlotU16PerRow = tp3_used_u16_per_row(0); // 784
static_assert(tp3_first_sum(2) + tp3_sums(2) == kSums, "three ranks cover the ten sums");
static_assert(kTp3SlotU16PerRow >= tp3_used_u16_per_row(1) && kTp3SlotU16PerRow >= tp3_used_u16_per_row(2));
static_assert(kOutBlocks * kTp3MaxSums * sizeof(uint32_t) <= kGroupCtrAllocBytes, "12 group counters fit in 128 B");

// What the wiring needs, for either world size. `qkv_elems` is the size of the all-gather without mHC.
inline constexpr int shard_ctas(int world, int rank) noexcept {
    return world == 2 ? kOutBlocks * 4 * kTp2Sums
         : (world == 3 ? kOutBlocks * 4 * tp3_sums(rank) : kShardCtas);
}
inline constexpr size_t shard_slot_elems(int world, int rows, size_t qkv_elems) noexcept {
    return world == 2 ? static_cast<size_t>(rows) * kTp2SlotU16PerRow
         : (world == 3 ? static_cast<size_t>(rows) * kTp3SlotU16PerRow
                       : qkv_elems + static_cast<size_t>(rows) * kPayloadU16PerRow);
}

DS41_MHC_SHARD_HD inline float add_rn_f32(float a, float b) noexcept {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

// Exact 10-group ascending summation matching dev_mhc_split_sinkhorn_warp16<40, true>.
DS41_MHC_SHARD_HD inline float reduce_rank_groups_to_f32(
    const float r0[3], const float r1[3], const float r2[3], const float r3[3]
) noexcept {
    float acc = 0.0f;
    acc = add_rn_f32(acc, r0[0]);                      // k=0: (s0+s1)+(s2+s3)
    acc = add_rn_f32(acc, r0[1]);                      // k=1: (s4+s5)+(s6+s7)
    acc = add_rn_f32(acc, add_rn_f32(r0[2], r1[0]));   // k=2: (s8+s9)+(s10+s11)
    acc = add_rn_f32(acc, r1[1]);                      // k=3: (s12+s13)+(s14+s15)
    acc = add_rn_f32(acc, r1[2]);                      // k=4: (s16+s17)+(s18+s19)
    acc = add_rn_f32(acc, r2[0]);                      // k=5: (s20+s21)+(s22+s23)
    acc = add_rn_f32(acc, r2[1]);                      // k=6: (s24+s25)+(s26+s27)
    acc = add_rn_f32(acc, add_rn_f32(r2[2], r3[0]));   // k=7: (s28+s29)+(s30+s31)
    acc = add_rn_f32(acc, r3[1]);                      // k=8: (s32+s33)+(s34+s35)
    acc = add_rn_f32(acc, r3[2]);                      // k=9: (s36+s37)+(s38+s39)
    return acc;
}

// The same ten sums from three ranks.
DS41_MHC_SHARD_HD inline float reduce_three_ranks_to_f32(
    const float r0[3], const float r1[3], const float r2[4]
) noexcept {
    float acc = 0.0f;
    for (int g = 0; g < 3; ++g) acc = add_rn_f32(acc, r0[g]); // k=0..2
    for (int g = 0; g < 3; ++g) acc = add_rn_f32(acc, r1[g]); // k=3..5
    for (int g = 0; g < 4; ++g) acc = add_rn_f32(acc, r2[g]); // k=6..9
    return acc;
}

// The same ten sums from two ranks (5 + 5 whole sums of 4, bit-identical 0-ULP to unsharded split40).
DS41_MHC_SHARD_HD inline float reduce_two_ranks_to_f32(
    const float r0[5], const float r1[5]
) noexcept {
    float acc = 0.0f;
    for (int g = 0; g < 5; ++g) acc = add_rn_f32(acc, r0[g]); // k=0..4
    for (int g = 0; g < 5; ++g) acc = add_rn_f32(acc, r1[g]); // k=5..9
    return acc;
}

// DS41_MHC_SHARDED (default 1, attention-only):
//   unset / "" / "1"  attention mHC sharded on the Direct-MR q AllGather (288 B/row/rank)
//   "0"               off (rollback to unsharded 120-CTA attention mHC)
//   anything else     off, with a warning in the init log
inline bool parse_mhc_sharded(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return v[0] == '1' && v[1] == '\0';
}

inline bool env_mhc_sharded() noexcept {
    return parse_mhc_sharded(std::getenv("DS41_MHC_SHARDED"));
}

inline bool mhc_sharded_value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}

// Eligibility for sharding attention mHC: BINV=1 paired split40 path (M=1..8,
// H=5120, four ranks or three with DS41_TP3_RANK2_BALANCE=1, raw FP32 hc_attn_fn, fused Sinkhorn, Direct-MR transport ready).
struct ShardPolicyInput {
    bool enabled      = false; // DS41_MHC_SHARDED=1 active
    bool binv         = false;
    bool deferred     = false; // Pass 17B deferral would apply
    bool onthefly_f32 = false;
    bool p41a_terms   = false; // DS41_P41A_MHC_TERMS uses another kernel
    bool paired       = true;  // DS41_C1_MHC_PAIRED selects split40<1,true,true>
    int  rows         = 0;
    int  hidden       = 0;
    int  world        = 0;
    bool transport_ok = false; // Direct-MR QKV carrying collective & side stream ready
    bool rank2_balance = false; // DS41_TP3_RANK2_BALANCE=1, three ranks only
};

inline constexpr bool can_shard(const ShardPolicyInput& in) noexcept {
    return in.enabled && in.binv && in.deferred && in.onthefly_f32 && !in.p41a_terms && in.paired &&
           in.rows >= 1 && in.rows <= kMaxRows && in.hidden == ds41::kHiddenSize &&
           ds41::tp::tp_feature_policy(in.world).sharded_mhc && (in.world != 3 || in.rank2_balance) && in.transport_ok;
}

// Effective switches that change the Direct-MR QKV AllGather wire payload;
// folded into the startup agreement digest so all 4 ranks must agree.
struct ShardAgreement {
    bool enabled        = false;
    bool onthefly_f32   = true;
    bool paired         = true;
    bool p41a_terms     = false;
    bool decode_fused   = true;
    bool tc_decode_gemv = true;
};

inline uint64_t fold_startup_agreement(uint64_t digest, const ShardAgreement& a) noexcept {
    if (!a.enabled) return digest; // off: digest unchanged
    const uint8_t tag[10] = {
        'M', 'H', 'S', '4',
        1u,
        static_cast<uint8_t>(a.onthefly_f32 ? 1u : 0u),
        static_cast<uint8_t>(a.paired ? 1u : 0u),
        static_cast<uint8_t>(a.p41a_terms ? 1u : 0u),
        static_cast<uint8_t>(a.decode_fused ? 1u : 0u),
        static_cast<uint8_t>(a.tc_decode_gemv ? 1u : 0u),
    };
    for (uint8_t b : tag) {
        digest ^= static_cast<uint64_t>(b);
        digest *= 1099511628211ULL;
    }
    return digest;
}

inline bool env_flag_is_one(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_flag_atoi_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_flag_bool_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

inline bool env_c1_mhc_paired() noexcept {
    return env_flag_atoi_default_on("DS41_C1_MHC_PAIRED");
}

inline ShardAgreement env_shard_agreement() noexcept {
    ShardAgreement a{};
    const bool behind_on = env_flag_bool_default_on("DS41_MHC_BEHIND_AR");
    a.enabled        = behind_on && env_mhc_sharded();
    a.onthefly_f32   = env_flag_bool_default_on("DS41_MHC_ONTHEFLY_FP32");
    a.paired         = env_c1_mhc_paired();
    a.p41a_terms     = env_flag_is_one(std::getenv("DS41_P41A_MHC_TERMS"));
    a.decode_fused   = env_flag_atoi_default_on("DS41_DECODE_FUSED");
    a.tc_decode_gemv = env_flag_atoi_default_on("DS41_TC_DECODE_GEMV");
    return a;
}

} // namespace ds41::mhc_sharded

#endif // DS41_MHC_SHARDED_HPP
