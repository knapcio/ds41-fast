#ifndef DS41_MHC_SHARDED_HPP
#define DS41_MHC_SHARDED_HPP

// ============================================================================
// Rank-sharded mHC projection: host/device layout, exact 3-group quarter math,
// policy, and startup agreement digest (0-ULP, BINV=1).
//
// Each rank r in {0..3} owns ten contiguous K-splits [10r, 10r+10) of the
// 40-split BINV=1 FP32 hc_fn projection (0.49 MB/sublayer vs 1.97 MB, 4x less
// DRAM, zero rank skew). Within each rank's 10 splits, the splits compress into
// exactly 3 FP32 partial sums per output column (24 x 3 = 72 FP32 = 288 B/row)
// matching `dev_mhc_split_sinkhorn_warp16<40, true>`'s exact "ten ordered sums
// of four" tree:
//   - Rank 0 (splits  0.. 9): g0=(s0+s1)+(s2+s3), g1=(s4+s5)+(s6+s7), g2L=(s8+s9)
//   - Rank 1 (splits 10..19): g2R=(s10+s11),      g3=(s12+s13)+(s14+s15), g4=(s16+s17)+(s18+s19)
//   - Rank 2 (splits 20..29): g5=(s20+s21)+(s22+s23), g6=(s24+s25)+(s26+s27), g7L=(s28+s29)
//   - Rank 3 (splits 30..39): g7R=(s30+s31),      g8=(s32+s33)+(s34+s35), g9=(s36+s37)+(s38+s39)
//
// The receiver reconstructs g2 = g2L + g2R and g7 = g7L + g7R and accumulates
// g0..g9 in ascending order before multiplying by rsqrt and running Sinkhorn.
// Every addition and parenthesization is bit-identical to the unsharded 40-split
// kernel (0-ULP on all 4 ranks).
//
// Inspired by rank-sharded mHC in MiaAI-Lab/ds41f-4xgx10-switchless (MIT),
// adapted here to preserve ds41-fast's exact BINV=1 3xBF16 split40 numerics
// and Direct-MR wave-synchronized transport.
// ============================================================================

#include "ds41_config.h"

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
inline constexpr size_t kFfnRxAllocBytes     =
    static_cast<size_t>(ds41::kWorldSize) * static_cast<size_t>(kMaxRows) * kPayloadBytesPerRow; // 9,216 B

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
DS41_MHC_SHARD_HD inline constexpr size_t local_stage_index(int row, int col, int local_sk) noexcept {
    return (static_cast<size_t>(row) * kCols + static_cast<size_t>(col)) * kSplitsPerRank +
           static_cast<size_t>(local_sk);
}

// Per-rank wire payload layout: [row, grp, col] (24 contiguous floats per group -> coalesced writes/reads)
DS41_MHC_SHARD_HD inline constexpr size_t payload_index(int row, int grp, int col) noexcept {
    return (static_cast<size_t>(row) * kGroupsPerRank + static_cast<size_t>(grp)) * kCols +
           static_cast<size_t>(col);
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

// DS41_MHC_SHARDED (default 0, opt-in):
//   0  off
//   1  both attention (on q all-gather) and FFN (on s_mhc_ during W1W3)
//   2  attention only
//   3  FFN only
enum class MhcShardMode : int { kOff = 0, kBoth = 1, kAttnOnly = 2, kFfnOnly = 3 };

inline MhcShardMode parse_mhc_sharded(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return MhcShardMode::kOff;
    if (v[0] < '0' || v[0] > '3' || v[1] != '\0') return MhcShardMode::kOff;
    return static_cast<MhcShardMode>(v[0] - '0');
}

inline MhcShardMode env_mhc_sharded_mode() noexcept {
    return parse_mhc_sharded(std::getenv("DS41_MHC_SHARDED"));
}

inline bool mhc_sharded_value_recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] >= '0' && v[0] <= '3' && v[1] == '\0');
}

inline constexpr bool shard_attn_enabled(MhcShardMode m) noexcept {
    return m == MhcShardMode::kBoth || m == MhcShardMode::kAttnOnly;
}

inline constexpr bool shard_ffn_enabled(MhcShardMode m) noexcept {
    return m == MhcShardMode::kBoth || m == MhcShardMode::kFfnOnly;
}

// Eligibility for sharding a sublayer: BINV=1 paired split40 path (M=1..8,
// H=5120, W=4, raw FP32 hc_fn, fused Sinkhorn, transport ready).
struct ShardPolicyInput {
    bool enabled      = false; // sublayer enabled by DS41_MHC_SHARDED mode
    bool binv         = false;
    bool deferred     = false; // Pass 17B deferral would apply
    bool onthefly_f32 = false;
    bool p41a_terms   = false; // DS41_P41A_MHC_TERMS uses another kernel
    bool paired       = true;  // DS41_C1_MHC_PAIRED selects split40<1,true,true>
    int  rows         = 0;
    int  hidden       = 0;
    int  world        = 0;
    bool transport_ok = false; // carrying collective / side stream ready
};

inline constexpr bool can_shard(const ShardPolicyInput& in) noexcept {
    return in.enabled && in.binv && in.deferred && in.onthefly_f32 && !in.p41a_terms && in.paired &&
           in.rows >= 1 && in.rows <= kMaxRows && in.hidden == ds41::kHiddenSize &&
           in.world == ds41::kWorldSize && in.transport_ok;
}

// Effective switches that change the collective wire payloads or collective count;
// folded into the startup agreement digest so all 4 ranks must agree.
struct ShardAgreement {
    MhcShardMode mode           = MhcShardMode::kOff;
    bool         onthefly_f32   = true;
    bool         paired         = true;
    bool         p41a_terms     = false;
    bool         decode_fused   = true;
    bool         tc_decode_gemv = true;
};

inline uint64_t fold_startup_agreement(uint64_t digest, const ShardAgreement& a) noexcept {
    if (a.mode == MhcShardMode::kOff) return digest; // off: digest unchanged
    const uint8_t tag[10] = {
        'M', 'H', 'S', '3',
        static_cast<uint8_t>(a.mode),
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
    const MhcShardMode mode = env_mhc_sharded_mode();
    a.mode           = behind_on ? mode : MhcShardMode::kOff;
    a.onthefly_f32   = env_flag_bool_default_on("DS41_MHC_ONTHEFLY_FP32");
    a.paired         = env_c1_mhc_paired();
    a.p41a_terms     = env_flag_is_one(std::getenv("DS41_P41A_MHC_TERMS"));
    a.decode_fused   = env_flag_atoi_default_on("DS41_DECODE_FUSED");
    a.tc_decode_gemv = env_flag_atoi_default_on("DS41_TC_DECODE_GEMV");
    return a;
}

} // namespace ds41::mhc_sharded

#endif // DS41_MHC_SHARDED_HPP
