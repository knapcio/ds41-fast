#pragma once

// ============================================================================
// include/ds41_decode_moe_lpt.cuh — Blackwell GB10 (sm_121a) 0-ULP
//   Persistent LPT-Sorted Work-Stealing Hybrid MoE Decode Kernel (M = 1..96)
//
// Target hardware: NVIDIA GB10 (sm_121a), 48 SMs, 24 MiB L2, 100 KiB SMEM/SM.
//
// Key Architectural Innovations (100% 0-ULP Bit-Exact & BINV=1 Safe!):
//   1. In-SMEM 4-Bucket LPT Expert Ordering (< 0.2 us, 0 extra launches,
//      0 global buffers):
//        Bucket 0: m_cnt >= 8   (heavy Zipf experts — launched FIRST at t=0!)
//        Bucket 1: m_cnt in 4..7
//        Bucket 2: m_cnt in 2..3
//        Bucket 3: m_cnt == 1
//      Within each bucket, experts remain in strictly ascending canonical `ei`
//      (`expert_id`) order -> 100% deterministic & CUDA-Graph capturable!
//   2. When shared W2 runs on the auxiliary stream, split routed
//      W1W3 and W2 at the shared completion event. DS41_LPT_SPLIT_SHARED_OVERLAP=0
//      restores the event-before-fused path described below.
//      Single-Launch Persistent W1W3 -> W2 -> Lock-Free Canonical Combine:
//      - Eliminates the W1W3 -> W2 inter-kernel barrier & launch gap across all
//        40 layers! Free CTAs seamlessly transition from W1W3 into W2 on
//        already-completed heavy experts via a lock-free per-expert ready queue
//        (`exp_w1w3_done[]` -> `ready_exp[]`) using PTX `.acq_rel.gpu` atomics
//        (zero full-SM `__threadfence()` pipeline drains!).
//      - Lock-free W2 output to independent `(tok * kTopK + slot, nt)` slices in
//        L2-hot `pair_out` (ZERO ticket spin-waits, 100% LPT-orderable!) with
//        6th-arriver immediate canonical `slot = 0..5` `__fadd_rn` combine into
//        `moe_out` + `discard.global.L2` on dead `pair_out` cache lines (0 B
//        DRAM writeback!).
//   3. Dual-Regime Occupancy & Tile Specialization:
//      - Compact Tier (`HEAVY_M32 = false`, M <= 20, 26.1 KiB SMEM, 3 CTAs/SM =
//        144 CTAs): `smA[8][64]`/`smA[16][32]` + `smW[32][32]` + W2 `M_TILE=16`.
//      - Hybrid-M32 3-CTA/SM Tier (`M32_3CTA = true`, 31.2 KiB SMEM, TRUE
//        3 CTAs/SM = 144 CTAs!): stride-36 `smA_w2[32][36]` (`M_TILE=32` W2
//        halving cold W2 reads for `m_cnt=17..32`!) + W1W3 throttled to 96
//        active CTAs during bulk W1W3 (preventing LPDDR5X bank thrash) and
//        unleashing all 144 CTAs on W1W3's tail & full W2!
//      - Heavy-M16 Tier (`HEAVY_M32 = true`, 34.9 KiB SMEM, 2 CTAs/SM = 96
//        CTAs): full `smA[16][64]` W1W3 + `M_TILE=32` W2 (0 spills!).
//      - ALL paths execute the EXACT same Blackwell `mxf8f6f4` m16n8k32 MMA
//        sequence in ascending K-block order -> strictly 0-ULP bit-identical
//        and 0-ULP batch-invariant (`M=1 == M=6 == M=16 == M=50`)!
// ============================================================================

#include "ds41_config.h"
#include "ds41_c1_decode.hpp"
#include "ds41_inline_w2_scales.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_pack.h"
#include "ds41_tp3_moe_2wave.hpp"
#include "ds41_wormhole_roce.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#include "ds41_decode_moe_opt.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <mutex>
#include <utility>
#endif

namespace ds41::decode_moe_lpt {

inline constexpr int kLptMaxExperts    = ds41::kNumRoutedExperts; // 384
inline constexpr int kLptNumBuckets    = 4;                       // >=8, 4..7, 2..3, 1
inline constexpr int kLptMinM          = 4;
inline constexpr int kLptAutoMaxM      = 32;                      // Auto ON for M=4..32 (C1/C2/C4/C8), OFF for M>=33
inline constexpr int kLptMaxM          = 96;

// The descriptor table is a decode-only view. A null row table continues
// to denote raw (uncompressed) UE8M0. Legacy kernel callers pass offsets.
struct W2Rows {
    const uint32_t* const* table;
    bool descriptors;
    constexpr W2Rows(const uint32_t* const* p, bool encoded = false)
        : table(p), descriptors(encoded) {}
};

inline bool inline_w2_enabled() noexcept {
    return c1::default_on(std::getenv("DS41_INLINE_W2_SCALES"));
}

#ifdef __CUDACC__
#define DS41_LPT_HD __host__ __device__ __forceinline__
#else
#define DS41_LPT_HD inline
#endif

// The packer uses mode 1 for spans of at most one. Forward other
// modes by byte offset, including literal rows and two-bit deltas.
DS41_LPT_HD bool w2_descriptor(const uint8_t* blob, uint32_t offset, uint32_t& word) {
    if (!blob || offset >= inline_w2::kFallback) return false;
    const auto* p = blob + offset;
    if (*p == pack::kScaleRow1Bit) {
        const uint32_t bits = p[2] | (uint32_t(p[3]) << 8) | (uint32_t(p[4] & 3) << 16);
        if (inline_w2::pack(p[1], bits, word)) return true;
    }
    word = inline_w2::kFallback | offset;
    return true;
}

DS41_LPT_HD uint32_t unpack_4sc_mode1(uint32_t base4, uint32_t nb4) {
    return base4 + (((nb4 & 0x0Fu) * 0x00204081u) & 0x01010101u);
}

DS41_LPT_HD void unpack_w2_descriptor(uint32_t word, uint32_t& w0, uint32_t& w1,
                                      uint32_t& w2, uint32_t& w3, uint32_t& w4) {
    const uint32_t base4 = (word >> inline_w2::kScales) * 0x01010101u;
    w0 = unpack_4sc_mode1(base4, word);
    w1 = unpack_4sc_mode1(base4, word >> 4);
    w2 = unpack_4sc_mode1(base4, word >> 8);
    w3 = unpack_4sc_mode1(base4, word >> 12);
    w4 = 0x7f7f0000u | (unpack_4sc_mode1(base4, (word >> 16) & 3u) & 0xffffu);
}
#undef DS41_LPT_HD

// Self-resetting device state layout (in uint32_t elements):
//   [0]              : w1w3_work_ctr
//   [1]              : w2_work_ctr
//   [2]              : ready_tail
//   [3]              : grid_arrive_ctr (w2_arrive_ctr in split PDL red.async mode)
//   [4..5]           : Direct-MR election and credit status
//   [6]              : w1w3_arrive_ctr (split PDL red.async mode only)
//   [7]              : w2_fault_flag (grid-wide sticky fault flag in split PDL red.async mode)
//   [8..15]          : reserved (aligned to 16 uint32_t = 64 B)
//   [16 .. 16+383]   : exp_w1w3_done[384] (per-expert ready_cnt in split PDL red.async mode)
//   [400 .. 400+383] : ready_exp[384] (stores ei + 1)
inline constexpr int kLptStateOffDone  = 16;
inline constexpr int kLptStateOffReady = 16 + kLptMaxExperts;
inline constexpr int kLptStateU32Count = 16 + 2 * kLptMaxExperts; // 784 uint32_t = 3136 B

// environment gate: DS41_DECODE_MOE_LPT
//   0 / off / false / no : Force OFF everywhere
//   1 / on  / true  / yes: Force ON across M = 4..96
//   2 / auto / unset     : Adaptive Auto DEFAULT -> ON for M = 4..32 (-0.53..-2.21 ms/40L on C1/C2/C4/C8),
//                          OFF for M >= 33 (where P15I's saturated 247 GB/s path wins on RandZipf/Uniform!)
enum class LptGateMode : int {
    Off     = 0,
    ForceOn = 1,
    Auto    = 2
};

inline LptGateMode parse_decode_moe_lpt_mode(const char* v) noexcept {
    if (!v || !*v) return LptGateMode::Auto;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return LptGateMode::Off;
    }
    if (v[0] == '2' || v[0] == 'a' || v[0] == 'A') {
        return LptGateMode::Auto;
    }
    return LptGateMode::ForceOn;
}

inline LptGateMode decode_moe_lpt_env_mode() noexcept {
    static const LptGateMode mode = []() -> LptGateMode {
        return parse_decode_moe_lpt_mode(std::getenv("DS41_DECODE_MOE_LPT"));
    }();
    return mode;
}

inline bool decode_moe_lpt_env_default() noexcept {
    return decode_moe_lpt_env_mode() != LptGateMode::Off;
}

inline bool decode_moe_lpt_enabled(int M, int override_flag = -1) noexcept {
    if (M < kLptMinM || M > kLptMaxM) return false;
    LptGateMode mode = decode_moe_lpt_env_mode();
    if (override_flag == 0) mode = LptGateMode::Off;
    else if (override_flag == 1) mode = LptGateMode::ForceOn;
    else if (override_flag >= 2) mode = LptGateMode::Auto;
    if (mode == LptGateMode::Off) return false;
    if (mode == LptGateMode::ForceOn) return true;
    return M <= kLptAutoMaxM;
}

// The operator profiler is local to the measuring rank. Only a single-rank
// run may replace a fused LPT pair with separately timed W1W3 and W2.
inline constexpr bool profile_lpt_separately(bool profiling, int world_size) noexcept {
    return profiling && world_size == 1;
}

// Keep transport selection independent of which rank collects timings and
// which rank computes the shared expert in a replicated pack.
struct LptDispatch {
    int rows;
    bool lpt;
    bool extended;
    bool shared_replicated;
    bool profile_separately;
    bool rows64 = false; // M = 33..64 under DS41_DECODE_M64_FAST bit 8, only with the two-wave ring

    constexpr bool allow_two_wave(int w0_cols) const noexcept {
        return lpt && (rows <= kLptAutoMaxM || rows64) && w0_cols > 0 && !profile_separately;
    }

    constexpr bool use_pair(bool c1_short, bool four_wave) const noexcept {
        // At M=1..3 the C1 split requires local shared work. Only rank 0
        // has it for replicated weights, so all ranks retain P13C there.
        return (lpt || (c1_short && !shared_replicated)) && !four_wave &&
               (rows <= 48 || extended || rows64) && !profile_separately;
    }
};

// Separate from the M<=32 decode policy and the two-wave wire gate.
// Compact W1W3 handles >8 rows in repeated M16 tiles with two K halves.
// W2 uses M32 tiles and canonical tickets, without an M*6*H scratch pass.
inline constexpr bool extend_prompt_lpt(bool prompt, int m, int intermediate,
                                        LptGateMode gate, bool profile_separately) noexcept {
    return prompt && !profile_separately && gate != LptGateMode::Off &&
           m > kLptAutoMaxM && m <= kLptMaxM && intermediate == kMoeInterPerRank;
}
inline constexpr int prompt_mode(bool extend, int configured) noexcept {
    return extend && configured < 0 ? 4 : -1;
}

// LPT-1K Fused Kernel Mode Override (`DS41_DECODE_MOE_LPT_MODE`)
//   -1 / auto / unset : Silicon-verified optimal auto-dispatch per M band
//    0 : Compact 3-CTA/SM Lock-Free       (<false, false, false>, 144 CTAs, M_TILE=16)
//    1 : Compact 3-CTA/SM In-Place Ticket (<false, false, true>,  144 CTAs, M_TILE=16, 0 B pair_out)
//    2 : Heavy   2-CTA/SM Lock-Free       (<true,  true,  false>,  96 CTAs, M_TILE=32)
//    3 : Heavy   2-CTA/SM In-Place Ticket (<true,  true,  true>,   96 CTAs, M_TILE=32, 0 B pair_out)
//    4 : M32_3CTA In-Place Ticket         (<false, true,  true>,  144 CTAs, M_TILE=32, W2_STRIDE=36, 0 B pair_out)
//    5 : M32_3CTA Lock-Free pair_out      (<false, true,  false>, 144 CTAs, M_TILE=32, W2_STRIDE=36, 0 spin-waits)
inline constexpr int kLptFusedModeMax = 5;

inline int parse_decode_moe_lpt_fused_mode(const char* v) noexcept {
    if (!v || !*v) return -1;
    if (v[0] == 'a' || v[0] == 'A' || v[0] == '-') return -1;
    if (v[0] >= '0' && v[0] <= '5' && v[1] == '\0') {
        return static_cast<int>(v[0] - '0');
    }
    return -1;
}

inline int decode_moe_lpt_fused_mode_env_default() noexcept {
    static const int mode = parse_decode_moe_lpt_fused_mode(std::getenv("DS41_DECODE_MOE_LPT_MODE"));
    return mode;
}

inline int select_decode_moe_lpt_fused_mode(int M, int mode_override = -1, bool is_wormhole_2wave = false,
                                            unsigned m32 = m32_fast::mask()) noexcept {
    if (mode_override >= 0 && mode_override <= kLptFusedModeMax) return mode_override;
    const int env_m = decode_moe_lpt_fused_mode_env_default();
    if (env_m >= 0 && env_m <= kLptFusedModeMax) return env_m;
    // GB10 silicon-verified auto-dispatch:
    //   M <= 12   : mode 0 (Compact 3-CTA/SM Lock-Free, 26.1 KiB SMEM, 0 spin-waits)
    //   M 13..32  : mode 5 (M32_3CTA 3-CTA/SM Lock-Free, 30.5 KiB SMEM, LPT Wave-0 early steal) under 2-Wave Wormhole,
    //               mode 4 (M32_3CTA 3-CTA/SM In-Place Ticket, 30.5 KiB SMEM, 0 B pair_out) otherwise
    //   M 33..48  : mode 4 (M32_3CTA 3-CTA/SM In-Place Ticket, beats Heavy 2-CTA mode 3 by -0.24..-0.70 ms/40L!)
    //   M >= 49   : mode 3 (Heavy 2-CTA/SM In-Place Ticket, full M16 W1W3 + M32 W2)
    //   M 33..64 with two waves (DS41_DECODE_M64_FAST bit 8): mode 5, as for 13..32
    if (is_wormhole_2wave && m32_fast::moe_two_wave64_on(m32, M)) return 5;
    if (M <= 12) return 0;
    if (M <= 32) return is_wormhole_2wave ? 5 : 4;
    if (M <= 48) return 4;
    return 3;
}

// The mode a launch at this expert width runs. 512 and 576 have all six, 768 only 0 and 1.
inline int select_decode_moe_lpt_width_mode(int M, int I_rank, int mode_override = -1,
                                            bool is_wormhole_2wave = false) noexcept {
    const int mode = select_decode_moe_lpt_fused_mode(M, mode_override, is_wormhole_2wave);
    if (I_rank != ds41::moe_w2::kTp3InterPerRank) return mode;
    const auto asked = [](int m) { return m >= 0 && m <= kLptFusedModeMax; };
    return ds41::moe_w2::lpt_mode_768(M, mode, asked(mode_override) || asked(decode_moe_lpt_fused_mode_env_default()));
}

// Controlled Non-Blocking Early W2 Admission in LPT-1K (`DS41_DECODE_MOE_LPT_EARLY_W2`)
//   Once >= k_ready experts have published `ready_exp`, a bounded fraction of CTAs
//   attempt non-blocking CAS claims on already-ready W2 tiles (falling back immediately
//   to W1W3 if none ready — NEVER spin-blocking!). Default ON; set =0 to disable.
inline constexpr int kLptEarlyW2DefaultKReady  = 8;
inline constexpr int kLptEarlyW2DefaultFracDen = 4; // 1/4 of grid CTAs (36/144)

struct LptEarlyW2Policy {
    bool enabled    = false;
    int  k_ready    = 0;
    int  steal_ctas = 0;
};

// Pass 17D-A/B/C env gates (host-safe for unit testing & StartupAgreement):
//   - DS41_DECODE_DIRECT_MR (default 1): Direct-MR 1-Wave LPT-1K & wo_b + Direct-MR QKV AG
//   - DS41_LPT_WORMHOLE     (default 1 for M=9..32): Wave-Major LPT-1K + 2-Wave 2560+2560 Wormhole
//   - DS41_LPT_WORMHOLE_ASYM(default 0 for M=6..8): Optional Asymmetric 4096+1024 Wormhole
//   - DS41_C1_RDMA_STRIPE   (default 0 for M=4..8): 3840 columns early + 1280 in one FP32 hop
inline bool parse_env_default_on(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N' ||
        ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F'))) {
        return false;
    }
    return true;
}

inline bool parse_lpt_early_w2_enabled(const char* v) noexcept {
    return parse_env_default_on(v);
}

inline bool lpt_early_w2_env_default() noexcept {
    static const bool enabled = []() -> bool {
        return parse_lpt_early_w2_enabled(std::getenv("DS41_DECODE_MOE_LPT_EARLY_W2"));
    }();
    return enabled;
}

inline LptEarlyW2Policy compute_lpt_early_w2_policy(
    int M, int grid_ctas,
    int early_override = -1,
    int k_ready_override = -1,
    int frac_den_override = -1
) noexcept {
    LptEarlyW2Policy pol{};
    const bool en = (early_override == 0) ? false
                  : (early_override > 0)  ? true
                  : lpt_early_w2_env_default();
    if (!en || M < kLptMinM || grid_ctas <= 4) return pol;
    const int kr = (k_ready_override > 0) ? k_ready_override : kLptEarlyW2DefaultKReady;
    const int fd = (frac_den_override >= 2) ? frac_den_override : kLptEarlyW2DefaultFracDen;
    int steal = grid_ctas / fd;
    if (steal < 1) steal = 1;
    if (steal > grid_ctas / 2) steal = grid_ctas / 2;
    pol.enabled    = true;
    pol.k_ready    = kr;
    pol.steal_ctas = steal;
    return pol;
}

inline bool parse_env_default_off(const char* v) noexcept {
    return ds41::wormhole::lpt_wormhole_asym_from_str(v);
}

inline bool lpt_split_shared_overlap_enabled() noexcept {
    static const bool enabled = parse_env_default_on(std::getenv("DS41_LPT_SPLIT_SHARED_OVERLAP"));
    return enabled;
}

// Mid-K2 PDL + per-expert red.async.release.gpu C1 decode W1/W3 -> W2 overlap
// (`DS41_C1_MOE_PDL_REDASYNC=0|1`, default 0). Preserves Shared-W2 on s_aux_.
inline constexpr bool kDefaultC1MoePdlRedasync = true;

inline constexpr bool parse_c1_moe_pdl_redasync(const char* v, bool default_val = kDefaultC1MoePdlRedasync) noexcept {
    return ds41::parse_bool_with_default(v, default_val);
}

inline bool c1_moe_pdl_redasync_explicit_env() noexcept {
    return ds41::env_is_explicitly_set(std::getenv("DS41_C1_MOE_PDL_REDASYNC"));
}

inline bool c1_moe_pdl_redasync_enabled() noexcept {
    return parse_c1_moe_pdl_redasync(std::getenv("DS41_C1_MOE_PDL_REDASYNC"));
}

inline constexpr bool c1_moe_pdl_redasync_supported(
    int M, int H, int I_rank, bool split, int mode, int dmr_mode,
    bool c1_w1w3, bool c1_w2, bool use_pdl = true
) noexcept {
    return use_pdl && c1_w1w3 && c1_w2 && c1::supports(M, H, I_rank, split, mode, dmr_mode);
}

// The same overlap for 9..32 rows with the general tiles (DS41_DECODE_M32_FAST bit 8).
// Modes 0 and 5 are the lock-free ones. The in-place ticket modes have no per-expert wait.
// `pdl` is DS41_DECODE_PDL alone: the M <= 16 limit of decode_pdl_enabled() is not wanted here.
// `redasync64` is the switch for 33..64 rows. The tiles walk the rows of an expert 16 or 32 at a
// time and the state has a counter for each of the 384 experts, so more rows need nothing new.
inline constexpr bool m32_moe_redasync_supported(
    int M, int H, int I_rank, bool split, int mode, bool redasync, bool pdl, bool redasync64 = false
) noexcept {
    return (M <= m32_fast::kMaxM ? redasync : redasync64) && pdl && split &&
           H == kHiddenSize && c1::supports_width(I_rank) &&
           M >= m32_fast::kMinM && M <= m32_fast::kMaxM64 && (mode == 0 || mode == 5);
}

// The join must succeed before any consumer of shared_out can be enqueued.
template<class W1W3, class Join, class W2, class Fused>
inline bool schedule_lpt_shared(bool split, W1W3 w1w3, Join join, W2 w2, Fused fused) {
    if (split) w1w3();
    if (!join()) return false;
    if (split) w2();
    else fused();
    return true;
}

inline bool decode_direct_mr_env_default() noexcept {
    static const bool enabled = parse_env_default_on(std::getenv("DS41_DECODE_DIRECT_MR"));
    return enabled;
}

inline bool decode_direct_mr_enabled(int override_flag = -1) noexcept {
    if (override_flag == 0) return false;
    if (override_flag > 0) return true;
    return decode_direct_mr_env_default();
}

inline bool lpt_wormhole_env_default() noexcept {
    static const bool enabled = parse_env_default_on(std::getenv("DS41_LPT_WORMHOLE"));
    return enabled;
}

inline bool lpt_wormhole_enabled(int M, int override_flag = -1) noexcept {
    if (M < 9 || M > kLptAutoMaxM) return false;
    if (override_flag == 0) return false;
    if (override_flag > 0) return true;
    return lpt_wormhole_env_default();
}

inline bool lpt_wormhole_asym_env_default() noexcept {
    return ds41::wormhole::lpt_wormhole_asym_env();
}

inline bool lpt_wormhole_asym_enabled(int M, int override_flag = -1) noexcept {
    if (M < 6 || M > 8) return false;
    if (override_flag == 0) return false;
    if (override_flag > 0) return true;
    return lpt_wormhole_asym_env_default();
}

inline constexpr int lpt_wormhole_w0_cols(int M, bool wh_enabled, bool asym_enabled,
                                          bool stripe_enabled = false) noexcept {
    if (ds41::wormhole::c1_rdma_stripe_rows(M, stripe_enabled)) {
        return static_cast<int>(ds41::comm::kRingWormhole2WaveStripeW0Cols); // 3840, one-hop tail
    }
    if (wh_enabled && M >= 9 && M <= kLptAutoMaxM) {
        return static_cast<int>(ds41::comm::kRingWormhole2WaveSymW0Cols);  // 2560
    }
    if (asym_enabled && M >= 6 && M <= 8) {
        return static_cast<int>(ds41::comm::kRingWormhole2WaveAsymW0Cols); // 4096
    }
    return 0;
}

inline int lpt_wormhole_w0_cols(int M, unsigned m32 = m32_fast::mask()) noexcept {
    if (m32_fast::moe_two_wave64_on(m32, M)) {
        return lpt_wormhole_env_default() ? static_cast<int>(ds41::comm::kRingWormhole2WaveSymW0Cols) : 0;
    }
    return lpt_wormhole_w0_cols(M, lpt_wormhole_env_default(), lpt_wormhole_asym_env_default(),
                                ds41::wormhole::c1_rdma_stripe_env());
}

// Pass 17D-A/B: Lightweight POD Direct-MR / 2-Wave Wormhole sink for LPT-1K.
enum class LptDirectMrMode : uint32_t {
    NONE            = 0u,
    DIRECT_MR_1WAVE = 1u,
    WORMHOLE_2WAVE  = 2u,
    MESH3_2WAVE     = 3u, // three ranks, width 768 (ds41_tp3_moe_2wave.hpp)
};
// Do the W2 kernels of this sink write two waves into a slot that W1/W3 has submitted?
template<int DMR_MODE>
inline constexpr bool kLptTwoWaves = DMR_MODE == static_cast<int>(LptDirectMrMode::WORMHOLE_2WAVE) ||
                                     DMR_MODE == static_cast<int>(LptDirectMrMode::MESH3_2WAVE);

struct LptDirectMrSink {
    ds41::comm::GpuDirectRingControl*       ring_ctrl = nullptr;
    ds41::comm::GpuRingDevState*            ring_ds   = nullptr;
    ds41::wormhole::WormholeSharedWaveSync* wave_sync = nullptr;
    ds41::comm::GpuDirectRingOp             op        = ds41::comm::GpuDirectRingOp::NONE;
    uint32_t                                flags     = 0u;
    int                                     M         = 0;
    int                                     w0_cols   = 0;
    LptDirectMrMode                         mode      = LptDirectMrMode::NONE;
};
static_assert(std::is_standard_layout<LptDirectMrSink>::value,
              "LptDirectMrSink must be standard-layout");
// 4-bucket descending LPT classification:
//   Bucket 0: m_cnt >= 8
//   Bucket 1: m_cnt in [4, 7]
//   Bucket 2: m_cnt in [2, 3]
//   Bucket 3: m_cnt == 1
inline int lpt_bucket_for_count(int m_cnt) noexcept {
    if (m_cnt >= 8) return 0;
    if (m_cnt >= 4) return 1;
    if (m_cnt >= 2) return 2;
    return 3;
}

// Host reference 4-bucket LPT ordering (preserves ascending canonical ei within each bucket).
inline void build_lpt_order_host(
    const int32_t* expert_offs,
    int n_act,
    std::vector<int32_t>& out_order,
    int out_bucket_offs[kLptNumBuckets + 1]
) {
    out_order.clear();
    if (n_act <= 0) {
        for (int b = 0; b <= kLptNumBuckets; ++b) out_bucket_offs[b] = 0;
        return;
    }
    int counts[kLptNumBuckets] = {0, 0, 0, 0};
    for (int ei = 0; ei < n_act; ++ei) {
        const int m = expert_offs[ei + 1] - expert_offs[ei];
        if (m > 0) ++counts[lpt_bucket_for_count(m)];
    }
    out_bucket_offs[0] = 0;
    for (int b = 0; b < kLptNumBuckets; ++b) {
        out_bucket_offs[b + 1] = out_bucket_offs[b] + counts[b];
    }
    out_order.resize(static_cast<size_t>(out_bucket_offs[kLptNumBuckets]));
    int cursor[kLptNumBuckets];
    for (int b = 0; b < kLptNumBuckets; ++b) cursor[b] = out_bucket_offs[b];
    for (int ei = 0; ei < n_act; ++ei) {
        const int m = expert_offs[ei + 1] - expert_offs[ei];
        if (m > 0) {
            const int b = lpt_bucket_for_count(m);
            out_order[static_cast<size_t>(cursor[b]++)] = ei;
        }
    }
}

// Mode 0 uses the same compact tiles in split and fused launches. Keep
// independent A/B switches without instantiating C1 for other shapes or sinks.
// `stripe`: the two-wave sink is DS41_C1_RDMA_STRIPE's. Only the RedAsync pair takes it with
// the C1 tiles. Every other two-wave launch keeps the general kernels.
template<int KD, int DMR, class Launch>
inline void dispatch_compact_lpt(int rows, int hidden, c1::Options opts, Launch launch, bool stripe = false) {
    if constexpr (KD == kMoeInterPerRank && DMR == 2) {
        if (stripe && opts.w1w3 && opts.w2 && ds41::wormhole::c1_rdma_stripe_rows(rows, true) &&
            c1::supports(rows, hidden, KD, /*split tile layout=*/true, /*mode=*/0, /*sink=*/1)) {
            return launch(std::true_type{}, std::true_type{});
        }
    }
    if constexpr ((c1::supports_width(KD) ||
                   KD == ds41::moe_w2::kTp2InterPerRank ||
                   KD == ds41::moe_w2::kTp1InterPerRank) && (DMR == 0 || DMR == 1)) {
        constexpr int kPolicyWidth = (KD == ds41::moe_w2::kTp2InterPerRank ||
                                      KD == ds41::moe_w2::kTp1InterPerRank) ? kMoeInterPerRank : KD;
        if (c1::supports(rows, hidden, kPolicyWidth, /*split tile layout=*/true, /*mode=*/0, DMR)) {
            if (opts.w1w3 && opts.w2) return launch(std::true_type{}, std::true_type{});
            if (opts.w1w3) return launch(std::true_type{}, std::false_type{});
            if (opts.w2) return launch(std::false_type{}, std::true_type{});
        }
    }
    launch(std::false_type{}, std::false_type{});
}

// Row tile of a split LPT launch: M16/M32 for every expert, the C1 tile for
// every expert (M <= 8), or the C1 tile only for experts with at most eight rows.
enum LptTile : int { kLptTileM16 = 0, kLptTileC1 = 1, kLptTileM8 = 2 };

// M = 9..32 (DS41_DECODE_M32_FAST bit 1). DS41_C1_W1W3 and DS41_C1_W2 still
// switch the two halves.
template<int KD, class Launch>
inline void dispatch_lpt_tile8(int rows, int hidden, bool split, c1::Options opts, Launch launch) {
    constexpr std::integral_constant<int, kLptTileM16> m16{};
    constexpr std::integral_constant<int, kLptTileM8> m8{};
    if constexpr (c1::supports_width(KD) ||
                  KD == ds41::moe_w2::kTp2InterPerRank ||
                  KD == ds41::moe_w2::kTp1InterPerRank) {
        if (opts.tile8 && split && hidden == kHiddenSize &&
            rows >= m32_fast::kMinM && rows <= m32_fast::kMaxM) {
            if (opts.w1w3 && opts.w2) return launch(m8, m8);
            if (opts.w1w3) return launch(m8, m16);
            if (opts.w2) return launch(m16, m8);
        }
    }
    launch(m16, m16);
}

// Production callers order shared W2 by event. Only low-level tests supply
// an already-signaled flag explicitly. No environment switch enables polling.
inline constexpr uint32_t* kLptSharedDoneFlag = nullptr;

inline constexpr int lpt_fused_grid(int M, int H, int sm_count, int mode) noexcept {
    const int cpsm = (mode == 2 || mode == 3) ? 2 : 3;
    const int experts = (M * kTopK < kNumRoutedExperts) ? M * kTopK : kNumRoutedExperts;
    const int tasks = experts * ((H + 63) / 64);
    return tasks < sm_count * cpsm ? tasks : sm_count * cpsm;
}

// Within each wave the ticket path must claim experts in canonical order.
// The lock-free path instead uses the same index into the LPT permutation.
struct LptW2Task {
    int expert_index;
    int nt;
    int wave;
    int wave_tiles;
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr LptW2Task lpt_w2_task(int task, int n_act, int ntiles, int w0_tiles) noexcept {
    const bool second = w0_tiles && task >= n_act * w0_tiles;
    const int first = second ? w0_tiles : 0;
    const int width = second ? ntiles - w0_tiles : (w0_tiles ? w0_tiles : ntiles);
    const int local = task - n_act * first;
    return {local / width, first + local % width, second ? 1 : 0, width};
}

namespace detail {

// One bit per canonical expert index. Higher buckets always precede us,
// while ties precede us only at smaller indices, including across lane 31.
struct C1LptMasks {
    uint32_t ge8, ge4, ge2, live;
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr uint32_t predecessors(int count, uint32_t earlier) const noexcept {
        return count >= 8 ? ge8 & earlier :
               count >= 4 ? ge8 | (ge4 & earlier) :
               count >= 2 ? ge4 | (ge2 & earlier) :
                            ge2 | (live & earlier);
    }
};

#ifdef __CUDACC__

using namespace ds41::decode_moe_opt::detail;

__device__ __forceinline__ int dev_lpt_bucket(int m_cnt) {
    if (m_cnt >= 8) return 0;
    if (m_cnt >= 4) return 1;
    if (m_cnt >= 2) return 2;
    return 3;
}

__device__ __forceinline__ uint4 ld_u4_cg_pol(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t ld_u8_cg(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t ld_u16_cg(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_u32_cg(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t load_u32_unaligned_cg(const uint8_t* p) {
    return static_cast<uint32_t>(ld_u8_cg(p + 0))
         | (static_cast<uint32_t>(ld_u8_cg(p + 1)) << 8)
         | (static_cast<uint32_t>(ld_u8_cg(p + 2)) << 16)
         | (static_cast<uint32_t>(ld_u8_cg(p + 3)) << 24);
}

// Fast 0-ULP bit-exact 1-bit & 2-bit UE8M0 scale unpackers (3 & 7 ALU ops)
__device__ __forceinline__ uint32_t unpack_4sc_mode2(uint32_t base4, uint32_t byte) {
    return base4 + ((byte & 0x03u)
                  | ((byte & 0x0Cu) << 6)
                  | ((byte & 0x30u) << 12)
                  | ((byte & 0xC0u) << 18));
}

template <int K_BLKS>
__device__ __forceinline__ void decode_row_scales_k_fast(
    const uint8_t* s2_e, const uint32_t* o2_e, bool descriptors, int gn, int N,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) {
    static_assert(K_BLKS == 16 || K_BLKS == 18);
    w0 = w1 = w2 = w3 = w4 = 0x7F7F7F7Fu;
    if (gn >= N) return;
    if (o2_e == nullptr) {
        const uint8_t* p = s2_e + static_cast<size_t>(gn) * K_BLKS;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if constexpr (K_BLKS == 16) {
            if ((addr & 15u) == 0u) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
                w0 = v.x; w1 = v.y; w2 = v.z; w3 = v.w;
                return;
            }
        }
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
            w0 = __ldg(p32 + 0); w1 = __ldg(p32 + 1);
            w2 = __ldg(p32 + 2); w3 = __ldg(p32 + 3);
            if constexpr (K_BLKS == 18) {
                w4 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 16))) | 0x7F7F0000u;
            }
            return;
        }
        if constexpr (K_BLKS == 18) {
            if ((addr & 1u) == 0u) {
                const uint32_t h0 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p + 2);
                const uint32_t u0 = __ldg(p32 + 0);
                const uint32_t u1 = __ldg(p32 + 1);
                const uint32_t u2 = __ldg(p32 + 2);
                const uint32_t u3 = __ldg(p32 + 3);
                w0 = __byte_perm(h0, u0, 0x5410u);
                w1 = __byte_perm(u0, u1, 0x5432u);
                w2 = __byte_perm(u1, u2, 0x5432u);
                w3 = __byte_perm(u2, u3, 0x5432u);
                w4 = (u3 >> 16) | 0x7F7F0000u;
                return;
            }
        }
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        if constexpr (K_BLKS == 18) {
            w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
        }
        return;
    }
    uint32_t offset = __ldg(o2_e + gn);
    if constexpr (K_BLKS == inline_w2::kScales) {
        if (descriptors) {
            if (inline_w2::is_inline(offset)) {
                unpack_w2_descriptor(offset, w0, w1, w2, w3, w4);
                return;
            }
            offset &= ~inline_w2::kFallback;
        }
    }
    const uint8_t* sp = s2_e + offset;
    const uint8_t mode = __ldg(sp);
    if (mode == 1u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t base4 = base * 0x01010101u;
        const uint32_t b0 = __ldg(sp + 2), b1 = __ldg(sp + 3);
        w0 = unpack_4sc_mode1(base4, b0);
        w1 = unpack_4sc_mode1(base4, b0 >> 4);
        w2 = unpack_4sc_mode1(base4, b1);
        w3 = unpack_4sc_mode1(base4, b1 >> 4);
        if constexpr (K_BLKS == 18) {
            const uint32_t b2 = __ldg(sp + 4);
            w4 = (base + (b2 & 1u)) | ((base + ((b2 >> 1) & 1u)) << 8) | 0x7F7F0000u;
        }
    } else if (mode == 2u) {
        const uint32_t base = __ldg(sp + 1);
        const uint32_t base4 = base * 0x01010101u;
        w0 = unpack_4sc_mode2(base4, __ldg(sp + 2));
        w1 = unpack_4sc_mode2(base4, __ldg(sp + 3));
        w2 = unpack_4sc_mode2(base4, __ldg(sp + 4));
        w3 = unpack_4sc_mode2(base4, __ldg(sp + 5));
        if constexpr (K_BLKS == 18) {
            const uint32_t b4 = __ldg(sp + 6);
            w4 = (base + (b4 & 3u)) | ((base + ((b4 >> 2) & 3u)) << 8) | 0x7F7F0000u;
        }
    } else {
        const uint8_t* p = sp + 1;
        w0 = load_u32_unaligned(p + 0);
        w1 = load_u32_unaligned(p + 4);
        w2 = load_u32_unaligned(p + 8);
        w3 = load_u32_unaligned(p + 12);
        if constexpr (K_BLKS == 18) {
            w4 = static_cast<uint32_t>(__ldg(p + 16)) | (static_cast<uint32_t>(__ldg(p + 17)) << 8) | 0x7F7F0000u;
        }
    }
}

template <int K_BLKS, bool ACT_CG>
__device__ __forceinline__ void load_act_scale_row_k(
    const uint8_t* sp, uint32_t out[5]
) {
    static_assert(K_BLKS == 16 || K_BLKS == 18);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sp);
    if constexpr (ACT_CG) {
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(sp);
            out[0] = ld_u32_cg(p32 + 0);
            out[1] = ld_u32_cg(p32 + 1);
            out[2] = ld_u32_cg(p32 + 2);
            out[3] = ld_u32_cg(p32 + 3);
            if constexpr (K_BLKS == 18) {
                out[4] = static_cast<uint32_t>(ld_u16_cg(reinterpret_cast<const uint16_t*>(sp + 16))) | 0x7F7F0000u;
            } else {
                out[4] = 0x7F7F7F7Fu;
            }
            return;
        }
        if constexpr (K_BLKS == 18) {
            if ((addr & 1u) == 0u) {
                const uint32_t h0 = static_cast<uint32_t>(ld_u16_cg(reinterpret_cast<const uint16_t*>(sp)));
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(sp + 2);
                const uint32_t u0 = ld_u32_cg(p32 + 0);
                const uint32_t u1 = ld_u32_cg(p32 + 1);
                const uint32_t u2 = ld_u32_cg(p32 + 2);
                const uint32_t u3 = ld_u32_cg(p32 + 3);
                out[0] = __byte_perm(h0, u0, 0x5410u);
                out[1] = __byte_perm(u0, u1, 0x5432u);
                out[2] = __byte_perm(u1, u2, 0x5432u);
                out[3] = __byte_perm(u2, u3, 0x5432u);
                out[4] = (u3 >> 16) | 0x7F7F0000u;
                return;
            }
        }
        out[0] = load_u32_unaligned_cg(sp + 0);
        out[1] = load_u32_unaligned_cg(sp + 4);
        out[2] = load_u32_unaligned_cg(sp + 8);
        out[3] = load_u32_unaligned_cg(sp + 12);
        if constexpr (K_BLKS == 18) {
            out[4] = static_cast<uint32_t>(ld_u8_cg(sp + 16))
                   | (static_cast<uint32_t>(ld_u8_cg(sp + 17)) << 8) | 0x7F7F0000u;
        } else {
            out[4] = 0x7F7F7F7Fu;
        }
    } else {
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(sp);
            out[0] = __ldg(p32 + 0);
            out[1] = __ldg(p32 + 1);
            out[2] = __ldg(p32 + 2);
            out[3] = __ldg(p32 + 3);
            if constexpr (K_BLKS == 18) {
                out[4] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp + 16))) | 0x7F7F0000u;
            } else {
                out[4] = 0x7F7F7F7Fu;
            }
            return;
        }
        if constexpr (K_BLKS == 18) {
            if ((addr & 1u) == 0u) {
                const uint32_t h0 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(sp)));
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(sp + 2);
                const uint32_t u0 = __ldg(p32 + 0);
                const uint32_t u1 = __ldg(p32 + 1);
                const uint32_t u2 = __ldg(p32 + 2);
                const uint32_t u3 = __ldg(p32 + 3);
                out[0] = __byte_perm(h0, u0, 0x5410u);
                out[1] = __byte_perm(u0, u1, 0x5432u);
                out[2] = __byte_perm(u1, u2, 0x5432u);
                out[3] = __byte_perm(u2, u3, 0x5432u);
                out[4] = (u3 >> 16) | 0x7F7F0000u;
                return;
            }
        }
        out[0] = load_u32_unaligned(sp + 0);
        out[1] = load_u32_unaligned(sp + 4);
        out[2] = load_u32_unaligned(sp + 8);
        out[3] = load_u32_unaligned(sp + 12);
        if constexpr (K_BLKS == 18) {
            out[4] = static_cast<uint32_t>(__ldg(sp + 16))
                   | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
        } else {
            out[4] = 0x7F7F7F7Fu;
        }
    }
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
#else
    return atomicAdd(ptr, val);
#endif
}

__device__ __forceinline__ void red_async_release_gpu_add_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    (void)atomic_add_acq_rel_gpu_u32(ptr, val);
#endif
}

__device__ __forceinline__ void discard_l2_128b(void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

// ============================================================================
// In-SMEM 4-Bucket LPT Expert Order Builder (128 threads, < 0.2 us, 0 atomics!)
// ============================================================================
__device__ __forceinline__ void build_lpt_order_smem_128t(
    const int32_t* __restrict__ expert_offs,
    int n_act,
    int32_t* sm_offs_scratch,      // >= 385 int32_t (can alias compute SMEM!)
    uint16_t* sm_lpt_ei,           // >= 384 uint16_t (768 B)
    int32_t* out_bucket_offs = nullptr
) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int wid  = tid >> 5;                      // 0..3
    const int lane = tid & 31;                      // 0..31

    for (int i = tid; i <= n_act; i += 128) {
        sm_offs_scratch[i] = __ldg(expert_offs + i);
    }
    __syncthreads();

    const int e_base = tid * 3;
    int8_t bk[3] = {-1, -1, -1};
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int ei = e_base + k;
        if (ei < n_act) {
            const int m = sm_offs_scratch[ei + 1] - sm_offs_scratch[ei];
            if (m > 0) {
                const int b = dev_lpt_bucket(m);
                bk[k] = static_cast<int8_t>(b);
                if (b == 0) ++c0;
                else if (b == 1) ++c1;
                else if (b == 2) ++c2;
                else ++c3;
            }
        }
    }

    uint32_t p01 = c0 | (c1 << 16);
    uint32_t p23 = c2 | (c3 << 16);
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const uint32_t v01 = __shfl_up_sync(0xFFFFFFFFu, p01, s);
        const uint32_t v23 = __shfl_up_sync(0xFFFFFFFFu, p23, s);
        if (lane >= s) {
            p01 += v01;
            p23 += v23;
        }
    }

    __shared__ uint32_t sm_w01[4];
    __shared__ uint32_t sm_w23[4];
    if (lane == 31) {
        sm_w01[wid] = p01;
        sm_w23[wid] = p23;
    }
    __syncthreads();

    if (wid == 0 && lane < 4) {
        uint32_t w01 = sm_w01[lane];
        uint32_t w23 = sm_w23[lane];
        const uint32_t a01 = __shfl_up_sync(0xFu, w01, 1);
        const uint32_t a23 = __shfl_up_sync(0xFu, w23, 1);
        if (lane >= 1) { w01 += a01; w23 += a23; }
        const uint32_t b01 = __shfl_up_sync(0xFu, w01, 2);
        const uint32_t b23 = __shfl_up_sync(0xFu, w23, 2);
        if (lane >= 2) { w01 += b01; w23 += b23; }
        sm_w01[lane] = w01;
        sm_w23[lane] = w23;
    }
    __syncthreads();

    const uint32_t tot01 = sm_w01[3];
    const uint32_t tot23 = sm_w23[3];
    const uint32_t T0 = tot01 & 0xFFFFu;
    const uint32_t T1 = tot01 >> 16;
    const uint32_t T2 = tot23 & 0xFFFFu;
    const uint32_t T3 = tot23 >> 16;

    const uint32_t B0 = 0u;
    const uint32_t B1 = T0;
    const uint32_t B2 = T0 + T1;
    const uint32_t B3 = T0 + T1 + T2;

    if (out_bucket_offs != nullptr && tid == 0) {
        out_bucket_offs[0] = 0;
        out_bucket_offs[1] = static_cast<int32_t>(B1);
        out_bucket_offs[2] = static_cast<int32_t>(B2);
        out_bucket_offs[3] = static_cast<int32_t>(B3);
        out_bucket_offs[4] = static_cast<int32_t>(B3 + T3);
    }

    const uint32_t prev01 = (wid > 0) ? sm_w01[wid - 1] : 0u;
    const uint32_t prev23 = (wid > 0) ? sm_w23[wid - 1] : 0u;
    uint32_t off[4] = {
        B0 + (prev01 & 0xFFFFu) + (p01 & 0xFFFFu) - c0,
        B1 + (prev01 >> 16)     + (p01 >> 16)     - c1,
        B2 + (prev23 & 0xFFFFu) + (p23 & 0xFFFFu) - c2,
        B3 + (prev23 >> 16)     + (p23 >> 16)     - c3
    };

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (bk[k] >= 0) {
            sm_lpt_ei[off[bk[k]]++] = static_cast<uint16_t>(e_base + k);
        }
    }
    __syncthreads();
}

// Top-6 gives at most 36 experts at M=6, but up to 48 at M=8, when
// an expert can also hit the >=8 bucket. Only warp zero reads the CSR.
template<bool C1>
__device__ __forceinline__ void build_tile_lpt_order(
    const int32_t* expert_offs, int n_act, int32_t* scratch, uint16_t* order
) {
    if constexpr (!C1) {
        build_lpt_order_smem_128t(expert_offs, n_act, scratch, order);
    } else {
        static_assert(8 * kTopK <= 64);
        const int lane = static_cast<int>(threadIdx.x);
        if (lane < 32) {
            auto count = [&](int ei) {
                return ei < n_act ? __ldg(expert_offs + ei + 1) - __ldg(expert_offs + ei) : 0;
            };
            auto masks = [](int m) {
                return C1LptMasks{__ballot_sync(~0u, m >= 8), __ballot_sync(~0u, m >= 4),
                                  __ballot_sync(~0u, m >= 2), __ballot_sync(~0u, m > 0)};
            };
            const uint32_t earlier = (1u << lane) - 1u;
            const int m = count(lane);
            const auto lo = masks(m);
            int rank = __popc(lo.predecessors(m, earlier));
            if (n_act > 32) {
                const int tail = count(lane + 32);
                const auto hi = masks(tail);
                rank += __popc(hi.predecessors(m, 0u));
                const int tail_rank = __popc(lo.predecessors(tail, ~0u)) +
                                      __popc(hi.predecessors(tail, earlier));
                if (tail > 0) order[tail_rank] = static_cast<uint16_t>(lane + 32);
            }
            if (m > 0) order[rank] = static_cast<uint16_t>(lane);
        }
        __syncthreads();
    }
}

// Counted C1 LPT order builder: returns exact live positive-count expert count
// so nonpositive/invalid CSR buckets can never read uninitialized order slots.
__device__ __forceinline__ int build_c1_lpt_order_counted(
    const int32_t* expert_offs, int n_act_clamped, uint16_t* order, int32_t* sm_live_out
) {
    static_assert(8 * kTopK <= 64);
    const int lane = static_cast<int>(threadIdx.x);
    if (lane < 32) {
        auto count = [&](int ei) {
            return ei < n_act_clamped ? __ldg(expert_offs + ei + 1) - __ldg(expert_offs + ei) : 0;
        };
        auto masks = [](int m) {
            return C1LptMasks{__ballot_sync(~0u, m >= 8), __ballot_sync(~0u, m >= 4),
                              __ballot_sync(~0u, m >= 2), __ballot_sync(~0u, m > 0)};
        };
        const uint32_t earlier = (1u << lane) - 1u;
        const int m = count(lane);
        const auto lo = masks(m);
        int rank = __popc(lo.predecessors(m, earlier));
        int live = __popc(lo.live);
        if (n_act_clamped > 32) {
            const int tail = count(lane + 32);
            const auto hi = masks(tail);
            rank += __popc(hi.predecessors(m, 0u));
            live += __popc(hi.live);
            const int tail_rank = __popc(lo.predecessors(tail, ~0u)) +
                                  __popc(hi.predecessors(tail, earlier));
            if (tail > 0) order[tail_rank] = static_cast<uint16_t>(lane + 32);
        }
        if (m > 0) order[rank] = static_cast<uint16_t>(lane);
        if (lane == 0) *sm_live_out = live;
    }
    __syncthreads();
    return *sm_live_out;
}

using LptUint4 = uint4;
#else
// Match CUDA uint4 so host tests exercise the actual shared workspace layout.
struct alignas(16) LptUint4 { uint32_t data[4]; };
#endif

// ============================================================================
// Templated Shared SMEM Workspace:
//   - W1_FULL16 = false, W2_M32 = false : 26.1 KiB -> 3 CTAs/SM (144 CTAs!)
//   - W1_FULL16 = false, W2_M32 = true  : 31.2 KiB -> 3 CTAs/SM (144 CTAs!)
//       (uses stride-36 smA_w2[32][36] with c16^(mr&3) swizzle -> saves 2 KiB!)
//   - W1_FULL16 = true,  W2_M32 = true  : 34.5 KiB -> 2 CTAs/SM (96 CTAs!)
// ============================================================================
//   - expert width 768 (TP3)            : 27.5 KiB -> 3 CTAs/SM, compact tiles only (modes 0, 1)
// K_LAY is the expert width the W2 arrays are laid out for. 512 shares the layout of 576.
template <int K_DIM> inline constexpr int kLay = K_DIM == 768 ? 768 : 576;
template <int K_DIM> inline constexpr int kSfW = ds41::moe_w2::Geom<K_DIM>::kSfWords;

template <bool W1_FULL16, bool W2_M32, int K_LAY = 576>
union alignas(16) LptComputeUnionT {
    static constexpr int W2_STRIDE = K_LAY == 768 ? 48 : (W2_M32 && !W1_FULL16) ? 36 : 40;
    int32_t sm_offs_init[kLptMaxExperts + 1]; // 1540 B (prologue only!)
    struct {
        union {
            LptUint4 smA8[8][64];                         // 8 KiB
            LptUint4 smA16[16][W1_FULL16 ? 64 : 32];      // 8 KiB or 16 KiB
            float smAct[16][36];                       // 2.3 KiB
        } a;
        LptUint4 smW[32][32];                             // 16 KiB (full-warp 512B burst!)
    } w1w3;
    struct {
        LptUint4 smA[W2_M32 ? 32 : 16][W2_STRIDE];        // 10.24 KiB, 18.43 KiB, or 20.48 KiB
        union {
            LptUint4 smB[32][K_LAY / 32 + 1];          // 9.73 KiB
            float smOut[16][36];                       // 2.3 KiB
        } b;
        uint32_t smSFB[64][kSfW<K_LAY>];               // 1.28 KiB
    } w2;
};

template <bool W2_M32, int K_LAY = 576>
struct alignas(16) LptMetaSmemT {
    static constexpr int MAX_M_W2 = W2_M32 ? 32 : 16;
    uint16_t sm_lpt_ei[kLptMaxExperts]; // 768 B
    union {
        uint32_t w1[16][8];             // 512 B
        uint32_t w2[MAX_M_W2][kSfW<K_LAY>]; // 320 B or 640 B
    } smSFA;
    int32_t  sm_rids[MAX_M_W2];         // 64 B or 128 B
    float    sm_rw[16];                 // 64 B
    uint8_t  sm_slot[MAX_M_W2];         // 16 B or 32 B
    int32_t  sm_comb_tok[MAX_M_W2];     // 64 B or 128 B
    int32_t  sm_comb_cnt;               // 4 B
    int32_t  sm_dmr_status;             // First W2 credit result, never aliases the task ID
    int32_t  sm_task;                   // 4 B
    int32_t  sm_task_kind;              // 4 B (0=done, 1=W1W3, 2=early ready W2, 3=phase-2 W2)
    int32_t  sm_task_ei;                // 4 B (resolved ei for kind==2)
};

// Include both four-warp prefix scan arrays in build_lpt_order_smem_128t.
template <bool M32, int K_LAY = 576>
inline constexpr size_t kLptThreeCtaBytes =
    sizeof(LptComputeUnionT<false, M32, K_LAY>) + sizeof(LptMetaSmemT<M32, K_LAY>) + 8 * sizeof(uint32_t);
static_assert(kLptThreeCtaBytes<false> <= 32768); // modes 0, 1
static_assert(kLptThreeCtaBytes<true>  <= 32768); // modes 4, 5
static_assert(kLptThreeCtaBytes<false, 768> <= 32768); // modes 0, 1 at width 768
static_assert(kLptThreeCtaBytes<true, 768>  >  32768); // why modes 4 and 5 do not exist there
// Widths 1152 (TP=2) and 2304 (TP=1) use K_CHUNK=576 staging (kLay<1152>==kLay<2304>==576),
// keeping BOTH M16 and M32 <= 32 KiB (3 CTAs/SM).
static_assert(kLptThreeCtaBytes<false, kLay<1152>> <= 32768);
static_assert(kLptThreeCtaBytes<true,  kLay<1152>> <= 32768);
static_assert(kLptThreeCtaBytes<false, kLay<2304>> <= 32768);
static_assert(kLptThreeCtaBytes<true,  kLay<2304>> <= 32768);

} // namespace detail

#ifdef __CUDACC__
namespace detail {

// ============================================================================
// Reusable Hybrid W1W3 Tile Executor (0-ULP Bit-Exact to P15I k32pp!)
// ============================================================================
// C1 has at most eight distinct token rows per expert. Recreate the
// duplicated A fragments of the compact path with half the shared reads.
__device__ __forceinline__ void load_c1_a(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(a0), "=r"(a2) : "r"(addr));
    a1 = a0;
    a3 = a2;
}

// General tiles: once per CTA, in the W1 pass of its first tile.
template <int TRIGGER_KS>
__device__ __forceinline__ void fire_pdl_once(int ks, bool* fired) {
    if constexpr (TRIGGER_KS >= 0) {
        if (!*fired && ks == TRIGGER_KS) {
            pdl_launch_dependents<true>();
            *fired = true;
        }
    }
}

template <bool W1_FULL16, bool W2_M32, bool C1 = false, int PDL_TRIGGER_KS = -1, bool FAST_M8 = false>
__device__ __forceinline__ void run_w1w3_tile_hybrid(
    LptComputeUnionT<W1_FULL16, W2_M32>& sm,
    LptMetaSmemT<W2_M32>& meta,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    int p0, int m_cnt, int e, int nb, int K, int N,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    uint64_t ef, uint64_t el,
    bool* pdl_fired = nullptr
) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w    = warp_id * 8 + g;

    const int k_blocks      = K >> 5;  // 160
    const int k_steps       = k_blocks >> 5; // 5
    const int row_u4_stride = K >> 5;  // 160
    const int n_blocks      = N >> 5;
    const int n_tile        = nb * 32;

    const uint8_t*  w1_e = w1_ptrs[e];
    const uint8_t*  s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t*  w3_e = w3_ptrs[e];
    const uint8_t*  s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const int warp_n_base = n_tile + warp_id * 8;
    const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
    const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
    const bool warp_full8 = (warp_n_base + 8 <= N);

    auto issue_w = [&](const uint4* w_base, int kb0, uint64_t pol, uint4 out_reg[8]) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            out_reg[r] = (warp_full8 || (warp_n_base + r < N))
                ? ld_u4_l1na_pol(w_base + static_cast<size_t>(r) * row_u4_stride + kb0 + lane, pol)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_w = [&](const uint4 reg[8]) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lr = warp_id * 8 + r;
            sm.w1w3.smW[lr][lane ^ (lr & 7)] = reg[r];
        }
    };

    uint4 wreg[8];
    const uint64_t w_pol0 = (m_cnt <= 16) ? ef : el;
    issue_w(w1_warp, 0, w_pol0, wreg);

    const int gn_g = n_tile + col_w;
    const uint8_t* sp_row = nullptr;
    uint8_t mode_row = 254u, base_row = 0u;
    uint32_t base4_row = 0u;
    uint32_t hyb_w[5] = {0u, 0u, 0u, 0u, 0u};
    uint32_t m2_lo = 0u, m2_hi = 0u;
    const bool preload_m1 = (K == 5120);
    if (gn_g < N && t < 2) {
        const bool is3 = (t == 1);
        const uint8_t*  s_e = is3 ? s3_e : s1_e;
        const uint32_t* o_e = is3 ? o3_e : o1_e;
        if (o_e == nullptr) {
            sp_row = s_e + static_cast<size_t>(gn_g) * k_blocks;
            mode_row = 255u;
        } else {
            sp_row = s_e + __ldg(o_e + gn_g);
            mode_row = __ldg(sp_row);
            if (mode_row == 1u) {
                base_row = __ldg(sp_row + 1);
                base4_row = static_cast<uint32_t>(base_row) * 0x01010101u;
                if (preload_m1) {
                    #pragma unroll
                    for (int w = 0; w < 5; ++w) hyb_w[w] = load_u32_unaligned(sp_row + 2 + w * 4);
                }
            } else if (mode_row == 2u) {
                base_row = __ldg(sp_row + 1);
                base4_row = static_cast<uint32_t>(base_row) * 0x01010101u;
                if (preload_m1) {
                    m2_lo = load_u32_unaligned(sp_row + 2);
                    m2_hi = load_u32_unaligned(sp_row + 6);
                }
            }
        }
    }

    auto prefetch_m2_ks = [&](int want_t, int next_ks) {
        if (preload_m1 && t == want_t && mode_row == 2u) {
            const uint8_t* p = sp_row + 2 + next_ks * 8;
            m2_lo = load_u32_unaligned(p + 0);
            m2_hi = load_u32_unaligned(p + 4);
        }
    };

    auto fetch_sfb_q = [&](int want_t, int ks, int q) -> uint32_t {
        uint32_t val = 0x7F7F7F7Fu;
        if (t == want_t && mode_row != 254u) {
            if (mode_row == 1u && preload_m1) {
                const uint32_t wv = (ks == 0) ? hyb_w[0] : ((ks == 1) ? hyb_w[1] : ((ks == 2) ? hyb_w[2] : ((ks == 3) ? hyb_w[3] : hyb_w[4])));
                val = unpack_4sc_mode1(base4_row, wv >> (q * 4));
            } else if (mode_row == 2u && preload_m1) {
                const uint32_t by = ((q < 4) ? (m2_lo >> (q * 8)) : (m2_hi >> ((q - 4) * 8))) & 0xFFu;
                val = unpack_4sc_mode2(base4_row, by);
            } else {
                val = read_4sc_hoisted(sp_row, mode_row, base_row, ks * 32 + q * 4, k_blocks);
            }
        }
        return __shfl_sync(0xFFFFFFFFu, val, g * 4 + want_t);
    };

    if constexpr (W1_FULL16) {
        for (int m_off = 0; m_off < m_cnt; m_off += 16) {
            const int m_valid = min(16, m_cnt - m_off);
            const uint64_t w_pol = (m_off + 16 >= m_cnt) ? ef : el;
            if (m_off > 0) {
                issue_w(w1_warp, 0, w_pol, wreg);
                if (preload_m1 && t < 2 && mode_row == 2u) {
                    m2_lo = load_u32_unaligned(sp_row + 2);
                    m2_hi = load_u32_unaligned(sp_row + 6);
                }
            }

            if (tid < 16) {
                meta.sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                meta.sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < 16) {
                const int pad_u4 = (16 - m_valid) * 64;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.w1w3.a.smA16[m_valid + (u >> 6)][u & 63] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < 16) {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) meta.smSFA.w1[tid][q] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a32 = [&](int kb0) {
                const int tot_a = m_valid * 64;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 6, c16 = u & 63;
                    const int rid = meta.sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.w1w3.a.smA16[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = meta.sm_rids[tid];
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0);
                    uint4 sv0 = __ldg(sp), sv1 = __ldg(sp + 1);
                    meta.smSFA.w1[tid][0] = sv0.x; meta.smSFA.w1[tid][1] = sv0.y; meta.smSFA.w1[tid][2] = sv0.z; meta.smSFA.w1[tid][3] = sv0.w;
                    meta.smSFA.w1[tid][4] = sv1.x; meta.smSFA.w1[tid][5] = sv1.y; meta.smSFA.w1[tid][6] = sv1.z; meta.smSFA.w1[tid][7] = sv1.w;
                }
            };

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            load_a32(0);
            store_w(wreg);
            __syncthreads();

            const int sfa_row = (t & 1) ? (g + 8) : g;

            auto run_32_mma_m16 = [&](float& d0, float& d1, float& d2, float& d3, int want_t, int ks) {
                #pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const uint32_t sfb_pk = fetch_sfb_q(want_t, ks, q);
                    const uint32_t sfa_pk = meta.smSFA.w1[sfa_row][q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w1w3.smW[col_w][swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.w1w3.a.smA16[a_lane_r][ac ^ (a_lane_r & 7)]);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w1_warp, kb0 + 32, w_pol, wreg);
                else                  issue_w(w3_warp, 0,        w_pol, wreg);
                run_32_mma_m16(g0, g1, g2, g3, 0, ks);
                __syncthreads();
                if (ks + 1 < k_steps) prefetch_m2_ks(0, ks + 1);
                store_w(wreg);
                load_a32((ks + 1 < k_steps) ? (kb0 + 32) : 0);
                __syncthreads();
            }

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w3_warp, kb0 + 32, w_pol, wreg);
                run_32_mma_m16(u0, u1, u2, u3, 1, ks);
                if (ks + 1 < k_steps) {
                    __syncthreads();
                    prefetch_m2_ks(1, ks + 1);
                    store_w(wreg);
                    load_a32(kb0 + 32);
                    __syncthreads();
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = meta.sm_rw[g];
                sm.w1w3.a.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.w1w3.a.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            const int lr1 = g + 8;
            if (lr1 < m_valid) {
                const float rw = meta.sm_rw[lr1];
                sm.w1w3.a.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2, u2, rw);
                sm.w1w3.a.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3, u3, rw);
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.w1w3.a.smAct[mr][lane] : 0.0f;
                const float amax = ds41::prim::warp_amax_f32_full(v);
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + 16 < m_cnt) __syncthreads();
        }
        return;
    } else {
        if (C1 || m_cnt <= 8) {
            constexpr bool USE_C1_M8 = C1 || FAST_M8;
            if (tid < 8) {
                meta.sm_rids[tid] = (tid < m_cnt) ? expert_rows[p0 + tid] : -1;
                meta.sm_rw[tid]   = (tid < m_cnt) ? __ldg(pair_rw + p0 + tid) : 0.0f;
            }
            if (!USE_C1_M8 && m_cnt < 8) {
                const int pad_u4 = (8 - m_cnt) * 64;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.w1w3.a.smA8[m_cnt + (u >> 6)][u & 63] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_cnt && tid < 8) {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) meta.smSFA.w1[tid][q] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a32 = [&](int kb0) {
                const int tot_a = m_cnt * 64;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 6, c16 = u & 63;
                    const int rid = meta.sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.w1w3.a.smA8[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_cnt) {
                    const int rid = meta.sm_rids[tid];
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0);
                    uint4 sv0 = __ldg(sp), sv1 = __ldg(sp + 1);
                    meta.smSFA.w1[tid][0] = sv0.x; meta.smSFA.w1[tid][1] = sv0.y; meta.smSFA.w1[tid][2] = sv0.z; meta.smSFA.w1[tid][3] = sv0.w;
                    meta.smSFA.w1[tid][4] = sv1.x; meta.smSFA.w1[tid][5] = sv1.y; meta.smSFA.w1[tid][6] = sv1.z; meta.smSFA.w1[tid][7] = sv1.w;
                }
            };

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            load_a32(0);
            store_w(wreg);
            __syncthreads();

            // Unused MMA rows may read row zero. Only g < m_cnt reaches SwiGLU.
            const int ar8 = USE_C1_M8 && (a_lane_r & 7) >= m_cnt ? 0 : (a_lane_r & 7);
            const int sr8 = USE_C1_M8 && g >= m_cnt ? 0 : g;

            auto run_32_mma_m8 = [&](float& d0, float& d1, float& d2, float& d3, int want_t, int ks) {
                #pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const uint32_t sfb_pk = fetch_sfb_q(want_t, ks, q);
                    const uint32_t sfa_pk = meta.smSFA.w1[sr8][q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w1w3.smW[col_w][swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ac = kb_in * 2 + (USE_C1_M8 ? c1::a_half(lane) : a_lane_c);
                        uint32_t a0, a1, a2, a3;
                        const auto* ap = &sm.w1w3.a.smA8[ar8][ac ^ ar8];
                        if constexpr (USE_C1_M8) load_c1_a(a0, a1, a2, a3, ap);
                        else ldmatrix_x4(a0, a1, a2, a3, ap);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            if constexpr (USE_C1_M8) {
                // Both projections consume the same A slab. Each warp owns
                // eight B rows, so replacing W1 by W3 needs only warp sync.
                // Keep one full 512-byte burst in flight and both K chains
                // strictly ascending, including the mode-2 scale prefetch.
                #pragma unroll 1
                for (int ks = 0; ks < k_steps; ++ks) {
                    fire_pdl_once<PDL_TRIGGER_KS>(ks, pdl_fired);
                    issue_w(w3_warp, ks * 32, ef, wreg);
                    run_32_mma_m8(g0, g1, g2, g3, 0, ks);
                    __syncwarp();
                    store_w(wreg);
                    __syncwarp();
                    if (ks + 1 < k_steps) {
                        prefetch_m2_ks(0, ks + 1);
                        issue_w(w1_warp, (ks + 1) * 32, ef, wreg);
                    }
                    run_32_mma_m8(u0, u1, u2, u3, 1, ks);
                    if (ks + 1 < k_steps) {
                        __syncthreads();
                        prefetch_m2_ks(1, ks + 1);
                        store_w(wreg);
                        load_a32((ks + 1) * 32);
                        __syncthreads();
                    }
                }
            } else {
                #pragma unroll 1
                for (int ks = 0; ks < k_steps; ++ks) {
                    const int kb0 = ks * 32;
                    fire_pdl_once<PDL_TRIGGER_KS>(ks, pdl_fired);
                    if (ks + 1 < k_steps) issue_w(w1_warp, kb0 + 32, ef, wreg);
                    else                  issue_w(w3_warp, 0,        ef, wreg);
                    run_32_mma_m8(g0, g1, g2, g3, 0, ks);
                    __syncthreads();
                    if (ks + 1 < k_steps) prefetch_m2_ks(0, ks + 1);
                    store_w(wreg);
                    load_a32((ks + 1 < k_steps) ? (kb0 + 32) : 0);
                    __syncthreads();
                }

                #pragma unroll 1
                for (int ks = 0; ks < k_steps; ++ks) {
                    const int kb0 = ks * 32;
                    if (ks + 1 < k_steps) issue_w(w3_warp, kb0 + 32, ef, wreg);
                    run_32_mma_m8(u0, u1, u2, u3, 1, ks);
                    if (ks + 1 < k_steps) {
                        __syncthreads();
                        prefetch_m2_ks(1, ks + 1);
                        store_w(wreg);
                        load_a32(kb0 + 32);
                        __syncthreads();
                    }
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_cnt) {
                const float rw = meta.sm_rw[g];
                sm.w1w3.a.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.w1w3.a.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_cnt; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.w1w3.a.smAct[mr][lane] : 0.0f;
                const float amax = ds41::prim::warp_amax_f32_full(v);
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            return;
        }

        // C1 always completes in the M8 path above.
        if constexpr (!C1) for (int m_off = 0; m_off < m_cnt; m_off += 16) {
            const int m_valid = min(16, m_cnt - m_off);
            const uint64_t w_pol = (m_off + 16 >= m_cnt) ? ef : el;
            if (m_off > 0) {
                issue_w(w1_warp, 0, w_pol, wreg);
                if (preload_m1 && t < 2 && mode_row == 2u) {
                    m2_lo = load_u32_unaligned(sp_row + 2);
                    m2_hi = load_u32_unaligned(sp_row + 6);
                }
            }

            if (tid < 16) {
                meta.sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                meta.sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < 16) {
                const int pad_u4 = (16 - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.w1w3.a.smA16[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < 16) {
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) meta.smSFA.w1[tid][q] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            auto load_a16_half = [&](int kb_half, bool load_scales32) {
                const int tot_a = m_valid * 32;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 5, c16 = u & 31;
                    const int rid = meta.sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb_half * 32);
                    sm.w1w3.a.smA16[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (load_scales32 && tid < m_valid) {
                    const int rid = meta.sm_rids[tid];
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb_half);
                    uint4 sv0 = __ldg(sp), sv1 = __ldg(sp + 1);
                    meta.smSFA.w1[tid][0] = sv0.x; meta.smSFA.w1[tid][1] = sv0.y; meta.smSFA.w1[tid][2] = sv0.z; meta.smSFA.w1[tid][3] = sv0.w;
                    meta.smSFA.w1[tid][4] = sv1.x; meta.smSFA.w1[tid][5] = sv1.y; meta.smSFA.w1[tid][6] = sv1.z; meta.smSFA.w1[tid][7] = sv1.w;
                }
            };

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            load_a16_half(0, true);
            store_w(wreg);
            __syncthreads();

            const int sfa_row = (t & 1) ? (g + 8) : g;

            auto run_16_mma_half = [&](float& d0, float& d1, float& d2, float& d3, int want_t, int ks, int half_idx) {
                const int q_base = half_idx * 4;
                #pragma unroll
                for (int qi = 0; qi < 4; ++qi) {
                    const int q = q_base + qi;
                    const uint32_t sfb_pk = fetch_sfb_q(want_t, ks, q);
                    const uint32_t sfa_pk = meta.smSFA.w1[sfa_row][q];
                    const int base_kb_w = q * 4;
                    const int base_kb_a = qi * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_w = base_kb_w + bid;
                        const int kb_a = base_kb_a + bid;
                        const int swb = kb_w ^ (col_w & 7);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w1w3.smW[col_w][swb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const int ac = kb_a * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.w1w3.a.smA16[a_lane_r][ac ^ (a_lane_r & 7)]);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa_pk, sfb_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
            };

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                fire_pdl_once<PDL_TRIGGER_KS>(ks, pdl_fired);
                if (ks + 1 < k_steps) issue_w(w1_warp, kb0 + 32, w_pol, wreg);
                else                  issue_w(w3_warp, 0,        w_pol, wreg);
                run_16_mma_half(g0, g1, g2, g3, 0, ks, 0);
                __syncthreads();
                load_a16_half(kb0 + 16, false);
                __syncthreads();
                run_16_mma_half(g0, g1, g2, g3, 0, ks, 1);
                __syncthreads();
                if (ks + 1 < k_steps) prefetch_m2_ks(0, ks + 1);
                store_w(wreg);
                load_a16_half((ks + 1 < k_steps) ? (kb0 + 32) : 0, true);
                __syncthreads();
            }

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 32;
                if (ks + 1 < k_steps) issue_w(w3_warp, kb0 + 32, w_pol, wreg);
                run_16_mma_half(u0, u1, u2, u3, 1, ks, 0);
                __syncthreads();
                load_a16_half(kb0 + 16, false);
                __syncthreads();
                run_16_mma_half(u0, u1, u2, u3, 1, ks, 1);
                if (ks + 1 < k_steps) {
                    __syncthreads();
                    prefetch_m2_ks(1, ks + 1);
                    store_w(wreg);
                    load_a16_half(kb0 + 32, true);
                    __syncthreads();
                }
            }
            __syncthreads();

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = meta.sm_rw[g];
                sm.w1w3.a.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.w1w3.a.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            const int lr1 = g + 8;
            if (lr1 < m_valid) {
                const float rw = meta.sm_rw[lr1];
                sm.w1w3.a.smAct[lr1][local_c0] = exact1214_swiglu_rw(g2, u2, rw);
                sm.w1w3.a.smAct[lr1][local_c1] = exact1214_swiglu_rw(g3, u3, rw);
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.w1w3.a.smAct[mr][lane] : 0.0f;
                const float amax = ds41::prim::warp_amax_f32_full(v);
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + 16 < m_cnt) __syncthreads();
        }
    }
}

// ============================================================================
// Reusable Hybrid W2 + Lock-Free Canonical Combine Executor (0-ULP Bit-Exact!)
//   - Uses PTX `atom.acq_rel.gpu` on `tile_arrive` (ZERO 128T `__threadfence`!)
//   - Supports stride-36 `smA` (`c16 ^ (mr & 3)`) for 3-CTA/SM M_TILE=32!
// ============================================================================
template <int K_DIM, bool W1_FULL16, bool W2_M32, bool ACT_CG, int DMR_MODE = 0, bool C1 = false,
          bool WAIT_READY = false, bool FAST_M8 = false>
__device__ __forceinline__ void run_w2_tile_lockfree(
    LptComputeUnionT<W1_FULL16, W2_M32, kLay<K_DIM>>& sm,
    LptMetaSmemT<W2_M32, kLay<K_DIM>>& meta,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    int p0, int m_cnt, int e, int nt, int n_ntiles, int N,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ pair_out,       // [M * kTopK, N] indexed by (tok * kTopK + slot)
    float* __restrict__ moe_out,        // [M, N]
    uint32_t* __restrict__ tile_arrive, // [M, n_ntiles] zero-init, self-resetting
    uint32_t* __restrict__ shared_done_flag,
    bool& shared_ready_seen,
    bool can_discard_pair_out,
    uint64_t ef, uint64_t el,
    float* __restrict__ tx_out_ptr = nullptr,
    int dmr_M = 0,
    int dmr_w0_cols = 0,
    int wave = 0,
    uint32_t wave_expected_tiles = 0u,
    ds41::comm::GpuDirectRingControl* dmr_ctrl = nullptr,
    ds41::wormhole::WormholeSharedWaveSync* wave_sync = nullptr,
    uint32_t active_sidx = 0u,
    uint64_t active_seq = 0ull,
    const uint32_t* __restrict__ ready_cnt = nullptr,
    int ready_ei = -1,
    int* last_ready_ei = nullptr,
    uint32_t* __restrict__ w2_fault_flag = nullptr,
    uint32_t* __restrict__ dmr_fault_cached = nullptr,
    uint32_t max_ready_spins = 200000000u,
    bool* aborted_out = nullptr
) {
    static_assert(K_DIM == 512 || K_DIM == 576 || (K_DIM == 768 && !W2_M32) || K_DIM == 1152 || K_DIM == 2304);
    constexpr int SFW = detail::kSfW<K_DIM>;
    constexpr int M_SUB        = (W2_M32 && !C1) ? 2 : 1; // C1: at most eight rows
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_LOOPS      = 2;
    constexpr int N_CTA        = 64;
    constexpr int K_BLKS       = K_DIM >> 5;           // 16, 18, 24, 36 or 72
    constexpr int U4_ROW       = K_DIM >> 4;           // 32, 36, 48, 72 or 144
    constexpr int SM_A_STRIDE  = LptComputeUnionT<W1_FULL16, W2_M32, kLay<K_DIM>>::W2_STRIDE; // 36, 40 or 48
    constexpr int SWZ_MASK     = (SM_A_STRIDE == 36) ? 3 : 7;
    constexpr int BURST_U4     = 32 * ((K_DIM == 1152 || K_DIM == 2304) ? 18 : K_BLKS); // 512, 576 or 768
    constexpr int BURST_ITERS  = (BURST_U4 + 127) / 128; // 4, 5 or 6
    constexpr int W2_ROW_BYTES = K_DIM >> 1;           // 256, 288, 384, 576 or 1152

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;
    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    const int n_cta_base = nt * N_CTA;
    if (n_cta_base >= N) return;

    const uint8_t*  w2_e = w2_ptrs[e];
    const uint8_t*  s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs.table ? s2_offs.table[e] : nullptr;

    const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid   = min(M_TILE, m_cnt - m_off);
        const int m_sub_act = (m_valid + 15) >> 4;
        const bool half_m   = C1 || (m_valid <= 8);
        const bool fast_m8  = C1 || (FAST_M8 && half_m);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

        if constexpr (K_DIM == 1152 || K_DIM == 2304) {
            constexpr int CHUNK_DIM  = 576;
            constexpr int CHUNK_BLKS = 18;
            constexpr int CHUNK_U4   = 36;
            constexpr int NUM_CHUNKS = K_DIM / CHUNK_DIM;
            auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[5]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + r * K_BLKS + kc * CHUNK_BLKS + kb, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl_chunk = [&](const uint4 wreg[5]) {
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        sm.w2.b.smB[r][kb] = wreg[it];
                    }
                }
            };

            // Fire cold DRAM W2 weight burst for (nl=0, kc=0) at cycle 0 BEFORE metadata/WAIT_READY!
            uint4 wreg[5];
            issue_nl_chunk(0, 0, wreg);

            if (tid == 0) meta.sm_comb_cnt = 0;
            if (tid < m_valid) {
                meta.sm_rids[tid] = __ldg(expert_rows + p0 + m_off + tid);
                meta.sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }

            if constexpr (WAIT_READY) {
                if (m_off == 0 && ready_ei != *last_ready_ei) {
                    if (tid == 0) {
                        int wait_aborted = 0;
                        uint32_t cur = ld_acquire_gpu_u32(ready_cnt + ready_ei);
                        if (cur < static_cast<uint32_t>(K_BLKS)) {
                            uint32_t backoff = 16u;
                            uint32_t spins = 0u;
                            while (cur < static_cast<uint32_t>(K_BLKS)) {
                                ++spins;
                                if ((spins & 1023u) == 0u) {
                                    if ((w2_fault_flag != nullptr && ld_acquire_gpu_u32(w2_fault_flag) != 0u) ||
                                        (dmr_ctrl != nullptr && ds41::comm::ds41_ring_load_fault_device(dmr_ctrl) != 0u)) {
                                        wait_aborted = 1;
                                        break;
                                    }
                                }
                                if (spins >= max_ready_spins) {
                                    wait_aborted = 1;
                                    if (dmr_ctrl != nullptr) {
                                        __threadfence_system();
                                        atomicCAS_system(reinterpret_cast<unsigned int*>(&dmr_ctrl->fault),
                                                         0u,
                                                         static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                                    }
                                    break;
                                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                __nanosleep(backoff);
                                if (backoff < 256u) backoff <<= 1;
#endif
                                cur = ld_acquire_gpu_u32(ready_cnt + ready_ei);
                            }
                        }
                        if (wait_aborted != 0) {
                            if (w2_fault_flag != nullptr) atomicOr(w2_fault_flag, 1u);
                            if (dmr_fault_cached != nullptr) atomicOr(reinterpret_cast<unsigned int*>(dmr_fault_cached), 1u);
                            meta.sm_comb_cnt = -1;
                        }
                    }
                    __syncthreads();
                    if (meta.sm_comb_cnt < 0) {
                        if (aborted_out != nullptr) *aborted_out = true;
                        return;
                    }
                    *last_ready_ei = ready_ei;
                }
            }

            float dc0[N_LOOPS][M_SUB], dc1[N_LOOPS][M_SUB], dc2[N_LOOPS][M_SUB], dc3[N_LOOPS][M_SUB];
            #pragma unroll
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    dc0[nl][ms] = dc1[nl][ms] = dc2[nl][ms] = dc3[nl][ms] = 0.0f;
                }
            }

            const int r_end = C1 ? m_valid : (half_m ? 8 : (m_sub_act * 16));
            const int tot_a_u4 = m_valid * CHUNK_U4;

            #pragma unroll 1
            for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                if (kc > 0) __syncthreads();

                if (tid < N_CTA) {
                    uint32_t w0, w1, w2, w3, w4;
                    ds41::decode_moe_opt::detail::decode_row_scales_chunk<K_BLKS>(
                        s2_e, o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
                    sm.w2.smSFB[tid][0] = w0; sm.w2.smSFB[tid][1] = w1;
                    sm.w2.smSFB[tid][2] = w2; sm.w2.smSFB[tid][3] = w3; sm.w2.smSFB[tid][4] = w4;
                }

                for (int u = tid; u < tot_a_u4; u += 128) {
                    const int mr  = u / CHUNK_U4;
                    const int c16 = u - mr * CHUNK_U4;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * CHUNK_DIM);
                    sm.w2.smA[mr][c16 ^ (mr & SWZ_MASK)] = ACT_CG ? ld_u4_cg_pol(src + c16, el) : __ldg(src + c16);
                }
                if (kc == 0 && m_valid < r_end) {
                    const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                    for (int u = tid; u < pad_u4; u += 128) {
                        const int mr = m_valid + u / SM_A_STRIDE;
                        const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                        sm.w2.smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < r_end) {
                    if (tid < m_valid) {
                        const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kc * CHUNK_BLKS;
                        load_act_scale_row_k<CHUNK_BLKS, ACT_CG>(sp, meta.smSFA.w2[tid]);
                    } else if (kc == 0) {
                        meta.smSFA.w2[tid][0] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][1] = 0x7F7F7F7Fu;
                        meta.smSFA.w2[tid][2] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][3] = 0x7F7F7F7Fu;
                        meta.smSFA.w2[tid][4] = 0x7F7F7F7Fu;
                    }
                }

                store_nl_chunk(wreg);
                __syncthreads();

                uint32_t sfa[M_SUB][5];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    if (ms < m_sub_act) {
                        const int r0 = ms * 16 + g;
                        const int sr = C1 && g >= m_valid ? 0 : (half_m ? g : ((t & 1) ? (r0 + 8) : r0));
                        sfa[ms][0] = meta.smSFA.w2[sr][0]; sfa[ms][1] = meta.smSFA.w2[sr][1];
                        sfa[ms][2] = meta.smSFA.w2[sr][2]; sfa[ms][3] = meta.smSFA.w2[sr][3];
                        sfa[ms][4] = meta.smSFA.w2[sr][4];
                    }
                }

                #pragma unroll 1
                for (int nl = 0; nl < num_nl; ++nl) {
                    if (nl + 1 < num_nl)          issue_nl_chunk(nl + 1, kc, wreg);
                    else if (kc + 1 < NUM_CHUNKS) issue_nl_chunk(0, kc + 1, wreg);

                    const int sf_row = nl * 32 + col_w;
                    const uint32_t sf0 = sm.w2.smSFB[sf_row][0], sf1 = sm.w2.smSFB[sf_row][1],
                                   sf2 = sm.w2.smSFB[sf_row][2], sf3 = sm.w2.smSFB[sf_row][3], sf4 = sm.w2.smSFB[sf_row][4];

                    auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w2.b.smB[col_w][kb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int row = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                const int ar = C1 && row >= m_valid ? 0 : row;
                                const int ac = kb * 2 + (C1 ? c1::a_half(lane) : a_lane_c);
                                uint32_t a0, a1, a2, a3;
                                const auto* ap = &sm.w2.smA[ar][ac ^ (ar & SWZ_MASK)];
                                if constexpr (C1) load_c1_a(a0, a1, a2, a3, ap);
                                else ldmatrix_x4(a0, a1, a2, a3, ap);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(dc0[nl][ms], dc1[nl][ms], dc2[nl][ms], dc3[nl][ms],
                                                                a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                            }
                        }
                    };

                    step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                    step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                    step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                    step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                    step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                    step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                    step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                    step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                    step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                    step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                    step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                    step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                    step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                    step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                    step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                    step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);

                    if (nl + 1 < num_nl) {
                        __syncthreads();
                        store_nl_chunk(wreg);
                        __syncthreads();
                    }
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                if constexpr (C1) {
                    if (g < m_valid) {
                        const int pair = meta.sm_rids[g] * kTopK + meta.sm_slot[g];
                        float* dst = pair_out + static_cast<size_t>(pair) * N + n_tile + c1::pair_col(tid);
                        asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                                     :: "l"(dst), "f"(dc0[nl][0]), "f"(dc1[nl][0]), "l"(el) : "memory");
                    }
                } else {
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        const int r_cnt = min(16, max(0, m_valid - ms * 16));
                        if (r_cnt <= 0) break;
                        __syncthreads();
                        sm.w2.b.smOut[g][local_c0 + 0] = dc0[nl][ms];
                        sm.w2.b.smOut[g][local_c0 + 1] = dc1[nl][ms];
                        if (!half_m) {
                            sm.w2.b.smOut[g + 8][local_c0 + 0] = dc2[nl][ms];
                            sm.w2.b.smOut[g + 8][local_c0 + 1] = dc3[nl][ms];
                        }
                        __syncthreads();

                        if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                            const float4 ov = *reinterpret_cast<const float4*>(&sm.w2.b.smOut[ep_r][ep_sub * 4]);
                            const int mr   = ms * 16 + ep_r;
                            const int tok  = meta.sm_rids[mr];
                            const int slot = static_cast<int>(meta.sm_slot[mr]);
                            float4* dst = reinterpret_cast<float4*>(
                                pair_out + (static_cast<size_t>(tok) * kTopK + slot) * N + n_tile + ep_sub * 4);
                            st_f4_cg_pol(dst, ov, el);
                        }
                    }
                }
            }
        } else {
        auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS]) {
            const int n_tile = n_cta_base + nl_idx * 32;
            const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
            const bool full32 = (n_tile + 32 <= N);
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                    wreg[it] = (full32 || (n_tile + r < N))
                        ? ld_u4_l1na_pol(w2_tile_u4 + u, w_pol)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r  = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                    const int kb = u - r * K_BLKS;
                    sm.w2.b.smB[r][kb] = wreg[it];
                }
            }
        };

        // Fire cold DRAM W2 weight burst at cycle 0 BEFORE serialized scale/meta loads!
        uint4 wreg[BURST_ITERS];
        issue_nl(0, wreg);

        if (m_off == 0 && tid < N_CTA) {
            if constexpr (K_BLKS == 24) {
                uint32_t w[6];
                ds41::decode_moe_opt::detail::decode_row_scales_24(s2_e, o2_e, n_cta_base + tid, N, w);
                #pragma unroll
                for (int i = 0; i < 6; ++i) sm.w2.smSFB[tid][i] = w[i];
            } else {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k_fast<K_BLKS>(s2_e, o2_e, s2_offs.descriptors, n_cta_base + tid, N,
                                               w0, w1, w2, w3, w4);
            sm.w2.smSFB[tid][0] = w0; sm.w2.smSFB[tid][1] = w1;
            sm.w2.smSFB[tid][2] = w2; sm.w2.smSFB[tid][3] = w3; sm.w2.smSFB[tid][4] = w4;
            }
        }
        if (tid == 0) meta.sm_comb_cnt = 0;
        if (tid < m_valid) {
            meta.sm_rids[tid] = __ldg(expert_rows + p0 + m_off + tid);
            meta.sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
        }

        if constexpr (WAIT_READY) {
            if (m_off == 0 && ready_ei != *last_ready_ei) {
                if (tid == 0) {
                    int wait_aborted = 0;
                    uint32_t cur = ld_acquire_gpu_u32(ready_cnt + ready_ei);
                    if (cur < static_cast<uint32_t>(K_BLKS)) {
                        uint32_t backoff = 16u;
                        uint32_t spins = 0u;
                        while (cur < static_cast<uint32_t>(K_BLKS)) {
                            ++spins;
                            if ((spins & 1023u) == 0u) {
                                if ((w2_fault_flag != nullptr && ld_acquire_gpu_u32(w2_fault_flag) != 0u) ||
                                    (dmr_ctrl != nullptr && ds41::comm::ds41_ring_load_fault_device(dmr_ctrl) != 0u)) {
                                    wait_aborted = 1;
                                    break;
                                }
                            }
                            if (spins >= max_ready_spins) {
                                wait_aborted = 1;
                                if (dmr_ctrl != nullptr) {
                                    __threadfence_system();
                                    atomicCAS_system(reinterpret_cast<unsigned int*>(&dmr_ctrl->fault),
                                                     0u,
                                                     static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                                }
                                break;
                            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
#endif
                            cur = ld_acquire_gpu_u32(ready_cnt + ready_ei);
                        }
                    }
                    if (wait_aborted != 0) {
                        if (w2_fault_flag != nullptr) atomicOr(w2_fault_flag, 1u);
                        if (dmr_fault_cached != nullptr) atomicOr(reinterpret_cast<unsigned int*>(dmr_fault_cached), 1u);
                        meta.sm_comb_cnt = -1;
                    }
                }
                __syncthreads();
                if (meta.sm_comb_cnt < 0) {
                    if (aborted_out != nullptr) *aborted_out = true;
                    return;
                }
                *last_ready_ei = ready_ei;
            }
        }

        const int tot_a_u4 = m_valid * U4_ROW;
        for (int u = tid; u < tot_a_u4; u += 128) {
            const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
            const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
            const uint4* src = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
            sm.w2.smA[mr][c16 ^ (mr & SWZ_MASK)] = ACT_CG ? ld_u4_cg_pol(src + c16, el) : __ldg(src + c16);
        }
        const int r_end = fast_m8 ? m_valid : (half_m ? 8 : (m_sub_act * 16));
        if (m_valid < r_end) {
            const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
            for (int u = tid; u < pad_u4; u += 128) {
                const int mr = m_valid + u / SM_A_STRIDE;
                const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                sm.w2.smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < r_end) {
            if (tid < m_valid) {
                const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                if constexpr (K_BLKS == 24) {
                    const uint2* p = reinterpret_cast<const uint2*>(sp); // 24 bytes per row: always 8-byte aligned
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        uint2 v; if constexpr (ACT_CG) asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p + i) : "memory"); else v = __ldg(p + i);
                        meta.smSFA.w2[tid][2 * i] = v.x; meta.smSFA.w2[tid][2 * i + 1] = v.y;
                    }
                } else load_act_scale_row_k<K_BLKS, ACT_CG>(sp, meta.smSFA.w2[tid]);
            } else {
                meta.smSFA.w2[tid][0] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][1] = 0x7F7F7F7Fu;
                meta.smSFA.w2[tid][2] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][3] = 0x7F7F7F7Fu;
                meta.smSFA.w2[tid][4] = 0x7F7F7F7Fu;
                if constexpr (SFW == 6) meta.smSFA.w2[tid][5] = 0x7F7F7F7Fu;
            }
        }

        store_nl(wreg);
        __syncthreads();

        uint32_t sfa[M_SUB][SFW];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            if (ms < m_sub_act) {
                const int r0 = ms * 16 + g;
                const int sr = fast_m8 && g >= m_valid ? 0 : (half_m ? g : ((t & 1) ? (r0 + 8) : r0));
                sfa[ms][0] = meta.smSFA.w2[sr][0]; sfa[ms][1] = meta.smSFA.w2[sr][1];
                sfa[ms][2] = meta.smSFA.w2[sr][2]; sfa[ms][3] = meta.smSFA.w2[sr][3];
                sfa[ms][4] = meta.smSFA.w2[sr][4];
                if constexpr (SFW == 6) sfa[ms][5] = meta.smSFA.w2[sr][5];
            }
        }

        #pragma unroll 1
        for (int nl = 0; nl < num_nl; ++nl) {
            const int n_tile = n_cta_base + nl * 32;
            if (nl + 1 < num_nl) issue_nl(nl + 1, wreg);

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            const int sf_row = nl * 32 + col_w;
            const uint32_t sf0 = sm.w2.smSFB[sf_row][0], sf1 = sm.w2.smSFB[sf_row][1],
                           sf2 = sm.w2.smSFB[sf_row][2], sf3 = sm.w2.smSFB[sf_row][3], sf4 = sm.w2.smSFB[sf_row][4];

            auto run_k_steps = [&](auto m8_fast_tag) {
                constexpr bool M8F = decltype(m8_fast_tag)::value;
                const int ar_m8     = (a_lane_r & 7) >= m_valid ? 0 : (a_lane_r & 7);
                const int ar_m8_swz = ar_m8 & SWZ_MASK;
                const int ac_m8     = c1::a_half(lane);
                auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                    constexpr int bid = decltype(bid_tag)::value;
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w2.b.smB[col_w][kb]);
                    const uint32_t pk = __byte_perm(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                    uint32_t b0, b1;
                    expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    if constexpr (M8F) {
                        uint32_t a0, a1, a2, a3;
                        const auto* ap = &sm.w2.smA[ar_m8][(kb * 2 + ac_m8) ^ ar_m8_swz];
                        load_c1_a(a0, a1, a2, a3, ap);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[0], d1[0], d2[0], d3[0],
                                                        a0, a1, a2, a3, b0, b1, sfa[0][q_idx], sfb_pk);
                    } else {
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int ar = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                const int ac = kb * 2 + a_lane_c;
                                uint32_t a0, a1, a2, a3;
                                const auto* ap = &sm.w2.smA[ar][ac ^ (ar & SWZ_MASK)];
                                ldmatrix_x4(a0, a1, a2, a3, ap);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[ms], d1[ms], d2[ms], d3[ms],
                                                                a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                            }
                        }
                    }
                };

                step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                if constexpr (K_BLKS >= 18) {
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                }
                if constexpr (K_BLKS == 24) {
                    const uint32_t sf5 = sm.w2.smSFB[sf_row][5];
                    step_kb(std::integral_constant<int, 2>{}, 18, sf4, 4);
                    step_kb(std::integral_constant<int, 3>{}, 19, sf4, 4);
                    step_kb(std::integral_constant<int, 0>{}, 20, sf5, 5);
                    step_kb(std::integral_constant<int, 1>{}, 21, sf5, 5);
                    step_kb(std::integral_constant<int, 2>{}, 22, sf5, 5);
                    step_kb(std::integral_constant<int, 3>{}, 23, sf5, 5);
                }
            };

            if constexpr (C1) {
                run_k_steps(std::true_type{});
            } else if constexpr (FAST_M8) {
                if (half_m) run_k_steps(std::true_type{});
                else        run_k_steps(std::false_type{});
            } else {
                run_k_steps(std::false_type{});
            }

            if constexpr (C1) {
                // Four adjacent lanes own an aligned 32-byte sector. Store
                // the live fragment directly, bypassing smB -> smOut reuse
                // and two CTA barriers per half. Publication is unchanged.
                if (g < m_valid) {
                    const int pair = meta.sm_rids[g] * kTopK + meta.sm_slot[g];
                    float* dst = pair_out + static_cast<size_t>(pair) * N + n_tile + c1::pair_col(tid);
                    asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                                 :: "l"(dst), "f"(d0[0]), "f"(d1[0]), "l"(el) : "memory");
                }
            } else if (FAST_M8 && half_m && (n_tile + 32 <= N)) {
                if (g < m_valid) {
                    const int pair = meta.sm_rids[g] * kTopK + meta.sm_slot[g];
                    float* dst = pair_out + static_cast<size_t>(pair) * N + n_tile + c1::pair_col(tid);
                    asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                                 :: "l"(dst), "f"(d0[0]), "f"(d1[0]), "l"(el) : "memory");
                }
            } else {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    sm.w2.b.smOut[g][local_c0 + 0] = d0[ms];
                    sm.w2.b.smOut[g][local_c0 + 1] = d1[ms];
                    if (!half_m) {
                        sm.w2.b.smOut[g + 8][local_c0 + 0] = d2[ms];
                        sm.w2.b.smOut[g + 8][local_c0 + 1] = d3[ms];
                    }
                    __syncthreads();

                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&sm.w2.b.smOut[ep_r][ep_sub * 4]);
                        const int mr   = ms * 16 + ep_r;
                        const int tok  = meta.sm_rids[mr];
                        const int slot = static_cast<int>(meta.sm_slot[mr]);
                        float4* dst = reinterpret_cast<float4*>(
                            pair_out + (static_cast<size_t>(tok) * kTopK + slot) * N + n_tile + ep_sub * 4);
                        st_f4_cg_pol(dst, ov, el);
                    }
                }
            }

            if (nl + 1 < num_nl) {
                __syncthreads();
                store_nl(wreg);
                __syncthreads();
            }
        }
        } // end K_DIM == 1152 vs else

        // Single __syncthreads() + cumulative PTX atom.acq_rel.gpu (ZERO 128T __threadfence!)
        __syncthreads();
        if (tid < m_valid) {
            const int tok = meta.sm_rids[tid];
            uint32_t* aptr = tile_arrive + static_cast<size_t>(tok) * n_ntiles + nt;
            const uint32_t prev = atomic_add_acq_rel_gpu_u32(aptr, 1u);
            if (prev + 1u == static_cast<uint32_t>(kTopK)) {
                *aptr = 0u; // self-resetting for CUDA Graph!
                const int idx = atomicAdd(&meta.sm_comb_cnt, 1);
                meta.sm_comb_tok[idx] = tok;
            }
        }
        __syncthreads();

        const int n_comb = meta.sm_comb_cnt;
        if (n_comb > 0) {
            if (!shared_ready_seen && shared_out != nullptr && shared_done_flag != nullptr) {
                if (tid == 0) {
                    uint32_t backoff = 16u;
                    while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(backoff);
                        if (backoff < 256u) backoff <<= 1;
#endif
                    }
                }
                __syncthreads();
                shared_ready_seen = true;
            }

            const int tot_f4 = n_comb * 16;
            for (int u = tid; u < tot_f4; u += 128) {
                const int ci = u >> 4;
                const int c4 = u & 15;
                const int col = n_cta_base + c4 * 4;
                if (col + 3 < N) {
                    const int tok = meta.sm_comb_tok[ci];
                    float4 acc = (shared_out != nullptr)
                        ? __ldg(reinterpret_cast<const float4*>(shared_out + static_cast<size_t>(tok) * N + col))
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const size_t pbase = static_cast<size_t>(tok) * kTopK;
                    #pragma unroll
                    for (int s = 0; s < kTopK; ++s) {
                        const float4 pv = ld_f4_cg_pol(
                            reinterpret_cast<const float4*>(pair_out + (pbase + s) * N + col), ef);
                        acc.x = __fadd_rn(acc.x, pv.x);
                        acc.y = __fadd_rn(acc.y, pv.y);
                        acc.z = __fadd_rn(acc.z, pv.z);
                        acc.w = __fadd_rn(acc.w, pv.w);
                    }
                    if constexpr (DMR_MODE == 1) {
                        if (tx_out_ptr != nullptr) {
                            __stcg(reinterpret_cast<float4*>(tx_out_ptr + static_cast<size_t>(tok) * N + col), acc);
                        }
                    } else if constexpr (DMR_MODE == 2) {
                        if (tx_out_ptr != nullptr) {
                            const size_t tx_off = ds41::comm::ring_wormhole_2wave_tx_index(dmr_M, tok, col, dmr_w0_cols);
                            __stcg(reinterpret_cast<float4*>(tx_out_ptr + tx_off), acc);
                        }
                    } else if constexpr (DMR_MODE == 3) {
                        if (tx_out_ptr != nullptr) {
                            __stcg(reinterpret_cast<float4*>(tx_out_ptr + ds41::tp3_moe_2wave::index(dmr_M, tok, col)), acc);
                        }
                    } else {
                        st_f4_pol(reinterpret_cast<float4*>(moe_out + static_cast<size_t>(tok) * N + col), acc, el);
                    }
                }
            }

            if constexpr (kLptTwoWaves<DMR_MODE>) {
                if (tx_out_ptr != nullptr && dmr_ctrl != nullptr && wave_sync != nullptr) {
                    __threadfence();
                    __syncthreads();
                    if (tid == 0) {
                        const uint32_t add_n = static_cast<uint32_t>(n_comb);
                        const uint32_t prev = atomic_add_acq_rel_gpu_u32(&wave_sync->lpt_wh_wave_done[wave], add_n);
                        if (prev + add_n == wave_expected_tiles) {
                            wave_sync->lpt_wh_wave_done[wave] = 0u;
                            __threadfence_system();
                            ds41::comm::ds41_st_rel_sys_u64(
                                &dmr_ctrl->slots[active_sidx].gpu_wave_ready_seq[wave].seq,
                                active_seq);
                        }
                    }
                }
            }

            if (can_discard_pair_out && (n_cta_base + N_CTA <= N)) {
                __syncthreads();
                const int tot_lines = n_comb * kTopK * 2;
                for (int u = tid; u < tot_lines; u += 128) {
                    const int ci   = u / (kTopK * 2);
                    const int rem  = u - ci * (kTopK * 2);
                    const int s    = rem >> 1;
                    const int l128 = rem & 1;
                    const int tok  = meta.sm_comb_tok[ci];
                    void* ptr = reinterpret_cast<void*>(
                        pair_out + (static_cast<size_t>(tok) * kTopK + s) * N + n_cta_base + l128 * 32);
                    discard_l2_128b(ptr);
                }
            }
        }

        if (m_off + M_TILE < m_cnt) __syncthreads();
    }
}

// ============================================================================
// Reusable Hybrid W2 + In-Place Canonical Ticket Combine Executor (0-ULP!)
//   - Zero `pair_out` L2 footprint (writes directly into `moe_out[M, N]`!)
//   - Used by Single Persistent LPT-W1W3 -> Canonical-W2 Fused Kernel for
//     M >= 32 (where `pair_out` would exceed 4 MiB in GB10's 24 MiB L2!).
//   - Strictly ascending `ei = 0..n_act-1` in Phase 2 -> 100% deadlock-free!
// ============================================================================
template <int K_DIM, bool W1_FULL16, bool W2_M32, bool ACT_CG, int DMR_MODE = 0>
__device__ __forceinline__ void run_w2_tile_inplace_ticket(
    LptComputeUnionT<W1_FULL16, W2_M32, kLay<K_DIM>>& sm,
    LptMetaSmemT<W2_M32, kLay<K_DIM>>& meta,
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    int p0, int m_cnt, int e, int nt, int n_ntiles, int N,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ moe_out,
    uint32_t* __restrict__ ticket,
    uint32_t* __restrict__ shared_done_flag,
    bool& shared_ready_seen,
    uint64_t ef, uint64_t el,
    float* __restrict__ tx_out_ptr = nullptr,
    int dmr_M = 0,
    int dmr_w0_cols = 0,
    int wave = 0,
    uint32_t wave_expected_tiles = 0u,
    ds41::comm::GpuDirectRingControl* dmr_ctrl = nullptr,
    ds41::wormhole::WormholeSharedWaveSync* wave_sync = nullptr,
    uint32_t active_sidx = 0u,
    uint64_t active_seq = 0ull
) {
    static_assert(K_DIM == 512 || K_DIM == 576 || (K_DIM == 768 && !W2_M32) || K_DIM == 1152 || K_DIM == 2304);
    constexpr int SFW = detail::kSfW<K_DIM>;
    constexpr int M_SUB        = W2_M32 ? 2 : 1;
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_LOOPS      = 2;
    constexpr int N_CTA        = 64;
    constexpr int K_BLKS       = K_DIM >> 5;
    constexpr int U4_ROW       = K_DIM >> 4;
    constexpr int SM_A_STRIDE  = LptComputeUnionT<W1_FULL16, W2_M32, kLay<K_DIM>>::W2_STRIDE;
    constexpr int SWZ_MASK     = (SM_A_STRIDE == 36) ? 3 : 7;
    constexpr int BURST_U4     = 32 * ((K_DIM == 1152 || K_DIM == 2304) ? 18 : K_BLKS);
    constexpr int BURST_ITERS  = (BURST_U4 + 127) / 128;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;
    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    const int n_cta_base = nt * N_CTA;
    if (n_cta_base >= N) return;

    const uint8_t*  w2_e = w2_ptrs[e];
    const uint8_t*  s2_e = s2_ptrs[e];
    const uint32_t* o2_e = s2_offs.table ? s2_offs.table[e] : nullptr;

    const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

    for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
        const int m_valid   = min(M_TILE, m_cnt - m_off);
        const int m_sub_act = (m_valid + 15) >> 4;
        const bool half_m   = (m_valid <= 8);
        const uint64_t w_pol = (m_off + M_TILE >= m_cnt) ? ef : el;

        if constexpr (K_DIM == 1152 || K_DIM == 2304) {
            constexpr int CHUNK_DIM  = 576;
            constexpr int CHUNK_BLKS = 18;
            constexpr int CHUNK_U4   = 36;
            constexpr int NUM_CHUNKS = K_DIM / CHUNK_DIM;
            auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[5]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + r * K_BLKS + kc * CHUNK_BLKS + kb, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl_chunk = [&](const uint4 wreg[5]) {
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        sm.w2.b.smB[r][kb] = wreg[it];
                    }
                }
            };

            uint4 wreg[5];
            issue_nl_chunk(0, 0, wreg);

            if (tid < m_valid) {
                meta.sm_rids[tid] = __ldg(expert_rows + p0 + m_off + tid);
                meta.sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }

            float dc0[N_LOOPS][M_SUB], dc1[N_LOOPS][M_SUB], dc2[N_LOOPS][M_SUB], dc3[N_LOOPS][M_SUB];
            #pragma unroll
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    dc0[nl][ms] = dc1[nl][ms] = dc2[nl][ms] = dc3[nl][ms] = 0.0f;
                }
            }

            const int r_end = half_m ? 8 : (m_sub_act * 16);
            const int tot_a_u4 = m_valid * CHUNK_U4;

            #pragma unroll 1
            for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                if (kc > 0) __syncthreads();

                if (tid < N_CTA) {
                    uint32_t w0, w1, w2, w3, w4;
                    ds41::decode_moe_opt::detail::decode_row_scales_chunk<K_BLKS>(
                        s2_e, o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
                    sm.w2.smSFB[tid][0] = w0; sm.w2.smSFB[tid][1] = w1;
                    sm.w2.smSFB[tid][2] = w2; sm.w2.smSFB[tid][3] = w3; sm.w2.smSFB[tid][4] = w4;
                }

                for (int u = tid; u < tot_a_u4; u += 128) {
                    const int mr  = u / CHUNK_U4;
                    const int c16 = u - mr * CHUNK_U4;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * CHUNK_DIM);
                    sm.w2.smA[mr][c16 ^ (mr & SWZ_MASK)] = ACT_CG ? ld_u4_cg_pol(src + c16, el) : __ldg(src + c16);
                }
                if (kc == 0 && m_valid < r_end) {
                    const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
                    for (int u = tid; u < pad_u4; u += 128) {
                        const int mr = m_valid + u / SM_A_STRIDE;
                        const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                        sm.w2.smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < r_end) {
                    if (tid < m_valid) {
                        const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kc * CHUNK_BLKS;
                        load_act_scale_row_k<CHUNK_BLKS, ACT_CG>(sp, meta.smSFA.w2[tid]);
                    } else if (kc == 0) {
                        meta.smSFA.w2[tid][0] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][1] = 0x7F7F7F7Fu;
                        meta.smSFA.w2[tid][2] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][3] = 0x7F7F7F7Fu;
                        meta.smSFA.w2[tid][4] = 0x7F7F7F7Fu;
                    }
                }

                store_nl_chunk(wreg);
                __syncthreads();

                uint32_t sfa[M_SUB][5];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    if (ms < m_sub_act) {
                        const int r0 = ms * 16 + g;
                        const int sr = half_m ? g : ((t & 1) ? (r0 + 8) : r0);
                        sfa[ms][0] = meta.smSFA.w2[sr][0]; sfa[ms][1] = meta.smSFA.w2[sr][1];
                        sfa[ms][2] = meta.smSFA.w2[sr][2]; sfa[ms][3] = meta.smSFA.w2[sr][3];
                        sfa[ms][4] = meta.smSFA.w2[sr][4];
                    }
                }

                #pragma unroll 1
                for (int nl = 0; nl < num_nl; ++nl) {
                    if (nl + 1 < num_nl)          issue_nl_chunk(nl + 1, kc, wreg);
                    else if (kc + 1 < NUM_CHUNKS) issue_nl_chunk(0, kc + 1, wreg);

                    const int sf_row = nl * 32 + col_w;
                    const uint32_t sf0 = sm.w2.smSFB[sf_row][0], sf1 = sm.w2.smSFB[sf_row][1],
                                   sf2 = sm.w2.smSFB[sf_row][2], sf3 = sm.w2.smSFB[sf_row][3], sf4 = sm.w2.smSFB[sf_row][4];

                    auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w2.b.smB[col_w][kb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int ar = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                const int ac = kb * 2 + a_lane_c;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, &sm.w2.smA[ar][ac ^ (ar & SWZ_MASK)]);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(dc0[nl][ms], dc1[nl][ms], dc2[nl][ms], dc3[nl][ms],
                                                                a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                            }
                        }
                    };

                    step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                    step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                    step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                    step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                    step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                    step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                    step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                    step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                    step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                    step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                    step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                    step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                    step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                    step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                    step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                    step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);

                    if (nl + 1 < num_nl) {
                        __syncthreads();
                        store_nl_chunk(wreg);
                        __syncthreads();
                    }
                }
            }

            if (!shared_ready_seen && shared_out != nullptr && shared_done_flag != nullptr) {
                bool need_shared = false;
                for (int i = tid; i < m_valid; i += 128) {
                    if (meta.sm_slot[i] == 0u) need_shared = true;
                }
                if (__syncthreads_or(need_shared)) {
                    if (tid == 0) {
                        uint32_t backoff = 16u;
                        while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
#endif
                        }
                    }
                    __syncthreads();
                    shared_ready_seen = true;
                }
            }
            if (tid < m_valid) {
                const int tok = meta.sm_rids[tid];
                const uint32_t slot = static_cast<uint32_t>(meta.sm_slot[tid]);
                if (slot > 0u) {
                    const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                    uint32_t backoff = 16u;
                    while (ld_acquire_gpu_u32(tptr) != slot) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(backoff);
                        if (backoff < 256u) backoff <<= 1;
#endif
                    }
                }
            }

            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    sm.w2.b.smOut[g][local_c0 + 0] = dc0[nl][ms];
                    sm.w2.b.smOut[g][local_c0 + 1] = dc1[nl][ms];
                    if (!half_m) {
                        sm.w2.b.smOut[g + 8][local_c0 + 0] = dc2[nl][ms];
                        sm.w2.b.smOut[g + 8][local_c0 + 1] = dc3[nl][ms];
                    }
                    __syncthreads();

                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&sm.w2.b.smOut[ep_r][ep_sub * 4]);
                        const int mr   = ms * 16 + ep_r;
                        const int tok  = meta.sm_rids[mr];
                        const uint32_t slot = static_cast<uint32_t>(meta.sm_slot[mr]);
                        const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                        float4* dst = reinterpret_cast<float4*>(moe_out + off);
                        float4 acc;
                        if (slot == 0u) {
                            acc = (shared_out != nullptr)
                                ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        } else {
                            acc = ld_f4_cg_pol(dst, el);
                        }
                        acc.x = __fadd_rn(acc.x, ov.x);
                        acc.y = __fadd_rn(acc.y, ov.y);
                        acc.z = __fadd_rn(acc.z, ov.z);
                        acc.w = __fadd_rn(acc.w, ov.w);
                        if constexpr (DMR_MODE == 1) {
                            if (slot == static_cast<uint32_t>(kTopK - 1)) {
                                if (tx_out_ptr != nullptr) {
                                    __stcg(reinterpret_cast<float4*>(tx_out_ptr + off), acc);
                                }
                            } else {
                                st_f4_cg_pol(dst, acc, el);
                            }
                        } else if constexpr (DMR_MODE == 2) {
                            if (slot == static_cast<uint32_t>(kTopK - 1)) {
                                if (tx_out_ptr != nullptr) {
                                    const int col = n_tile + ep_sub * 4;
                                    const size_t tx_off = ds41::comm::ring_wormhole_2wave_tx_index(dmr_M, tok, col, dmr_w0_cols);
                                    __stcg(reinterpret_cast<float4*>(tx_out_ptr + tx_off), acc);
                                }
                            } else {
                                st_f4_cg_pol(dst, acc, el);
                            }
                        } else {
                            st_f4_cg_pol(dst, acc, el);
                        }
                    }
                }
            }
        } else {
        auto issue_nl = [&](int nl_idx, uint4 wreg[BURST_ITERS]) {
            const int n_tile = n_cta_base + nl_idx * 32;
            const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
            const bool full32 = (n_tile + 32 <= N);
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                    wreg[it] = (full32 || (n_tile + r < N))
                        ? ld_u4_l1na_pol(w2_tile_u4 + u, w_pol)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto store_nl = [&](const uint4 wreg[BURST_ITERS]) {
            #pragma unroll
            for (int it = 0; it < BURST_ITERS; ++it) {
                const int u = it * 128 + tid;
                if (K_DIM == 512 || it < 4 || u < BURST_U4) {
                    const int r  = (K_DIM == 512) ? (u >> 4) : ((u * (K_DIM == 768 ? 2731 : 3641)) >> 16);
                    const int kb = u - r * K_BLKS;
                    sm.w2.b.smB[r][kb] = wreg[it];
                }
            }
        };

        // Fire cold DRAM W2 weight burst at cycle 0 BEFORE serialized scale/meta loads!
        uint4 wreg[BURST_ITERS];
        issue_nl(0, wreg);

        if (m_off == 0 && tid < N_CTA) {
            if constexpr (K_BLKS == 24) {
                uint32_t w[6];
                ds41::decode_moe_opt::detail::decode_row_scales_24(s2_e, o2_e, n_cta_base + tid, N, w);
                #pragma unroll
                for (int i = 0; i < 6; ++i) sm.w2.smSFB[tid][i] = w[i];
            } else {
            uint32_t w0, w1, w2, w3, w4;
            decode_row_scales_k_fast<K_BLKS>(s2_e, o2_e, s2_offs.descriptors, n_cta_base + tid, N,
                                               w0, w1, w2, w3, w4);
            sm.w2.smSFB[tid][0] = w0; sm.w2.smSFB[tid][1] = w1;
            sm.w2.smSFB[tid][2] = w2; sm.w2.smSFB[tid][3] = w3; sm.w2.smSFB[tid][4] = w4;
            }
        }
        if (tid < m_valid) {
            meta.sm_rids[tid] = __ldg(expert_rows + p0 + m_off + tid);
            meta.sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
        }

        const int tot_a_u4 = m_valid * U4_ROW;
        for (int u = tid; u < tot_a_u4; u += 128) {
            const int mr  = (K_DIM == 512) ? (u >> 5) : (u / U4_ROW);
            const int c16 = (K_DIM == 512) ? (u & 31) : (u - mr * U4_ROW);
            const uint4* src = reinterpret_cast<const uint4*>(
                act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM);
            sm.w2.smA[mr][c16 ^ (mr & SWZ_MASK)] = ACT_CG ? ld_u4_cg_pol(src + c16, el) : __ldg(src + c16);
        }
        const int r_end = half_m ? 8 : (m_sub_act * 16);
        if (m_valid < r_end) {
            const int pad_u4 = (r_end - m_valid) * SM_A_STRIDE;
            for (int u = tid; u < pad_u4; u += 128) {
                const int mr = m_valid + u / SM_A_STRIDE;
                const int c  = u - (mr - m_valid) * SM_A_STRIDE;
                sm.w2.smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < r_end) {
            if (tid < m_valid) {
                const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS;
                if constexpr (K_BLKS == 24) {
                    const uint2* p = reinterpret_cast<const uint2*>(sp); // 24 bytes per row: always 8-byte aligned
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        uint2 v; if constexpr (ACT_CG) asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p + i) : "memory"); else v = __ldg(p + i);
                        meta.smSFA.w2[tid][2 * i] = v.x; meta.smSFA.w2[tid][2 * i + 1] = v.y;
                    }
                } else load_act_scale_row_k<K_BLKS, ACT_CG>(sp, meta.smSFA.w2[tid]);
            } else {
                meta.smSFA.w2[tid][0] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][1] = 0x7F7F7F7Fu;
                meta.smSFA.w2[tid][2] = 0x7F7F7F7Fu; meta.smSFA.w2[tid][3] = 0x7F7F7F7Fu;
                meta.smSFA.w2[tid][4] = 0x7F7F7F7Fu;
                if constexpr (SFW == 6) meta.smSFA.w2[tid][5] = 0x7F7F7F7Fu;
            }
        }

        store_nl(wreg);
        __syncthreads();

        uint32_t sfa[M_SUB][SFW];
        #pragma unroll
        for (int ms = 0; ms < M_SUB; ++ms) {
            if (ms < m_sub_act) {
                const int r0 = ms * 16 + g;
                const int sr = half_m ? g : ((t & 1) ? (r0 + 8) : r0);
                sfa[ms][0] = meta.smSFA.w2[sr][0]; sfa[ms][1] = meta.smSFA.w2[sr][1];
                sfa[ms][2] = meta.smSFA.w2[sr][2]; sfa[ms][3] = meta.smSFA.w2[sr][3];
                sfa[ms][4] = meta.smSFA.w2[sr][4];
                if constexpr (SFW == 6) sfa[ms][5] = meta.smSFA.w2[sr][5];
            }
        }

        #pragma unroll 1
        for (int nl = 0; nl < num_nl; ++nl) {
            const int n_tile = n_cta_base + nl * 32;
            if (nl + 1 < num_nl) issue_nl(nl + 1, wreg);

            float d0[M_SUB], d1[M_SUB], d2[M_SUB], d3[M_SUB];
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) d0[ms] = d1[ms] = d2[ms] = d3[ms] = 0.0f;

            const int sf_row = nl * 32 + col_w;
            const uint32_t sf0 = sm.w2.smSFB[sf_row][0], sf1 = sm.w2.smSFB[sf_row][1],
                           sf2 = sm.w2.smSFB[sf_row][2], sf3 = sm.w2.smSFB[sf_row][3], sf4 = sm.w2.smSFB[sf_row][4];

            auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                constexpr int bid = decltype(bid_tag)::value;
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&sm.w2.b.smB[col_w][kb]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                uint32_t b0, b1;
                expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    if (ms < m_sub_act) {
                        const int ar = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                        const int ac = kb * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.w2.smA[ar][ac ^ (ar & SWZ_MASK)]);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(d0[ms], d1[ms], d2[ms], d3[ms],
                                                        a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                    }
                }
            };

            step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
            step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
            step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
            step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
            step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
            step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
            step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
            step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
            step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
            step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
            step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
            step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
            step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
            step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
            step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
            step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
            if constexpr (K_BLKS >= 18) {
                step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
            }
            if constexpr (K_BLKS == 24) {
                const uint32_t sf5 = sm.w2.smSFB[sf_row][5];
                step_kb(std::integral_constant<int, 2>{}, 18, sf4, 4);
                step_kb(std::integral_constant<int, 3>{}, 19, sf4, 4);
                step_kb(std::integral_constant<int, 0>{}, 20, sf5, 5);
                step_kb(std::integral_constant<int, 1>{}, 21, sf5, 5);
                step_kb(std::integral_constant<int, 2>{}, 22, sf5, 5);
                step_kb(std::integral_constant<int, 3>{}, 23, sf5, 5);
            }

            if (nl == 0) {
                if (!shared_ready_seen && shared_out != nullptr && shared_done_flag != nullptr) {
                    bool need_shared = false;
                    for (int i = tid; i < m_valid; i += 128) {
                        if (meta.sm_slot[i] == 0u) need_shared = true;
                    }
                    if (__syncthreads_or(need_shared)) {
                        if (tid == 0) {
                            uint32_t backoff = 16u;
                            while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                                __nanosleep(backoff);
                                if (backoff < 256u) backoff <<= 1;
#endif
                            }
                        }
                        __syncthreads();
                        shared_ready_seen = true;
                    }
                }
                if (tid < m_valid) {
                    const int tok = meta.sm_rids[tid];
                    const uint32_t slot = static_cast<uint32_t>(meta.sm_slot[tid]);
                    if (slot > 0u) {
                        const uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
                        uint32_t backoff = 16u;
                        while (ld_acquire_gpu_u32(tptr) != slot) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
#endif
                        }
                    }
                }
            }

            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                const int r_cnt = min(16, max(0, m_valid - ms * 16));
                if (r_cnt <= 0) break;
                __syncthreads();
                sm.w2.b.smOut[g][local_c0 + 0] = d0[ms];
                sm.w2.b.smOut[g][local_c0 + 1] = d1[ms];
                if (!half_m) {
                    sm.w2.b.smOut[g + 8][local_c0 + 0] = d2[ms];
                    sm.w2.b.smOut[g + 8][local_c0 + 1] = d3[ms];
                }
                __syncthreads();

                if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                    const float4 ov = *reinterpret_cast<const float4*>(&sm.w2.b.smOut[ep_r][ep_sub * 4]);
                    const int mr   = ms * 16 + ep_r;
                    const int tok  = meta.sm_rids[mr];
                    const uint32_t slot = static_cast<uint32_t>(meta.sm_slot[mr]);
                    const size_t off = static_cast<size_t>(tok) * N + n_tile + ep_sub * 4;
                    float4* dst = reinterpret_cast<float4*>(moe_out + off);
                    float4 acc;
                    if (slot == 0u) {
                        acc = (shared_out != nullptr)
                            ? __ldg(reinterpret_cast<const float4*>(shared_out + off))
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    } else {
                        acc = ld_f4_cg_pol(dst, el);
                    }
                    acc.x = __fadd_rn(acc.x, ov.x);
                    acc.y = __fadd_rn(acc.y, ov.y);
                    acc.z = __fadd_rn(acc.z, ov.z);
                    acc.w = __fadd_rn(acc.w, ov.w);
                    if constexpr (DMR_MODE == 1) {
                        if (slot == static_cast<uint32_t>(kTopK - 1)) {
                            if (tx_out_ptr != nullptr) {
                                __stcg(reinterpret_cast<float4*>(tx_out_ptr + off), acc);
                            }
                        } else {
                            st_f4_cg_pol(dst, acc, el);
                        }
                    } else if constexpr (DMR_MODE == 2) {
                        if (slot == static_cast<uint32_t>(kTopK - 1)) {
                            if (tx_out_ptr != nullptr) {
                                const int col = n_tile + ep_sub * 4;
                                const size_t tx_off = ds41::comm::ring_wormhole_2wave_tx_index(dmr_M, tok, col, dmr_w0_cols);
                                __stcg(reinterpret_cast<float4*>(tx_out_ptr + tx_off), acc);
                            }
                        } else {
                            st_f4_cg_pol(dst, acc, el);
                        }
                    } else {
                        st_f4_cg_pol(dst, acc, el);
                    }
                }
            }

            if (nl + 1 < num_nl) {
                __syncthreads();
                store_nl(wreg);
                __syncthreads();
            }
        }
        } // end K_DIM == 1152 vs else

        __syncthreads();
        if constexpr (DMR_MODE == 2) {
            if (tid < 32) {
                const bool is5 = (tid < m_valid) && (meta.sm_slot[tid] == static_cast<uint8_t>(kTopK - 1));
                const uint32_t cnt5 = __popc(__ballot_sync(0xFFFFFFFFu, is5));
                if (tid == 0) meta.sm_comb_cnt = static_cast<int>(cnt5);
            }
            __syncthreads();
            const uint32_t cnt5 = static_cast<uint32_t>(meta.sm_comb_cnt);
            if (cnt5 > 0u && tx_out_ptr != nullptr && dmr_ctrl != nullptr && wave_sync != nullptr) {
                __threadfence();
                __syncthreads();
                if (tid == 0) {
                    const uint32_t prev = atomic_add_acq_rel_gpu_u32(&wave_sync->lpt_wh_wave_done[wave], cnt5);
                    if (prev + cnt5 == wave_expected_tiles) {
                        wave_sync->lpt_wh_wave_done[wave] = 0u;
                        __threadfence_system();
                        ds41::comm::ds41_st_rel_sys_u64(
                            &dmr_ctrl->slots[active_sidx].gpu_wave_ready_seq[wave].seq,
                            active_seq);
                    }
                }
            }
        }
        bool need_fence_any = false;
        for (int i = tid; i < m_valid; i += 128) {
            if (meta.sm_slot[i] < static_cast<uint8_t>(kTopK - 1)) need_fence_any = true;
        }
        if (__syncthreads_or(need_fence_any)) {
            __threadfence();
        }
        if (tid < m_valid) {
            const int tok = meta.sm_rids[tid];
            const uint32_t slot = static_cast<uint32_t>(meta.sm_slot[tid]);
            uint32_t* tptr = ticket + static_cast<size_t>(tok) * n_ntiles + nt;
            if (slot < static_cast<uint32_t>(kTopK - 1)) {
                st_release_gpu_u32(tptr, slot + 1u);
            } else {
                *tptr = 0u;
            }
        }

        if (m_off + M_TILE < m_cnt) __syncthreads();
    }
}

template<bool GENERAL>
inline constexpr int kLptRedAsyncExperts = GENERAL ? kLptMaxExperts : 8 * kTopK;

// The RedAsync pair skips experts without rows, so it needs the live count: the end of the
// last bucket. meta.sm_comb_tok (at least 16 ints) holds the bucket bounds until the first tile.
template<bool GENERAL, class Meta>
__device__ __forceinline__ int build_redasync_lpt_order(
    const int32_t* expert_offs, int n_act, int32_t* scratch, Meta& meta
) {
    if constexpr (GENERAL) {
        build_lpt_order_smem_128t(expert_offs, n_act, scratch, meta.sm_lpt_ei, meta.sm_comb_tok);
        return meta.sm_comb_tok[4];
    } else {
        return build_c1_lpt_order_counted(expert_offs, n_act, meta.sm_lpt_ei, &scratch[0]);
    }
}

// The split path obtains credit during W1W3. The next kernel sees the
// completed status through stream ordering, without a device-side wait.
template<int DMR_MODE, bool M32>
__device__ __forceinline__ void begin_lpt_direct_mr(
    LptMetaSmemT<M32>& meta, uint32_t* lpt_state, int H, const LptDirectMrSink& dmr_sink
) {
    const int tid = static_cast<int>(threadIdx.x);
    // Pass 17D-A/B: Elected first CTA verifies send credit (1-Wave) OR arms 2-Wave Wormhole slot
    // & wakes Grace proxy BEFORE Phase 1 W1W3 finishes -> ZERO extra begin_op / credit launches!
    if constexpr (DMR_MODE != 0) {
        if (tid == 0) {
            meta.sm_task = (atomicExch(lpt_state + 4, 1u) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (meta.sm_task != 0) {
            if (tid < 32) {
                auto* ctrl = dmr_sink.ring_ctrl;
                auto* ds   = dmr_sink.ring_ds;
                if constexpr (DMR_MODE == 1) {
                    bool ok = false;
                    if (ctrl != nullptr && ds != nullptr && ds->fault_cached == 0u) {
                        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
                        ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(ctrl, ds, next_seq);
                    }
                    if (tid == 0) {
                        st_release_gpu_u32(lpt_state + 5, ok ? 1u : 2u);
                    }
                } else {
                    if (ctrl == nullptr || ds == nullptr || ds->fault_cached != 0u) {
                        if (tid == 0) st_release_gpu_u32(lpt_state + 5, 2u);
                    } else {
                        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
                        const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, ds->initial_seq);
                        ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                        const bool ok = ds41::comm::ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq);
                        if (tid == 0) {
                            if (!ok) {
                                ds->fault_cached = 1u;
                                st_release_gpu_u32(lpt_state + 5, 2u);
                            } else {
                                constexpr auto kWh2Op = DMR_MODE == 3
                                    ? ds41::comm::GpuDirectRingOp::MESH3_2WAVE_F32_1HOP
                                    : ds41::comm::GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
                                slot->op          = kWh2Op;
                                slot->flags       = dmr_sink.flags;
                                slot->elem_count  = static_cast<uint64_t>(dmr_sink.M) * static_cast<uint64_t>(H);
                                slot->dtype_bytes = static_cast<uint32_t>(sizeof(float));
                                slot->reserved0   = ds41::comm::ring_wormhole_2wave_pack_meta(
                                    static_cast<uint32_t>(dmr_sink.M), static_cast<uint32_t>(dmr_sink.w0_cols));
                                ctrl->gpu_seq_counter      = next_seq;
                                ds->gpu_seq_counter        = next_seq;
                                ds->active_seq             = next_seq;
                                ds->active_slot_idx        = sidx;
                                ds->active_op              = static_cast<uint32_t>(kWh2Op);
                                ds->active_M               = static_cast<uint32_t>(dmr_sink.M);
                                ds->active_w0_cols         = static_cast<uint32_t>(dmr_sink.w0_cols);
                                ds->slot_op[sidx]          = static_cast<uint32_t>(kWh2Op);
                                ds->slot_flags[sidx]       = dmr_sink.flags;
                                ds->slot_M[sidx]           = static_cast<uint32_t>(dmr_sink.M);
                                ds->slot_w0_cols[sidx]     = static_cast<uint32_t>(dmr_sink.w0_cols);
                                ds->direct_mr_credit_seq   = next_seq;
                                ds->fault_cached           = 0u;
                                __threadfence_system();
                                ds41::comm::ds41_st_rel_sys_u64(&slot->gpu_ready_seq, next_seq);
                                st_release_gpu_u32(lpt_state + 5, 1u);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

template<int DMR_MODE, bool USE_PDL, bool FUSED, class Meta>
__device__ __forceinline__ void finish_lpt_grid(
    Meta& meta, uint32_t* lpt_state, int n_act, int H,
    uint32_t* shared_done_flag, const LptDirectMrSink& dmr_sink
) {
    const int tid = static_cast<int>(threadIdx.x);
    uint32_t* const arrive_ctr = lpt_state + 3;
    // ------------------------------------------------------------------------
    // Self-Reset Epilogue (last arriving CTA resets lpt_state for CUDA Graph
    // and rings 1-Wave Direct-MR system-scope doorbell when DMR_MODE == 1!)
    // ------------------------------------------------------------------------
    if constexpr (DMR_MODE == 1) {
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        meta.sm_task = (atomic_add_acq_rel_gpu_u32(arrive_ctr, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) ? 1 : 0;
    }
    __syncthreads();
    if (meta.sm_task != 0) {
        if constexpr (FUSED) {
            for (int i = tid; i < n_act; i += 128) lpt_state[kLptStateOffReady + i] = 0u;
        }
        if (tid < 6) {
            lpt_state[tid] = 0u;
        }
        if (FUSED && tid == 0 && shared_done_flag != nullptr) {
            uint32_t backoff = 16u;
            while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(backoff);
                if (backoff < 256u) backoff <<= 1;
#endif
            }
            st_release_gpu_u32(shared_done_flag, 0u);
        }
        if constexpr (DMR_MODE == 1) {
            __syncthreads();
            if (tid == 0 && dmr_sink.ring_ctrl != nullptr && dmr_sink.ring_ds != nullptr) {
                (void)ds41::comm::ds41_ring_signal_ready_device(
                    dmr_sink.ring_ctrl, dmr_sink.op,
                    static_cast<uint64_t>(dmr_sink.M) * static_cast<uint64_t>(H),
                    static_cast<uint32_t>(sizeof(float)), dmr_sink.flags,
                    dmr_sink.ring_ds, /*skip_ctrl_fault_check=*/true);
            }
        }
        if constexpr (DMR_MODE != 0) {
            pdl_launch_dependents<USE_PDL>();
        }
    }
    if constexpr (DMR_MODE == 0) {
        pdl_launch_dependents<USE_PDL>();
    }
}

} // namespace detail

// ============================================================================
// 0. Standalone GPU 4-Bucket LPT Order Kernel (1 CTA x 128T, < 2 us!)
// ============================================================================
static __global__ void rt_moe_build_lpt_order_kernel(
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ d_num_active,
    int32_t* __restrict__ out_lpt_ei,
    int32_t* __restrict__ out_bucket_offs, // [5] (nullable)
    uint32_t* __restrict__ out_work_ctr    // [4] (nullable, zeroed)
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0 && out_work_ctr != nullptr) {
        out_work_ctr[0] = 0u;
        out_work_ctr[1] = 0u;
        out_work_ctr[2] = 0u;
        out_work_ctr[3] = 0u;
    }
    const int n_act = *d_num_active;
    if (n_act <= 0) {
        if (tid < 5 && out_bucket_offs != nullptr) out_bucket_offs[tid] = 0;
        return;
    }
    __shared__ int32_t  sm_offs[kLptMaxExperts + 1];
    __shared__ uint16_t sm_lpt[kLptMaxExperts];
    detail::build_lpt_order_smem_128t(expert_offs, n_act, sm_offs, sm_lpt, out_bucket_offs);
    for (int i = tid; i < n_act; i += 128) {
        out_lpt_ei[i] = static_cast<int32_t>(sm_lpt[i]);
    }
}

// ============================================================================
// 1. Standalone Persistent LPT Hybrid W1W3 Kernel (Usable with Wormhole W2!)
// ============================================================================
// TILE8 keeps the general order and picks the C1 tile per expert, for m_cnt <= 8.
template <bool W1_FULL16 = true, bool USE_PDL = false, int DMR_MODE = 0, bool C1 = false,
          bool TILE8 = false>
__global__ __launch_bounds__(128, W1_FULL16 ? 2 : 3)
void rt_moe_decode_w1w3_lpt_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ work_ctr,
    LptDirectMrSink dmr_sink = {}
) {
    static_assert(!TILE8 || (!C1 && !W1_FULL16));
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<USE_PDL>();

    const int n_act = *d_num_active;
    if (n_act <= 0) {
        pdl_launch_dependents<USE_PDL>();
        return;
    }

    __shared__ LptComputeUnionT<W1_FULL16, false> sm;
    __shared__ LptMetaSmemT<false>                meta;

    // Split launches pass the base of lpt_state as work_ctr (counter 0).
    begin_lpt_direct_mr<DMR_MODE>(meta, work_ctr, K, dmr_sink);
    build_tile_lpt_order<C1>(expert_offs, n_act, sm.sm_offs_init, meta.sm_lpt_ei);

    const int n_ntiles    = (N + 31) >> 5;
    const int total_tasks = n_act * n_ntiles;

    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (first_iter) {
                task = static_cast<int>(blockIdx.x);
                first_iter = 0;
            } else {
                if (tid == 0) meta.sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = meta.sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int lpt_idx = task / n_ntiles;
        const int nb      = task - lpt_idx * n_ntiles;
        if (nb * 32 >= N) { __syncthreads(); continue; }

        const int ei    = static_cast<int>(meta.sm_lpt_ei[lpt_idx]);
        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const int e = active_exp[ei];
        bool small = false;
        if constexpr (TILE8) {
            small = m_cnt <= 8;
            if (small)
                run_w1w3_tile_hybrid<W1_FULL16, false, true>(
                    sm, meta, x_fp8, x_scale, expert_rows, pair_rw,
                    p0, m_cnt, e, nb, K, N,
                    w1_ptrs, s1_ptrs, s1_offs, w3_ptrs, s3_ptrs, s3_offs,
                    act_fp8_out, act_sc_out, ef, el);
        }
        if (!small)
            run_w1w3_tile_hybrid<W1_FULL16, false, C1>(
                sm, meta, x_fp8, x_scale, expert_rows, pair_rw,
                p0, m_cnt, e, nb, K, N,
                w1_ptrs, s1_ptrs, s1_offs, w3_ptrs, s3_ptrs, s3_offs,
                act_fp8_out, act_sc_out, ef, el);
        __syncthreads();
    }
    pdl_launch_dependents<USE_PDL>();
}

// ============================================================================
// 2. Standalone Persistent LPT Hybrid W2 + Lock-Free Combine (3 CTAs/SM!)
// ============================================================================
template <int K_DIM, bool W2_M32 = false, bool USE_PDL = false>
__global__ __launch_bounds__(128, 3)
void rt_moe_decode_w2_lpt_lockfree_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const float* __restrict__ shared_out,
    float* __restrict__ pair_out,
    float* __restrict__ moe_out,
    uint32_t* __restrict__ tile_arrive,
    uint32_t* __restrict__ work_ctr,
    int N,
    uint32_t* __restrict__ shared_done_flag = nullptr,
    uint32_t* __restrict__ w2_arrive_ctr    = nullptr
) {
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<USE_PDL>();

    const int n_act = *d_num_active;
    if (n_act <= 0) {
        if (shared_done_flag != nullptr && w2_arrive_ctr != nullptr) {
            __syncthreads();
            if (tid == 0 && atomicAdd(w2_arrive_ctr, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
                uint32_t backoff = 16u;
                while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(backoff);
                    if (backoff < 256u) backoff <<= 1;
#endif
                }
                *w2_arrive_ctr = 0u;
                st_release_gpu_u32(shared_done_flag, 0u);
            }
        }
        pdl_launch_dependents<USE_PDL>();
        return;
    }

    __shared__ LptComputeUnionT<false, W2_M32, kLay<K_DIM>> sm;
    __shared__ LptMetaSmemT<W2_M32, kLay<K_DIM>>            meta;

    build_lpt_order_smem_128t(expert_offs, n_act, sm.sm_offs_init, meta.sm_lpt_ei);

    const int n_ntiles    = (N + 63) / 64;
    const int total_tasks = n_act * n_ntiles;
    const bool can_discard = ((reinterpret_cast<uintptr_t>(pair_out) & 127u) == 0u) && ((N & 63) == 0);
    bool shared_ready_seen = (shared_done_flag == nullptr);

    int first_iter = 1;
    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (first_iter) {
                task = static_cast<int>(blockIdx.x);
                first_iter = 0;
            } else {
                if (tid == 0) meta.sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
                __syncthreads();
                task = meta.sm_task;
            }
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int lpt_idx = task / n_ntiles;
        const int nt      = task - lpt_idx * n_ntiles;
        const int ei      = static_cast<int>(meta.sm_lpt_ei[lpt_idx]);
        const int p0      = expert_offs[ei];
        const int p1      = expert_offs[ei + 1];
        const int m_cnt   = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const int e = active_exp[ei];
        run_w2_tile_lockfree<K_DIM, false, W2_M32, false>(
            sm, meta, act_fp8, act_scale, expert_rows, pair_slot,
            p0, m_cnt, e, nt, n_ntiles, N,
            w2_ptrs, s2_ptrs, s2_offs,
            shared_out, pair_out, moe_out, tile_arrive,
            shared_done_flag, shared_ready_seen, can_discard, ef, el);
        __syncthreads();
    }

    if (shared_done_flag != nullptr && w2_arrive_ctr != nullptr) {
        __syncthreads();
        if (tid == 0 && atomicAdd(w2_arrive_ctr, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
            uint32_t backoff = 16u;
            while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                __nanosleep(backoff);
                if (backoff < 256u) backoff <<= 1;
#endif
            }
            *w2_arrive_ctr = 0u;
            st_release_gpu_u32(shared_done_flag, 0u);
        }
    }
    pdl_launch_dependents<USE_PDL>();
}

// Pass 30A. A normal stream edge from W1W3 publishes all routed activations
// and the Direct-MR credit result. The event join publishes shared_out.
// No producer queue, shared flag or programmatic launch dependency is needed.
// TILE8 as in rt_moe_decode_w1w3_lpt_kernel.
template<int K_DIM, bool W1_FULL16, bool W2_M32, bool INPLACE_TICKET, int DMR_MODE, bool C1 = false,
         bool TILE8 = false>
__global__ __launch_bounds__(128, W1_FULL16 ? 2 : 3)
void rt_moe_decode_w2_lpt_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const float* __restrict__ shared_out,
    float* __restrict__ pair_out,
    float* __restrict__ moe_out,
    uint32_t* __restrict__ tile_arrive,
    uint32_t* __restrict__ lpt_state, int H, LptDirectMrSink sink
) {
    static_assert(!TILE8 || (!C1 && !INPLACE_TICKET && !W1_FULL16));
    static_assert(DMR_MODE != 3 || !INPLACE_TICKET); // the ticket tile has no [4][M][1280] sink
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_act = *d_num_active;
    if (n_act <= 0) return;

    __shared__ LptComputeUnionT<W1_FULL16, W2_M32, kLay<K_DIM>> sm;
    __shared__ LptMetaSmemT<W2_M32, kLay<K_DIM>> meta;
    if constexpr (!INPLACE_TICKET) {
        build_tile_lpt_order<C1>(expert_offs, n_act, sm.sm_offs_init, meta.sm_lpt_ei);
    }

    float* tx = nullptr;
    uint32_t sidx = 0;
    uint64_t seq = 0;
    if constexpr (DMR_MODE != 0) {
        if (lpt_state[5] == 1u) {
            auto* ds = sink.ring_ds;
            if constexpr (DMR_MODE == 1) {
                seq = ds->gpu_seq_counter + 1ull;
                sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
            } else {
                seq = ds->active_seq;
                sidx = ds->active_slot_idx;
            }
            tx = reinterpret_cast<float*>(ds->tx_buf[sidx]);
        }
    }

    const int ntiles = (H + 63) / 64;
    const int w0_tiles = kLptTwoWaves<DMR_MODE> ? sink.w0_cols / 64 : 0;
    const bool discard = ((reinterpret_cast<uintptr_t>(pair_out) & 127u) == 0u) && ((H & 63) == 0);
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();
    bool shared_ready = true;
    while (true) {
        // Dynamic from the first claim. Each predecessor of a ticket holder
        // has already been claimed by a running CTA, even with partial residency.
        if (tid == 0) meta.sm_task = static_cast<int>(atomicAdd(lpt_state + 1, 1u));
        __syncthreads();
        const int task = meta.sm_task;
        if (task >= n_act * ntiles) break;
        const auto tile = lpt_w2_task(task, n_act, ntiles, w0_tiles);
        const int ei = INPLACE_TICKET ? tile.expert_index : meta.sm_lpt_ei[tile.expert_index];
        const int p0 = expert_offs[ei];
        const int count = expert_offs[ei + 1] - p0;
        const int e = active_exp[ei];
        const uint32_t expected = kLptTwoWaves<DMR_MODE> ? sink.M * tile.wave_tiles : 0;
        if constexpr (INPLACE_TICKET) {
            run_w2_tile_inplace_ticket<K_DIM, W1_FULL16, W2_M32, true, DMR_MODE>(
                sm, meta, act_fp8, act_scale, expert_rows, pair_slot,
                p0, count, e, tile.nt, ntiles, H, w2_ptrs, s2_ptrs, s2_offs,
                shared_out, moe_out, tile_arrive, nullptr, shared_ready, ef, el,
                tx, sink.M, sink.w0_cols, tile.wave, expected, sink.ring_ctrl, sink.wave_sync, sidx, seq);
        } else {
            bool small = false;
            if constexpr (TILE8) {
                small = count <= 8;
                if (small)
                    run_w2_tile_lockfree<K_DIM, W1_FULL16, W2_M32, true, DMR_MODE, true>(
                        sm, meta, act_fp8, act_scale, expert_rows, pair_slot,
                        p0, count, e, tile.nt, ntiles, H, w2_ptrs, s2_ptrs, s2_offs,
                        shared_out, pair_out, moe_out, tile_arrive, nullptr, shared_ready, discard, ef, el,
                        tx, sink.M, sink.w0_cols, tile.wave, expected, sink.ring_ctrl, sink.wave_sync, sidx, seq);
            }
            if (!small)
                run_w2_tile_lockfree<K_DIM, W1_FULL16, W2_M32, true, DMR_MODE, C1>(
                    sm, meta, act_fp8, act_scale, expert_rows, pair_slot,
                    p0, count, e, tile.nt, ntiles, H, w2_ptrs, s2_ptrs, s2_offs,
                    shared_out, pair_out, moe_out, tile_arrive, nullptr, shared_ready, discard, ef, el,
                    tx, sink.M, sink.w0_cols, tile.wave, expected, sink.ring_ctrl, sink.wave_sync, sidx, seq);
        }
        __syncthreads();
    }
    finish_lpt_grid<DMR_MODE, false, false>(meta, lpt_state, n_act, H, nullptr, sink);
}

// ============================================================================
// 2B. C1 Mid-K2 PDL + Per-Expert red.async.release.gpu W1/W3 & W2 Overlap
//     (`DS41_C1_MOE_PDL_REDASYNC=1`, M=1..8, H=5120, I=576 or 768, 3 CTAs/SM, STACK:0B)
//   - W1/W3 runs on `stream_` with `cudaLaunchAttributeProgrammaticEvent`,
//     fires `griddepcontrol.launch_dependents` once per CTA at `ks == 2`,
//     signals per-expert tile completion via `red.async.release.gpu.global.add.u32`,
//     and self-resets W1/W3-owned `lpt_state[0, 4, 6]` on its last arriving CTA.
//   - W2 runs on `s_w2_` waiting on BOTH `ev_shared_done_` (preserving Shared-W2
//     on `s_aux_`) AND `ev_w1w3_pdl_`, acquires `lpt_state[5]` under `DMR_MODE=1`,
//     pre-streams cold W2 weights BEFORE checking `ready_cnt[ei] == I / 32`, and
//     self-resets W2-owned `lpt_state[1, 3, 5]` + `ready_cnt[0..n_act-1]` on its
//     last arriving CTA. `stream_` waits on `ev_w2_done_` before next layer.
// ============================================================================
struct LptPdlRedAsyncCtx {
    cudaStream_t s_w2         = nullptr;
    cudaEvent_t  ev_csr_ready = nullptr;
    cudaEvent_t  ev_sh_done   = nullptr;
    cudaEvent_t  ev_w1w3_pdl  = nullptr;
    cudaEvent_t  ev_w2_done   = nullptr;
    bool*        fatal_out    = nullptr;
    constexpr bool valid() const noexcept {
        return s_w2 != nullptr && ev_csr_ready != nullptr && ev_sh_done != nullptr &&
               ev_w1w3_pdl != nullptr && ev_w2_done != nullptr;
    }
};

static __global__ void rt_lpt_poison_direct_mr_kernel(
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (ds != nullptr) ds->fault_cached = 1u;
        __threadfence_system();
        if (ctrl != nullptr) {
            atomicCAS_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                             0u,
                             ds41::comm::kRingStatusInvalidBounds);
        }
    }
}

// GENERAL (bit 8 of DS41_DECODE_M32_FAST for 9..32 rows, of DS41_DECODE_M64_FAST for 33..64): up to
// 384 experts in the general LPT order, and the M16/M32 tiles of the split kernels instead of the
// C1 ones. The protocol is the same.
template <int DMR_MODE, bool GENERAL = false, bool FAST_M8 = false>
__global__ __launch_bounds__(128, 3)
void rt_moe_decode_w1w3_lpt_redasync_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int K, int N,
    const int32_t* __restrict__ d_num_active,
    uint32_t* __restrict__ lpt_state,
    LptDirectMrSink dmr_sink = {}
) {
    static_assert(DMR_MODE >= 0 && DMR_MODE <= 3);
    static_assert(GENERAL || !FAST_M8);
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<true>();

    __shared__ LptComputeUnionT<false, false> sm;
    __shared__ LptMetaSmemT<false>            meta;

    begin_lpt_direct_mr<DMR_MODE>(meta, lpt_state, K, dmr_sink);

    const int raw_n_act = *d_num_active;
    const int n_act_clamped = (raw_n_act <= 0) ? 0 : min(raw_n_act, kLptRedAsyncExperts<GENERAL>);
    const int live_act = (n_act_clamped > 0)
        ? build_redasync_lpt_order<GENERAL>(expert_offs, n_act_clamped, sm.sm_offs_init, meta)
        : 0;

    uint32_t* const work_ctr  = lpt_state + 0;
    uint32_t* const w1_arrive = lpt_state + 6;
    uint32_t* const ready_cnt = lpt_state + kLptStateOffDone;

    const int n_ntiles    = (N + 31) >> 5;
    const int total_tasks = live_act * n_ntiles;

    bool pdl_fired = false;
    int first_iter = 1;
    while (total_tasks > 0) {
        int task;
        if (first_iter) {
            task = static_cast<int>(blockIdx.x);
            first_iter = 0;
        } else {
            if (tid == 0) {
                meta.sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(work_ctr, 1u));
            }
            __syncthreads();
            task = meta.sm_task;
        }
        if (task >= total_tasks) break;

        const int lpt_idx = task / n_ntiles;
        const int nb      = task - lpt_idx * n_ntiles;
        if (nb * 32 >= N) { __syncthreads(); continue; }

        const int ei    = static_cast<int>(meta.sm_lpt_ei[lpt_idx]);
        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { __syncthreads(); continue; }

        const int e = active_exp[ei];
        run_w1w3_tile_hybrid<false, false, !GENERAL, 2, FAST_M8>(
            sm, meta, x_fp8, x_scale, expert_rows, pair_rw,
            p0, m_cnt, e, nb, K, N,
            w1_ptrs, s1_ptrs, s1_offs, w3_ptrs, s3_ptrs, s3_offs,
            act_fp8_out, act_sc_out, ef, el, &pdl_fired);
        __syncthreads();
        if (tid == 0) {
            red_async_release_gpu_add_u32(ready_cnt + ei, 1u);
        }
    }

    if (!pdl_fired) {
        pdl_launch_dependents<true>();
    }
    __syncthreads();
    if (tid == 0) {
        if (atomic_add_acq_rel_gpu_u32(w1_arrive, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
            lpt_state[0] = 0u;
            if constexpr (DMR_MODE != 0) {
                lpt_state[4] = 0u;
            }
            lpt_state[6] = 0u;
        }
    }
}

template <int DMR_MODE, bool GENERAL = false, bool W2_M32 = false, int K_DIM = 576, bool FAST_M8 = false>
__global__ __launch_bounds__(128, 3)
void rt_moe_decode_w2_lpt_redasync_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const float* __restrict__ shared_out,
    float* __restrict__ pair_out,
    float* __restrict__ moe_out,
    uint32_t* __restrict__ tile_arrive,
    uint32_t* __restrict__ lpt_state,
    int H,
    LptDirectMrSink sink,
    uint32_t max_wait_spins = 200000000u
) {
    static_assert(DMR_MODE >= 0 && DMR_MODE <= 3);
    static_assert(GENERAL || !W2_M32);
    static_assert(GENERAL || !FAST_M8);
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ LptComputeUnionT<false, W2_M32, kLay<K_DIM>> sm;
    __shared__ LptMetaSmemT<W2_M32, kLay<K_DIM>>            meta;

    const int raw_n_act = *d_num_active;
    const int n_act_clamped = (raw_n_act <= 0) ? 0 : min(raw_n_act, kLptRedAsyncExperts<GENERAL>);
    const int live_act = (n_act_clamped > 0)
        ? build_redasync_lpt_order<GENERAL>(expert_offs, n_act_clamped, sm.sm_offs_init, meta)
        : 0;

    uint32_t* const w2_ctr        = lpt_state + 1;
    uint32_t* const w2_arrive     = lpt_state + 3;
    uint32_t* const w2_fault_flag = lpt_state + 7;
    uint32_t* const ready_cnt     = lpt_state + kLptStateOffDone;
    uint32_t* const dmr_fc_ptr    = (DMR_MODE != 0 && sink.ring_ds != nullptr)
        ? reinterpret_cast<uint32_t*>(&sink.ring_ds->fault_cached) : nullptr;

    float* tx = nullptr;
    uint64_t seq  = 0ull;
    uint32_t sidx = 0u;
    bool cta_faulted = false;
    if constexpr (DMR_MODE != 0) {
        if (tid == 0) {
            uint32_t st = ld_acquire_gpu_u32(lpt_state + 5);
            if (ld_acquire_gpu_u32(w2_fault_flag) != 0u) {
                st = 2u;
            } else if (st == 0u) {
                uint32_t backoff = 16u;
                uint32_t spins = 0u;
                while (st == 0u) {
                    ++spins;
                    if ((spins & 1023u) == 0u) {
                        if (ld_acquire_gpu_u32(w2_fault_flag) != 0u ||
                            (sink.ring_ctrl != nullptr &&
                             ds41::comm::ds41_ring_load_fault_device(sink.ring_ctrl) != 0u)) {
                            st = 2u;
                            break;
                        }
                    }
                    if (spins >= max_wait_spins) {
                        st = 2u;
                        if (sink.ring_ctrl != nullptr) {
                            __threadfence_system();
                            atomicCAS_system(reinterpret_cast<unsigned int*>(&sink.ring_ctrl->fault),
                                             0u,
                                             static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                        }
                        break;
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(backoff);
                    if (backoff < 256u) backoff <<= 1;
#endif
                    st = ld_acquire_gpu_u32(lpt_state + 5);
                }
            }
            if (st != 1u) {
                atomicOr(w2_fault_flag, 1u);
                if (dmr_fc_ptr != nullptr) atomicOr(dmr_fc_ptr, 1u);
            }
            meta.sm_dmr_status = static_cast<int>(st);
        }
        __syncthreads();
        if (meta.sm_dmr_status == 1 && sink.ring_ds != nullptr) {
            if constexpr (kLptTwoWaves<DMR_MODE>) {
                // W1/W3 armed the slot. lpt_state[5] == 1 was released after these two fields.
                seq  = sink.ring_ds->active_seq;
                sidx = sink.ring_ds->active_slot_idx;
            } else {
                seq  = sink.ring_ds->gpu_seq_counter + 1ull;
                sidx = ds41::comm::ring_slot_index(seq, sink.ring_ds->initial_seq);
            }
            tx = reinterpret_cast<float*>(sink.ring_ds->tx_buf[sidx]);
        } else {
            cta_faulted = true;
        }
    } else {
        if (tid == 0) {
            meta.sm_dmr_status = (ld_acquire_gpu_u32(w2_fault_flag) != 0u) ? 2 : 1;
        }
        __syncthreads();
        if (meta.sm_dmr_status != 1) {
            cta_faulted = true;
        }
    }

    const int ntiles    = (H + 63) / 64;
    const int tot_tasks = live_act * ntiles;
    if (live_act <= 0) {
        if (tid == 0) {
            atomicOr(w2_fault_flag, 1u);
            if (dmr_fc_ptr != nullptr) atomicOr(dmr_fc_ptr, 1u);
        }
        __syncthreads();
        cta_faulted = true;
    }
    const bool discard  = ((reinterpret_cast<uintptr_t>(pair_out) & 127u) == 0u) && ((H & 63) == 0);
    const uint64_t ef   = evict_first_pol();
    const uint64_t el   = evict_last_pol();
    // Stripe: all experts' tiles of the first columns come before any tile of the tail.
    const int w0_tiles  = kLptTwoWaves<DMR_MODE> ? sink.w0_cols / 64 : 0;
    bool shared_ready   = true;
    int last_ready_ei   = -1;

    int first_iter = 1;
    while (!cta_faulted && tot_tasks > 0) {
        int task;
        if (first_iter) {
            task = static_cast<int>(blockIdx.x);
            first_iter = 0;
        } else {
            if (tid == 0) {
                meta.sm_task = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(w2_ctr, 1u));
            }
            __syncthreads();
            task = meta.sm_task;
        }
        if (task >= tot_tasks) break;

        LptW2Task tile{task / ntiles, 0, 0, 0};
        if constexpr (kLptTwoWaves<DMR_MODE>) {
            tile = lpt_w2_task(task, live_act, ntiles, w0_tiles);
        } else {
            tile.nt = task - tile.expert_index * ntiles;
        }
        const int nt      = tile.nt;
        const int ei      = static_cast<int>(meta.sm_lpt_ei[tile.expert_index]);
        const int p0      = expert_offs[ei];
        const int count   = expert_offs[ei + 1] - p0;
        if (count <= 0) { __syncthreads(); continue; }

        const int e = active_exp[ei];
        run_w2_tile_lockfree<K_DIM, false, W2_M32, true, DMR_MODE, !GENERAL, true, FAST_M8>(
            sm, meta, act_fp8, act_scale, expert_rows, pair_slot,
            p0, count, e, nt, ntiles, H, w2_ptrs, s2_ptrs, s2_offs,
            shared_out, pair_out, moe_out, tile_arrive, nullptr, shared_ready, discard, ef, el,
            tx, sink.M, kLptTwoWaves<DMR_MODE> ? sink.w0_cols : 0, tile.wave,
            kLptTwoWaves<DMR_MODE> ? static_cast<uint32_t>(sink.M * tile.wave_tiles) : 0u,
            sink.ring_ctrl, kLptTwoWaves<DMR_MODE> ? sink.wave_sync : nullptr, sidx, seq,
            ready_cnt, ei, &last_ready_ei, w2_fault_flag, dmr_fc_ptr, max_wait_spins, &cta_faulted);
        __syncthreads();
    }

    // PTX §9.7.13.13 / CUDA §4.6.5: every programmatic dependent grid must execute
    // griddepcontrol.wait before completion (deferred after all useful W2 tiles).
    pdl_wait<true>();

    if constexpr (DMR_MODE == 1) {
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        meta.sm_task = (atomic_add_acq_rel_gpu_u32(w2_arrive, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) ? 1 : 0;
    }
    __syncthreads();
    if (meta.sm_task != 0) {
        if (tid == 0) {
            bool gf = (ld_acquire_gpu_u32(w2_fault_flag) != 0u);
            if constexpr (DMR_MODE != 0) {
                if (!gf && sink.ring_ctrl != nullptr &&
                    ds41::comm::ds41_ring_load_fault_device(sink.ring_ctrl) != 0u) {
                    gf = true;
                    atomicOr(w2_fault_flag, 1u);
                }
            }
            meta.sm_comb_cnt = gf ? 1 : 0;
        }
        __syncthreads();
        const bool grid_faulted = (meta.sm_comb_cnt != 0);
        for (int i = tid; i < n_act_clamped; i += 128) {
            ready_cnt[i] = 0u;
        }
        if (grid_faulted && tile_arrive != nullptr) {
            // Clear any partial tile_arrive tickets accumulated before a late-expert
            // timeout so subsequent non-PDL W2 dispatches reusing d_moe_ticket_
            // cannot observe stale arrival counts and trigger premature combine.
            const int m_rows = (sink.M > 0) ? sink.M : 1;
            const size_t n_tickets = static_cast<size_t>(m_rows) * static_cast<size_t>(ntiles);
            for (size_t idx = static_cast<size_t>(tid); idx < n_tickets; idx += 128u) {
                tile_arrive[idx] = 0u;
            }
        }
        if constexpr (DMR_MODE == 0) {
            // Propagate non-Direct-MR W2 faults into moe_out as canonical quiet NaN
            // (detected by numerical quarantine) and keep lpt_state[7] sticky so
            // subsequent graph replays abort immediately without touching partial tiles.
            if (grid_faulted && moe_out != nullptr) {
                const int m_rows = (sink.M > 0) ? sink.M : 1;
                const size_t n_el = static_cast<size_t>(m_rows) * static_cast<size_t>(H);
                const float qnan = __int_as_float(0x7FC00000);
                for (size_t idx = static_cast<size_t>(tid); idx < n_el; idx += 128u) {
                    moe_out[idx] = qnan;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            lpt_state[1] = 0u;
            lpt_state[3] = 0u;
            // Keep lpt_state[7] sticky when faulted so subsequent replays abort fail-closed.
            if (!grid_faulted) {
                lpt_state[7] = 0u;
            }
            if constexpr (DMR_MODE != 0) {
                lpt_state[5] = 0u;
            }
            if constexpr (kLptTwoWaves<DMR_MODE>) {
                // Complete waves reset their own count. Drop what a faulted grid left behind.
                if (grid_faulted && sink.wave_sync != nullptr) {
                    sink.wave_sync->lpt_wh_wave_done[0] = 0u;
                    sink.wave_sync->lpt_wh_wave_done[1] = 0u;
                }
            }
        }
        if (grid_faulted) {
            __threadfence();
        }
        if constexpr (DMR_MODE != 0) {
            __syncthreads();
            if (tid == 0 && sink.ring_ctrl != nullptr && sink.ring_ds != nullptr) {
                if (!grid_faulted && live_act > 0 && meta.sm_dmr_status == 1) {
                    // Two waves: the CTA that finished the last tile of each one has rung for it.
                    if constexpr (DMR_MODE == 1) {
                        (void)ds41::comm::ds41_ring_signal_ready_device(
                            sink.ring_ctrl, sink.op,
                            static_cast<uint64_t>(sink.M) * static_cast<uint64_t>(H),
                            static_cast<uint32_t>(sizeof(float)), sink.flags,
                            sink.ring_ds, /*skip_ctrl_fault_check=*/true);
                    }
                } else {
                    atomicOr(dmr_fc_ptr, 1u);
                    if (live_act <= 0) {
                        __threadfence_system();
                        atomicCAS_system(reinterpret_cast<unsigned int*>(&sink.ring_ctrl->fault),
                                         0u,
                                         ds41::comm::kRingStatusInvalidBounds);
                    } else if (ds41::comm::ds41_ring_load_fault_device(sink.ring_ctrl) == 0u) {
                        __threadfence_system();
                        atomicCAS_system(reinterpret_cast<unsigned int*>(&sink.ring_ctrl->fault),
                                         0u,
                                         ds41::comm::kRingStatusTimeout);
                    }
                }
            }
        }
    }
}

namespace detail {
// One bit per device. Widths 768, 1152 and 2304 are prepared independently of 576.
inline int redasync_mask_slot(int I_rank) noexcept {
    if (I_rank == ds41::moe_w2::kTp3InterPerRank) return 1;
    if (I_rank == ds41::moe_w2::kTp2InterPerRank) return 2;
    if (I_rank == ds41::moe_w2::kTp1InterPerRank) return 3;
    return 0;
}
inline std::atomic<uint64_t>& c1_pdl_redasync_prepared_mask(int I_rank) noexcept {
    static std::atomic<uint64_t> mask[4]{};
    return mask[redasync_mask_slot(I_rank)];
}
inline bool c1_pdl_redasync_is_prepared(int dev, int I_rank) noexcept {
    if (dev < 0 || dev >= 64) return false;
    return (c1_pdl_redasync_prepared_mask(I_rank).load(std::memory_order_acquire) & (1ull << dev)) != 0ull;
}
inline std::atomic<uint64_t>& m32_redasync_prepared_mask(int I_rank) noexcept {
    static std::atomic<uint64_t> mask[4]{};
    return mask[redasync_mask_slot(I_rank)];
}
inline bool m32_redasync_is_prepared(int dev, int I_rank) noexcept {
    if (dev < 0 || dev >= 64) return false;
    return (m32_redasync_prepared_mask(I_rank).load(std::memory_order_acquire) & (1ull << dev)) != 0ull;
}
// Carveout for one RedAsync kernel. Fewer than three CTAs per SM would leave W1/W3 CTAs
// waiting for a slot, and W2 is not allowed to start before all of them have run.
template<class Kernel>
inline cudaError_t prepare_redasync_kernel(Kernel fn) {
    cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) return err;
    int ctas = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, 128, 0);
    if (err != cudaSuccess) return err;
    return ctas < 3 ? cudaErrorInvalidConfiguration : cudaSuccess;
}
inline std::atomic<uint64_t>& mesh3_redasync_prepared_mask() noexcept {
    static std::atomic<uint64_t> mask{0};
    return mask;
}
inline bool mesh3_redasync_is_prepared(int dev) noexcept {
    if (dev < 0 || dev >= 64) return false;
    return (mesh3_redasync_prepared_mask().load(std::memory_order_acquire) & (1ull << dev)) != 0ull;
}
inline std::atomic<uint64_t>& m32_redasync_fast_m8_w1w3_prepared_mask(int I_rank) noexcept {
    static std::atomic<uint64_t> mask[2]{};
    return mask[I_rank == ds41::moe_w2::kTp3InterPerRank ? 1 : 0];
}
inline std::atomic<uint64_t>& m32_redasync_fast_m8_w2_prepared_mask(int I_rank) noexcept {
    static std::atomic<uint64_t> mask[2]{};
    return mask[I_rank == ds41::moe_w2::kTp3InterPerRank ? 1 : 0];
}
inline bool m32_redasync_fast_m8_is_prepared(int dev, int I_rank, unsigned fast_m8_mask) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const uint64_t bit = 1ull << dev;
    if ((fast_m8_mask & m32_fast::kFastM8W1W3) != 0u &&
        (m32_redasync_fast_m8_w1w3_prepared_mask(I_rank).load(std::memory_order_acquire) & bit) == 0ull) {
        return false;
    }
    if ((fast_m8_mask & m32_fast::kFastM8W2) != 0u &&
        (m32_redasync_fast_m8_w2_prepared_mask(I_rank).load(std::memory_order_acquire) & bit) == 0ull) {
        return false;
    }
    return true;
}
inline std::atomic<uint64_t>& mesh3_redasync_fast_m8_w1w3_prepared_mask() noexcept {
    static std::atomic<uint64_t> mask{0};
    return mask;
}
inline std::atomic<uint64_t>& mesh3_redasync_fast_m8_w2_prepared_mask() noexcept {
    static std::atomic<uint64_t> mask{0};
    return mask;
}
inline bool mesh3_redasync_fast_m8_is_prepared(int dev, unsigned fast_m8_mask) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const uint64_t bit = 1ull << dev;
    if ((fast_m8_mask & m32_fast::kFastM8W1W3) != 0u &&
        (mesh3_redasync_fast_m8_w1w3_prepared_mask().load(std::memory_order_acquire) & bit) == 0ull) {
        return false;
    }
    if ((fast_m8_mask & m32_fast::kFastM8W2) != 0u &&
        (mesh3_redasync_fast_m8_w2_prepared_mask().load(std::memory_order_acquire) & bit) == 0ull) {
        return false;
    }
    return true;
}
} // namespace detail

// `I_rank`: the expert width whose W2 kernels run. At 768 this prepares no two-wave sink: only
// DS41_TP3_MOE_2WAVE_AR has one, for 17..64 rows (prepare_mesh3_redasync_kernels).
inline cudaError_t prepare_c1_pdl_redasync_kernels(bool stripe = ds41::wormhole::c1_rdma_stripe_env(),
                                                   int I_rank = kMoeInterPerRank) {
    if (!c1::supports_width(I_rank) &&
        I_rank != ds41::moe_w2::kTp2InterPerRank &&
        I_rank != ds41::moe_w2::kTp1InterPerRank) return cudaErrorInvalidValue;
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    auto cfg = [](auto fn) { return detail::prepare_redasync_kernel(fn); };
    e = cfg(rt_moe_decode_w1w3_lpt_redasync_kernel<0>);
    if (e != cudaSuccess) return e;
    e = cfg(rt_moe_decode_w1w3_lpt_redasync_kernel<1>);
    if (e != cudaSuccess) return e;
    if (I_rank == ds41::moe_w2::kTp3InterPerRank) {
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, 768>);
        if (e != cudaSuccess) return e;
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, 768>);
        if (e != cudaSuccess) return e;
    } else if (I_rank == ds41::moe_w2::kTp2InterPerRank) {
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, 1152>);
        if (e != cudaSuccess) return e;
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, 1152>);
        if (e != cudaSuccess) return e;
    } else if (I_rank == ds41::moe_w2::kTp1InterPerRank) {
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<0, false, false, 2304>);
        if (e != cudaSuccess) return e;
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<1, false, false, 2304>);
        if (e != cudaSuccess) return e;
    } else {
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<0>);
        if (e != cudaSuccess) return e;
        e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<1>);
        if (e != cudaSuccess) return e;
        if (stripe) {
            e = cfg(rt_moe_decode_w1w3_lpt_redasync_kernel<2>);
            if (e != cudaSuccess) return e;
            e = cfg(rt_moe_decode_w2_lpt_redasync_kernel<2>);
            if (e != cudaSuccess) return e;
        }
    }
    if (dev >= 0 && dev < 64) {
        detail::c1_pdl_redasync_prepared_mask(I_rank).fetch_or(1ull << dev, std::memory_order_release);
    }
    return cudaSuccess;
}

// The 9..64-row pair, every sink of the width. Call it before a graph capture, like the one above.
inline cudaError_t prepare_m32_redasync_kernels(int I_rank = kMoeInterPerRank) {
    if (!c1::supports_width(I_rank) &&
        I_rank != ds41::moe_w2::kTp2InterPerRank &&
        I_rank != ds41::moe_w2::kTp1InterPerRank) return cudaErrorInvalidValue;
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    auto prepare = [&](auto fn) { if (e == cudaSuccess) e = detail::prepare_redasync_kernel(fn); };
    auto sink = [&](auto dmr) {
        constexpr int DMR = decltype(dmr)::value;
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<DMR, true>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<DMR, true, false>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<DMR, true, true>);
    };
    if (I_rank == ds41::moe_w2::kTp3InterPerRank) {
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<0, true>);
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<1, true>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, false, 768>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, false, 768>);
    } else if (I_rank == ds41::moe_w2::kTp2InterPerRank) {
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<0, true>);
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<1, true>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, false, 1152>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, true,  1152>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, false, 1152>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, true,  1152>);
    } else if (I_rank == ds41::moe_w2::kTp1InterPerRank) {
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<0, true>);
        prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<1, true>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, false, 2304>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, true,  2304>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, false, 2304>);
        prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, true,  2304>);
    } else {
        sink(std::integral_constant<int, 0>{});
        sink(std::integral_constant<int, 1>{});
        sink(std::integral_constant<int, 2>{});
    }
    if (e == cudaSuccess && dev >= 0 && dev < 64) {
        detail::m32_redasync_prepared_mask(I_rank).fetch_or(1ull << dev, std::memory_order_release);
    }
    return e;
}

// The pair of DS41_TP3_MOE_2WAVE_AR. Apart from the others, so that nothing changes while the switch is off.
inline cudaError_t prepare_mesh3_redasync_kernels() {
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e == cudaSuccess) e = detail::prepare_redasync_kernel(rt_moe_decode_w1w3_lpt_redasync_kernel<3, true>);
    if (e == cudaSuccess) e = detail::prepare_redasync_kernel(rt_moe_decode_w2_lpt_redasync_kernel<3, true, false, 768>);
    if (e == cudaSuccess && dev >= 0 && dev < 64) {
        detail::mesh3_redasync_prepared_mask().fetch_or(1ull << dev, std::memory_order_release);
    }
    return e;
}

// Opt-in FAST_M8 variants of the 9..64-row RedAsync kernels (`DS41_MOE_REDASYNC_FAST_M8`).
inline cudaError_t prepare_m32_redasync_fast_m8_kernels(int I_rank = kMoeInterPerRank,
                                                        unsigned fast_m8_mask = m32_fast::kFastM8All) {
    fast_m8_mask &= m32_fast::kFastM8All;
    if (fast_m8_mask == 0u) return cudaSuccess;
    if (!c1::supports_width(I_rank)) return cudaErrorInvalidValue;
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    const bool do_w1 = (fast_m8_mask & m32_fast::kFastM8W1W3) != 0u;
    const bool do_w2 = (fast_m8_mask & m32_fast::kFastM8W2) != 0u;
    auto prepare = [&](auto fn) { if (e == cudaSuccess) e = detail::prepare_redasync_kernel(fn); };
    auto sink = [&](auto dmr) {
        constexpr int DMR = decltype(dmr)::value;
        if (do_w1) prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<DMR, true, true>);
        if (do_w2) {
            prepare(rt_moe_decode_w2_lpt_redasync_kernel<DMR, true, false, 576, true>);
            prepare(rt_moe_decode_w2_lpt_redasync_kernel<DMR, true, true,  576, true>);
        }
    };
    if (I_rank == ds41::moe_w2::kTp3InterPerRank) {
        if (do_w1) {
            prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<0, true, true>);
            prepare(rt_moe_decode_w1w3_lpt_redasync_kernel<1, true, true>);
        }
        if (do_w2) {
            prepare(rt_moe_decode_w2_lpt_redasync_kernel<0, true, false, 768, true>);
            prepare(rt_moe_decode_w2_lpt_redasync_kernel<1, true, false, 768, true>);
        }
    } else {
        sink(std::integral_constant<int, 0>{});
        sink(std::integral_constant<int, 1>{});
        sink(std::integral_constant<int, 2>{});
    }
    if (e == cudaSuccess && dev >= 0 && dev < 64) {
        if (do_w1) detail::m32_redasync_fast_m8_w1w3_prepared_mask(I_rank).fetch_or(1ull << dev, std::memory_order_release);
        if (do_w2) detail::m32_redasync_fast_m8_w2_prepared_mask(I_rank).fetch_or(1ull << dev, std::memory_order_release);
    }
    return e;
}

inline cudaError_t prepare_mesh3_redasync_fast_m8_kernels(unsigned fast_m8_mask = m32_fast::kFastM8All) {
    fast_m8_mask &= m32_fast::kFastM8All;
    if (fast_m8_mask == 0u) return cudaSuccess;
    int dev = -1;
    cudaError_t e = cudaGetDevice(&dev);
    const bool do_w1 = (fast_m8_mask & m32_fast::kFastM8W1W3) != 0u;
    const bool do_w2 = (fast_m8_mask & m32_fast::kFastM8W2) != 0u;
    if (e == cudaSuccess && do_w1) e = detail::prepare_redasync_kernel(rt_moe_decode_w1w3_lpt_redasync_kernel<3, true, true>);
    if (e == cudaSuccess && do_w2) e = detail::prepare_redasync_kernel(rt_moe_decode_w2_lpt_redasync_kernel<3, true, false, 768, true>);
    if (e == cudaSuccess && dev >= 0 && dev < 64) {
        if (do_w1) detail::mesh3_redasync_fast_m8_w1w3_prepared_mask().fetch_or(1ull << dev, std::memory_order_release);
        if (do_w2) detail::mesh3_redasync_fast_m8_w2_prepared_mask().fetch_or(1ull << dev, std::memory_order_release);
    }
    return e;
}

// ============================================================================
// 3. SINGLE PERSISTENT LPT-SORTED WORK-STEALING HYBRID MoE DECODE KERNEL
//    (ONE Launch for BOTH W1W3 + W2 + Canonical Combine!)
//    - INPLACE_TICKET = false (M <= 26): Lock-free LPT W2 -> pair_out + 6th-arriver
//      combine + discard.global.L2 (3 CTAs/SM, 0 spin-waits!)
//    - INPLACE_TICKET = true  (M >= 27): LPT W1W3 -> zero-pair_out in-place
//      canonical ticket W2 (`M_TILE=32`, 0 B pair_out L2 footprint!)
// ============================================================================
template <int K_DIM, bool W1_FULL16 = false, bool W2_M32 = false, bool USE_PDL = false,
          bool INPLACE_TICKET = false, int DMR_MODE = 0, bool C1_W1W3 = false, bool C1_W2 = false>
__global__ __launch_bounds__(128, W1_FULL16 ? 2 : 3)
void rt_moe_decode_lpt_fused_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ expert_rows,
    const float* __restrict__ pair_rw,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ d_num_active,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    W2Rows s2_offs,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_sc,
    const float* __restrict__ shared_out,
    float* __restrict__ pair_out,
    float* __restrict__ moe_out,
    uint32_t* __restrict__ tile_arrive,
    uint32_t* __restrict__ lpt_state,       // [kLptStateU32Count], zero-init, self-resetting!
    int H, int I_rank,
    uint32_t* __restrict__ shared_done_flag = nullptr,
    int early_w2_k_ready = 0,               // >= K_ready completed experts enables non-blocking early W2 steal
    int early_w2_steal_ctas = 0,            // bounded # of CTAs allowed to steal ready W2 tiles (0 => disabled)
    LptDirectMrSink dmr_sink = {}           // Pass 17D-A/B: Direct-MR 1-Wave / 2-Wave Wormhole sink
) {
    using namespace detail;
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

    pdl_wait<USE_PDL>();

    const int n_act = *d_num_active;
    if (n_act <= 0) {
        if (shared_done_flag != nullptr) {
            __syncthreads();
            if (tid == 0 && atomicAdd(lpt_state + 3, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
                uint32_t backoff = 16u;
                while (ld_acquire_gpu_u32(shared_done_flag) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(backoff);
                    if (backoff < 256u) backoff <<= 1;
#endif
                }
                lpt_state[3] = 0u;
                st_release_gpu_u32(shared_done_flag, 0u);
            }
        }
        pdl_launch_dependents<USE_PDL>();
        return;
    }

    __shared__ LptComputeUnionT<W1_FULL16, W2_M32> sm;
    __shared__ LptMetaSmemT<W2_M32>                meta;

    begin_lpt_direct_mr<DMR_MODE>(meta, lpt_state, H, dmr_sink);

    build_tile_lpt_order<C1_W1W3 || C1_W2>(expert_offs, n_act, sm.sm_offs_init, meta.sm_lpt_ei);

    uint32_t* const w1w3_ctr      = lpt_state + 0;
    uint32_t* const w2_ctr        = lpt_state + 1;
    uint32_t* const ready_tail    = lpt_state + 2;
    uint32_t* const exp_w1w3_done = lpt_state + kLptStateOffDone;
    uint32_t* const ready_exp     = lpt_state + kLptStateOffReady;

    const int n_w1w3_tiles     = (I_rank + 31) >> 5;
    const int total_w1w3_tasks = n_act * n_w1w3_tiles;
    const int n_w2_tiles       = (H + 63) / 64;
    const int total_w2_tasks   = n_act * n_w2_tiles;

    // ------------------------------------------------------------------------
    // Unified Persistent Work-Stealing W1W3 + Non-Blocking Early W2
    //   - Claim every W1W3 tile dynamically. No pending CTA can own a producer
    //     needed by resident CTAs waiting on ready_exp.
    //   - Once >= eff_k_ready experts have published `ready_exp` (and shared_w2 is ready),
    //     up to `early_w2_steal_ctas` CTAs try a non-blocking CAS claim on `w2_ctr` for an
    //     already-ready expert, falling back immediately to W1W3 if none ready (NEVER
    //     spin-blocking!). Overlaps W1W3 tail + W2 DRAM reads & improves act_fp8 L2 hit!
    //   - Once W1W3 exhausts, all CTAs seamlessly drain remaining W2 tasks (ZERO barrier!).
    // ------------------------------------------------------------------------
    const bool can_steal_early_w2 =
        (early_w2_steal_ctas > 0) && (early_w2_k_ready > 0) &&
        (static_cast<int>(blockIdx.x) >= static_cast<int>(gridDim.x) - early_w2_steal_ctas);
    const uint32_t eff_k_ready =
        (early_w2_k_ready > 0) ? static_cast<uint32_t>(min(early_w2_k_ready, n_act)) : 0u;
    const bool can_discard = ((reinterpret_cast<uintptr_t>(pair_out) & 127u) == 0u) && ((H & 63) == 0);
    bool shared_ready_seen = (shared_done_flag == nullptr);
    bool w1w3_exhausted    = false;
    bool first_w1          = true;

    // Pass 17D-A/B: Direct-MR / Wave-Major 2-Wave Wormhole state (resolved lazily on first W2 task so W1W3 never stalls!)
    float*   tx_out_ptr    = nullptr;
    uint32_t active_sidx   = 0u;
    uint64_t active_seq    = 0ull;
    bool     dmr_resolved  = (DMR_MODE == 0);
    const int w0_ntiles    = (DMR_MODE == 2) ? (dmr_sink.w0_cols >> 6) : 0;

    while (true) {
        if (tid == 0) {
            int kind   = 0;
            int task   = 0;
            int ei_val = 0;

            if (!w1w3_exhausted) {
                if (!first_w1 && can_steal_early_w2 && ld_acquire_gpu_u32(ready_tail) >= eff_k_ready) {
                    const bool sh_ok = shared_ready_seen || (ld_acquire_gpu_u32(shared_done_flag) != 0u);
                    if (sh_ok) {
                        uint32_t cur = ld_acquire_gpu_u32(w2_ctr);
                        #pragma unroll
                        for (int tries = 0; tries < 4; ++tries) {
                            if (cur >= static_cast<uint32_t>(total_w2_tasks)) break;
                            const int slot = lpt_w2_task(static_cast<int>(cur), n_act,
                                                         n_w2_tiles, w0_ntiles).expert_index;
                            uint32_t enc;
                            if constexpr (INPLACE_TICKET) {
                                enc = (ld_acquire_gpu_u32(ready_exp + slot) != 0u) ? (slot + 1u) : 0u;
                            } else {
                                enc = ld_acquire_gpu_u32(ready_exp + slot);
                            }
                            if (enc == 0u) break;
                            const uint32_t prev = atomicCAS(w2_ctr, cur, cur + 1u);
                            if (prev == cur) {
                                kind   = 2;
                                task   = static_cast<int>(cur);
                                ei_val = static_cast<int>(enc - 1u);
                                break;
                            }
                            cur = prev;
                        }
                    }
                }
                if (kind == 0) {
                    task = static_cast<int>(atomicAdd(w1w3_ctr, 1u));
                    if (task < total_w1w3_tasks) {
                        kind = 1;
                    }
                }
            }

            if (kind == 0) {
                task = static_cast<int>(atomicAdd(w2_ctr, 1u));
                if (task < total_w2_tasks) {
                    kind = 3;
                }
            }

            meta.sm_task      = task;
            meta.sm_task_kind = kind;
            meta.sm_task_ei   = ei_val;
        }
        __syncthreads();

        const int kind = meta.sm_task_kind;
        const int task = meta.sm_task;
        first_w1 = false;
        if (kind == 0) break;

        if (kind == 1) {
            const int lpt_idx = task / n_w1w3_tiles;
            const int nb      = task - lpt_idx * n_w1w3_tiles;
            const int ei      = static_cast<int>(meta.sm_lpt_ei[lpt_idx]);
            const int p0      = expert_offs[ei];
            const int p1      = expert_offs[ei + 1];
            const int m_cnt   = p1 - p0;

            if (m_cnt > 0 && nb * 32 < I_rank) {
                const int e = active_exp[ei];
                run_w1w3_tile_hybrid<W1_FULL16, W2_M32, C1_W1W3>(
                    sm, meta, x_fp8, x_scale, expert_rows, pair_rw,
                    p0, m_cnt, e, nb, H, I_rank,
                    w1_ptrs, s1_ptrs, s1_offs, w3_ptrs, s3_ptrs, s3_offs,
                    act_fp8, act_sc, ef, el);
            }
            __syncthreads();
            if (tid == 0) {
                const uint32_t done = atomic_add_acq_rel_gpu_u32(exp_w1w3_done + ei, 1u) + 1u;
                if (done == static_cast<uint32_t>(n_w1w3_tiles)) {
                    exp_w1w3_done[ei] = 0u;
                    if constexpr (INPLACE_TICKET) {
                        st_release_gpu_u32(ready_exp + ei, 1u);
                        atomicAdd(ready_tail, 1u);
                    } else {
                        const uint32_t rslot = atomicAdd(ready_tail, 1u);
                        st_release_gpu_u32(ready_exp + rslot, static_cast<uint32_t>(ei) + 1u);
                    }
                }
            }
            __syncthreads();
        } else {
            if (kind == 3) w1w3_exhausted = true;
            if constexpr (DMR_MODE != 0) {
                if (!dmr_resolved) {
                    if (tid == 0) {
                        uint32_t st = ld_acquire_gpu_u32(lpt_state + 5);
                        uint32_t backoff = 16u;
                        while (st == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
#endif
                            st = ld_acquire_gpu_u32(lpt_state + 5);
                        }
                        meta.sm_dmr_status = static_cast<int>(st);
                    }
                    __syncthreads();
                    const bool dmr_ok = (meta.sm_dmr_status == 1);
                    if (dmr_ok && dmr_sink.ring_ds != nullptr) {
                        if constexpr (DMR_MODE == 1) {
                            active_seq  = dmr_sink.ring_ds->gpu_seq_counter + 1ull;
                            active_sidx = ds41::comm::ring_slot_index(active_seq, dmr_sink.ring_ds->initial_seq);
                        } else {
                            active_seq  = dmr_sink.ring_ds->active_seq;
                            active_sidx = dmr_sink.ring_ds->active_slot_idx;
                        }
                        tx_out_ptr = reinterpret_cast<float*>(dmr_sink.ring_ds->tx_buf[active_sidx]);
                    }
                    dmr_resolved = true;
                }
            }

            const auto tile = lpt_w2_task(task, n_act, n_w2_tiles, w0_ntiles);
            const int wave = tile.wave;
            const int slot_or_ei = tile.expert_index;
            const int nt = tile.nt;
            int ei;
            if (kind == 2) {
                ei = meta.sm_task_ei;
                shared_ready_seen = true; // verified by tid==0 before claiming kind==2!
            } else if constexpr (INPLACE_TICKET) {
                ei = slot_or_ei; // strictly ascending canonical ei per wave -> 100% deadlock-free ticket!
                if (tid == 0) {
                    uint32_t backoff = 16u;
                    while (ld_acquire_gpu_u32(ready_exp + ei) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(backoff);
                        if (backoff < 256u) backoff <<= 1;
#endif
                    }
                }
                __syncthreads();
            } else {
                if (tid == 0) {
                    uint32_t enc = ld_acquire_gpu_u32(ready_exp + slot_or_ei);
                    if (enc == 0u) {
                        uint32_t backoff = 16u;
                        while ((enc = ld_acquire_gpu_u32(ready_exp + slot_or_ei)) == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                            __nanosleep(backoff);
                            if (backoff < 256u) backoff <<= 1;
#endif
                        }
                    }
                    meta.sm_task_ei = static_cast<int>(enc - 1u);
                }
                __syncthreads();
                ei = meta.sm_task_ei;
            }

            const int p0    = expert_offs[ei];
            const int p1    = expert_offs[ei + 1];
            const int m_cnt = p1 - p0;
            if (m_cnt <= 0) { __syncthreads(); continue; }

            const int e = active_exp[ei];
            const uint32_t wave_expected = (DMR_MODE == 2)
                ? (static_cast<uint32_t>(dmr_sink.M) * static_cast<uint32_t>(tile.wave_tiles))
                : 0u;
            if constexpr (INPLACE_TICKET) {
                run_w2_tile_inplace_ticket<K_DIM, W1_FULL16, W2_M32, true, DMR_MODE>(
                    sm, meta, act_fp8, act_sc, expert_rows, pair_slot,
                    p0, m_cnt, e, nt, n_w2_tiles, H,
                    w2_ptrs, s2_ptrs, s2_offs,
                    shared_out, moe_out, tile_arrive,
                    shared_done_flag, shared_ready_seen, ef, el,
                    tx_out_ptr, dmr_sink.M, dmr_sink.w0_cols, wave, wave_expected,
                    dmr_sink.ring_ctrl, dmr_sink.wave_sync, active_sidx, active_seq);
            } else {
                run_w2_tile_lockfree<K_DIM, W1_FULL16, W2_M32, true, DMR_MODE, C1_W2>(
                    sm, meta, act_fp8, act_sc, expert_rows, pair_slot,
                    p0, m_cnt, e, nt, n_w2_tiles, H,
                    w2_ptrs, s2_ptrs, s2_offs,
                    shared_out, pair_out, moe_out, tile_arrive,
                    shared_done_flag, shared_ready_seen, can_discard, ef, el,
                    tx_out_ptr, dmr_sink.M, dmr_sink.w0_cols, wave, wave_expected,
                    dmr_sink.ring_ctrl, dmr_sink.wave_sync, active_sidx, active_seq);
            }
            __syncthreads();
        }
    }

    finish_lpt_grid<DMR_MODE, USE_PDL, true>(meta, lpt_state, n_act, H, shared_done_flag, dmr_sink);
}

// ============================================================================
// 4. Clean Drop-In Launchers
//    Widths 512, 576 and 768 only. At any other width they launch nothing and say so:
//    cudaErrorInvalidValue, or false from the bool ones.
// ============================================================================

inline void launch_build_lpt_order(
    const int32_t* d_expert_offs,
    const int32_t* d_num_active,
    int32_t* d_out_lpt_ei,
    int32_t* d_out_bucket_offs,
    uint32_t* d_out_work_ctr,
    cudaStream_t stream
) {
    rt_moe_build_lpt_order_kernel<<<1, 128, 0, stream>>>(
        d_expert_offs, d_num_active, d_out_lpt_ei, d_out_bucket_offs, d_out_work_ctr);
}

inline cudaError_t launch_decode_w1w3_lpt(
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw,
    const int32_t* d_expert_offs, const int32_t* d_active_exp,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    uint8_t* d_act_fp8_out, uint8_t* d_act_sc_out,
    int M, int K, int N, int sm_count,
    const int32_t* d_num_active, uint32_t* d_work_ctr,
    cudaStream_t stream,
    int pdl_override = -1, bool compact = false
) {
    if (!ds41::moe_w2::lpt_width(N) && N != ds41::moe_w2::kTp2InterPerRank && N != ds41::moe_w2::kTp1InterPerRank) return cudaErrorInvalidValue;
    const int max_active = (M * kTopK < kNumRoutedExperts) ? (M * kTopK) : kNumRoutedExperts;
    const int ntiles     = (N + 31) / 32;
    const bool use_full16 = !compact && (M >= 7);
    const int cpsm       = use_full16 ? 2 : 3;
    const int grid       = (max_active * ntiles < sm_count * cpsm) ? (max_active * ntiles) : (sm_count * cpsm);
    const bool use_pdl   = ds41::decode_moe_opt::decode_pdl_enabled(M, pdl_override);

    auto launch_fn = [&](auto full_tag) {
        constexpr bool F16 = decltype(full_tag)::value;
        if (use_pdl) {
            detail::launch_pdl_kernel<true>(
                dim3(grid), dim3(128), 0, stream, rt_moe_decode_w1w3_lpt_kernel<F16, true>,
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr, LptDirectMrSink{});
        } else {
            rt_moe_decode_w1w3_lpt_kernel<F16, false><<<grid, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_act_fp8_out, d_act_sc_out, K, N, d_num_active, d_work_ctr, LptDirectMrSink{});
        }
    };
    if (use_full16) launch_fn(std::true_type{});
    else            launch_fn(std::false_type{});
    return cudaPeekAtLastError();
}

namespace detail {

// One allocation per immutable TP4 layer. The offsets and scale pointer
// tables are fully populated at model bind, before the first decode.
struct W2Table {
    const uint32_t* rows[kNumRoutedExperts];
    uint32_t words[kNumRoutedExperts][kHiddenSize];
};

static __global__ void build_w2_table(W2Table* dst, const uint8_t* const* scales,
                                      const uint32_t* const* offsets) {
    const int e = blockIdx.y, row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* off = offsets[e];
    if (row == 0) dst->rows[e] = off ? dst->words[e] : nullptr;
    if (off && row < kHiddenSize) {
        // A validated 5120-row blob occupies at most 5120 * 19 bytes.
        uint32_t word = 0;
        w2_descriptor(scales[e], off[row], word);
        dst->words[e][row] = word;
    }
}

#if CUDART_VERSION >= 12050
// Use allocation IDs, not just virtual addresses, across model reloads.
// Resolve via cudart so standalone LPT callers need no extra driver link.
inline bool w2_table_id(const void* ptr, unsigned long long& id) {
    using Attr = CUresult (CUDAAPI *)(void*, CUpointer_attribute, CUdeviceptr);
    using Range = CUresult (CUDAAPI *)(CUdeviceptr*, size_t*, CUdeviceptr);
    static auto resolve = [](const char* name) {
        void* fn = nullptr;
        return cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault) == cudaSuccess
                ? fn : nullptr;
    };
    static const auto attr = reinterpret_cast<Attr>(resolve("cuPointerGetAttribute"));
    static const auto range = reinterpret_cast<Range>(resolve("cuMemGetAddressRange"));
    const auto address = reinterpret_cast<CUdeviceptr>(ptr);
    CUdeviceptr base = 0;
    size_t bytes = 0;
    return attr && range && range(&base, &bytes, address) == CUDA_SUCCESS &&
           address >= base && (address - base) + kNumRoutedExperts * sizeof(void*) <= bytes &&
           attr(&id, CU_POINTER_ATTRIBUTE_BUFFER_ID, address) == CUDA_SUCCESS;
}
#endif

#if CUDART_VERSION >= 12050
struct W2CacheEntry {
    unsigned long long scale_id, offset_id;
    const void* scales_ptr;
    const void* offsets_ptr;
    W2Table* table;
};

struct W2CacheStore {
    std::mutex lock;
    std::vector<std::pair<int, W2CacheEntry>> entries;
};

inline W2CacheStore& w2_cache_store() {
    static W2CacheStore store;
    return store;
}
#endif

// Pre-build the per-layer inline W2 scale table once during engine init (strictly
// outside CUDA Graph capture — never cudaMalloc inside a capturing thread!).
inline bool prepare_w2_rows(const uint8_t* const* scales, const uint32_t* const* offsets,
                            int hidden, int intermediate) {
    if (!offsets || !scales || intermediate != 576 || hidden != kHiddenSize ||
        !inline_w2_enabled()) return false;
#if CUDART_VERSION >= 12050
    unsigned long long sid{}, oid{};
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || !w2_table_id(scales, sid) ||
        !w2_table_id(offsets, oid)) return false;
    auto& store = w2_cache_store();
    auto present_locked = [&](int& layers) {
        layers = 0;
        for (const auto& item : store.entries) {
            if (item.first != device) continue;
            ++layers;
            if (item.second.scale_id == sid && item.second.offset_id == oid &&
                item.second.scales_ptr == static_cast<const void*>(scales) &&
                item.second.offsets_ptr == static_cast<const void*>(offsets))
                return true;
        }
        return false;
    };
    int layers;
    {
        std::lock_guard<std::mutex> guard(store.lock);
        if (present_locked(layers)) return true;
        if (layers >= kNumLayers) return false;
    }
    cudaStream_t init{};
    if (cudaStreamCreateWithFlags(&init, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    W2Table* table = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&table), sizeof(W2Table));
    if (status == cudaSuccess) {
        build_w2_table<<<dim3((kHiddenSize + 255) / 256, kNumRoutedExperts), 256, 0, init>>>(
            table, scales, offsets);
        status = cudaPeekAtLastError();
        if (status == cudaSuccess) status = cudaStreamSynchronize(init);
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(table);
        }
    } else {
        (void)cudaGetLastError();
    }
    cudaStreamDestroy(init);
    if (status != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    bool present;
    {
        std::lock_guard<std::mutex> guard(store.lock);
        present = present_locked(layers);
        if (!present && layers < kNumLayers) {
            store.entries.push_back({device, {sid, oid, scales, offsets, table}});
            return true;
        }
    }
    cudaFree(table);
    return present;
#else
    return false;
#endif
}

// Pure lookup during decode/capture: NEVER allocates or synchronizes!
inline W2Rows w2_rows(const uint8_t* const* scales, const uint32_t* const* offsets,
                      int hidden, int intermediate) {
    if (!offsets || !scales || intermediate != 576 || hidden != kHiddenSize ||
        !inline_w2_enabled()) return offsets;
#if CUDART_VERSION >= 12050
    unsigned long long sid{}, oid{};
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || !w2_table_id(scales, sid) ||
        !w2_table_id(offsets, oid)) return offsets;
    auto& store = w2_cache_store();
    std::lock_guard<std::mutex> guard(store.lock);
    for (const auto& item : store.entries) {
        if (item.first != device) continue;
        if (item.second.scale_id == sid && item.second.offset_id == oid &&
            item.second.scales_ptr == static_cast<const void*>(scales) &&
            item.second.offsets_ptr == static_cast<const void*>(offsets))
            return {item.second.table->rows, true};
    }
    return offsets;
#else
    return offsets;
#endif
}
} // namespace detail

inline cudaError_t launch_decode_w2_lpt_lockfree(
    const uint8_t* d_act_fp8, const uint8_t* d_act_scale,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    const int32_t* d_expert_rows, const uint8_t* d_pair_slot,
    const float* d_shared_out, float* d_pair_out, float* d_moe_out,
    uint32_t* d_tile_arrive, uint32_t* d_work_ctr,
    int M, int K, int N, int sm_count,
    cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* d_shared_done_flag = kLptSharedDoneFlag,
    uint32_t* d_w2_arrive_ctr    = nullptr
) {
    if (!ds41::moe_w2::lpt_width(K) && K != ds41::moe_w2::kTp2InterPerRank && K != ds41::moe_w2::kTp1InterPerRank) return cudaErrorInvalidValue;
    const W2Rows rows = detail::w2_rows(d_s2_ptrs, d_s2_offs, N, K);
    const int max_active = (M * kTopK < kNumRoutedExperts) ? (M * kTopK) : kNumRoutedExperts;
    const int ntiles     = (N + 63) / 64;
    const bool use_m32   = (M >= 24) && K != 768; // three CTAs per SM hold no 32-row tile at 768
    const int grid       = (max_active * ntiles < sm_count * 3) ? (max_active * ntiles) : (sm_count * 3);
    const bool use_pdl   = ds41::decode_moe_opt::decode_pdl_enabled(M, pdl_override);

    auto dispatch = [&](auto k_tag, auto m32_tag) {
        constexpr int KD = decltype(k_tag)::value;
        constexpr bool M32 = decltype(m32_tag)::value;
        if (use_pdl) {
            detail::launch_pdl_kernel<true>(
                dim3(grid), dim3(128), 0, stream, rt_moe_decode_w2_lpt_lockfree_kernel<KD, M32, true>,
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, rows,
                d_expert_rows, d_pair_slot, d_shared_out, d_pair_out, d_moe_out,
                d_tile_arrive, d_work_ctr, N, d_shared_done_flag, d_w2_arrive_ctr);
        } else {
            rt_moe_decode_w2_lpt_lockfree_kernel<KD, M32, false><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, rows,
                d_expert_rows, d_pair_slot, d_shared_out, d_pair_out, d_moe_out,
                d_tile_arrive, d_work_ctr, N, d_shared_done_flag, d_w2_arrive_ctr);
        }
    };
    if (K == 576) {
        if (use_m32) dispatch(std::integral_constant<int, 576>{}, std::true_type{});
        else         dispatch(std::integral_constant<int, 576>{}, std::false_type{});
    } else if (K == 512) {
        if (use_m32) dispatch(std::integral_constant<int, 512>{}, std::true_type{});
        else         dispatch(std::integral_constant<int, 512>{}, std::false_type{});
    } else if (K == 768) {
        dispatch(std::integral_constant<int, 768>{}, std::false_type{});
    } else if (K == 1152) {
        if (use_m32) dispatch(std::integral_constant<int, 1152>{}, std::true_type{});
        else         dispatch(std::integral_constant<int, 1152>{}, std::false_type{});
    } else if (K == 2304) {
        if (use_m32) dispatch(std::integral_constant<int, 2304>{}, std::true_type{});
        else         dispatch(std::integral_constant<int, 2304>{}, std::false_type{});
    }
    return cudaPeekAtLastError();
}

// mode_override:
//   -1 : auto (honors DS41_DECODE_MOE_LPT_MODE env, else silicon-verified optimal mode per M band)
//    0 : Compact 3-CTA/SM Lock-Free       (<false, false, false>, 144 CTAs, M_TILE=16)
//    1 : Compact 3-CTA/SM In-Place Ticket (<false, false, true>,  144 CTAs, M_TILE=16, 0 B pair_out!)
//    2 : Heavy   2-CTA/SM Lock-Free       (<true,  true,  false>,  96 CTAs, M_TILE=32)
//    3 : Heavy   2-CTA/SM In-Place Ticket (<true,  true,  true>,   96 CTAs, full M16 W1W3 + M32 W2, 0 B pair_out!)
//    4 : M32_3CTA 3-CTA/SM In-Place Ticket(<false, true,  true>,  144 CTAs, M_TILE=32 W2_STRIDE=36, 0 B pair_out!)
//    5 : M32_3CTA 3-CTA/SM Lock-Free      (<false, true,  false>, 144 CTAs, M_TILE=32 W2_STRIDE=36, 0 spin-waits!)
// Width 768 has modes 0 and 1. It runs a request for 2 or 5 as 0 and one for 3 or 4 as 1.
template<class Join>
inline bool launch_decode_moe_lpt_ordered(
    bool split, Join join,
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw, const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    const float* d_shared_out, float* d_pair_out, float* d_moe_out,
    uint32_t* d_tile_arrive, uint32_t* d_lpt_state,
    int M, int H, int I_rank, int sm_count,
    cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* d_shared_done_flag = kLptSharedDoneFlag,
    int mode_override = -1,
    LptDirectMrSink dmr_sink = {},
    int early_w2_override = -1,
    int early_w2_k_ready_override = -1,
    int early_w2_frac_den_override = -1,
    c1::Options c1_opts = {},
    LptPdlRedAsyncCtx pdl_ra = {}
) {
    if (!ds41::moe_w2::lpt_width(I_rank) && I_rank != ds41::moe_w2::kTp2InterPerRank && I_rank != ds41::moe_w2::kTp1InterPerRank) return false;
    // Width 768 has no fused kernel. Its split pair gives the same bits, but only a fused kernel can
    // poll the shared-expert flag of a low-level caller.
    const bool has_fused = I_rank != ds41::moe_w2::kTp3InterPerRank;
    if (!has_fused && !split && d_shared_done_flag != nullptr) return false;
    const W2Rows rows = detail::w2_rows(d_s2_ptrs, d_s2_offs, H, I_rank);
    const bool is_wh2w   = (dmr_sink.mode == LptDirectMrMode::WORMHOLE_2WAVE) &&
                           (dmr_sink.ring_ctrl != nullptr) && (dmr_sink.ring_ds != nullptr) &&
                           (dmr_sink.wave_sync != nullptr) &&
                           ds41::comm::ring_wormhole_2wave_valid_w0_cols(static_cast<uint32_t>(dmr_sink.w0_cols));
    const bool is_mesh3  = (dmr_sink.mode == LptDirectMrMode::MESH3_2WAVE);
    if (is_mesh3 && (dmr_sink.ring_ctrl == nullptr || dmr_sink.ring_ds == nullptr || dmr_sink.wave_sync == nullptr ||
                     dmr_sink.M != M || dmr_sink.w0_cols != ds41::tp3_moe_2wave::kW0Cols ||
                     I_rank != ds41::moe_w2::kTp3InterPerRank || H != ds41::tp3_moe_2wave::kHidden)) return false;
    const int mode       = select_decode_moe_lpt_width_mode(M, I_rank, mode_override, is_wh2w);
    const int grid       = lpt_fused_grid(M, H, sm_count, mode);
    const LptEarlyW2Policy ew2 = compute_lpt_early_w2_policy(
        M, grid, early_w2_override, early_w2_k_ready_override, early_w2_frac_den_override);
    const bool use_pdl   = ds41::decode_moe_opt::decode_pdl_enabled(M, pdl_override);

    // Without a context for the second stream the split launch below stays as it was.
    const int ra_policy_width = (I_rank == ds41::moe_w2::kTp2InterPerRank ||
                                 I_rank == ds41::moe_w2::kTp1InterPerRank) ? kMoeInterPerRank : I_rank;
    const bool m32_redasync = pdl_ra.valid() &&
        m32_moe_redasync_supported(M, H, ra_policy_width, split, mode, c1_opts.redasync,
            pdl_override < 0 ? ds41::decode_moe_opt::decode_pdl_env_default() : pdl_override != 0,
            c1_opts.redasync64);

    bool joined = false;
    auto dispatch = [&](auto k_tag, auto f16_tag, auto m32_tag, auto inp_tag, auto dmr_tag,
                        auto w1w3_tag, auto w2_tag) {
        constexpr int KD   = decltype(k_tag)::value;
        constexpr bool F16 = decltype(f16_tag)::value;
        constexpr bool M32 = decltype(m32_tag)::value;
        constexpr bool INP = decltype(inp_tag)::value;
        constexpr int DMR  = decltype(dmr_tag)::value;
        constexpr int T13  = decltype(w1w3_tag)::value; // LptTile
        constexpr int T2   = decltype(w2_tag)::value;
#if CUDART_VERSION >= 12030
        constexpr bool RaC1 = !M32 && T13 == kLptTileC1 && T2 == kLptTileC1;
        constexpr bool RaGeneral = T13 == kLptTileM16 && T2 == kLptTileM16;
        if constexpr ((c1::supports_width(KD) ||
                       KD == ds41::moe_w2::kTp2InterPerRank ||
                       KD == ds41::moe_w2::kTp1InterPerRank) &&
                      !F16 && !INP && (RaC1 || RaGeneral)) {
            const bool overlap = RaGeneral ? m32_redasync : c1_moe_pdl_redasync_supported(
                M, H, ra_policy_width, split, mode, kLptTwoWaves<DMR> ? 1 : DMR, // 2: dispatch_compact_lpt let only the stripe in
                true, true, use_pdl);
            if (pdl_ra.valid() && overlap) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) {
                    joined = false;
                    return;
                }
                const bool capturing = (cap_status != cudaStreamCaptureStatusNone);
                const unsigned fast_m8 = RaGeneral ? (c1_opts.redasync_fast_m8 & m32_fast::kFastM8All) : 0u;
                int cur_dev = -1;
                if (cudaGetDevice(&cur_dev) != cudaSuccess ||
                    !(DMR == 3 ? detail::mesh3_redasync_is_prepared(cur_dev)
                      : RaGeneral ? detail::m32_redasync_is_prepared(cur_dev, KD)
                                  : detail::c1_pdl_redasync_is_prepared(cur_dev, KD))) {
                    if (capturing || (DMR == 3 ? prepare_mesh3_redasync_kernels()
                                      : RaGeneral ? prepare_m32_redasync_kernels(KD)
                                                  : prepare_c1_pdl_redasync_kernels(
                                                        ds41::wormhole::c1_rdma_stripe_env(), KD)) != cudaSuccess) {
                        joined = false;
                        return;
                    }
                }
                if constexpr (RaGeneral) {
                    if (fast_m8 != 0u &&
                        !(DMR == 3 ? detail::mesh3_redasync_fast_m8_is_prepared(cur_dev, fast_m8)
                                   : detail::m32_redasync_fast_m8_is_prepared(cur_dev, KD, fast_m8))) {
                        if (capturing || (DMR == 3 ? prepare_mesh3_redasync_fast_m8_kernels(fast_m8)
                                                   : prepare_m32_redasync_fast_m8_kernels(KD, fast_m8)) != cudaSuccess) {
                            joined = false;
                            return;
                        }
                    }
                }

                // Order CSR metadata & Shared-W2 visibility onto s_w2_ BEFORE submitting W1/W3
                // so a failure here leaves zero submitted kernels or dirty lpt_state.
                if (cudaEventRecord(pdl_ra.ev_csr_ready, stream) != cudaSuccess ||
                    cudaStreamWaitEvent(pdl_ra.s_w2, pdl_ra.ev_csr_ready, 0) != cudaSuccess ||
                    cudaStreamWaitEvent(pdl_ra.s_w2, pdl_ra.ev_sh_done, 0) != cudaSuccess) {
                    joined = false;
                    return;
                }

                cudaLaunchAttribute w1_attrs[2]{};
                w1_attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                w1_attrs[0].val.programmaticStreamSerializationAllowed = 1;
                w1_attrs[1].id = cudaLaunchAttributeProgrammaticEvent;
                w1_attrs[1].val.programmaticEvent.event = pdl_ra.ev_w1w3_pdl;
                w1_attrs[1].val.programmaticEvent.flags = cudaEventRecordDefault;
                w1_attrs[1].val.programmaticEvent.triggerAtBlockStart = 0;

                cudaLaunchConfig_t w1_cfg{};
                w1_cfg.gridDim = dim3(grid);
                w1_cfg.blockDim = dim3(128);
                w1_cfg.dynamicSmemBytes = 0;
                w1_cfg.stream = stream;
                w1_cfg.attrs = w1_attrs;
                w1_cfg.numAttrs = 2u;

                auto launch_w1 = [&](auto fm8_tag) {
                    constexpr bool FM8 = decltype(fm8_tag)::value;
                    return cudaLaunchKernelEx(
                        &w1_cfg, rt_moe_decode_w1w3_lpt_redasync_kernel<DMR, RaGeneral, FM8>,
                        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                        d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                        d_act_fp8, d_act_sc, H, I_rank, d_num_active, d_lpt_state, dmr_sink);
                };
                const cudaError_t w1_err = [&] {
                    if constexpr (RaGeneral) {
                        if ((fast_m8 & m32_fast::kFastM8W1W3) != 0u) return launch_w1(std::true_type{});
                    }
                    return launch_w1(std::false_type{});
                }();
                if (w1_err != cudaSuccess) {
                    joined = false;
                    return;
                }

                auto recover_post_w1_failure = [&](bool w2_launched) {
                    if (!capturing) {
                        const cudaError_t s1 = cudaStreamSynchronize(stream);
                        const cudaError_t s2 = cudaStreamSynchronize(pdl_ra.s_w2);
                        bool clean_ok = (s1 == cudaSuccess && s2 == cudaSuccess);
                        if (clean_ok) {
                            cudaError_t s3 = cudaMemsetAsync(
                                d_lpt_state, 0, kLptStateU32Count * sizeof(uint32_t), stream);
                            if (s3 == cudaSuccess && d_tile_arrive != nullptr && M > 0 && H > 0) {
                                const size_t n_tickets =
                                    static_cast<size_t>(M) * static_cast<size_t>((H + 63) / 64);
                                s3 = cudaMemsetAsync(
                                    d_tile_arrive, 0, n_tickets * sizeof(uint32_t), stream);
                            }
                            if (s3 == cudaSuccess) s3 = cudaStreamSynchronize(stream);
                            clean_ok = (s3 == cudaSuccess);
                        }
                        // Two waves: W1/W3 itself has armed the slot, W2 or not.
                        if (w2_launched || kLptTwoWaves<DMR>) {
                            if constexpr (DMR != 0) {
                                // W2 may have advanced gpu_seq_counter / rung the Direct-MR doorbell;
                                // poison the ring fail-closed so no subsequent collective can diverge.
                                if (dmr_sink.ring_ctrl != nullptr || dmr_sink.ring_ds != nullptr) {
                                    rt_lpt_poison_direct_mr_kernel<<<1, 1, 0, stream>>>(
                                        dmr_sink.ring_ctrl, dmr_sink.ring_ds);
                                    (void)cudaStreamSynchronize(stream);
                                }
                            }
                            clean_ok = false;
                        }
                        if (!clean_ok && pdl_ra.fatal_out != nullptr) {
                            *pdl_ra.fatal_out = true;
                        }
                    }
                    joined = false;
                };

                if (cudaStreamWaitEvent(pdl_ra.s_w2, pdl_ra.ev_w1w3_pdl, 0) != cudaSuccess) {
                    recover_post_w1_failure(/*w2_launched=*/false);
                    return;
                }

                LptDirectMrSink w2_sink = dmr_sink;
                if (w2_sink.M <= 0) w2_sink.M = M;
                cudaLaunchConfig_t w2_cfg{};
                w2_cfg.gridDim = dim3(grid);
                w2_cfg.blockDim = dim3(128);
                w2_cfg.dynamicSmemBytes = 0;
                w2_cfg.stream = pdl_ra.s_w2;
                auto launch_w2 = [&](auto fm8_tag) {
                    constexpr bool FM8 = decltype(fm8_tag)::value;
                    return cudaLaunchKernelEx(
                        &w2_cfg, rt_moe_decode_w2_lpt_redasync_kernel<DMR, RaGeneral, M32, KD, FM8>,
                        d_act_fp8, d_act_sc, d_expert_offs, d_active_exp, d_num_active,
                        d_w2_ptrs, d_s2_ptrs, rows, d_expert_rows, d_pair_slot,
                        d_shared_out, d_pair_out, d_moe_out, d_tile_arrive, d_lpt_state, H, w2_sink,
                        200000000u);
                };
                const cudaError_t w2_err = [&] {
                    if constexpr (RaGeneral) {
                        if ((fast_m8 & m32_fast::kFastM8W2) != 0u) return launch_w2(std::true_type{});
                    }
                    return launch_w2(std::false_type{});
                }();
                if (w2_err != cudaSuccess) {
                    recover_post_w1_failure(/*w2_launched=*/false);
                    return;
                }
                if (cudaEventRecord(pdl_ra.ev_w2_done, pdl_ra.s_w2) != cudaSuccess ||
                    cudaStreamWaitEvent(stream, pdl_ra.ev_w2_done, 0) != cudaSuccess) {
                    recover_post_w1_failure(/*w2_launched=*/true);
                    return;
                }
                joined = true;
                return;
            }
        }
#endif
        // No C1 instance of the split and fused kernels exists for two waves. The M8 tile has one.
        constexpr int F13 = DMR == 2 && T13 == kLptTileC1 ? kLptTileM16 : T13;
        constexpr int F2  = DMR == 2 && T2 == kLptTileC1 ? kLptTileM16 : T2;
        // Fallback path: W1W3 immediately follows router_shared (before the shared_w2
        // event join), so input-side PDL on W1W3 cleanly overlaps launch with router_shared.
        // W2 still sits after the event join and stays non-PDL when RedAsync is not active.
        auto w1w3 = [&] {
            auto run_w1w3 = [&](auto pdl_tag) {
                constexpr bool PDL = decltype(pdl_tag)::value;
                auto kernel = rt_moe_decode_w1w3_lpt_kernel<F16, PDL, DMR, F13 == kLptTileC1, F13 == kLptTileM8>;
                static const bool c_w1w3 = (
                    cudaFuncSetAttribute(
                        kernel,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared),
                    true);
                (void)c_w1w3;
                detail::launch_pdl_kernel<PDL>(
                    dim3(grid), dim3(128), 0, stream, kernel,
                    d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                    d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                    d_act_fp8, d_act_sc, H, I_rank, d_num_active, d_lpt_state, dmr_sink);
            };
            if (use_pdl) run_w1w3(std::true_type{});
            else         run_w1w3(std::false_type{});
        };
        auto w2 = [&] {
            constexpr bool C1 = F2 == kLptTileC1, T8 = F2 == kLptTileM8;
            static const bool c_w2 = (
                cudaFuncSetAttribute(
                    rt_moe_decode_w2_lpt_kernel<KD, F16, M32, INP, DMR, C1, T8>,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared),
                true);
            (void)c_w2;
            rt_moe_decode_w2_lpt_kernel<KD, F16, M32, INP, DMR, C1, T8><<<grid, 128, 0, stream>>>(
                d_act_fp8, d_act_sc, d_expert_offs, d_active_exp, d_num_active,
                d_w2_ptrs, d_s2_ptrs, rows, d_expert_rows, d_pair_slot,
                d_shared_out, d_pair_out, d_moe_out, d_tile_arrive, d_lpt_state, H, dmr_sink);
        };
        auto launch_fused = [&](auto pdl_tag) {
            constexpr bool PDL = decltype(pdl_tag)::value;
            constexpr bool W13 = F13 == kLptTileC1;
            constexpr bool W2 = F2 == kLptTileC1;
            auto kernel = rt_moe_decode_lpt_fused_kernel<KD, F16, M32, PDL, INP, DMR, W13, W2>;
            static const bool configured = (
                cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared), true);
            (void)configured;
            detail::launch_pdl_kernel<PDL>(
                dim3(grid), dim3(128), 0, stream, kernel,
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_pair_slot,
                d_expert_offs, d_active_exp, d_num_active,
                d_w1_ptrs, d_s1_ptrs, d_s1_offs,
                d_w3_ptrs, d_s3_ptrs, d_s3_offs,
                d_w2_ptrs, d_s2_ptrs, rows,
                d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
                d_tile_arrive, d_lpt_state, H, I_rank, d_shared_done_flag,
                ew2.k_ready, ew2.steal_ctas, dmr_sink);
        };
        auto fused = [&] {
            if constexpr (KD != ds41::moe_w2::kTp3InterPerRank) {
                if (use_pdl) launch_fused(std::true_type{});
                else launch_fused(std::false_type{});
            }
        };
        joined = schedule_lpt_shared(split || !has_fused, w1w3, join, w2, fused);
    };
    auto dispatch_mode = [&](auto k_tag, auto dmr_tag) {
        constexpr std::false_type off{};
        constexpr std::true_type on{};
        // Modes 0 and 5 share the lock-free tiles.
        // The overlap runs the general tile for every expert.
        auto dispatch_tile8 = [&](auto m32_tag) {
            dispatch_lpt_tile8<decltype(k_tag)::value>(
                M, H, split && !m32_redasync, c1_opts, [&](auto w13, auto w2) {
                    dispatch(k_tag, off, m32_tag, off, dmr_tag, w13, w2);
                });
        };
        if (mode == 0) {
            dispatch_compact_lpt<decltype(k_tag)::value, decltype(dmr_tag)::value>(
                M, H, c1_opts, [&](auto w13, auto w2) {
                    if constexpr (decltype(w13)::value || decltype(w2)::value)
                        dispatch(k_tag, off, off, off, dmr_tag, w13, w2);
                    else dispatch_tile8(off);
                }, is_wh2w && ds41::comm::ring_wormhole_2wave_tail_1hop(static_cast<uint32_t>(dmr_sink.w0_cols)));
        } else if (mode == 1) dispatch(k_tag, off, off, on,  dmr_tag, off, off);
        else if constexpr (decltype(k_tag)::value != ds41::moe_w2::kTp3InterPerRank) {
            if (mode == 2)      dispatch(k_tag, on,  on,  off, dmr_tag, off, off);
            else if (mode == 3) dispatch(k_tag, on,  on,  on,  dmr_tag, off, off);
            else if (mode == 4) dispatch(k_tag, off, on,  on,  dmr_tag, off, off);
            else                dispatch_tile8(on);
        }
    };
    auto dispatch_dmr = [&](auto k_tag) {
        if (dmr_sink.mode == LptDirectMrMode::DIRECT_MR_1WAVE &&
            dmr_sink.ring_ctrl != nullptr && dmr_sink.ring_ds != nullptr) {
            dispatch_mode(k_tag, std::integral_constant<int, 1>{});
        } else if (is_mesh3) {
            // Only the lock-free 16-row tiles have this sink. In any other mode nothing is launched and the
            // caller gets false.
            if constexpr (decltype(k_tag)::value == ds41::moe_w2::kTp3InterPerRank) {
                constexpr std::false_type off{};
                constexpr std::integral_constant<int, kLptTileM16> m16{};
                if (mode == 0) dispatch(k_tag, off, off, off, std::integral_constant<int, 3>{}, m16, m16);
            }
        } else if (is_wh2w) {
            // Without a two-wave kernel nothing is launched and the caller gets false.
            if constexpr (ds41::moe_w2::wormhole_width(decltype(k_tag)::value))
                dispatch_mode(k_tag, std::integral_constant<int, 2>{});
        } else {
            dispatch_mode(k_tag, std::integral_constant<int, 0>{});
        }
    };
    if (I_rank == 576) {
        dispatch_dmr(std::integral_constant<int, 576>{});
    } else if (I_rank == 512) {
        dispatch_dmr(std::integral_constant<int, 512>{});
    } else if (I_rank == 768) {
        dispatch_dmr(std::integral_constant<int, 768>{});
    } else if (I_rank == 1152) {
        dispatch_dmr(std::integral_constant<int, 1152>{});
    } else if (I_rank == 2304) {
        dispatch_dmr(std::integral_constant<int, 2304>{});
    }
    return joined;
}

// Low-level callers and benchmarks explicitly request the original fused kernel.
inline bool launch_decode_moe_lpt_fused(
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw, const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    const float* d_shared_out, float* d_pair_out, float* d_moe_out,
    uint32_t* d_tile_arrive, uint32_t* d_lpt_state,
    int M, int H, int I_rank, int sm_count,
    cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* d_shared_done_flag = kLptSharedDoneFlag,
    int mode_override = -1,
    LptDirectMrSink dmr_sink = {},
    int early_w2_override = -1,
    int early_w2_k_ready_override = -1,
    int early_w2_frac_den_override = -1
) {
    return launch_decode_moe_lpt_ordered(false, [] { return true; },
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_pair_slot, d_expert_offs, d_active_exp, d_num_active,
        d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs, d_w2_ptrs, d_s2_ptrs, d_s2_offs,
        d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out, d_tile_arrive, d_lpt_state,
        M, H, I_rank, sm_count, stream, pdl_override, d_shared_done_flag, mode_override, dmr_sink,
        early_w2_override, early_w2_k_ready_override, early_w2_frac_den_override);
}

// Unified Auto-Dispatch:
//   - M <= 12 : Single-Launch Persistent LPT Fused Lock-Free (3 CTAs/SM, 0 spin-waits)
//   - M 13..32: Single-Launch Persistent LPT Fused In-Place Ticket (3 CTAs/SM, 0 B pair_out)
//   - M 33..96: Persistent LPT Full-M16 W1W3 (2 CTAs/SM) + In-Place Ticket M_TILE=32 W2 (3 CTAs/SM)
inline bool launch_decode_moe_lpt_auto(
    const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
    const int32_t* d_expert_rows, const float* d_pair_rw, const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs, const int32_t* d_active_exp, const int32_t* d_num_active,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint32_t* const* d_s1_offs,
    const uint8_t* const* d_w3_ptrs, const uint8_t* const* d_s3_ptrs, const uint32_t* const* d_s3_offs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs, const uint32_t* const* d_s2_offs,
    uint8_t* d_act_fp8, uint8_t* d_act_sc,
    const float* d_shared_out, float* d_pair_out, float* d_moe_out,
    uint32_t* d_tile_arrive, uint32_t* d_lpt_state, uint32_t* d_work_ctr_pair,
    int M, int H, int I_rank, int sm_count,
    cudaStream_t stream,
    int pdl_override = -1,
    uint32_t* d_shared_done_flag = kLptSharedDoneFlag,
    uint32_t* d_w2_arrive_ctr    = nullptr
) {
    if (M <= 32) {
        return launch_decode_moe_lpt_fused(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_pair_slot,
            d_expert_offs, d_active_exp, d_num_active,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs,
            d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_w2_ptrs, d_s2_ptrs, d_s2_offs,
            d_act_fp8, d_act_sc, d_shared_out, d_pair_out, d_moe_out,
            d_tile_arrive, d_lpt_state, M, H, I_rank, sm_count, stream,
            pdl_override, d_shared_done_flag, -1);
    } else {
        if (launch_decode_w1w3_lpt(
            d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
            d_w1_ptrs, d_s1_ptrs, d_s1_offs, d_w3_ptrs, d_s3_ptrs, d_s3_offs,
            d_act_fp8, d_act_sc, M, H, I_rank, sm_count,
            d_num_active, d_work_ctr_pair + 0, stream, pdl_override) != cudaSuccess) return false;
        return ds41::decode_moe_opt::launch_decode_w2_fused_combine_p13c(
            d_act_fp8, d_act_sc, d_expert_offs, d_active_exp, d_num_active,
            d_w2_ptrs, d_s2_ptrs, d_s2_offs,
            d_expert_rows, d_pair_slot, d_shared_out,
            d_moe_out, d_tile_arrive, d_work_ctr_pair + 1,
            M, I_rank, H, sm_count, stream, pdl_override,
            d_shared_done_flag, d_w2_arrive_ctr) == cudaSuccess;
    }
}

#endif // __CUDACC__

} // namespace ds41::decode_moe_lpt
