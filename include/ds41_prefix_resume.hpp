#pragma once
// ============================================================================
// include/ds41_prefix_resume.hpp — exact cone resume from a parked slot
// (`DS41_PREFIX_RESUME`, default 2; 0 = off).
//
// A new prompt that shares a long token prefix d with a parked slot, but
// diverges before the slot's prompt-end / finish-end checkpoints, resumes from
// the slot's compressed KV pages instead of a cold prefill:
//
//   1. Keep the slot's compressed KV + index pages for positions [0, w).
//   2. Reset the 40 SWA rings and the 2:1 carries, set seq_len = s.
//   3. Replay [s, P) through the ordinary chunked prefill. While the first
//      replay chunk runs, every compressed/index write for positions [s, w) is
//      redirected to one sink page, so the resident (donor) entries stay in
//      place and are the only ones any reader sees.
//   4. The ordinary CED trapezoid, LM head and DSpark seed run unchanged.
//
// Pure C++17 planner + provenance bookkeeping (no CUDA). All decisions are made
// on rank 0 from host state only and broadcast; workers execute the plan.
//
// The cone (verified against src/runtime/25_attention.cuh, 24_engram_kv_write.cuh,
// 29_decode_forward.cuh and include/ds41_tp4_runtime.hpp):
//   - SWA window of row r is [r - 127, r] (kSwaWindow = 128 incl. self).
//   - With empty/zeroed rings at s, the layer-l input of row r is exact iff
//     r >= s + 127 * l (layer-0 input = embedding, exact for all r >= s).
//   - Compressed KV for source layer l in {2, 8, 14, 20} is written from the
//     layer-l input, so entries for positions >= s + 127 * 20 = s + 2540 are
//     exact; the 2:1 pair (2k, 2k+1) needs both rows, s even keeps pairs whole.
//   - Every compressed entry < w comes from the donor (redirect), every entry
//     >= w is written by a row >= w >= s + 2540, i.e. by an exact row.
//   - The CED trapezoid needs exact layer-20 inputs for the last
//     ced_exact_win_tail_for_layer(20) = 128 + 127 * 19 = 2541 rows, so
//     P - 2541 >= s + 2540, i.e. s <= P - 5081. We use the conservative
//     2560 (= ced_keep_tail_for_layer(20), the non-exact trim) => P - 5100.
//   - `ds41_swa_cone::min_replay_tokens()` = 3072 only covers the encoder cone
//     (2540) plus page guards; it ignores the trapezoid and is NOT sufficient.
//
// Two exactness levels (see the DS41_PREFIX_RESUME row in docs/tuning.md):
//   Level 1 (strict, shape-identical): s is a multiple of the prefill chunk C;
//     the replay runs exactly the chunks a cold prefill of the new prompt runs;
//     every donor entry that is kept was computed by a donor chunk with the
//     same (start, M=C, non-final, non-trapezoid) signature as the cold chunk
//     covering it. Remaining assumption: per-row outputs of a chunk do not
//     depend on the CONTENT of other rows of the same chunk except through
//     attention (BINV batch invariance at fixed shape).
//   Level 2 (cone-minimal, IDEAS-PREFILL A1): s as small as the cone allows,
//     any chunk alignment. Additionally assumes per-row M-invariance inside the
//     BINV M > 1024 prefill regime (the property CED exact trim already relies
//     on). Must be validated on TP4 before use (see README validation plan).
// ============================================================================

#include "ds41_config.h"
#include "ds41_force_prefill_fast.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::prefix_resume {

// Page-aligned for both ratios: 64 entries per page, ratio 2 -> 128 positions.
inline constexpr int32_t kGranule = 128;
// Encoder cone: (window - 1) * encoder layers.
inline constexpr int32_t kEncoderCone = (kSwaWindow - 1) * kNumEncoderLayers;            // 2540
// Exact CED L20 window tail (ced_exact_win_tail_for_layer(20)).
inline constexpr int32_t kCedExactTrapRows = kSwaWindow + (kSwaWindow - 1) * (kNumLayers - 1 - 20); // 2541
// Conservative trapezoid rows (also covers DS41_CED_EXACT_TRIM=0: ced_keep_tail_for_layer(20)).
inline constexpr int32_t kTrapRows = 2560;
// Exact minimum replay (no alignment): 5081. Conservative: 5100.
inline constexpr int32_t kExactMinReplay = kEncoderCone + kCedExactTrapRows;            // 5081
inline constexpr int32_t kMinReplay = kEncoderCone + kTrapRows;                         // 5100
// Largest chunk of the small class. Since v0.12.0 a text chunk of this size runs the prefill kernels at
// every row count (29_decode_forward.cuh, force_prefill_class), and from kSpMinRows rows on it runs
// them sharded over the ranks, with the same bits. A vision chunk below kSpMinRows rows and a
// prompt-logprob tail of <= 192 rows still run decode-style kernels. With DS41_PREFIX_MICRO_CONT (the
// default) the gates below count the rows of a small text chunk as rows of the full class. With 0 they
// treat all of them as a class of their own.
inline constexpr int32_t kBinvSmallMaxM = 1024;

// Smallest chunk that runs sequence-parallel prefill (SP), which splits its rows over the ranks.
// The runtime and the Engram store must agree on it: the store gives a rank only its own quarter of an
// SP chunk, and a runtime that read all rows would find zeros. Both use this function, and the value
// is part of the startup agreement.
// DS41_SP_MIN_M: unset or empty -> 640, otherwise at least 256. BINV=1 never goes below 640: every
// rank then has at least 158 rows, and small-batch kernels end at 128. DS41_SP_MIN_M=1025 brings back
// the threshold used before v0.13.0.
// DS41_FORCE_PREFILL_FAST bit 16 lowers both the default and the bound of BINV=1 to 256 rows. It is opt-in on
// four ranks and on by default on three (force_prefill_fast::sp256_on): four prompts of about 150 tokens
// make one chunk of about 600 rows, and three ranks would otherwise each compute all of it. A rank then has
// 62 rows or more. All of them run the prefill class, so no small-batch kernel is involved.
// A DS41_SP_MIN_M that is set still counts.
// `world` has no default, so that no caller falls back to the four-rank limit. Without BINV it has no effect.
inline constexpr int32_t kSpMinRows = 640;
inline int32_t sp_min_rows_from_env(bool binv, int world) noexcept {
    const char* e = std::getenv("DS41_SP_MIN_M");
    const bool sp256 = binv && force_prefill_fast::sp256_on(world);
    const int32_t lowest = sp256 ? force_prefill_fast::kSp256MinRows : kSpMinRows;
    const int32_t m = (!e || e[0] == '\0') ? lowest : std::max(256, std::atoi(e));
    return binv ? std::max(lowest, m) : m;
}

// Prefill kernel-dispatch thresholds by chunk rows M (rank-consistent: from env + cluster
// capabilities, reported by Ds41Tp4Runtime::prefix_resume_dispatch_thresholds()).
//   - M <= kBinvSmallMaxM: BINV small-M regime (see above) -- never mixed with the
//     larger chunks.
//   - M >= sp_min_m: sequence-parallel prefill (sp_min_rows_from_env).
//   - M >= pp_min_m: dual-microbatch ping-pong eligible (DS41_PREFILL_PINGPONG_MIN_M, 3584).
// Level 2 only pairs chunks of the SAME class (see plan_cone / Provenance).
//   - M >= kernel_min_m: the W1/W3 MoE GEMM, the MoE AllGather layout and the fused FFN norm are
//     the ones a full chunk runs (they switch at 4,096 rows). The bound was introduced after
//     a four-node mismatch at 4,077 rows; its cause was the Engram dedup bug (test_engram_sp_dedup_host), not a kernel.
//     tests/test_prefill_thresholds_host.cpp records all thresholds.
// This is the compiled class, above every automatic kernel switch. Since v0.12.0 the engine lowers
// it to kDefaultClassMinRows: cached turns of that class matched cold prefills on four nodes (22/22, GLP).
inline constexpr int32_t kKernelClassMinRows = 4096;
// First chunk size above the BINV small-M regime; no class may start lower.
inline constexpr int32_t kDefaultClassMinRows = kBinvSmallMaxM + 1;
// DS41_PREFIX_CLASS_MIN_M: unset or empty -> 1025; positive -> max(1025, value); anything else -> 0,
// no override, i.e. the compiled 4,096-row class (rollback). Part of the startup agreement.
inline int32_t class_min_override_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_CLASS_MIN_M");
    if (!e || e[0] == '\0') return kDefaultClassMinRows;
    const int v = std::atoi(e);
    return (v > 0) ? std::max(kDefaultClassMinRows, v) : 0;
}
struct DispatchThresholds {
    int32_t sp_min_m = kSpMinRows;
    int32_t pp_min_m = 3584;
    int32_t kernel_min_m = kKernelClassMinRows;
};
// Applies class_min_override_from_env() to the runtime's thresholds.
inline constexpr DispatchThresholds with_class_min(DispatchThresholds th, int32_t override_m) noexcept {
    if (override_m > 0) {
        th.kernel_min_m = override_m;
        th.pp_min_m = std::min(th.pp_min_m, override_m); // a value below 3,584 must take effect too
    }
    return th;
}
inline constexpr uint32_t dispatch_class(int64_t m, const DispatchThresholds& th) noexcept {
    return (m > 1024 ? 1u : 0u) | (m >= th.sp_min_m ? 2u : 0u) | (m >= th.pp_min_m ? 4u : 0u) |
           (m >= th.kernel_min_m ? 8u : 0u);
}

// Smallest chunk in the class of a full chunk of `chunk` rows (for the startup log).
inline constexpr int32_t class_min_rows(int32_t chunk, const DispatchThresholds& th) noexcept {
    int32_t lo = kBinvSmallMaxM + 1;
    for (const int32_t t : {th.sp_min_m, th.pp_min_m, th.kernel_min_m}) {
        if (t <= chunk && t > lo) lo = t;
    }
    return lo;
}

static_assert(kEncoderCone == 2540, "encoder cone");
static_assert(kCedExactTrapRows == 2541, "CED L20 exact window tail");
static_assert(kTrapRows >= kCedExactTrapRows, "conservative trapezoid must cover the exact one");
static_assert(kGranule % 2 == 0, "pairs must stay whole");

enum : int32_t {
    kLevelOff     = 0,
    kLevelStrict  = 1,
    kLevelCone    = 2,
    kLevelL20     = 3, // DS41_L20_CKPT (include/ds41_l20_ckpt.hpp); never a DS41_PREFIX_RESUME setting
};

// DS41_PREFIX_RESUME: unset or empty -> 2 (cone-minimal, default), 0 off, 1 strict,
// 2 cone-minimal. Anything else -> off. Only acts with DS41_PREFIX_PARK=1.
inline int32_t level_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_RESUME");
    if (!e || !*e) return kLevelCone;
    if (std::strcmp(e, "1") == 0) return kLevelStrict;
    if (std::strcmp(e, "2") == 0) return kLevelCone;
    return kLevelOff;
}

constexpr int32_t floor_to(int32_t v, int32_t g) noexcept {
    return (g <= 0 || v <= 0) ? 0 : (v / g) * g;
}

// Longest common token prefix.
inline int32_t common_prefix_len(const int32_t* a, size_t na, const int32_t* b, size_t nb) noexcept {
    if (!a || !b) return 0;
    const size_t n = std::min(na, nb);
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int32_t>(std::min<size_t>(i, static_cast<size_t>(INT32_MAX)));
}

// Which positions of a slot hold compressed entries whose bytes provably equal
// what a cold prefill (of any prompt sharing those tokens) would write.
struct Provenance {
    // Level 1: [0, strict_end) was produced by contiguous single-slot chunks
    // [kC, (k+1)C) with M == C that were neither final nor touched by the CED
    // trapezoid of their own prefill. strict_chunk records C.
    int32_t strict_end    = 0;
    int32_t strict_chunk  = 0;
    bool    strict_frozen = false; // no further extension (state not cold-equivalent)
    // Level 2: [0, relaxed_end) was produced by contiguous single-slot prefill
    // chunks whose dispatch class equals that of a full chunk C (see dispatch_class).
    // DS41_PREFIX_MICRO_CONT: a chunk of <= 1024 rows that ran the prefill kernels counts as such a
    // chunk. Those are the forced continuations and every other text chunk (see kBinvSmallMaxM).
    int32_t relaxed_end   = 0;

    void reset() noexcept { *this = Provenance{}; }

    // After an existing PREFIX_PARK checkpoint adoption at `len` (or any
    // truncation): entries below len are untouched, the next chunk starts at
    // len (not chunk-aligned), so strict extension stops.
    void adopt_checkpoint(int32_t len) noexcept {
        if (len < 0) len = 0;
        strict_end = std::min(strict_end, floor_to(len, std::max(1, strict_chunk)));
        relaxed_end = std::min(relaxed_end, len);
        strict_frozen = true;
    }

    // Called on rank 0 after every successful single-slot prefill forward. `small_prefill_class`:
    // DS41_PREFIX_MICRO_CONT is on and the chunk, if it has <= 1024 rows, ran the prefill kernels on
    // every layer (forced or a text chunk). Larger chunks ignore it.
    void observe_prefill_chunk(int32_t pos0, int32_t m, int32_t prompt_total_len, int32_t chunk_c,
                               const DispatchThresholds& th = DispatchThresholds{},
                               bool small_prefill_class = false) noexcept {
        if (pos0 < 0 || m <= 0) return;
        const int64_t end = static_cast<int64_t>(pos0) + m;
        // Level 1.
        if (!strict_frozen && chunk_c > 0 && m == chunk_c && (pos0 % chunk_c) == 0 &&
            (strict_chunk == 0 || strict_chunk == chunk_c) &&
            pos0 <= strict_end && end > strict_end &&
            end + kTrapRows <= static_cast<int64_t>(prompt_total_len)) {
            strict_end = static_cast<int32_t>(end);
            strict_chunk = chunk_c;
        }
        // Level 2.
        const bool full_class = (m > kBinvSmallMaxM)
            ? (chunk_c > 0 && dispatch_class(m, th) == dispatch_class(chunk_c, th))
            : small_prefill_class;
        if (full_class && pos0 <= relaxed_end && end > relaxed_end) {
            relaxed_end = static_cast<int32_t>(std::min<int64_t>(end, INT32_MAX));
        }
    }
};

struct Plan {
    bool    found        = false;
    int32_t level        = kLevelOff;
    int32_t replay_start = 0; // s: first recomputed position (prefill_done = s)
    int32_t keep_len     = 0; // w: donor entries [0, w) kept, writes in [s, w) redirected
    int32_t prompt_len   = 0; // P
    int32_t lcp          = 0; // d
    // Rows of the first replay chunk. It always ends on a cold chunk boundary (a multiple of
    // C) or at P, so every later replay chunk is identical to the cold run's chunk.
    int32_t first_chunk  = 0;
    // kLevelL20 only: as in CkptGateResult.
    bool    micro               = false;
    bool    force_prefill_class = false;

    int32_t replay_rows() const noexcept { return found ? (prompt_len - replay_start) : 0; }
};

struct Inputs {
    int32_t lcp          = 0;     // d = common prefix of donor tokens and the new prompt
    int32_t prompt_len   = 0;     // P
    int32_t donor_len    = 0;     // tokens held by the donor slot (seq_len at park)
    int32_t chunk        = 0;     // engine max_prefill_chunk C
    Provenance prov{};
    DispatchThresholds disp{};
};

// Shared preconditions. A plan always has s >= kGranule, s % kGranule == 0,
// w % kGranule == 0, s + kEncoderCone <= w, w <= min(d, donor_len), P - s >= kMinReplay,
// a first replay chunk of M1 > kBinvSmallMaxM rows that ends on a cold chunk boundary
// (or at P) and covers the whole kept window (w <= s + M1).
inline bool plan_invariants_hold(const Plan& p, const Inputs& in) noexcept {
    if (!p.found) return true;
    const int32_t s = p.replay_start, w = p.keep_len, m1 = p.first_chunk;
    const int32_t b1 = s + m1;
    return s >= kGranule && (s % kGranule) == 0 && (w % kGranule) == 0 &&
           s + kEncoderCone <= w && w <= in.lcp && w <= in.donor_len &&
           in.lcp <= in.prompt_len && in.prompt_len - s >= kMinReplay &&
           m1 > kBinvSmallMaxM && m1 <= in.chunk && w <= b1 &&
           dispatch_class(m1, in.disp) == dispatch_class(in.chunk, in.disp) &&
           (b1 == in.prompt_len || (in.chunk > 0 && (b1 % in.chunk) == 0)) &&
           (in.chunk % 2) == 0;
}

inline bool common_inputs_ok(const Inputs& in) noexcept {
    return in.chunk >= kTrapRows + kGranule && (in.chunk % kGranule) == 0 &&
           in.prompt_len > 0 && in.lcp > 0 && in.lcp <= in.prompt_len &&
           in.lcp <= in.donor_len;
}

// Level 1: s = k*C; donor chunks 0..k and cold chunks 0..k share the signature
// (jC, C, non-final, non-trapezoid); the kept entries [s, w) come from donor
// chunk k whose rows < w are token-identical with the new prompt.
inline Plan plan_strict(const Inputs& in) noexcept {
    Plan p;
    p.prompt_len = in.prompt_len;
    p.lcp = in.lcp;
    if (!common_inputs_ok(in)) return p;
    const int32_t C = in.chunk;
    if (in.prov.strict_chunk != C || in.prov.strict_end < 2 * C) return p;
    const int32_t dw = floor_to(std::min(in.lcp, in.donor_len), kGranule);
    // kC + (kEncoderCone rounded to granule) <= dw
    const int32_t cone_g = ((kEncoderCone + kGranule - 1) / kGranule) * kGranule; // 2560
    if (dw < cone_g) return p;
    int64_t k = (dw - cone_g) / C;
    k = std::min<int64_t>(k, in.prov.strict_end / C - 1);
    const int64_t cold_limit = static_cast<int64_t>(in.prompt_len) - kTrapRows; // (k+1)C <= P - trap
    if (cold_limit < 2LL * C) return p;
    k = std::min<int64_t>(k, cold_limit / C - 1);
    if (k < 1) return p;
    const int32_t s = static_cast<int32_t>(k * C);
    const int32_t w = std::min<int32_t>(dw, static_cast<int32_t>((k + 1) * C));
    p.found = true;
    p.level = kLevelStrict;
    p.replay_start = s;
    p.keep_len = w;
    p.first_chunk = C; // (k+1)C <= P - kTrapRows < P
    if (!plan_invariants_hold(p, in)) p = Plan{};
    return p;
}

// Level 2: IDEAS-PREFILL A1 with page-aligned s and w, plus chunk-regime parity.
//
// TP4 finding (2026-12-17, doc17k_new_question): with natural chunking from s, a cold run whose
// LAST chunk is short (P = 16384 + 648) computes those rows in the BINV small-M regime
// (M <= 1024: different kernels, ced_force_prefill off), while the replay computed them inside
// one 5128-row chunk (prefill regime) -> different bits. The M-invariance assumption only holds
// within one regime. Fix: the first replay chunk ends on the next cold chunk boundary, so every
// later replay chunk is IDENTICAL to the cold chunk (whatever its regime), and only the first
// chunk differs in shape -- it and the cold chunk containing its rows both have M > 1024. The
// kept window [s, w) must lie inside that first chunk (donor entries in a later cold chunk could
// sit in a small-M cold chunk), so w <= s + M1.
inline Plan plan_cone(const Inputs& in) noexcept {
    Plan p;
    p.prompt_len = in.prompt_len;
    p.lcp = in.lcp;
    if (!common_inputs_ok(in)) return p;
    const int32_t C = in.chunk;
    const int32_t P = in.prompt_len;
    const int32_t w0 = floor_to(std::min({in.lcp, in.donor_len, in.prov.relaxed_end}), kGranule);
    if (w0 <= 0) return p;
    int32_t s = floor_to(std::min(w0 - kEncoderCone, P - kMinReplay), kGranule);
    for (; s >= kGranule; s -= kGranule) {
        const int64_t next = (static_cast<int64_t>(s) / C + 1) * C;  // next cold chunk boundary
        const int32_t b1 = static_cast<int32_t>(std::min<int64_t>(next, P));
        const int32_t m1 = b1 - s;
        const int32_t w = std::min(w0, floor_to(b1, kGranule));
        if (m1 <= kBinvSmallMaxM || s + kEncoderCone > w) continue;
        // Dispatch parity: the lead-in chunk, the cold chunk holding its rows (and the kept
        // donor rows) and a full chunk must share one kernel-dispatch class.
        const int64_t cold_start = (static_cast<int64_t>(s) / C) * C;
        const int64_t m_cold = std::min<int64_t>(C, P - cold_start);
        const uint32_t cls = dispatch_class(C, in.disp);
        if (dispatch_class(m1, in.disp) != cls || dispatch_class(m_cold, in.disp) != cls) continue;
        p.found = true;
        p.level = kLevelCone;
        p.replay_start = s;
        p.keep_len = w;
        p.first_chunk = m1;
        break;
    }
    if (!plan_invariants_hold(p, in)) {
        Plan none;
        none.prompt_len = in.prompt_len;
        none.lcp = in.lcp;
        return none;
    }
    return p;
}

// Best plan for `level`: level 2 also accepts a strict plan if it replays fewer rows.
inline Plan plan_best(int32_t level, const Inputs& in) noexcept {
    if (level == kLevelStrict) return plan_strict(in);
    if (level != kLevelCone) return Plan{};
    Plan a = plan_cone(in);
    Plan b = plan_strict(in);
    if (!a.found) return b;
    if (!b.found) return a;
    return (b.replay_start > a.replay_start) ? b : a;
}

// The resume of one submit: a plan and the slot it starts from.
struct ResumeChoice {
    Plan    plan{};
    int32_t donor  = -1;
    bool    unsafe = false; // DS41_PREFIX_RESUME_VALIDATION only
};
// The plans that a submit replaced by a better one, for when it cannot use that one. A Layer-20 plan takes the
// place of a replay plan, and a running donor or a hold (DS41_PREFIX_INFLIGHT_SHARE) that of either. After the
// last of them comes the checkpoint match, then a cold prefill.
class ResumeFallbacks {
public:
    void displace(const ResumeChoice& c) noexcept {
        if (c.plan.found && n_ < left_.size()) left_[n_++] = c;
    }
    // Some rank voted `refused` down. A Layer-20 plan is followed by the replay plan it displaced. After any
    // other plan the submit tries no second resume.
    void voted_down(const Plan& refused) noexcept {
        if (refused.level != kLevelL20) n_ = 0;
    }
    // Donor of the next plan, -1 if there is none.
    int32_t donor() const noexcept { return n_ > 0 ? left_[n_ - 1].donor : -1; }
    // The next plan whose donor is still parked. Not found if there is none.
    template <class IsParked>
    ResumeChoice take(IsParked&& is_parked) {
        while (n_ > 0) {
            const ResumeChoice c = left_[--n_];
            if (is_parked(c.donor)) return c;
        }
        return {};
    }

private:
    std::array<ResumeChoice, 2> left_{};
    size_t n_ = 0;
};

// Startup-agreement capability: folded into the startup protocol revision whenever resume is
// enabled, so a peer without (or with a different) resume protocol fails closed at boot.
// Version 4: CMD_ADOPT_PARKED also carries kAdoptFlagShare (DS41_PREFIX_SHARE) and truncation
// copies a shared tail page before appending into it.
// Version 5: a plain (consuming) CMD_ADOPT_PARKED also runs the all-rank vote, so the tag is
// folded in whenever prefix parking is on (`park`).
// Version 6: CMD_FORWARD bit 21 (kFwdFlagVisionClass, DS41_PREFIX_XMODAL).
// Version 7: all-rank CMD_ADOPT_PARKED admission runs a pre-flush boundary vote before run_resume_admission.
// Version 8: CMD_FORWARD bit 24 (kFwdFlagForcePrefillClass, DS41_PREFIX_MICRO_CONT).
// Ranks that disagree about one of these toggles fail at boot. Each has its own bit:
//   0x00100000 share, 0x00200000 park,
//   0x00400000 inflight (DS41_PREFIX_INFLIGHT_SHARE, only with level > 0): a CMD_ADOPT_PARKED resume
//              may name a live donor slot; the wire format is the same,
//   0x00800000 micro (DS41_PREFIX_MICRO_CONT).
inline constexpr uint64_t kResumeProtoVersion = 8;
inline constexpr uint64_t startup_proto_tag(int32_t level, bool share = false, bool park = false,
                                            bool inflight = false, bool micro = false) noexcept {
    return (level <= 0 && !share && !park && !micro)
               ? 0ULL
               : (0x5052534D00000000ULL | (kResumeProtoVersion << 8) |
                  (static_cast<uint64_t>(level < 0 ? 0 : (level & 0xFF)) << 24) | (share ? 0x00100000ULL : 0ULL) |
                  (park ? 0x00200000ULL : 0ULL) | ((inflight && level > 0) ? 0x00400000ULL : 0ULL) |
                  (micro ? 0x00800000ULL : 0ULL));
}

// All-rank admission protocol for a resume (CMD_ADOPT_PARKED + kAdoptFlagResume): every rank
// applies the share/arm locally (exceptions count as failure), then all ranks exchange one vote.
//   transport failed            -> Fatal (the mesh is unusable, as for any failed collective)
//   transport ok, all ranks ok  -> Commit
//   transport ok, any rank fail -> RollbackLocal: every rank resets the child locally (drops the
//                                  page references; the donor is never modified) and rank 0 takes
//                                  the RESUME=0 path for the request.
enum class ResumeVote : uint8_t { kCommit = 0, kRollbackLocal = 1, kFatal = 2 };
inline constexpr ResumeVote resume_vote_outcome(bool transport_ok, bool all_ranks_ok) noexcept {
    return !transport_ok ? ResumeVote::kFatal : (all_ranks_ok ? ResumeVote::kCommit : ResumeVote::kRollbackLocal);
}

// Full admission protocol, identical on every rank (rank 0 and workers run it for the same
// CMD_ADOPT_PARKED). Two collective votes keep every rank on the same outcome:
//   1. apply locally, vote.  all ok -> kCommitted.
//   2. otherwise every rank resets the child locally and votes again on the reset result
//      (rollback acknowledgement). all ok -> kRolledBack (rank 0 takes the RESUME=0 path).
//   Any failed vote transport, or any rank failing its reset -> kFatal on EVERY rank.
// `apply()` and `reset()` return bool and may throw (a throw counts as failure);
// `vote(bool local, bool* all_ok)` returns false when the transport failed.
enum class ResumeAdmission : uint8_t { kCommitted = 0, kRolledBack = 1, kFatal = 2 };
template <class Apply, class Vote, class Reset>
ResumeAdmission run_resume_admission(Apply&& apply, Vote&& vote, Reset&& reset) {
    bool local_ok = false;
    try { local_ok = apply(); } catch (...) { local_ok = false; }
    bool all_ok = false;
    bool transport_ok = false;
    try { transport_ok = vote(local_ok, &all_ok); } catch (...) { transport_ok = false; }
    switch (resume_vote_outcome(transport_ok, all_ok)) {
        case ResumeVote::kCommit: return ResumeAdmission::kCommitted;
        case ResumeVote::kFatal: return ResumeAdmission::kFatal;
        case ResumeVote::kRollbackLocal: break;
    }
    bool reset_ok = false;
    try { reset_ok = reset(); } catch (...) { reset_ok = false; }
    bool all_reset = false;
    try { transport_ok = vote(reset_ok, &all_reset); } catch (...) { transport_ok = false; }
    return (transport_ok && all_reset) ? ResumeAdmission::kRolledBack : ResumeAdmission::kFatal;
}

// Wire encoding of a resume inside CMD_ADOPT_PARKED: hdr.flags = kAdoptFlagResume,
// hdr.count = the NEW (child) slot, payload int32 {replay_start, keep_len, donor_slot}.
// The donor stays parked and unchanged; the child references its pages [0, keep_len).
inline constexpr uint32_t kAdoptFlagResume = 0x00010000u;
// DS41_PREFIX_SHARE: non-consuming checkpoint adoption. hdr.flags = kAdoptFlagShare | ckpt_id,
// hdr.count = the NEW (child) slot, payload int32 {hit_len, hit_len, donor_slot}. The child gets
// the donor's whole pages below hit (shared), a private copy of the partial tail page and the
// donor's checkpoint snapshot; the donor stays parked and unchanged.
inline constexpr uint32_t kAdoptFlagShare = 0x00020000u;
// DS41_L20_CKPT: resume from a Layer-20 checkpoint of the donor. Payload int32 {boundary, prompt_len, donor_slot}.
// Ranks agree at startup on ds41::l20_ckpt::startup_tag, so only peers that know this flag receive it.
inline constexpr uint32_t kAdoptFlagL20 = 0x00040000u;
inline constexpr uint32_t kAdoptFlagMask = kAdoptFlagResume | kAdoptFlagShare | kAdoptFlagL20;
inline constexpr bool adopt_has_payload(uint32_t flags) noexcept { return (flags & kAdoptFlagMask) != 0u; }

// DS41_PREFIX_SHARE (default 1; "0" = consuming adoption as before).
inline bool share_enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_SHARE");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}

// DS41_PREFIX_MICRO_CONT (default 1; "0" = replay as before): a checkpoint continuation of <= 1024
// rows may run from the prompt-end checkpoint in the kernel class of the cold run
// (micro_continuation_gate).
inline bool micro_cont_enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_MICRO_CONT");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}
// True if the variable is set to anything but "0". Only then is a configuration that cannot run it
// worth a warning.
inline bool micro_cont_requested_in_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_MICRO_CONT");
    return e && *e && std::strcmp(e, "0") != 0;
}
// Strict opt-in ("1") used for three-rank continuation so malformed values like "false" never activate it.
inline bool micro_cont_strict_opt_in_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_MICRO_CONT");
    return e && std::strcmp(e, "1") == 0;
}
// What the toggle needs: prefix parking, and kernels whose per-row results do not depend on the
// chunk size (BINV exact math, CED with the exact trim).
//
// DS41_PREFILL_CUBLASLT may be on. A chunk of up to 2,048 rows never enters cuBLASLt
// (PrefillCublasLtBlockGuard), so a continuation chunk of <= 1,024 rows runs the native prefill
// kernels. The cold chunk that covers its rows may have used cuBLASLt (more than 1,024 rows on one
// rank), so both must round alike. The default 1,025-row class already relies on this for longer
// continuations. make test-prefix-micro-cont-cublaslt-gpu compares the bytes.
inline constexpr bool micro_cont_supported(bool park, bool binv_exact, bool ced_exact) noexcept {
    return park && binv_exact && ced_exact;
}
// The decoder tail of the exact trim. Four ranks need Cyclic-4 (DS41_CED_CYCLIC4_SP=1, the default). Three
// ranks have no Cyclic-4 and crop the tail in blocks. Short continuations use the same kernels there, but
// no test on three nodes has compared their bits yet, so they run only when `requested`
// (DS41_PREFIX_MICRO_CONT=1 or DS41_L20_CKPT=1 is set). Otherwise such a turn replays about 5K rows.
inline constexpr bool micro_cont_tail_ok(bool has_cyclic4, bool cyclic4_on, bool requested) noexcept {
    return has_cyclic4 ? cyclic4_on : requested;
}

// The ranks of the cluster. Without sequence-parallel prefill several ranks run other mHC kernels in a cold chunk than
// in a forced one, so they need it, and a tail that qualifies. One rank shares neither chunks nor tails: its cold chunks
// of any size run the kernels of a forced one, or kernels that round alike.
inline constexpr bool micro_cont_ranks_ok(int world, bool sp_prefill, bool tail_ok) noexcept {
    return world == 1 || (sp_prefill && tail_ok);
}

// CMD_FORWARD bit 24 (kFwdFlagForcePrefillClass in the engine).
inline constexpr uint32_t kForwardFlagForcePrefillClass = 1u << 24;
// Chunks that may carry it: 1..1024 prompt rows inside [0, prompt_total_len).
inline constexpr bool force_prefill_rows_ok(int64_t rows, int64_t pos0, uint64_t prompt_total_len) noexcept {
    return rows >= 1 && rows <= kBinvSmallMaxM && pos0 >= 0 && prompt_total_len > 0 &&
           static_cast<uint64_t>(pos0 + rows) <= prompt_total_len;
}
// Worker check of a CMD_FORWARD header, before its arrays are read. `excluded`: the flags that never
// go with the bit. A frame without the bit always passes.
inline constexpr bool force_prefill_wire_ok(uint32_t flags, uint32_t excluded, uint32_t rows,
                                            uint32_t prompt_total_len) noexcept {
    return (flags & kForwardFlagForcePrefillClass) == 0u ||
           ((flags & excluded) == 0u && force_prefill_rows_ok(rows, 0, prompt_total_len));
}

// A checkpoint can be shared only from a copied (host) snapshot of exactly the hit length:
// a resident (zero-copy) snapshot lives in the donor's own slot buffers.
inline constexpr bool share_snapshot_eligible(bool valid, bool resident, int32_t snap_len, int32_t hit_len) noexcept {
    return valid && !resident && hit_len > 0 && snap_len == hit_len;
}

// Admission: serve a checkpoint match by a share (DS41_PREFIX_SHARE) when no resume plan is
// chosen; recomputed whenever the resume plan is abandoned and the checkpoint match restored.
inline constexpr bool share_plan_wanted(bool resume_found, bool park_found, bool has_vision, bool enabled,
                                        bool snapshot_ok, bool history_ok) noexcept {
    return !resume_found && park_found && !has_vision && enabled && snapshot_ok && history_ok;
}

// Tokens a child holds through whole pages shared with its donor (counted once in the parked
// budget while both are parked): all sources page-aligned below `len`.
inline constexpr int32_t shared_prefix_tokens(int32_t len) noexcept {
    return len <= 0 ? 0 : (len / (2 * 64)) * (2 * 64);
}

// Extra holders per physical KV page (Ds41KvPool). A page normally has exactly one holder
// (the slot whose page table lists it). share() adds holders; release() returns true only
// when the last holder lets go, i.e. when the page must go back to the free list.
class PageShareCounts {
public:
    bool active() const noexcept { return !extra_.empty(); }
    void init(int32_t total_pages) { if (extra_.empty() && total_pages > 0) extra_.assign(static_cast<size_t>(total_pages), 0u); }
    void clear() noexcept { extra_.clear(); extra_.shrink_to_fit(); }
    bool can_add(int32_t pg) const noexcept {
        return pg >= 0 && static_cast<size_t>(pg) < extra_.size() && extra_[static_cast<size_t>(pg)] < 0xFFFFu;
    }
    void add(int32_t pg) noexcept { if (can_add(pg)) ++extra_[static_cast<size_t>(pg)]; }
    bool release(int32_t pg) noexcept {
        if (pg < 0) return false;
        if (static_cast<size_t>(pg) < extra_.size() && extra_[static_cast<size_t>(pg)] > 0u) {
            --extra_[static_cast<size_t>(pg)];
            return false;
        }
        return true;
    }
    int refs(int32_t pg) const noexcept {
        return (pg >= 0 && static_cast<size_t>(pg) < extra_.size()) ? extra_[static_cast<size_t>(pg)] : 0;
    }
private:
    std::vector<uint16_t> extra_;
};

// A consuming adoption truncates the slot to `entries` compressed entries of a source and then
// appends from there. It is safe only if no page from index floor(entries / 64) on (the page the
// next append writes into, and every page the truncation releases) has another holder: those
// pages are then freed or written by this slot alone, and the admission budget's credit for
// them is real.
inline bool pages_shared_from(const std::vector<int32_t>& table, int32_t entries, const PageShareCounts& sc) noexcept {
    if (!sc.active() || entries < 0) return false;
    for (size_t i = static_cast<size_t>(entries / 64); i < table.size(); ++i) {
        if (table[i] >= 0 && sc.refs(table[i]) > 0) return true;
    }
    return false;
}

// Do two slots hold the same physical page of a source?
inline bool share_a_page(const std::vector<int32_t>& a, const std::vector<int32_t>& b, const PageShareCounts& sc) noexcept {
    if (!sc.active()) return false;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) { // shared pages keep their place in the table
        if (a[i] >= 0 && a[i] == b[i] && sc.refs(a[i]) > 0) return true;
    }
    return false;
}

// Pages a child shares with its donor for keep length `len` (64 entries per page).
inline constexpr int32_t shared_pages_for(int32_t len) noexcept {
    int32_t pages = 0;
    for (int src = 0; src < kNumKvSources; ++src) pages += (len / kKvCompressRatios[src]) / 64;
    return pages;
}

// Prefill work in layer-rows for the last n rows of a prompt: all 20 encoder layers run on
// every row; decoder layer L (CED exact trim) runs on min(n, W_in(L)) rows with
// W_in(L) = 128 + 127 * (39 - L). Used to compare a checkpoint continuation (n = P - hit)
// with a resume replay (n = P - s): the resume must be strictly cheaper.
inline constexpr int64_t prefill_cost_rows(int64_t n) noexcept {
    if (n <= 0) return 0;
    int64_t c = static_cast<int64_t>(kNumEncoderLayers) * n;
    for (int L = kNumEncoderLayers; L < kNumLayers; ++L) {
        const int64_t w = kSwaWindow + static_cast<int64_t>(kSwaWindow - 1) * (kNumLayers - 1 - L);
        c += (n < w) ? n : w;
    }
    return c;
}

// ============================================================================
// Checkpoint exactness gate.
//
// A checkpoint continuation prefills [hit, P) in its own chunks. Until v0.12.0 a chunk of at most
// 1,024 rows ran the small-M kernel set under BINV=1 (no SP, no forced prefill kernels, M-dependent
// splits) while a cold prefill computed the same rows inside a larger chunk: different bits (four
// nodes: 20/24 small continuations diverged from DS41_PREFIX_PARK=0, every continuation > 1,024 rows
// matched). Text chunks now run the prefill kernels, and DS41_PREFIX_MICRO_CONT (default 1) admits
// short continuations and cached rows from short chunks (micro_continuation_gate). For everything
// else, and with the toggle off, the gate admits a checkpoint only where the level-2 resume rule holds:
//   - exact full-prompt hit (hit == P): only a prompt-end checkpoint (ckpt 0). A finish-end ckpt 1
//     holds decode-written rows, which a cold prefill never produces.
//   - continuation (hit < P):
//       * provenance: the slot's rows [0, hit) come from full-chunk-class prefill chunks
//         (Provenance::relaxed_end >= hit), so rows in the cold chunk holding `hit` match;
//       * the cold run's final chunk of P is in the full-chunk class (rows of the continuation
//         and the parked rows of that chunk are computed in one class by both runs);
//       * every continuation chunk is in the full-chunk class (>= 1,025 rows with defaults): the
//         first chunk is sized so that no tail chunk falls below the class (returned as
//         first_chunk; later chunks are min(rest, C) like every long prefill).
// Anything else is redirected: the request takes a resume plan if one exists, else a cold prefill.
// ============================================================================
enum class CkptGate : uint8_t {
    kAllow = 0,
    kNotPromptEnd = 1,        // exact hit on a finish-end (decode) checkpoint
    kProvenance = 2,          // rows below hit not all from full-class prefill chunks
    kContinuationClass = 3,   // continuation would need a chunk outside the full-chunk class
    kColdFinalClass = 4,      // the cold run's final chunk of P is outside the full-chunk class
    kBadInputs = 5,
    kImage = 6,               // an image of the prompt or the donor differs below hit (ds41_prefix_image.hpp)
    kVisionClass = 7,         // a cold chunk below hit is a vision chunk for only one of the two prompts
};

inline const char* ckpt_gate_reason(CkptGate g) noexcept {
    switch (g) {
        case CkptGate::kAllow: return "allow";
        case CkptGate::kNotPromptEnd: return "exact_hit_not_prompt_end";
        case CkptGate::kProvenance: return "provenance_below_hit";
        case CkptGate::kContinuationClass: return "small_continuation";
        case CkptGate::kColdFinalClass: return "cold_final_chunk_class";
        case CkptGate::kImage: return "image_mismatch";
        case CkptGate::kVisionClass: return "vision_chunk_class";
        default: return "bad_inputs";
    }
}

struct CkptGateResult {
    CkptGate verdict = CkptGate::kBadInputs;
    int32_t first_chunk = 0; // rows of the first continuation chunk (0 for an exact hit)
    bool micro = false;               // a continuation of <= 1024 rows (DS41_PREFIX_MICRO_CONT)
    bool force_prefill_class = false; // run the first chunk with the prefill kernels
    bool allowed() const noexcept { return verdict == CkptGate::kAllow; }
};

// Chunk rows the engine's long-prefill lane uses after the first chunk (ds41_sched.hpp).
inline constexpr int32_t long_lane_chunk(int32_t chunk) noexcept { return (chunk / 2) * 2; }

// True if a continuation of `rows` rows starting with a `first`-row chunk keeps every chunk in
// class `cls` (first, then min(rest, long_lane_chunk(C)) chunks).
inline bool continuation_chunks_in_class(int32_t rows, int32_t first, int32_t chunk, uint32_t cls,
                                         const DispatchThresholds& th) noexcept {
    const int32_t c = long_lane_chunk(chunk);
    if (first <= 0 || first > chunk || first > rows || c <= 0) return false;
    if (dispatch_class(first, th) != cls) return false;
    int32_t rest = rows - first;
    while (rest > 0) {
        const int32_t m = std::min(rest, c);
        if (dispatch_class(m, th) != cls) return false;
        rest -= m;
    }
    return true;
}

// DS41_PREFIX_MICRO_CONT: continuation of 1..1024 rows from the prompt-end checkpoint.
//
// Let B be the first row of the cold run's last chunk and F = P - B its rows. Every recomputed row
// must run in the class of the cold chunk that covers it, and every kept row must have been written
// in that class:
//   hit <  B:  the continuation crosses B. [hit, B) belongs to a full cold chunk: the first chunk is
//              B - hit rows, FORCED. [B, P) is the cold run's own last chunk.
//   hit == B:  F <= 1024 and the continuation is the cold run's own last chunk (same rows, same M):
//              NOT forced.
//   hit >  B, F in the full-chunk class (th.kernel_min_m, i.e. DS41_PREFIX_CLASS_MIN_M, default
//              1,025): FORCED.
//   hit >  B, F <= 1024: FORCED. The cold chunk is a text chunk, which runs the same kernels at every
//              row count since v0.12.0. (Decode-style kernels, before that and still for vision
//              chunks, are not M-invariant: on one GB10, 616 + 270 rows gave other L38/L39 rings and
//              logits than 886 rows, 17,000 -> 17,270.)
//   hit >  B, F between the two (only with DS41_PREFIX_CLASS_MIN_M above 1,025): refused.
// Every row below hit must come from such chunks (Provenance::relaxed_end). Text prompts only: the
// caller turns the rule off for prompts with images.
inline CkptGateResult micro_continuation_gate(int32_t ckpt_id, int32_t hit, int32_t prompt_len, int32_t chunk,
                                              const Provenance& prov, const DispatchThresholds& th) noexcept {
    CkptGateResult r;
    const int32_t c = long_lane_chunk(chunk);
    const int32_t rows = prompt_len - hit;
    if (c <= kBinvSmallMaxM || hit <= 0 || rows <= 0 || rows > kBinvSmallMaxM) return r;
    if (ckpt_id != 0) { // the finish-end checkpoint holds decode-written rows
        r.verdict = CkptGate::kNotPromptEnd;
        return r;
    }
    const int32_t b = ((prompt_len - 1) / c) * c;
    const int32_t f = prompt_len - b;
    if (hit > b && f > kBinvSmallMaxM && dispatch_class(f, th) != dispatch_class(chunk, th)) {
        r.verdict = CkptGate::kColdFinalClass;
        return r;
    }
    if (prov.relaxed_end < hit) {
        r.verdict = CkptGate::kProvenance;
        return r;
    }
    r.verdict = CkptGate::kAllow;
    r.first_chunk = (hit < b) ? b - hit : rows;
    r.micro = true;
    r.force_prefill_class = hit != b;
    return r;
}

inline CkptGateResult checkpoint_gate(int32_t ckpt_id, int32_t hit, int32_t prompt_len, int32_t chunk,
                                      const Provenance& prov,
                                      const DispatchThresholds& th = DispatchThresholds{},
                                      bool micro_cont_enabled = false) noexcept {
    CkptGateResult r;
    if (chunk <= kBinvSmallMaxM || hit <= 0 || prompt_len <= 0 || hit > prompt_len) return r;
    if (hit == prompt_len) {
        r.verdict = (ckpt_id == 0) ? CkptGate::kAllow : CkptGate::kNotPromptEnd;
        return r;
    }
    if (micro_cont_enabled && prompt_len - hit <= kBinvSmallMaxM) {
        return micro_continuation_gate(ckpt_id, hit, prompt_len, chunk, prov, th);
    }
    const uint32_t cls = dispatch_class(chunk, th);
    const int32_t cold_c = long_lane_chunk(chunk);
    const int32_t cold_final = prompt_len - ((prompt_len - 1) / cold_c) * cold_c;
    if (dispatch_class(cold_final, th) != cls) {
        r.verdict = CkptGate::kColdFinalClass;
        return r;
    }
    if (prov.relaxed_end < hit) {
        r.verdict = CkptGate::kProvenance;
        return r;
    }
    const int32_t rows = prompt_len - hit;
    const int32_t c = long_lane_chunk(chunk);
    const int32_t n = (rows + c - 1) / c;
    const int32_t rest = rows - (n - 1) * c;
    const int32_t cands[3] = {rest, (rows + n - 1) / n, (n >= 2) ? ((c + rest + 1) / 2) : rest};
    for (int32_t f : cands) {
        if (continuation_chunks_in_class(rows, f, chunk, cls, th)) {
            r.verdict = CkptGate::kAllow;
            r.first_chunk = f;
            return r;
        }
    }
    r.verdict = CkptGate::kContinuationClass;
    return r;
}

// Should a resume plan replace the checkpoint match (hit_len, exact)? Never against an
// exact full-prompt hit; otherwise only if the replay is strictly cheaper. Resume never
// consumes the donor, so nothing else is lost.
inline bool resume_beats_checkpoint(const Plan& p, bool ckpt_found, int32_t ckpt_hit, bool ckpt_exact) noexcept {
    if (!p.found) return false;
    if (!ckpt_found) return true;
    if (ckpt_exact) return false;
    return prefill_cost_rows(p.prompt_len - p.replay_start) < prefill_cost_rows(p.prompt_len - ckpt_hit);
}

// ============================================================================
// Single-flight prefix sharing on live donors (`DS41_PREFIX_INFLIGHT_SHARE`, default 1; 0 = only
// parked slots are donors). Requests that arrive together with a shared uncached prefix compute it
// once: the first one (the leader) prefills it, the others (followers) resume from its slot.
//
// A live slot is a donor under exactly the rules of a parked one. The follower's plan comes from
// plan_best() with the donor's own provenance, and the attach is the ordinary CMD_ADOPT_PARKED
// resume with its all-rank vote and rollback, so its output has the same exactness argument.
// What makes a donor that keeps running safe:
//   - Provenance grows only after a whole prefill chunk completed and never covers decode rows, so
//     keep_len <= relaxed_end <= min(positions prefilled, donor prompt). The donor writes only at
//     or above its sequence length, and a speculative rollback never goes below its prompt end.
//     keep_len is page-aligned: no page the follower shares is ever written again.
//   - Every shared page has its own holder count (PageShareCounts). A donor that finishes, is
//     cancelled, faults or is evicted later only drops its own references.
//
// While the leader still prefills the shared part, a follower is held: it owns a slot and its KV
// budget, and nothing of it is computed. A held request only ever waits for a request that is
// itself in the prefill queue (never for another held one), so waits cannot form a cycle. When the
// leader is gone the follower is planned again in the same step: it attaches to what is available,
// waits for another running request, or prefills cold.
//
// Rank 0 only: workers see the same resume command as for a parked donor.
// ============================================================================
inline bool inflight_share_enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_INFLIGHT_SHARE");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}

// Smallest shared prefix worth an all-rank attach or a wait, and by how much a live donor must beat
// the best parked match (also: by how much waiting must beat attaching right now).
inline constexpr int32_t kMinInflightShareTokens = 8192;
inline constexpr int32_t kMinInflightGainTokens  = 4096;

// Provenance of a prompt after the chunks it still has to prefill: `first_chunk` rows (0 = a full
// chunk), then full chunks, exactly as the long-prefill lane cuts them. `first_forced`: the first
// chunk runs with the prefill kernels (DS41_PREFIX_MICRO_CONT). A last chunk of <= 1024 rows may turn
// out to count too (observe_prefill_chunk): the prediction is then up to 1,024 rows low, never high.
inline Provenance predict_prompt_provenance(Provenance pv, int32_t prefill_done, int32_t first_chunk,
                                            int32_t prompt_len, int32_t chunk,
                                            const DispatchThresholds& th = DispatchThresholds{},
                                            bool first_forced = false) noexcept {
    const int32_t c = long_lane_chunk(chunk);
    if (c <= 0 || prefill_done < 0) return pv;
    int32_t m = first_chunk > 0 ? std::min(first_chunk, c) : c;
    for (int32_t pos = prefill_done; pos < prompt_len; pos += m, m = c, first_forced = false) {
        m = std::min(m, prompt_len - pos);
        pv.observe_prefill_chunk(pos, m, prompt_len, chunk, th, first_forced);
    }
    return pv;
}

// A slot that may serve as donor: a running request, or a parked slot (serial 0, all positions
// prefilled) when a held request is planned again.
struct LiveDonor {
    int32_t  slot_id = -1;
    uint64_t request_id = 0;
    uint64_t serial = 0;              // admission serial; request ids and slots can be reused
    uint64_t namespace_id = 0;        // model + GLP vector
    uint64_t salt_id = 0;             // cache_salt
    const int32_t* tokens = nullptr;  // the donor's prompt
    int32_t  prompt_len = 0;
    int32_t  prefill_done = 0;        // completed prefill chunks only
    int32_t  first_chunk = 0;         // rows of its next chunk if not a full one, else 0
    bool     first_forced = false;    // that chunk runs with the prefill kernels (DS41_PREFIX_MICRO_CONT)
    int32_t  seq_len = 0;             // positions its slot holds now
    bool     redirect_armed = false;  // first replay chunk pending: seq_len is not the kept length yet
    bool     cancelled = false;
    bool     faulted = false;
    bool     waiting = false;         // held itself: nothing of it will be computed soon
    bool     no_reuse = false;        // state that must not be shared (or a refused earlier attach)
    Provenance prov{};

    bool prefilling() const noexcept { return prefill_done < prompt_len; }
};

struct InflightRequest {
    const int32_t* prompt = nullptr;
    int32_t  prompt_len = 0;
    uint64_t namespace_id = 0;
    uint64_t salt_id = 0;
    int32_t  level = kLevelOff;
    int32_t  chunk = 0;
    DispatchThresholds disp{};
    // Best reuse the parked slots offer: matched tokens and first recomputed position.
    int32_t  parked_tokens = 0;
    int32_t  parked_start = 0;
};

inline bool live_donor_eligible(const LiveDonor& d, const InflightRequest& rq) noexcept {
    return d.slot_id >= 0 && d.tokens != nullptr && d.namespace_id == rq.namespace_id && d.salt_id == rq.salt_id &&
           !d.cancelled && !d.faulted && !d.waiting && !d.no_reuse;
}

enum class InflightAction : uint8_t {
    kNone = 0,    // no live donor is worth it: the request takes its parked or cold path
    kAttach = 1,  // the donor already holds everything `plan` keeps
    kHold = 2,    // `plan` becomes possible once the donor has prefilled past plan.keep_len
};

struct InflightChoice {
    InflightAction action = InflightAction::kNone;
    Plan     plan{};
    int32_t  slot_id = -1;
    uint64_t request_id = 0;
    uint64_t serial = 0;
    int32_t  donor_done = 0;  // the donor's prefill_done when this was planned
    bool     split = false;   // DS41_PREFIX_SPLIT: wait for the checkpoint of an internal request, see InflightHold
};

// Best donor for `rq`. `reuse_cap(donor, lcp)` returns the usable part of a token match (images,
// ds41_prefix_image.hpp). Deterministic in the order of `donors`: the first of equal plans wins.
template <class ReuseCap>
InflightChoice choose_live_donor(const InflightRequest& rq, const std::vector<LiveDonor>& donors,
                                 ReuseCap&& reuse_cap) {
    InflightChoice now, later;
    if (rq.level <= kLevelOff || rq.prompt == nullptr || rq.prompt_len < kMinInflightShareTokens) return now;
    const int32_t min_tokens = std::max(kMinInflightShareTokens, rq.parked_tokens + kMinInflightGainTokens);
    auto worth = [&](const Plan& p) {
        return p.found && p.keep_len >= floor_to(min_tokens, kGranule) && p.replay_start > rq.parked_start;
    };
    auto take = [](InflightChoice& best, InflightAction action, const Plan& p, const LiveDonor& d) {
        if (best.plan.found && (p.replay_start < best.plan.replay_start ||
                                (p.replay_start == best.plan.replay_start && p.keep_len <= best.plan.keep_len))) {
            return;
        }
        best = InflightChoice{action, p, d.slot_id, d.request_id, d.serial, d.prefill_done};
    };
    for (const LiveDonor& d : donors) {
        if (!live_donor_eligible(d, rq) || d.prompt_len < min_tokens) continue;
        const int32_t match = common_prefix_len(d.tokens, static_cast<size_t>(d.prompt_len),
                                                rq.prompt, static_cast<size_t>(rq.prompt_len));
        const int32_t lcp = std::min(match, static_cast<int32_t>(reuse_cap(d, match)));
        if (lcp < min_tokens) continue;
        Inputs in{};
        in.prompt_len = rq.prompt_len;
        in.chunk = rq.chunk;
        in.disp = rq.disp;
        if (!d.redirect_armed) {
            in.donor_len = std::min(d.seq_len, d.prompt_len);
            in.lcp = std::min(lcp, in.donor_len);
            in.prov = d.prov;
            const Plan p = plan_best(rq.level, in);
            if (worth(p)) take(now, InflightAction::kAttach, p, d);
        }
        if (d.prefilling()) {
            in.donor_len = d.prompt_len;
            in.lcp = lcp;
            in.prov = predict_prompt_provenance(d.prov, d.prefill_done, d.first_chunk, d.prompt_len, rq.chunk, rq.disp,
                                                d.first_forced);
            const Plan p = plan_best(rq.level, in);
            if (worth(p)) take(later, InflightAction::kHold, p, d);
        }
    }
    if (later.plan.found &&
        (!now.plan.found || later.plan.replay_start >= now.plan.replay_start + kMinInflightGainTokens)) {
        return later;
    }
    return now;
}

// State of a held request (inactive by default).
struct InflightHold {
    uint64_t leader_id = 0;
    uint64_t leader_serial = 0;  // 0 = not held
    int32_t  leader_done = 0;    // the leader's prefill_done when the hold was last planned
    int32_t  keep_len = 0;       // what the leader has to reach
    bool     split = false;      // DS41_PREFIX_SPLIT: the leader parks when it is done, and this request takes its checkpoint
    bool active() const noexcept { return leader_serial != 0u; }
    // Rows the leader still has to prefill for this request (PrefillQueueItem::unblock_tokens).
    // At least 1: until it is planned again it waits for one more command boundary.
    int32_t rows_left(int32_t leader_prefill_done) const noexcept { return std::max(1, keep_len - leader_prefill_done); }
};

// Must a held request be planned again? Yes when its leader completed a chunk or left. A cancelled
// leader whose suspended chunk still has to finish (DS41_PREFILL_SLICE) keeps the hold for that one
// step: no other prefill can run in it, and afterwards the leader's parked state is a donor.
inline constexpr bool hold_needs_plan(const InflightHold& h, bool leader_found, uint64_t leader_serial,
                                      bool leader_terminal, bool leader_owns_suspended_chunk,
                                      int32_t leader_prefill_done) noexcept {
    if (!leader_found || leader_serial != h.leader_serial) return true;
    if (leader_owns_suspended_chunk) return false;
    return leader_terminal || leader_prefill_done != h.leader_done;
}

enum class HoldOutcome : uint8_t { kHeld = 0, kAttached = 1, kReleased = 2, kFatal = 3 };

// Next state of one held request. Requests are resolved in admission order, each seeing the result
// of the ones before it: after a lost leader the first follower takes over and the rest wait for it.
//   plan()                  -> InflightChoice for the current donors
//   hold(choice)               records the (new) leader
//   attach(choice, &done)   -> false if fatal on every rank; done = false after a clean all-rank rollback
//   release()                  hands the request to the ordinary cold prefill queue
template <class PlanFn, class HoldFn, class AttachFn, class ReleaseFn>
HoldOutcome resolve_hold(bool needs_plan, PlanFn&& plan, HoldFn&& hold, AttachFn&& attach, ReleaseFn&& release) {
    if (!needs_plan) return HoldOutcome::kHeld;
    const InflightChoice c = plan();
    if (c.action == InflightAction::kHold) {
        hold(c);
        return HoldOutcome::kHeld;
    }
    if (c.action == InflightAction::kAttach) {
        bool committed = false;
        if (!attach(c, &committed)) return HoldOutcome::kFatal;
        if (committed) return HoldOutcome::kAttached;
    }
    release();
    return HoldOutcome::kReleased;
}

} // namespace ds41::prefix_resume
