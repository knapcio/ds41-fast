#pragma once

// ============================================================================
// include/ds41_conc_unify.hpp — Concurrent Decode C=2..64 Unification
//   Policy, Env Resolution, and Fail-Closed StartupAgreement Tag
//
// Controls `DS41_CONC_UNIFY=0|1` (default 1 since v0.11.0; explicit 0 restores
// legacy v0.9.0 parity with zero change to C=1 and zero StartupAgreement tag).
//
// When `DS41_CONC_UNIFY=1` (all sub-knobs independently overridable via env):
//   1. Keep speculation enabled through C=64 unless explicitly overridden.
//   2. Extends 0-ULP Certified INT8 LM Head to M <= 96 with single-read fused
//      TC-INT8 Pass-1 (`M_TILE = 48/64/96`, zero yhat_f32 DRAM bounce, zero
//      331 MB BF16 fallback at M=65..96).
//   3. Enables cost-aware `DS41_PROFILED_BUDGET` across C = 2..64 & M <= 192
//      (strictly TVD = 0 under Gumbel / greedy verification; never affects C=1).
//   4. Defaults `DS41_DSPARK_C16_BLK` to 3 for C >= 8 (cutting C=16 DSpark
//      80 -> 48 rows and C=8 DSpark 40 -> 24 rows; BINV=1 + BlockVerify untouched).
//   5. Allows specialized M_TILE=16 `DS41_DSPARK_MOE_M3_PDL` for M_d = 9..16
//      when DS41_DSPARK_MOE_M3_PDL=1 is active (M <= 8 M_TILE=8 4-CTA/SM path
//      stays bit-for-bit identical -> zero C=1 regression).
//
// Zero CUDA-only dependencies so host unit tests can include this header
// directly without nvcc.
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::conc_unify {

inline constexpr int kCertInt8DefaultMaxM = 64;
inline constexpr int kCertInt8ExtMaxM     = 96;
inline constexpr int kDefaultC64K0Slots   = 0;
inline constexpr int kUnifyC64K0Slots     = 0;
inline constexpr int kDefaultProfiledMaxC = 16;
inline constexpr int kExtProfiledMaxC     = 64;
inline constexpr int kUnifyC16ShortBlk    = 3;
inline constexpr int kUnifyMidConcRowCap  = 64; // Cap B18 default budget for C=17..31 inside M<=64

// Strict opt-in parser: ONLY literal "1" enables an opt-in switch.
inline constexpr bool parse_strict_opt_in(const char* v) noexcept {
    return (v != nullptr) && (v[0] == '1') && (v[1] == '\0');
}

// Default ON (unset or empty -> true; explicit "1" -> true; "0" or malformed -> false).
inline bool parse_conc_unify_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return parse_strict_opt_in(v);
}

inline bool env_conc_unify() noexcept {
    return parse_conc_unify_env(std::getenv("DS41_CONC_UNIFY"));
}

// Parse optional 0|1 boolean override; returns `default_val` when unset/empty/invalid.
inline bool parse_opt_bool_override(const char* v, bool default_val) noexcept {
    if (!v || !*v) return default_val;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return default_val;
}

// Certified INT8 LM Head max M: 64 default, 96 when DS41_CONC_UNIFY=1 or DS41_CERT_INT8_MAX_M=96.
inline int resolve_cert_int8_max_m(bool conc_unify, const char* env_val) noexcept {
    const int def_m = conc_unify ? kCertInt8ExtMaxM : kCertInt8DefaultMaxM;
    if (!env_val || !*env_val) return def_m;
    char* end = nullptr;
    const long n = std::strtol(env_val, &end, 10);
    if (!end || end == env_val || *end != '\0') return def_m;
    if (n == static_cast<long>(kCertInt8DefaultMaxM) ||
        n == static_cast<long>(kCertInt8ExtMaxM)) {
        return static_cast<int>(n);
    }
    return def_m;
}

inline int env_cert_int8_max_m() noexcept {
    return resolve_cert_int8_max_m(env_conc_unify(), std::getenv("DS41_CERT_INT8_MAX_M"));
}

// Single-read wide fused TC-INT8 Pass-1 (M = 33..96): false default, true under DS41_CONC_UNIFY=1
// or explicit DS41_CERT_INT8_WIDE_FUSED=1.
inline bool resolve_cert_int8_wide_fused(bool conc_unify, const char* env_val) noexcept {
    return parse_opt_bool_override(env_val, conc_unify);
}

inline bool env_cert_int8_wide_fused() noexcept {
    return resolve_cert_int8_wide_fused(env_conc_unify(), std::getenv("DS41_CERT_INT8_WIDE_FUSED"));
}

// C64 K=0 target-only slot crossover:
//   - Explicit valid DS41_C64_K0_MIN_SLOTS (0 or 17..kMaxActiveRequests+1) ALWAYS takes precedence.
//   - Zero disables the crossover.
inline int resolve_c64_k0_min_slots(bool conc_unify, const char* env_val) noexcept {
    const int def_slots = conc_unify ? kUnifyC64K0Slots : kDefaultC64K0Slots;
    if (!env_val || !*env_val) return def_slots;
    char* end = nullptr;
    const long n = std::strtol(env_val, &end, 10);
    if (end && end != env_val && *end == '\0' &&
        (n == 0L || (n > 16L && n <= static_cast<long>(ds41::kMaxActiveRequests + 1)))) {
        return static_cast<int>(n);
    }
    return def_slots;
}

inline int env_c64_k0_min_slots() noexcept {
    return resolve_c64_k0_min_slots(env_conc_unify(), std::getenv("DS41_C64_K0_MIN_SLOTS"));
}

// Multi-user short-block DSpark draft length (`DS41_DSPARK_C16_BLK`, active for B >= 8):
//   - Explicit valid 0|2|3 ALWAYS takes precedence.
//   - Otherwise 3 under DS41_CONC_UNIFY=1 (C=16: 80->48 DSpark rows; C=8: 40->24), 0 when off.
inline int resolve_dspark_c16_blk(bool conc_unify, const char* env_val) noexcept {
    const int def_blk = conc_unify ? kUnifyC16ShortBlk : 0;
    if (!env_val || !*env_val) return def_blk;
    char* end = nullptr;
    const long v = std::strtol(env_val, &end, 10);
    if (!end || end == env_val) return def_blk;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return def_blk;
    if (v == 0L || v == 2L || v == 3L) return static_cast<int>(v);
    return def_blk;
}

inline int env_dspark_c16_blk() noexcept {
    return resolve_dspark_c16_blk(env_conc_unify(), std::getenv("DS41_DSPARK_C16_BLK"));
}

// Profiled verify budget enable & max concurrency (`DS41_PROFILED_BUDGET`, `DS41_PROFILED_BUDGET_MAX_C`):
//   - Default (conc_unify=false): enabled=false, max_c=16.
//   - Under DS41_CONC_UNIFY=1:    enabled=true,  max_c=64 (both independently overridable!).
inline bool resolve_profiled_budget_enable(bool conc_unify, const char* env_val) noexcept {
    if (!env_val || !*env_val) return conc_unify;
    return std::atoi(env_val) != 0;
}

inline int resolve_profiled_budget_max_c(bool conc_unify, const char* env_val) noexcept {
    const int def_c = conc_unify ? kExtProfiledMaxC : kDefaultProfiledMaxC;
    if (!env_val || !*env_val) return def_c;
    char* end = nullptr;
    const long n = std::strtol(env_val, &end, 10);
    if (!end || end == env_val || *end != '\0') return def_c;
    if (n >= 2L && n <= static_cast<long>(kExtProfiledMaxC)) {
        return static_cast<int>(n);
    }
    return def_c;
}

inline int decode_max_m(const char* raw) noexcept {
    if (raw && std::strcmp(raw, "96") == 0) return 96;
    if (raw && std::strcmp(raw, "128") == 0) return 128;
    if (raw && std::strcmp(raw, "160") == 0) return 160;
    return kMaxVerifyRows;
}

inline int resolve_profiled_budget_max_m(bool conc_unify, const char* env_val) noexcept {
    const int cap = conc_unify ? kMaxVerifyRows : kCertInt8DefaultMaxM;
    if (!env_val || !*env_val) return cap;
    char* end = nullptr;
    const long m = std::strtol(env_val, &end, 10);
    if (!end || end == env_val || *end != '\0') return cap;
    if (m >= 2L && m <= static_cast<long>(cap)) {
        return static_cast<int>(m);
    }
    return cap;
}

// Guard K=0 target-only crossover under BINV=1 + exact Block/Token verification:
// stochastic requests in exact Block/Token verify derive a per-step verification seed,
// so switching them to the target-only path at C >= c64_k0_min_slots would break
// fixed-seed batch invariance across batch sizes. Shared-Gumbel and greedy requests
// are 0-ULP identical across K=0 and K>0.
inline constexpr bool allow_k0_target_only_crossover(
    bool binv_exact_bv_step, bool any_stochastic_req) noexcept {
    return !(binv_exact_bv_step && any_stochastic_req);
}

// DS41_C64_COPY_ONLY (unset, empty or "1" -> on, anything else -> off): at the K=0 crossover,
// requests that are repeating their own earlier text still get prompt-lookup drafts. DSpark stays off.
// The crossover needs an explicit DS41_C64_K0_MIN_SLOTS > 0; at the default 0 this never acts.
inline bool parse_c64_copy_only_env(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || parse_strict_opt_in(v);
}

// Shortest repeated suffix (tokens) that earns verify rows. Far above the 4-gram index key, because
// at this concurrency a rejected draft costs a row in every stream's step.
inline constexpr int kCopyOnlyMinMatch = 16;

struct CopyOnlySlot {
    int match_len = 0; // suffix length matched in the request's own tokens, 0 = none
    int available = 0; // continuation tokens it could draft now
};

// Splits the rows between the `slots` root rows and `row_cap` among the slots with a long enough
// match: one draft per slot and round, longest match first (ties: lower index). Writes every slot's
// draft count to `k_out` and returns their sum; 0 = run the plain target-only step. Rank 0 only.
inline int plan_copy_only_drafts(const CopyOnlySlot* in, int slots, int row_cap, int* k_out) noexcept {
    if (!in || !k_out || slots <= 0 || slots > ds41::kMaxActiveRequests) return 0;
    int order[ds41::kMaxActiveRequests];
    int n = 0;
    for (int i = 0; i < slots; ++i) {
        k_out[i] = 0;
        if (in[i].match_len < kCopyOnlyMinMatch || in[i].available <= 0) continue;
        int at = n++;
        for (; at > 0 && in[order[at - 1]].match_len < in[i].match_len; --at) order[at] = order[at - 1];
        order[at] = i;
    }
    const int extra = row_cap - slots;
    int used = 0;
    for (int before = -1; used < extra && used != before;) {
        before = used;
        for (int j = 0; j < n && used < extra; ++j) {
            const int i = order[j];
            if (k_out[i] < in[i].available) { ++k_out[i]; ++used; }
        }
    }
    return used;
}

// Bounded microbatch capacity for BINV=1 exact Block/Token verification when active
// concurrency exceeds either the single-step verification row budget OR the rectangular
// DSpark body footprint, so every admitted slot keeps its full independent proposal depth
// (including dynamic K, wide-copy, and stochastic SAM) and full blk>=5 DSpark context.
inline constexpr int exact_bv_microbatch_cap(
    int verify_limit, int max_proposal_k, int dspark_chunk_limit, int dspark_body_blk) noexcept {
    const int k = (max_proposal_k > 0) ? max_proposal_k : 0;
    const int rows_per_slot = k + 1;
    const int by_verify = (verify_limit <= rows_per_slot) ? 1 : (verify_limit / rows_per_slot);
    const int blk = (dspark_body_blk > 0) ? dspark_body_blk : 1;
    const int by_dspark = (dspark_chunk_limit <= blk) ? 1 : (dspark_chunk_limit / blk);
    int cap = (by_verify < by_dspark) ? by_verify : by_dspark;
    if (cap > 16) cap = 16;
    return (cap < 1) ? 1 : cap;
}

// Fair round-robin microbatch window selection of size <= min(n, cap) with optional
// compatibility-key partitioning (e.g., identical frozen proposal scales under legacy
// DS41_PROPOSAL_CALIBRATE=1 && DS41_PROPCAL_5X4=0). Advances `cursor_inout` strictly
// to the first unpicked slot so skipped decode steps (prefill slicing) never starve slots.
inline size_t select_exact_bv_microbatch(
    const uint64_t* ids,
    const uint64_t* compat_keys,
    size_t n,
    size_t cap,
    uint64_t& cursor_inout,
    uint64_t* out
) noexcept {
    if (!ids || !out || n == 0u || cap == 0u) return 0u;
    const size_t start = static_cast<size_t>(cursor_inout % static_cast<uint64_t>(n));
    const uint64_t anchor_key = compat_keys ? compat_keys[start] : 0ULL;
    size_t chosen = 0u;
    size_t next_start = start;
    bool found_unpicked = false;
    for (size_t off = 0u; off < n; ++off) {
        const size_t idx = (start + off) % n;
        const bool key_ok = (!compat_keys) || (compat_keys[idx] == anchor_key);
        if (chosen < cap && key_ok) {
            out[chosen++] = ids[idx];
        } else if (!found_unpicked) {
            next_start = idx;
            found_unpicked = true;
        }
    }
    cursor_inout = found_unpicked ? static_cast<uint64_t>(next_start) : 0ULL;
    return chosen;
}

// Specialized M_TILE=16 DSpark M3 Dual-PDL MoE (`M_d = 9..16`, zero change to M <= 8):
//   - Default (conc_unify=false): false (max M = 8).
//   - Under DS41_CONC_UNIFY=1 or explicit DS41_DSPARK_MOE_M3_MAX_M=16: true (max M = 16).
inline bool resolve_dspark_m3_allow_m16(bool conc_unify, const char* env_val) noexcept {
    if (!env_val || !*env_val) return conc_unify;
    char* end = nullptr;
    const long n = std::strtol(env_val, &end, 10);
    if (!end || end == env_val || *end != '\0') return conc_unify;
    if (n == 8L) return false;
    if (n == 16L) return true;
    return conc_unify;
}

inline bool env_dspark_m3_allow_m16() noexcept {
    return resolve_dspark_m3_allow_m16(env_conc_unify(), std::getenv("DS41_DSPARK_MOE_M3_MAX_M"));
}

// Under DS41_CONC_UNIFY=1, cap default B18 verify-row budget for intermediate concurrency
// C = 17..31 at 64 rows so C=24 does not overshoot into M=96 when speculation runs.
inline constexpr int resolve_conc_b18_row_cap(int active_slots, bool conc_unify, int b18_rows) noexcept {
    if (!conc_unify || active_slots <= 16 || active_slots >= 32) return b18_rows;
    return (b18_rows > kUnifyMidConcRowCap) ? kUnifyMidConcRowCap : b18_rows;
}

// Draft depth from recent acceptance (`DS41_DSPARK_C8_ADAPT_BLK`, `DS41_DSPARK_C2_ADAPT_K7`, see
// ds41_dspark_adapt_blk.hpp). They act only on steps planned by DS41_PROFILED_BUDGET.
//   - Explicit "1" ALWAYS turns a switch on; any other explicit value turns it off.
//   - Otherwise on under DS41_CONC_UNIFY=1 (since v0.13.0), off under DS41_CONC_UNIFY=0.
inline constexpr bool resolve_dspark_adapt(bool conc_unify, const char* env_val) noexcept {
    return (env_val == nullptr || env_val[0] == '\0') ? conc_unify : parse_strict_opt_in(env_val);
}

inline bool env_dspark_c8_adapt_blk() noexcept {
    return resolve_dspark_adapt(env_conc_unify(), std::getenv("DS41_DSPARK_C8_ADAPT_BLK"));
}

inline bool env_dspark_c2_adapt_k7() noexcept {
    return resolve_dspark_adapt(env_conc_unify(), std::getenv("DS41_DSPARK_C2_ADAPT_K7"));
}

struct EffectiveConfig {
    bool     conc_unify                   = false;
    int      cert_int8_max_m              = kCertInt8DefaultMaxM;
    bool     cert_int8_wide_fused         = false;
    int      c64_k0_min_slots             = kDefaultC64K0Slots;
    int      dspark_c16_blk               = 0;
    bool     profiled_budget_enabled      = false;
    bool     profiled_budget_sweep        = false;
    int      profiled_budget_max_c        = kDefaultProfiledMaxC;
    int      profiled_budget_max_m        = kCertInt8DefaultMaxM;
    uint64_t profiled_budget_table_digest = 0ULL;
    bool     dspark_m3_allow_m16          = false;
    bool     dspark_c8_adapt_blk          = false; // DS41_DSPARK_C8_ADAPT_BLK
    bool     dspark_c2_adapt_k7           = false; // DS41_DSPARK_C2_ADAPT_K7

    static EffectiveConfig from_env() noexcept {
        EffectiveConfig c{};
        c.conc_unify              = env_conc_unify();
        c.cert_int8_max_m         = resolve_cert_int8_max_m(c.conc_unify, std::getenv("DS41_CERT_INT8_MAX_M"));
        c.cert_int8_wide_fused    = resolve_cert_int8_wide_fused(c.conc_unify, std::getenv("DS41_CERT_INT8_WIDE_FUSED"));
        c.c64_k0_min_slots        = resolve_c64_k0_min_slots(c.conc_unify, std::getenv("DS41_C64_K0_MIN_SLOTS"));
        c.dspark_c16_blk          = resolve_dspark_c16_blk(c.conc_unify, std::getenv("DS41_DSPARK_C16_BLK"));
        c.profiled_budget_enabled = resolve_profiled_budget_enable(c.conc_unify, std::getenv("DS41_PROFILED_BUDGET"));
        if (const char* sv = std::getenv("DS41_PROFILED_BUDGET_SWEEP"); sv && *sv) {
            c.profiled_budget_sweep = (std::atoi(sv) != 0);
        }
        c.profiled_budget_max_c   = resolve_profiled_budget_max_c(c.conc_unify, std::getenv("DS41_PROFILED_BUDGET_MAX_C"));
        c.profiled_budget_max_m   = resolve_profiled_budget_max_m(c.conc_unify, std::getenv("DS41_PROFILED_BUDGET_MAX_M"));
        c.dspark_m3_allow_m16     = resolve_dspark_m3_allow_m16(c.conc_unify, std::getenv("DS41_DSPARK_MOE_M3_MAX_M"));
        c.dspark_c8_adapt_blk     = resolve_dspark_adapt(c.conc_unify, std::getenv("DS41_DSPARK_C8_ADAPT_BLK"));
        c.dspark_c2_adapt_k7      = resolve_dspark_adapt(c.conc_unify, std::getenv("DS41_DSPARK_C2_ADAPT_K7"));
        return c;
    }

    constexpr bool any_extended_active() const noexcept {
        return conc_unify ||
               (cert_int8_max_m != kCertInt8DefaultMaxM) ||
               cert_int8_wide_fused ||
               profiled_budget_enabled ||
               profiled_budget_sweep ||
               (profiled_budget_max_c != kDefaultProfiledMaxC) ||
               (profiled_budget_max_m != kCertInt8DefaultMaxM) ||
               (profiled_budget_table_digest != 0ULL) ||
               dspark_m3_allow_m16 ||
               dspark_c8_adapt_blk ||
               dspark_c2_adapt_k7;
    }
};

// Fail-closed StartupAgreement tag for concurrent decode unification.
// Returns 0ULL when DS41_CONC_UNIFY=0 and all extended knobs are at v0.9.0 defaults,
// preserving the exact frozen v0.9.0 StartupAgreement digest!
inline constexpr uint64_t startup_tag(const EffectiveConfig& c) noexcept {
    if (!c.any_extended_active()) {
        return 0ULL;
    }
    uint64_t h = 0x434F4E43554E4931ULL; // "CONCUNI1"
    auto mix = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    };
    const uint64_t flags =
        (c.conc_unify ? 1ULL : 0ULL) |
        (c.cert_int8_wide_fused ? 2ULL : 0ULL) |
        (c.profiled_budget_enabled ? 4ULL : 0ULL) |
        (c.dspark_m3_allow_m16 ? 8ULL : 0ULL) |
        (c.profiled_budget_sweep ? 16ULL : 0ULL);
    mix(flags);
    mix((static_cast<uint64_t>(static_cast<uint32_t>(c.cert_int8_max_m)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(c.c64_k0_min_slots)));
    mix((static_cast<uint64_t>(static_cast<uint32_t>(c.profiled_budget_max_c)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(c.profiled_budget_max_m)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(c.dspark_c16_blk)));
    mix(c.profiled_budget_table_digest);
    // Mixed only when set, so the digest of every earlier configuration stays the same.
    const uint64_t adapt = (c.dspark_c8_adapt_blk ? 1ULL : 0ULL) | (c.dspark_c2_adapt_k7 ? 2ULL : 0ULL);
    if (adapt != 0ULL) mix(0x4144415054ULL << 8 | adapt); // "ADAPT"
    return h ? h : 0x434F4E43554E4931ULL;
}

inline constexpr uint64_t fold_startup_agreement(uint64_t binary_digest_u64, uint64_t tag) noexcept {
    if (tag == 0ULL) return binary_digest_u64;
    uint64_t h = binary_digest_u64;
    for (int i = 0; i < 8; ++i) {
        h ^= (tag >> (8 * i)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace ds41::conc_unify
