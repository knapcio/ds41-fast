#pragma once

// Profiled verify budget for concurrent speculative decode (2..64 active requests).
//
// Each step verifies Q rows: one root per request plus Q - B draft rows. A draft row pays off with
// the probability that its whole prefix is accepted, so the best Q rows are the B roots and the
// Q - B largest prefix survivals. The planner evaluates every feasible graph size and picks
//
//     argmax_Q (B + sum of the top Q - B survivals) / T(Q, B, context)
//
// T is a frozen table measured offline. No wall clock enters the decision, so it is a pure function
// of the request state. Rank 0 decides and broadcasts the rows, as for every other budget policy.
// The choice only changes speed: under shared-Gumbel or greedy verify each committed token is the
// target's own draw at that position, whichever rows are computed.
//
// With DS41_BUDGET_FINISH_WEIGHT the tokens of a request count less the sooner it will finish
// (finish_weights below), so the drafts go to the request that the others would have to wait for.
//
// The graph-size objective follows DeepSeek's DeepInfer (MIT), csrc/engine/mtp_varlen.hpp. This is an
// independent implementation; DeepInfer's online latency correction is deliberately not used.

#include "ds41_conc_unify.hpp"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::profiled_budget {

inline constexpr int kMinBatch    = 2;
inline constexpr int kMaxBatch    = 16;
inline constexpr int kExtMaxBatch = 64; // extended concurrency ceiling under DS41_CONC_UNIFY=1 / DS41_PROFILED_BUDGET_MAX_C
inline constexpr int kMaxRows     = 64; // default certified LM head and single-CTA router limit
inline constexpr int kExtMaxRows  = kMaxVerifyRows;

// Graph sizes the planner may choose: every M up to 24, then the canonical decode buckets.
inline constexpr bool feasible_rows(int m) noexcept {
    return (m >= 1 && m <= 24) || m == 28 || m == 32 || m == 36 || m == 40 || m == 48 || m == 56 || m == 64;
}

// Extended canonical decode bucket predicate for M <= 192.
inline constexpr bool feasible_rows_ext(int m, int max_rows = kMaxRows) noexcept {
    if (m > max_rows) return false;
    return feasible_rows(m) || (max_rows > kMaxRows && (m == 80 || m == 96 || m == 128 || m == 160 || m == 192));
}

// Verify-forward milliseconds at fixed row counts, per concurrency. Linear in between.
// GB10 TP4 medians; the last concurrency anchor holds above C=16. The C=4 and C=8 rows were measured
// again on four nodes for v0.13.0, C=2 and C=16 are from the earlier sweep. The new C=8 row lies above
// the C=16 row, so between 8 and 16 streams the price of a batch falls with C.
// Rows above the last knot cost `tail_ms_per_row` each at every concurrency, or with
// DS41_DECODE_M192_FAST bit 128 what `wide_ms` says.
inline constexpr int kNumKnots   = 9;
inline constexpr int kNumAnchors = 4;
inline constexpr std::array<int, kNumKnots>   kKnotRows   = {1, 8, 9, 16, 17, 24, 32, 48, 64};
inline constexpr std::array<int, kNumAnchors> kAnchorConc = {2, 4, 8, 16};

// The graph sizes above 64 rows (feasible_rows_ext).
inline constexpr int kNumWideKnots = 5;
inline constexpr std::array<int, kNumWideKnots> kWideKnotRows = {80, 96, 128, 160, 192};
static_assert(kWideKnotRows.back() == kExtMaxRows);

struct CostTable {
    std::array<std::array<float, kNumKnots>, kNumAnchors> ms = {{
        {19.4f, 36.7f, 40.1f, 53.8f, 58.2f, 70.4f, 84.3f, 102.9f, 120.3f}, // C=2
        {21.2f, 40.0f, 44.7f, 60.8f, 65.5f, 78.5f, 88.2f, 105.1f, 122.5f}, // C=4
        {28.6f, 44.2f, 48.7f, 65.0f, 69.3f, 83.7f, 98.0f, 114.9f, 132.3f}, // C=8
        {21.9f, 37.5f, 41.9f, 57.5f, 61.9f, 72.3f, 82.9f, 99.9f, 119.6f}, // C=16
    }};
    // Cost outside the verify forward (draft pass and host work), with `drafting` proposing requests.
    float overhead_ms           = 3.4f;
    float overhead_per_draft_ms = 0.5f;
    // Additive cost of the mean context length. Measured up to 2.6K tokens, held flat above 8K.
    float ctx_ms_per_1k  = 0.27f;
    float ctx_max_tokens = 8192.0f;

    // Additional per-slot concurrency cost above the C=16 anchor (disabled pending per-concurrency sweeps).
    float extra_conc_ms_per_slot = 0.0f;

    // Marginal cost of one verify row above M=64. Four nodes measured 0.91 ms before the M=192 fast
    // paths (fused epilogue, mHC behind the AllReduce, 4-wave Wormhole); 0.80 allows for them and is
    // to be measured again. The M=48..64 slope (1.23 ms at C=16) does not carry over.
    float tail_ms_per_row = 0.8f;

    // DS41_DECODE_M192_FAST bit 128: the price of each graph size above 64 rows instead, in ms on top
    // of M=64, linear in between. A flat price hides that 160 rows cost far more than 128. The shape is
    // the C=64 sweep of v0.12 (+20.0, +34.1, +57.2, +96.6, +115.6 ms), scaled like the 0.8 above, so
    // 192 rows keep their price. Measured without bits 2 to 64: they lower the last two entries, which
    // "wide:" in DS41_PROFILED_BUDGET_TABLE can then replace.
    bool wide = false;
    std::array<float, kNumWideKnots> wide_ms = {17.7f, 30.2f, 50.7f, 85.6f, 102.4f};

    float above_64_ms(int rows) const noexcept {
        const int r = std::min(rows, kExtMaxRows);
        if (!wide) return tail_ms_per_row * static_cast<float>(r - kKnotRows.back());
        int   r0 = kKnotRows.back();
        float t0 = 0.0f;
        size_t k = 0;
        while (r > kWideKnotRows[k]) { r0 = kWideKnotRows[k]; t0 = wide_ms[k]; ++k; }
        return t0 + (wide_ms[k] - t0) * static_cast<float>(r - r0) / static_cast<float>(kWideKnotRows[k] - r0);
    }

    float forward_ms(int rows, int conc) const noexcept {
        const int m_clamped = std::max(1, std::min(rows, kKnotRows.back()));
        size_t k = 1;
        while (k + 1 < kKnotRows.size() && m_clamped > kKnotRows[k]) ++k;
        const float tm = static_cast<float>(m_clamped - kKnotRows[k - 1]) /
                         static_cast<float>(kKnotRows[k] - kKnotRows[k - 1]);
        const auto at = [&](size_t a) noexcept {
            return ms[a][k - 1] + tm * (ms[a][k] - ms[a][k - 1]);
        };
        const int c_clamped = std::max(kAnchorConc.front(), std::min(conc, kAnchorConc.back()));
        size_t a = 1;
        while (a + 1 < kAnchorConc.size() && c_clamped > kAnchorConc[a]) ++a;
        const float tc = static_cast<float>(c_clamped - kAnchorConc[a - 1]) /
                         static_cast<float>(kAnchorConc[a] - kAnchorConc[a - 1]);
        float res = at(a - 1) + tc * (at(a) - at(a - 1));
        if (rows > kKnotRows.back()) res += above_64_ms(rows);
        if (conc > kAnchorConc.back()) {
            const int extra_c = std::min(conc, kExtMaxBatch) - kAnchorConc.back();
            res += extra_conc_ms_per_slot * static_cast<float>(extra_c);
        }
        return res;
    }

    float step_ms(int rows, int conc, int drafting, float mean_ctx) const noexcept {
        const float ctx = std::isfinite(mean_ctx) ? std::max(0.0f, std::min(mean_ctx, ctx_max_tokens)) : 0.0f;
        return forward_ms(rows, conc) + overhead_ms + overhead_per_draft_ms * static_cast<float>(std::max(0, drafting)) +
               ctx_ms_per_1k * ctx / 1000.0f;
    }

    // The overhead stays: most of it is host work, which does not depend on the number of ranks.
    void scale(const tp3_cost::Scale& s) noexcept {
        if (!s.on()) return;
        for (auto& row : ms) {
            const float one_row = row[0];
            for (float& v : row) v = static_cast<float>(s.step(v, one_row));
        }
        for (float& v : wide_ms) v *= static_cast<float>(s.more_rows);
        tail_ms_per_row *= static_cast<float>(s.more_rows);
        ctx_ms_per_1k   *= static_cast<float>(s.context);
    }

    // Reads one non-decreasing list of positive values up to ';' or the end, and moves `s` behind it.
    template <size_t N>
    static bool parse_row(const char*& s, std::array<float, N>& row) noexcept {
        for (size_t k = 0; k < N; ++k) {
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            if (end == s || !std::isfinite(v) || v <= 0.0f || (k > 0 && v < row[k - 1])) return false;
            row[k] = v;
            const bool last = k + 1 == N;
            if (!last && *end != ',') return false;
            if (last && *end != ';' && *end != '\0') return false;
            s = (*end == '\0') ? end : end + 1;
        }
        return true;
    }

    // "C:ms,ms,...;C:...;tail:ms" with one value per entry of kKnotRows. Replaces the listed anchors
    // and, with "tail", the price of a row above M=64. A string without "tail" keeps the built-in one.
    // "wide:ms,ms,ms,ms,ms" replaces `wide_ms`. Without DS41_DECODE_M192_FAST bit 128 it is unknown.
    // All or nothing: any malformed, unknown, non-positive or decreasing entry rejects the string.
    bool parse(const char* s) noexcept {
        if (!s || !*s) return false;
        CostTable next = *this;
        while (*s) {
            char* end = nullptr;
            constexpr char kTail[] = "tail:";
            constexpr size_t kTailLen = sizeof(kTail) - 1;
            if (std::strncmp(s, kTail, kTailLen) == 0) {
                s += kTailLen;
                const float v = std::strtof(s, &end);
                if (end == s || !std::isfinite(v) || v <= 0.0f || (*end != ';' && *end != '\0')) return false;
                next.tail_ms_per_row = v;
                s = (*end == '\0') ? end : end + 1;
                continue;
            }
            constexpr char kWide[] = "wide:";
            if (wide && std::strncmp(s, kWide, sizeof(kWide) - 1) == 0) {
                s += sizeof(kWide) - 1;
                if (!parse_row(s, next.wide_ms)) return false;
                continue;
            }
            const long c = std::strtol(s, &end, 10);
            const auto it = std::find(kAnchorConc.begin(), kAnchorConc.end(), static_cast<int>(c));
            if (end == s || *end != ':' || it == kAnchorConc.end()) return false;
            auto& row = next.ms[static_cast<size_t>(it - kAnchorConc.begin())];
            s = end + 1;
            if (!parse_row(s, row)) return false;
        }
        *this = next;
        return true;
    }

    bool equals(const CostTable& o) const noexcept {
        return ms == o.ms &&
               overhead_ms == o.overhead_ms &&
               overhead_per_draft_ms == o.overhead_per_draft_ms &&
               ctx_ms_per_1k == o.ctx_ms_per_1k &&
               ctx_max_tokens == o.ctx_max_tokens &&
               extra_conc_ms_per_slot == o.extra_conc_ms_per_slot &&
               tail_ms_per_row == o.tail_ms_per_row &&
               wide == o.wide && (!wide || wide_ms == o.wide_ms);
    }

    uint64_t digest() const noexcept {
        uint64_t h = 0x504254424C303032ULL; // "PBTBL002"
        auto mix_f = [&](float f) noexcept {
            uint32_t bits = 0u;
            std::memcpy(&bits, &f, sizeof(bits));
            for (int i = 0; i < 4; ++i) {
                h ^= static_cast<uint64_t>((bits >> (8 * i)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        };
        for (const auto& row : ms) {
            for (float v : row) mix_f(v);
        }
        mix_f(overhead_ms);
        mix_f(overhead_per_draft_ms);
        mix_f(ctx_ms_per_1k);
        mix_f(ctx_max_tokens);
        mix_f(extra_conc_ms_per_slot);
        mix_f(tail_ms_per_row);
        if (wide) {
            for (float v : wide_ms) mix_f(v);
        }
        return h ? h : 0x504254424C303032ULL;
    }
};

// DS41_BUDGET_FINISH_WEIGHT: exponent of finish_weights(). On (1.5) at three ranks, off elsewhere.
inline constexpr float kThreeRankFinishWeight = 1.5f;
inline constexpr float kMaxFinishWeight       = 3.0f;

inline float finish_weight_from_env(int world) noexcept {
    const float def = world == 3 ? kThreeRankFinishWeight : 0.0f;
    const char* v = std::getenv("DS41_BUDGET_FINISH_WEIGHT");
    if (!v || !*v) return def;
    char* end = nullptr;
    const float x = std::strtof(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(x)) return def;
    return std::clamp(x, 0.0f, kMaxFinishWeight);
}

// Committed tokens per decode step of one request.
struct EmitRate {
    float value = 2.5f;
    void observe(int emitted) noexcept {
        value = std::max(1.0f, value + 0.1f * (static_cast<float>(emitted) - value));
    }
};

// What a token of each request is worth: 1 for the one with the most decode steps left, down to
// exp(-beta) for one that is about to finish. remaining = tokens up to max_tokens.
inline std::vector<float> finish_weights(const std::vector<int32_t>& remaining, const std::vector<EmitRate>& rate,
                                         float beta) {
    std::vector<float> w(remaining.size());
    float longest = 0.0f;
    for (size_t b = 0; b < w.size(); ++b) {
        w[b] = static_cast<float>(std::max<int32_t>(0, remaining[b])) / std::max(1.0f, rate[b].value);
        longest = std::max(longest, w[b]);
    }
    for (float& f : w) f = longest > 0.0f ? std::exp(beta * (f / longest - 1.0f)) : 1.0f;
    return w;
}

struct Config {
    bool      enabled        = false;     // DS41_PROFILED_BUDGET (default off; enabled by DS41_CONC_UNIFY=1)
    bool      sweep          = false;     // DS41_PROFILED_BUDGET_SWEEP (calibration only: cycles Q and logs step times)
    int       max_batch      = kMaxBatch; // DS41_PROFILED_BUDGET_MAX_C (default 16; 64 under DS41_CONC_UNIFY=1)
    int       max_rows       = kMaxRows;  // DS41_PROFILED_BUDGET_MAX_M (default 64; 192 under DS41_CONC_UNIFY=1; independent of CertINT8)
    bool      table_rejected = false;
    float     finish_weight  = 0.0f;      // DS41_BUDGET_FINISH_WEIGHT (0..3; default 1.5 at three ranks, else 0 = off)
    CostTable cost{};

    // The M192 mask is the one the kernels use, read once per process (ds41_decode_m192_fast.hpp).
    static Config from_env(unsigned m192_mask = ds41::m192_fast::mask(), const tp3_cost::Scale& scale = {},
                           int world = 4) noexcept {
        Config c;
        const auto cu = ds41::conc_unify::EffectiveConfig::from_env();
        c.enabled   = cu.profiled_budget_enabled;
        c.sweep     = cu.profiled_budget_sweep;
        c.max_batch = cu.profiled_budget_max_c;
        c.max_rows  = cu.profiled_budget_max_m;
        c.cost.wide = (m192_mask & ds41::m192_fast::kCostKnots) != 0u;
        c.cost.scale(scale);
        c.finish_weight = finish_weight_from_env(world);
        if (const char* v = std::getenv("DS41_PROFILED_BUDGET_TABLE"); v && *v) c.table_rejected = !c.cost.parse(v);
        return c;
    }

    uint64_t table_digest() const noexcept {
        return cost.equals(CostTable{}) ? 0ULL : cost.digest();
    }

    bool applies(int active) const noexcept { return enabled && active >= kMinBatch && active <= max_batch; }
};

// P(draft at `depth` is accepted | its prefix was accepted), from the shortlist posterior `pi`, the
// DSpark confidence head `conf` (< 0: absent) and the request temperature. Logistic blend, fitted on
// 324,303 verified rows (C=1 and C=8). Out of fold it beats both inputs; alone, `pi` is overconfident
// at T=0.6-0.7 (predicted 0.82, accepted 0.73).
inline float accept_probability(float pi, float conf, float temperature, int depth) noexcept {
    const bool has_pi   = std::isfinite(pi) && pi >= 0.0f;
    const bool has_conf = std::isfinite(conf) && conf >= 0.0f;
    if (!has_pi && !has_conf) return 0.0f;
    if (!has_pi) return std::min(conf, 1.0f);
    if (!has_conf) return std::min(pi, 1.0f);
    struct W { float bias, pi, conf, first; };
    constexpr W kGreedy{-0.409f, 0.518f, 0.544f, 0.180f};
    constexpr W kMid{-0.606f, 0.572f, 0.458f, -0.155f};
    constexpr W kHigh{-0.256f, 0.760f, 0.416f, -0.065f};
    const W& w = temperature <= 0.0f ? kGreedy : (temperature < 0.85f ? kMid : kHigh);
    const auto logit = [](float p) noexcept {
        const float q = std::max(1e-4f, std::min(p, 1.0f - 1e-4f));
        return std::log(q / (1.0f - q));
    };
    const float x = w.bias + w.pi * logit(pi) + w.conf * logit(conf) + (depth == 0 ? w.first : 0.0f);
    return 1.0f / (1.0f + std::exp(-x));
}

struct Plan {
    std::vector<int> drafts;       // rows to verify per request, beyond its root
    int   rows     = 0;            // Q
    float expected = 0.0f;         // expected committed tokens, each times its request's weight if there are any
    float step_ms  = 0.0f;         // table cost of Q
};

// `survival[b][d]`: probability that drafts 0..d of request b are all accepted. Values are clamped to
// be non-increasing in d, so the d-th row of a request is never taken before its (d-1)-th.
// `epoch` rotates ties between requests. `sweep` ignores the objective and cycles through the sizes.
// `weight`: one positive value per request (finish_weights), or null to count every token the same.
// `Cost`: CostTable, or with a part of the experts on NVMe tp2::RowCost.
template <typename Cost>
inline Plan plan(const std::vector<std::vector<float>>& survival, int max_depth, int row_cap,
                 float mean_ctx, uint64_t epoch, const Cost& cost, bool sweep = false,
                 const std::vector<float>* weight = nullptr) {
    const int B = static_cast<int>(survival.size());
    Plan best;
    best.drafts.assign(static_cast<size_t>(B), 0);
    if (B <= 0) return best;

    int available = B;
    int drafting  = 0;
    for (const auto& s : survival) {
        const int n = std::min(static_cast<int>(s.size()), std::max(0, max_depth));
        available += n;
        drafting  += n > 0;
    }
    const int cap   = std::max(B, std::min({available, row_cap, kExtMaxRows}));
    const int first = static_cast<int>(epoch % static_cast<uint64_t>(B));

    double expected = B;
    if (weight) {
        expected = 0.0;
        for (const float w : *weight) expected += w;
    }
    best.rows     = B;
    best.expected = static_cast<float>(expected);
    best.step_ms  = cost.step_ms(B, B, drafting, mean_ctx);
    int target = 0;
    if (sweep) {
        int sweep_buckets[kExtMaxRows + 1];
        int n_sweep = 0;
        for (int r = B; r <= cap; ++r) {
            if (r == B || feasible_rows_ext(r, cap)) {
                sweep_buckets[n_sweep++] = r;
            }
        }
        target = (n_sweep > 0) ? sweep_buckets[epoch % static_cast<uint64_t>(n_sweep)] : B;
    }

    std::vector<int>   cur(static_cast<size_t>(B), 0);
    std::vector<float> prev(static_cast<size_t>(B), 1.0f);
    for (int rows = B + 1; rows <= cap; ++rows) {
        int   win       = -1;
        float win_p     = 0.0f;
        float win_value = 0.0f; // win_p times the request's weight
        for (int i = 0; i < B; ++i) {
            const size_t b = static_cast<size_t>((i + first) % B);
            const int    d = cur[b];
            if (d >= max_depth || d >= static_cast<int>(survival[b].size())) continue;
            const float raw = survival[b][static_cast<size_t>(d)];
            const float p   = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev[b])) : 0.0f;
            const float value = weight ? (*weight)[b] * p : p;
            if (win < 0 || value > win_value || (value == win_value && d < cur[static_cast<size_t>(win)])) {
                win       = static_cast<int>(b);
                win_p     = p;
                win_value = value;
            }
        }
        if (win < 0 || (win_value <= 0.0f && !sweep)) break;
        ++cur[static_cast<size_t>(win)];
        prev[static_cast<size_t>(win)] = win_p;
        expected += win_value;
        if (sweep) {
            if (rows > target) break;
            if (!feasible_rows_ext(rows, cap)) continue;
        } else if (!feasible_rows_ext(rows, cap)) {
            continue;
        }
        const float ms = cost.step_ms(rows, B, drafting, mean_ctx);
        if (sweep || expected * best.step_ms > static_cast<double>(best.expected) * ms) {
            best.drafts   = cur;
            best.rows     = rows;
            best.expected = static_cast<float>(expected);
            best.step_ms  = ms;
        }
    }
    return best;
}

// DS41_PROFILED_BUDGET_SWEEP=1: logs the wall time between consecutive decisions, which is one whole
// step of the earlier one. Steps interrupted by a prefill show up as outliers; use medians.
struct SweepLog {
    std::chrono::steady_clock::time_point t0{};
    int   conc = 0, rows = 0, drafting = 0;
    float ctx  = 0.0f;

    void next(int c, int m, int d, float mean_ctx) noexcept {
        const auto now = std::chrono::steady_clock::now();
        if (conc > 0 && conc == c) {
            std::fprintf(stderr, "[ds41_budget] C=%d M=%d drafting=%d ctx=%.0f step_ms=%.3f\n", conc, rows, drafting,
                         static_cast<double>(ctx), std::chrono::duration<double, std::milli>(now - t0).count());
        }
        t0 = now; conc = c; rows = m; drafting = d; ctx = mean_ctx;
    }
};

} // namespace ds41::profiled_budget
