#pragma once

// Profiled verify budget for concurrent speculative decode (2..16 active requests).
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
// The graph-size objective follows DeepSeek's DeepInfer (MIT), csrc/engine/mtp_varlen.hpp. This is an
// independent implementation; DeepInfer's online latency correction is deliberately not used.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ds41::profiled_budget {

inline constexpr int kMinBatch = 2;
inline constexpr int kMaxBatch = 16;
inline constexpr int kMaxRows  = 64; // certified LM head and single-CTA router limit

// Graph sizes the planner may choose: every M up to 24, then the canonical decode buckets.
inline constexpr bool feasible_rows(int m) noexcept {
    return (m >= 1 && m <= 24) || m == 28 || m == 32 || m == 36 || m == 40 || m == 48 || m == 56 || m == 64;
}

// Verify-forward milliseconds at fixed row counts, per concurrency. Linear in between.
// M <= 24: fit to 94 (concurrency, M) medians over 84,907 traced steps at C=2..8 (GLP on, DS41TRC3
// captures of 2026-12-17 and 2026-12-18; weighted RMS 0.73 ms). The steps at M=9 and M=17 are real.
// The C=16 row and every value above M=24 are EXTRAPOLATED. DS41_PROFILED_BUDGET_SWEEP=1 measures them.
inline constexpr int kNumKnots   = 9;
inline constexpr int kNumAnchors = 4;
inline constexpr std::array<int, kNumKnots>   kKnotRows   = {1, 8, 9, 16, 17, 24, 32, 48, 64};
inline constexpr std::array<int, kNumAnchors> kAnchorConc = {2, 4, 8, 16};

struct CostTable {
    std::array<std::array<float, kNumKnots>, kNumAnchors> ms = {{
        {24.9f, 40.4f, 44.9f, 60.5f, 64.9f, 77.1f, 91.0f, 109.6f, 127.0f}, // C=2
        {27.4f, 43.0f, 47.5f, 63.0f, 67.4f, 79.6f, 93.5f, 112.1f, 129.5f}, // C=4
        {32.5f, 48.1f, 52.5f, 68.1f, 72.5f, 84.7f, 98.6f, 117.2f, 134.6f}, // C=8
        {42.7f, 58.3f, 62.7f, 78.3f, 82.7f, 94.9f, 108.8f, 127.4f, 144.8f}, // C=16
    }};
    // Cost outside the verify forward (draft pass and host work), with `drafting` proposing requests.
    float overhead_ms           = 3.4f;
    float overhead_per_draft_ms = 0.5f;
    // Additive cost of the mean context length. Measured up to 2.6K tokens, held flat above 8K.
    float ctx_ms_per_1k  = 0.27f;
    float ctx_max_tokens = 8192.0f;

    float forward_ms(int rows, int conc) const noexcept {
        const int m = std::max(1, std::min(rows, kKnotRows.back()));
        size_t k = 1;
        while (k + 1 < kKnotRows.size() && m > kKnotRows[k]) ++k;
        const float tm = static_cast<float>(m - kKnotRows[k - 1]) /
                         static_cast<float>(kKnotRows[k] - kKnotRows[k - 1]);
        const auto at = [&](size_t a) noexcept { return ms[a][k - 1] + tm * (ms[a][k] - ms[a][k - 1]); };
        const int c = std::max(kAnchorConc.front(), std::min(conc, kAnchorConc.back()));
        size_t a = 1;
        while (a + 1 < kAnchorConc.size() && c > kAnchorConc[a]) ++a;
        const float tc = static_cast<float>(c - kAnchorConc[a - 1]) /
                         static_cast<float>(kAnchorConc[a] - kAnchorConc[a - 1]);
        return at(a - 1) + tc * (at(a) - at(a - 1));
    }

    float step_ms(int rows, int conc, int drafting, float mean_ctx) const noexcept {
        const float ctx = std::isfinite(mean_ctx) ? std::max(0.0f, std::min(mean_ctx, ctx_max_tokens)) : 0.0f;
        return forward_ms(rows, conc) + overhead_ms + overhead_per_draft_ms * static_cast<float>(std::max(0, drafting)) +
               ctx_ms_per_1k * ctx / 1000.0f;
    }

    // "C:ms,ms,...;C:..." with one value per entry of kKnotRows. Replaces the listed anchors.
    // All or nothing: any malformed, unknown, non-positive or decreasing entry rejects the string.
    bool parse(const char* s) noexcept {
        if (!s || !*s) return false;
        CostTable next = *this;
        while (*s) {
            char* end = nullptr;
            const long c = std::strtol(s, &end, 10);
            const auto it = std::find(kAnchorConc.begin(), kAnchorConc.end(), static_cast<int>(c));
            if (end == s || *end != ':' || it == kAnchorConc.end()) return false;
            auto& row = next.ms[static_cast<size_t>(it - kAnchorConc.begin())];
            s = end + 1;
            for (size_t k = 0; k < row.size(); ++k) {
                const float v = std::strtof(s, &end);
                if (end == s || !std::isfinite(v) || v <= 0.0f || (k > 0 && v < row[k - 1])) return false;
                row[k] = v;
                const bool last = k + 1 == row.size();
                if (!last && *end != ',') return false;
                if (last && *end != ';' && *end != '\0') return false;
                s = (*end == '\0') ? end : end + 1;
            }
        }
        *this = next;
        return true;
    }
};

struct Config {
    bool      enabled  = false; // DS41_PROFILED_BUDGET (off until it is qualified on TP4)
    bool      sweep    = false; // DS41_PROFILED_BUDGET_SWEEP (calibration only: cycles Q and logs step times)
    int       max_rows = kMaxRows; // DS41_PROFILED_BUDGET_MAX_M
    bool      table_rejected = false;
    CostTable cost{};

    static Config from_env() noexcept {
        Config c;
        const auto flag = [](const char* name, bool def) noexcept {
            const char* v = std::getenv(name);
            return (v && *v) ? std::atoi(v) != 0 : def;
        };
        c.enabled = flag("DS41_PROFILED_BUDGET", false);
        c.sweep   = flag("DS41_PROFILED_BUDGET_SWEEP", false);
        if (const char* v = std::getenv("DS41_PROFILED_BUDGET_MAX_M"); v && *v) {
            const int m = std::atoi(v);
            if (m >= kMinBatch && m <= kMaxRows) c.max_rows = m;
        }
        if (const char* v = std::getenv("DS41_PROFILED_BUDGET_TABLE"); v && *v) c.table_rejected = !c.cost.parse(v);
        return c;
    }

    bool applies(int active) const noexcept { return enabled && active >= kMinBatch && active <= kMaxBatch; }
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
    float expected = 0.0f;         // expected committed tokens
    float step_ms  = 0.0f;         // table cost of Q
};

// `survival[b][d]`: probability that drafts 0..d of request b are all accepted. Values are clamped to
// be non-increasing in d, so the d-th row of a request is never taken before its (d-1)-th.
// `epoch` rotates ties between requests. `sweep` ignores the objective and cycles through the sizes.
inline Plan plan(const std::vector<std::vector<float>>& survival, int max_depth, int row_cap,
                 float mean_ctx, uint64_t epoch, const CostTable& cost, bool sweep = false) {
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
    const int cap   = std::max(B, std::min(available, row_cap));
    const int first = static_cast<int>(epoch % static_cast<uint64_t>(B));

    best.rows     = B;
    best.expected = static_cast<float>(B);
    best.step_ms  = cost.step_ms(B, B, drafting, mean_ctx);
    const int target = sweep ? B + static_cast<int>((epoch * 7u) % static_cast<uint64_t>(cap - B + 1)) : 0;

    std::vector<int>   cur(static_cast<size_t>(B), 0);
    std::vector<float> prev(static_cast<size_t>(B), 1.0f);
    double expected = B;
    for (int rows = B + 1; rows <= cap; ++rows) {
        int   win   = -1;
        float win_p = 0.0f;
        for (int i = 0; i < B; ++i) {
            const size_t b = static_cast<size_t>((i + first) % B);
            const int    d = cur[b];
            if (d >= max_depth || d >= static_cast<int>(survival[b].size())) continue;
            const float raw = survival[b][static_cast<size_t>(d)];
            const float p   = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev[b])) : 0.0f;
            if (win < 0 || p > win_p || (p == win_p && d < cur[static_cast<size_t>(win)])) {
                win   = static_cast<int>(b);
                win_p = p;
            }
        }
        if (win < 0 || (win_p <= 0.0f && !sweep)) break;
        ++cur[static_cast<size_t>(win)];
        prev[static_cast<size_t>(win)] = win_p;
        expected += win_p;
        if (sweep) {
            if (rows > target) break;
            if (!feasible_rows(rows)) continue;
        } else if (!feasible_rows(rows)) {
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
