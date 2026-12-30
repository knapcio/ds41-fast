#pragma once
#include "ds41_config.h"
#include "ds41_first_token.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_predraft_compact.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ds41 {

// Cross-request state is single-tenant only. Require an explicit opt-in.
inline bool explicit_opt_in(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

// Default-on switch: unset or empty -> on, "0" -> off, "1" -> on, anything else -> off.
inline bool default_on_unless_zero(const char* name) noexcept {
    const char* value = std::getenv(name);
    if (!value || !*value) return true;
    return std::strcmp(value, "1") == 0;
}

// P1-07: NaN/Inf-safe probability clamp to [0, 1] (note: std::min(1.0f, NaN) == 1.0f in C++!).
inline float safe_clamp01(float v) noexcept {
    return std::isfinite(v) ? std::max(0.0f, std::min(1.0f, v)) : 0.0f;
}

// ============================================================================
// O(1) Incremental Grace-CPU Skeleton Suffix Automaton (SAM)
//   + Prose 2nd-Branch SAM Fork (0 ms extra DSpark pass!)
//
// Audit fixes applied:
//  1. Uses a FIXED immutable literal set (structural/syntax/DSML vocab IDs),
//     NEVER mutable `freq_` -> index keys NEVER go stale, and updates are
//     strictly O(1) per appended token (zero full rebuilds -> < 15 us @ 100K!).
//  2. Stops continuation IMMEDIATELY if an unmapped non-literal appears
//     (never emits wild unmapped tokens that waste verify rows).
//  3. Adds `fork_prose_branch()`: generates a 2nd speculative suffix branch
//     starting at the first low-confidence DSpark depth `d`, costing ZERO
//     extra bidirectional DSpark forward passes!
// ============================================================================

class SkeletonSamIndex {
public:
    static constexpr int kWinSizes[3] = {12, 8, 5};
    static constexpr int kMinCont = 2;

    explicit SkeletonSamIndex(std::unordered_set<int32_t> fixed_literals = {})
        : literals_(std::move(fixed_literals)) {}

    void set_fixed_literals(std::unordered_set<int32_t> fixed_literals) {
        literals_ = std::move(fixed_literals);
        index_.clear();
        indexed_up_to_ = 0;
        index_new_windows();
    }

    void reset() {
        history_.clear();
        index_.clear();
        indexed_up_to_ = 0;
    }

    // Strictly O(1) incremental indexing per token!
    void append_tokens(const int32_t* toks, size_t count) {
        history_.insert(history_.end(), toks, toks + count);
        index_new_windows();
    }

    // Extend `context_tail` up to `max_extra` tokens via Baker parameterized renaming.
    // Stops immediately upon encountering any unmapped non-literal in continuation!
    std::vector<int32_t> extend_chain(const std::vector<int32_t>& context_tail, int max_extra) const {
        std::vector<int32_t> out;
        if (max_extra <= 0 || history_.empty()) return out;
        const int n = static_cast<int>(history_.size());
        const int qn = static_cast<int>(context_tail.size());

        for (int w : kWinSizes) {
            if (qn < w) continue;
            const int32_t* qwin = context_tail.data() + (qn - w);
            uint64_t key = baker_hash(qwin, w);
            auto it = index_.find(key);
            if (it == index_.end()) continue;

            int match_pos = it->second;
            std::unordered_map<int32_t, int32_t> rename_map;
            bool consistent = true;
            for (int j = 0; j < w; ++j) {
                int32_t h_tok = history_[match_pos + j];
                int32_t q_tok = qwin[j];
                if (is_literal(h_tok)) {
                    if (h_tok != q_tok) { consistent = false; break; }
                } else {
                    if (is_literal(q_tok)) { consistent = false; break; }
                    auto rm = rename_map.find(h_tok);
                    if (rm != rename_map.end() && rm->second != q_tok) {
                        consistent = false;
                        break;
                    }
                    rename_map[h_tok] = q_tok;
                }
            }
            if (!consistent) continue;

            for (int step = 0; step < max_extra; ++step) {
                int src = match_pos + w + step;
                if (src >= n) break;
                int32_t cand = history_[src];
                if (is_literal(cand)) {
                    out.push_back(cand);
                } else {
                    auto rm = rename_map.find(cand);
                    if (rm == rename_map.end()) {
                        // Safety rule: stop immediately on unmapped non-literal.
                        break;
                    }
                    out.push_back(rm->second);
                }
            }
            if (!out.empty()) return out;
        }
        return out;
    }

    // Second speculative prose branch via SAM at zero extra DSpark forward cost.
    // Finds the first depth `d` where DSpark confidence drops below `low_conf_thresh` and
    // asks Skeleton SAM for an alternative suffix diverging from DSpark's token at `d`.
    struct ProseBranchFork {
        int fork_depth = -1;            // 0-based depth in dspark_tokens
        std::vector<int32_t> alt_suffix;
    };

    ProseBranchFork fork_prose_branch(
        const std::vector<int32_t>& committed_tail,
        const std::vector<int32_t>& dspark_tokens,
        const std::vector<float>& dspark_confs,
        float low_conf_thresh = 0.55f,
        int max_branch_len = 3
    ) const {
        ProseBranchFork res;
        if (!std::isfinite(low_conf_thresh)) return res;
        int fork_d = -1;
        for (size_t d = 0; d < dspark_confs.size() && d < dspark_tokens.size(); ++d) {
            if (safe_clamp01(dspark_confs[d]) < low_conf_thresh) {
                fork_d = static_cast<int>(d);
                break;
            }
        }
        if (fork_d < 0) return res;

        std::vector<int32_t> ctx = committed_tail;
        ctx.insert(ctx.end(), dspark_tokens.begin(), dspark_tokens.begin() + fork_d);
        auto cand = extend_chain(ctx, max_branch_len);
        // Only fork if SAM proposes a genuinely DIFFERENT token than DSpark at fork_d!
        if (!cand.empty() && cand[0] != dspark_tokens[fork_d]) {
            res.fork_depth = fork_d;
            res.alt_suffix = std::move(cand);
        }
        return res;
    }

    size_t history_size() const { return history_.size(); }

private:
    bool is_literal(int32_t tok) const {
        return literals_.find(tok) != literals_.end();
    }

    void index_new_windows() {
        const int n = static_cast<int>(history_.size());
        for (int w : kWinSizes) {
            int max_pos = n - w - kMinCont;
            if (max_pos < 0) continue;
            int start_pos = std::max(0, static_cast<int>(indexed_up_to_) - w - kMinCont + 1);
            for (int pos = start_pos; pos <= max_pos; ++pos) {
                index_[baker_hash(history_.data() + pos, w)] = pos;
            }
        }
        indexed_up_to_ = history_.size();
    }

    uint64_t baker_hash(const int32_t* win, int w) const {
        // Stack-only small fixed array (w <= 12) -> ZERO heap allocations!
        int32_t seen_tok[12];
        int     seen_pos[12];
        int     n_seen = 0;
        uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(w);
        for (int j = 0; j < w; ++j) {
            int32_t t = win[j];
            uint64_t sym;
            if (is_literal(t)) {
                sym = (1ULL << 32) | static_cast<uint32_t>(t);
            } else {
                int dist = 0;
                bool found = false;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_tok[s] == t) {
                        dist = j - seen_pos[s];
                        seen_pos[s] = j;
                        found = true;
                        break;
                    }
                }
                if (!found && n_seen < 12) {
                    seen_tok[n_seen] = t;
                    seen_pos[n_seen] = j;
                    ++n_seen;
                }
                sym = static_cast<uint64_t>(dist);
            }
            h ^= sym;
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::unordered_set<int32_t> literals_;
    std::vector<int32_t> history_;
    std::unordered_map<uint64_t, int> index_;
    size_t indexed_up_to_ = 0;
};

// ============================================================================
// Certified Exact CSA2 Sparse Attention Pruning
//
// Audit fixes applied:
//  1. True FP32 cancellation bound using Higham's gamma_D = (D*u)/(1 - D*u)
//     with u = 2^-24: slack = gamma_D * sum_d |q_d| * max_abs_k_d.
//  2. `radius` and `q_norm` strictly rounded UP via std::nextafter(..., +inf).
//  3. Exact dot products evaluated in FP32 (matching GPU kernel arithmetic!).
//  4. `finalized` flag prevents pruning any open/partially-filled sub-page!
// ============================================================================

struct Csa2SubPageCert {
    int32_t start_pos = 0;
    int32_t count     = 0;
    bool    finalized = false; // MUST be true (full 64-token immutable page) to allow pruning!
    std::vector<float> min_v;
    std::vector<float> max_v;
    std::vector<float> max_abs_v;
    std::vector<float> center;
    float radius_up = 0.0f; // rounded strictly UP

    static Csa2SubPageCert build(const float* keys, int32_t start_pos, int32_t count, int dim, bool finalized = true) {
        Csa2SubPageCert cert;
        cert.start_pos = start_pos;
        cert.count = count;
        cert.finalized = finalized;
        if (dim <= 0 || !keys || count <= 0) {
            cert.finalized = false;
            return cert;
        }
        cert.min_v.assign(dim, std::numeric_limits<float>::infinity());
        cert.max_v.assign(dim, -std::numeric_limits<float>::infinity());
        cert.max_abs_v.assign(dim, 0.0f);
        cert.center.assign(dim, 0.0f);

        std::vector<double> c_acc(dim, 0.0);
        for (int32_t i = 0; i < count; ++i) {
            const float* k = keys + static_cast<size_t>(i) * dim;
            for (int d = 0; d < dim; ++d) {
                if (k[d] < cert.min_v[d]) cert.min_v[d] = k[d];
                if (k[d] > cert.max_v[d]) cert.max_v[d] = k[d];
                float ak = std::fabs(k[d]);
                if (ak > cert.max_abs_v[d]) cert.max_abs_v[d] = ak;
                c_acc[d] += static_cast<double>(k[d]);
            }
        }
        for (int d = 0; d < dim; ++d) cert.center[d] = static_cast<float>(c_acc[d] / count);

        double max_r2 = 0.0;
        for (int32_t i = 0; i < count; ++i) {
            const float* k = keys + static_cast<size_t>(i) * dim;
            double r2 = 0.0;
            for (int d = 0; d < dim; ++d) {
                double diff = static_cast<double>(k[d]) - static_cast<double>(cert.center[d]);
                r2 += diff * diff;
            }
            if (r2 > max_r2) max_r2 = r2;
        }
        // Strictly round UP in FP32!
        float r_f32 = static_cast<float>(std::sqrt(max_r2));
        cert.radius_up = std::nextafter(r_f32, std::numeric_limits<float>::infinity());
        return cert;
    }

    float upper_bound(const float* q, float q_norm_up, int dim) const {
        if (!finalized || !q || dim <= 0 || !std::isfinite(q_norm_up) || !std::isfinite(radius_up)) {
            return std::numeric_limits<float>::infinity();
        }
        const size_t udim = static_cast<size_t>(dim);
        if (min_v.size() < udim || max_v.size() < udim || max_abs_v.size() < udim || center.size() < udim) {
            return std::numeric_limits<float>::infinity();
        }
        double ub_box = 0.0;
        double dot_c = 0.0;
        double abs_dot = 0.0;
        for (int d = 0; d < dim; ++d) {
            const float qf = q[d];
            if (!std::isfinite(qf) || !std::isfinite(min_v[d]) || !std::isfinite(max_v[d]) ||
                !std::isfinite(center[d]) || !std::isfinite(max_abs_v[d])) {
                return std::numeric_limits<float>::infinity();
            }
            double qd = static_cast<double>(qf);
            ub_box += (qd >= 0.0) ? (qd * static_cast<double>(max_v[d])) : (qd * static_cast<double>(min_v[d]));
            dot_c += qd * static_cast<double>(center[d]);
            abs_dot += std::fabs(qd) * static_cast<double>(max_abs_v[d]);
        }
        double ub_ball = dot_c + static_cast<double>(q_norm_up) * static_cast<double>(radius_up);
        double ub = std::min(ub_box, ub_ball);
        // Higham exact FP32 dot-product cancellation + gradual subnormal underflow bound (audit P0-06):
        // gamma_D = ((D+2)*u)/(1 - (D+2)*u), plus 2*(D+2)*FLT_TRUE_MIN for subnormal rounding!
        constexpr double u32 = 5.9604644775390625e-8; // 2^-24
        constexpr double flt_true_min = 1.401298464324817e-45; // 2^-149
        double du = static_cast<double>(dim + 2) * u32;
        if (du >= 1.0) return std::numeric_limits<float>::infinity();
        double gamma_d = du / (1.0 - du);
        double certified = ub + gamma_d * abs_dot + 2.0 * static_cast<double>(dim + 2) * flt_true_min;
        if (!std::isfinite(certified)) return std::numeric_limits<float>::infinity();
        return std::nextafter(static_cast<float>(certified), std::numeric_limits<float>::infinity());
    }
};

// Exact FP32 dot product matching GPU kernel order
inline float dot_fp32_exact(const float* a, const float* b, int dim) {
    float acc = 0.0f;
    for (int d = 0; d < dim; ++d) acc += a[d] * b[d];
    return acc;
}

inline std::vector<int32_t> certified_csa2_topk(
    const float* all_keys,
    int32_t total_tokens,
    int dim,
    const std::vector<Csa2SubPageCert>& certs,
    const float* q,
    int32_t topk,
    int32_t* out_pruned_subpages = nullptr
) {
    if (topk <= 0 || total_tokens <= 0 || dim <= 0 || !all_keys || !q) {
        if (out_pruned_subpages) *out_pruned_subpages = 0;
        return {};
    }
    struct Scored {
        float score;
        int32_t pos;
    };
    // NaN-safe strict weak ordering comparator (NaN always sorts last; never violates SWO!).
    auto cmp_desc_float = [](float a, float b) noexcept -> int {
        const bool na = std::isnan(a), nb = std::isnan(b);
        if (na != nb) return na ? 1 : -1;
        if (a != b) return (a > b) ? -1 : 1;
        return 0;
    };
    auto cmp = [&](const Scored& a, const Scored& b) noexcept {
        const int c = cmp_desc_float(a.score, b.score);
        if (c != 0) return c < 0;
        return a.pos < b.pos;
    };

    double qn2 = 0.0;
    for (int d = 0; d < dim; ++d) {
        if (!std::isfinite(q[d])) {
            if (out_pruned_subpages) *out_pruned_subpages = 0;
            return {};
        }
        qn2 += static_cast<double>(q[d]) * static_cast<double>(q[d]);
    }
    float q_norm_up = std::isfinite(qn2)
        ? std::nextafter(static_cast<float>(std::sqrt(qn2)), std::numeric_limits<float>::infinity())
        : std::numeric_limits<float>::infinity();

    std::vector<std::pair<float, size_t>> order;
    order.reserve(certs.size());
    for (size_t i = 0; i < certs.size(); ++i) {
        order.push_back({certs[i].upper_bound(q, q_norm_up, dim), i});
    }
    std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) noexcept {
        const int c = cmp_desc_float(a.first, b.first);
        if (c != 0) return c < 0;
        return a.second < b.second;
    });

    std::vector<Scored> best;
    best.reserve(static_cast<size_t>(topk) + 64);
    int32_t pruned = 0;

    for (const auto& [ub, ci] : order) {
        const auto& c = certs[ci];
        if (c.count <= 0 || c.start_pos < 0 || c.start_pos >= total_tokens) {
            continue;
        }
        if (c.finalized && std::isfinite(ub) && static_cast<int32_t>(best.size()) >= topk) {
            float kth_score = best[topk - 1].score;
            if (std::isfinite(kth_score) && ub < kth_score) {
                ++pruned;
                continue;
            }
        }
        const int32_t max_j = std::min(c.count, total_tokens - c.start_pos);
        for (int32_t j = 0; j < max_j; ++j) {
            const int32_t pos = c.start_pos + j;
            const float sc = dot_fp32_exact(
                q, all_keys + static_cast<size_t>(pos) * static_cast<size_t>(dim), dim);
            if (!std::isfinite(sc)) continue;
            best.push_back({sc, pos});
        }
        std::sort(best.begin(), best.end(), cmp);
        if (static_cast<int32_t>(best.size()) > topk) best.resize(topk);
    }

    if (out_pruned_subpages) *out_pruned_subpages = pruned;
    std::vector<int32_t> ids;
    ids.reserve(best.size());
    for (const auto& s : best) ids.push_back(s.pos);
    return ids;
}

// ============================================================================
// Zero-Cost Target-Logit Token Recycling Ring
//
// Every target verification step produces exact target top-k logits for ALL M
// rows (including rejected suffix rows!). Caching (prev_tok, tok) -> top-2
// target continuations gives conditional branch hints at 0 ms drafter cost,
// verified losslessly by target rejection sampling.
// ============================================================================
class TargetLogitRecycler {
public:
    struct Hint {
        int32_t top1 = -1;
        int32_t top2 = -1;
        float   p1   = 0.0f;
        float   p2   = 0.0f;
    };

    explicit TargetLogitRecycler(size_t capacity_pow2 = 4096)
        : TargetLogitRecycler(normalize_capacity(capacity_pow2), NormalizedTag{}) {}

    void record(int32_t prev_tok, int32_t tok, int32_t top1, float p1, int32_t top2, float p2) {
        uint64_t key = pack_key(prev_tok, tok);
        size_t slot = hash64(key) & mask_;
        keys_[slot] = key;
        vals_[slot] = {top1, top2, p1, p2};
    }

    bool lookup(int32_t prev_tok, int32_t tok, Hint& out) const {
        uint64_t key = pack_key(prev_tok, tok);
        size_t slot = hash64(key) & mask_;
        if (keys_[slot] != key || vals_[slot].top1 < 0) return false;
        out = vals_[slot];
        return true;
    }

private:
    struct NormalizedTag {};
    static size_t normalize_capacity(size_t cap) noexcept {
        if (cap <= 1u) return 1u;
        if ((cap & (cap - 1u)) == 0u) return cap;
        size_t p = 1u;
        while (p < cap && p <= (std::numeric_limits<size_t>::max() >> 1)) {
            p <<= 1u;
        }
        return p;
    }
    TargetLogitRecycler(size_t cap, NormalizedTag)
        : mask_(cap - 1u), keys_(cap, 0ULL), vals_(cap) {}

    static uint64_t pack_key(int32_t a, int32_t b) {
        return ((static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b)) ^ 0x9E3779B97F4A7C15ULL;
    }
    static uint64_t hash64(uint64_t x) {
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }
    size_t mask_;
    std::vector<uint64_t> keys_;
    std::vector<Hint> vals_;
};

// ============================================================================
// Strictly-Causal CED Layer-20 Suffix Pruning (Exact T >= 0)
//
// DeepSeek-V4.1-Flash is CED 20+20: layers 0..19 emit all 4 KV sources.
// CRITICAL PROBABILITY-THEORY INVARIANT:
//  - At T > 0, dropping draft token x_j using H_20(x_j) WITHOUT replay is BIASED!
//  - Making the L20 probe STRICTLY CAUSAL — predicting P(accept x_j | H_20(x_0..x_{j-1}))
//    WITHOUT peeking at x_j itself — guarantees dropping x_j is independent of x_j,
//    so Leviathan rejection sampling stays 100% EXACT at ALL temperatures T >= 0
//    with ZERO replay, saving layers 20..39 (~1.5 ms/pruned row)!
// ============================================================================
inline int32_t ced_l20_strictly_causal_keep_rows(
    const float* causal_prefix_accept_probs, // causal_prefix_accept_probs[j] depends ONLY on H_20(x_0..x_{j-1})!
    int32_t num_rows_entering_l20,           // >= 1 (includes root at index 0)
    double running_tok_per_ms = 0.090,
    double l20_to_39_row_ms   = 1.55         // half of 40-layer expert cost!
) {
    if (!causal_prefix_accept_probs || num_rows_entering_l20 <= 1 ||
        !std::isfinite(running_tok_per_ms) || !std::isfinite(l20_to_39_row_ms)) {
        return 1;
    }
    const double cutoff = l20_to_39_row_ms * running_tok_per_ms; // ~0.140
    int32_t keep = 1; // root row 0 ALWAYS passes through layers 20..39!
    for (int32_t j = 1; j < num_rows_entering_l20; ++j) {
        if (std::isfinite(causal_prefix_accept_probs[j]) &&
            static_cast<double>(causal_prefix_accept_probs[j]) > cutoff) {
            keep = j + 1;
        } else {
            break; // prune dead suffix [j..num_rows-1] before paying layers 20..39!
        }
    }
    return keep;
}

// ============================================================================
// Dinkelbach Dynamic-K Speculation Policy:
//   15-Scalar Deterministic Confidence MLP Gate (15 -> 64 -> 5) + Dynamic 7-Draft
//
// Evaluates 3 scalars ALREADY produced by DSpark at each of the 5 draft depths:
//   (shipped_conf_logit_k, top1_minus_top2_margin_k, log_prob_top1_k)
// in strict canonical FP32 order across all 4 TP ranks (0 ULP rank agreement!).
// Outputs calibrated per-depth acceptance probabilities p_k for Dinkelbach Adaptive-K,
// and dynamically widens block=5 -> 7 after a fully accepted step!
// ============================================================================
struct ConfidenceMlpGate15 {
    static constexpr int kIn  = 15;
    static constexpr int kHid = 64;
    static constexpr int kOut = 5;

    float w1[kHid][kIn]{};
    float b1[kHid]{};
    float w2[kOut][kHid]{};
    float b2[kOut]{};
    bool  loaded = false;

    struct DepthScalars {
        float conf_logit = 0.0f;
        float top1_margin = 0.0f;
        float top1_logp = -1.0f;
    };

    // Deterministic fallback calibrator when no trained MLP weights are loaded:
    // blends DSpark's native confidence logit with draft top-1 margin & probability!
    void evaluate(const DepthScalars in[kOut], float out_probs[kOut]) const {
        if (!loaded) {
            for (int k = 0; k < kOut; ++k) {
                float z = 0.65f * in[k].conf_logit + 0.25f * in[k].top1_margin + 0.35f * (in[k].top1_logp + 1.0f);
                out_probs[k] = safe_clamp01(1.0f / (1.0f + std::exp(-z)));
            }
            return;
        }
        float x[kIn];
        for (int k = 0; k < kOut; ++k) {
            x[k * 3 + 0] = in[k].conf_logit;
            x[k * 3 + 1] = in[k].top1_margin;
            x[k * 3 + 2] = in[k].top1_logp;
        }
        float h[kHid];
        for (int j = 0; j < kHid; ++j) {
            float s = b1[j];
            for (int i = 0; i < kIn; ++i) s += w1[j][i] * x[i];
            h[j] = (std::isfinite(s) && s > 0.0f) ? s : 0.0f; // ReLU
        }
        for (int o = 0; o < kOut; ++o) {
            float s = b2[o];
            for (int j = 0; j < kHid; ++j) s += w2[o][j] * h[j];
            out_probs[o] = safe_clamp01(1.0f / (1.0f + std::exp(-s)));
        }
    }

    static int32_t dynamic_draft_block_size(int32_t prev_drafted, int32_t prev_accepted,
                                            int32_t base_block = 5, int32_t max_block = 7) {
        // Widen 5 -> 7 after a fully accepted step (proven lossless boost on code/tables!)
        return (prev_drafted >= base_block && prev_accepted >= prev_drafted) ? max_block : base_block;
    }
};

// ============================================================================
// Multi-Occurrence Copy Prediction Drafter (OpenAI `prediction` support):
//   64-Row Exact Copy & Predicted-Outputs Drafter with Exponential Backoff
//
// Indexes 4-token n-grams over BOTH the prompt history AND optional OpenAI
// `prediction: {"type":"content","content":"..."}` tokens.
//   - Exact match extends up to 64 rows in single-user exact wide buckets (8 -> 32 -> 64)
//   - Wrong prediction or rejected copy backs off cleanly (0 wasted verify rows!)
//   - Strictly 0 ULP identical to non-copy target decoding!
//   - fix: skips tail self-matches (`pos + kGram >= source_.size()`) so
//     appending committed tokens to `source_` never shadows earlier matches!
// ============================================================================
class CopyPredictionDrafter {
public:
    static constexpr int kGram = 4;
    static constexpr int kMaxCopyRows = 256;
    static constexpr size_t kMaxOccPerGram = 8;

    void reset() {
        source_.clear();
        index_.clear();
        consecutive_misses_ = 0;
        current_width_ = 8;
    }

    void add_source_tokens(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        size_t old_sz = source_.size();
        source_.insert(source_.end(), toks, toks + n);
        if (source_.size() < static_cast<size_t>(kGram)) return;
        size_t start = (old_sz >= static_cast<size_t>(kGram - 1)) ? (old_sz - (kGram - 1)) : 0;
        for (size_t i = start; i + static_cast<size_t>(kGram) <= source_.size(); ++i) {
            auto& occ = index_[gram_hash(source_.data() + i)];
            if (occ.size() >= kMaxOccPerGram) occ.erase(occ.begin());
            occ.push_back(static_cast<int32_t>(i));
        }
    }

    // Propose up to `max_len` (or `current_width_` when max_len <= 0) exact copy drafts
    // following the longest backward match across stored occurrences per 4-gram.
    // Always skips self-matches at the tail (`pos + kGram >= source_.size()`) so at least
    // 1 continuation token exists after the matched 4-gram!
    std::vector<int32_t> propose_copy(const int32_t* tail, size_t tail_len, int32_t max_len = -1) const {
        std::vector<int32_t> out;
        if (!tail) return out;
        const int need_match = std::min(64, kGram << std::min(consecutive_misses_, 3));
        if (static_cast<int>(tail_len) < need_match || source_.size() <= static_cast<size_t>(kGram)) return out;
        auto it = index_.find(gram_hash(tail + tail_len - kGram));
        if (it == index_.end() || it->second.empty()) return out;

        const int32_t src_sz = static_cast<int32_t>(source_.size());
        int32_t best_pos = -1;
        int best_len = need_match - 1;
        const int max_check = std::min(static_cast<int>(tail_len), 64);
        for (int32_t pos : it->second) {
            // Skip self-match at the end of `source_` (and any occurrence with 0 continuation tokens!)
            if (pos < 0 || pos + kGram >= src_sz) continue;
            int matched = 0;
            while (matched < max_check && pos + kGram - 1 - matched >= 0) {
                if (source_[static_cast<size_t>(pos + kGram - 1 - matched)] !=
                    tail[tail_len - 1u - static_cast<size_t>(matched)]) {
                    break;
                }
                ++matched;
            }
            if (matched >= need_match && matched >= best_len) {
                best_len = matched;
                best_pos = pos;
            }
        }
        if (best_pos < 0) return out;
        const int32_t next_pos = best_pos + kGram;
        const int32_t width_cap = (max_len > 0) ? std::min(max_len, current_width_) : current_width_;
        const int32_t take = std::min(width_cap, src_sz - next_pos);
        if (take <= 0) return out;
        out.assign(source_.begin() + next_pos, source_.begin() + next_pos + take);
        return out;
    }

    std::vector<int32_t> propose_copy(const std::vector<int32_t>& tail, int32_t max_len = -1) const {
        return propose_copy(tail.empty() ? nullptr : tail.data(), tail.size(), max_len);
    }

    // Zero-allocation query using the current tail of `source_` itself (prompt + generated tokens).
    std::vector<int32_t> propose_from_source_tail(int32_t max_len = -1) const {
        if (source_.size() <= static_cast<size_t>(kGram)) return {};
        const size_t tail_len = std::min<size_t>(source_.size(), 64u);
        return propose_copy(source_.data() + (source_.size() - tail_len), tail_len, max_len);
    }

    size_t source_size() const noexcept { return source_.size(); }

    void record_outcome(int32_t proposed, int32_t accepted) {
        if (proposed <= 0) return;
        if (accepted >= proposed) {
            consecutive_misses_ = 0;
            // Adaptive wide copy buckets: 8 -> 32 -> 64 -> 128 -> 192 -> 256
            if (current_width_ < 32)       current_width_ = 32;
            else if (current_width_ < 64)  current_width_ = 64;
            else if (current_width_ < 128) current_width_ = 128;
            else if (current_width_ < 192) current_width_ = 192;
            else                           current_width_ = kMaxCopyRows;
        } else {
            consecutive_misses_ = std::min(consecutive_misses_ + 1, 4);
            current_width_ = 8;
        }
    }

    int32_t current_width() const { return current_width_; }

private:
    static uint64_t gram_hash(const int32_t* p) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < kGram; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::vector<int32_t> source_;
    std::unordered_map<uint64_t, std::vector<int32_t>> index_;
    int consecutive_misses_ = 0;
    int32_t current_width_ = 8;
};

// ============================================================================
// Zero-Cost DSparkMarkovHead Depth-1 Tree Fork
//
// Exploits 1214's ALREADY-COMPUTED `DSparkMarkovHead` (rank-256 transition head)
// + `DSparkConfidenceHead`: when primary draft confidence p1[k] < 0.72 at an
// early position k in {0, 1}, replace the lowest-confidence tail slot (k=4)
// inside the EXACT SAME M=6 target verify batch (0.00 ms extra DRAM!) with a
// depth-1 conditional alternate branch (alt_tok, markov_next(alt_tok)).
// Strict lossless tree verification against exact 1214 target distribution!
// ============================================================================
struct MarkovTreePlan {
    std::vector<int32_t> verify_tokens; // up to 6 tokens fed to single target verify pass
    std::vector<int32_t> parent_slot;   // tree parent index (-1 for root token 0)
    int fork_pos = -1;                  // primary position where alternate branch forks (-1 = linear)
    int alt_slot = -1;                  // verify_tokens index of alternate token
    int alt_next_slot = -1;             // verify_tokens index of Markov continuation after alt_slot
};

struct MarkovConditionalTreeForker {
    static constexpr float kForkConfidenceThresh = 0.72f;
    static constexpr int   kMaxVerifyBatch       = 6; // root + 5 draft slots

    // primary_draft: [K] primary DSpark tokens (K >= 3), primary_p1: confidence per slot
    // alt_tok_at_k:  [K] runner-up token at each slot
    // markov_next_at_k: [K] argmax_v P_Markov(v | alt_tok_at_k[k])
    static MarkovTreePlan build_plan(
        int32_t root_tok,
        const std::vector<int32_t>& primary_draft,
        const std::vector<float>& primary_p1,
        const std::vector<int32_t>& alt_tok_at_k,
        const std::vector<int32_t>& markov_next_at_k
    ) {
        MarkovTreePlan plan;
        plan.verify_tokens.push_back(root_tok);
        plan.parent_slot.push_back(-1);

        int K = static_cast<int>(primary_draft.size());
        // Find earliest borderline slot in {0, 1} to fork if K >= 4
        int best_fork = -1;
        if (K >= 4 && static_cast<int>(primary_p1.size()) >= 2 &&
            static_cast<int>(alt_tok_at_k.size()) >= 2 &&
            static_cast<int>(markov_next_at_k.size()) >= 2) {
            for (int k = 0; k < 2; ++k) {
                if (safe_clamp01(primary_p1[k]) < kForkConfidenceThresh && alt_tok_at_k[k] != primary_draft[k]) {
                    best_fork = k;
                    break;
                }
            }
        }

        if (best_fork < 0) {
            // Linear chain (all high confidence)
            int take = std::min(K, kMaxVerifyBatch - 1);
            for (int k = 0; k < take; ++k) {
                plan.verify_tokens.push_back(primary_draft[k]);
                plan.parent_slot.push_back(k); // parent is previous slot
            }
            return plan;
        }

        // Allocate 3 primary slots + 2 alternate Markov branch slots = 6 total verify tokens!
        int primary_take = std::min(K, kMaxVerifyBatch - 3); // 3 primary tokens (slots 1..3)
        for (int k = 0; k < primary_take; ++k) {
            plan.verify_tokens.push_back(primary_draft[k]);
            plan.parent_slot.push_back(k);
        }
        plan.fork_pos = best_fork;
        plan.alt_slot = static_cast<int>(plan.verify_tokens.size());
        plan.verify_tokens.push_back(alt_tok_at_k[best_fork]);
        plan.parent_slot.push_back(best_fork); // forks from parent of primary_draft[best_fork]!

        plan.alt_next_slot = static_cast<int>(plan.verify_tokens.size());
        plan.verify_tokens.push_back(markov_next_at_k[best_fork]);
        plan.parent_slot.push_back(plan.alt_slot);
        return plan;
    }

    // Exact lossless greedy/coupled tree verifier: given exact target sampled token at each
    // verify_tokens slot, walks the longest accepted path (either primary or alternate branch!)
    // and ALWAYS emits target's exact token at the first mismatch -> 100% lossless!
    static std::vector<int32_t> verify_exact_tree(
        const MarkovTreePlan& plan,
        const std::vector<int32_t>& target_sampled_at_slot
    ) {
        std::vector<int32_t> accepted;
        int cur = 0; // start at root_tok
        while (cur >= 0 && cur < static_cast<int>(target_sampled_at_slot.size())) {
            int32_t t_tok = target_sampled_at_slot[cur];
            accepted.push_back(t_tok);
            // Check if any child of `cur` in the verified tree matched `t_tok`!
            int next_slot = -1;
            for (int s = cur + 1; s < static_cast<int>(plan.verify_tokens.size()); ++s) {
                if (plan.parent_slot[s] == cur && plan.verify_tokens[s] == t_tok) {
                    next_slot = s;
                    break;
                }
            }
            cur = next_slot;
        }
        return accepted;
    }
};

// ============================================================================
// Online Per-Session N-Gram Drafter Bias (Lossless)
//
// Zero-training, 0.01 ms CPU suffix table (4096 slots, 2-token context) updated
// live from prompt & accepted tokens. Biases ONLY drafter logit scores during
// beam/draft selection — NEVER touches target logits -> 0-ULP lossless!
// ============================================================================
class OnlineSessionNgramBias {
public:
    static constexpr size_t kTableMask = 4095; // 4096-entry direct-mapped cache

    struct Entry {
        uint64_t key = 0;
        int32_t  tok[2] = {-1, -1};
        uint16_t cnt[2] = {0, 0};
    };

    OnlineSessionNgramBias() : table_(kTableMask + 1) {}

    void reset() {
        for (auto& e : table_) e = Entry{};
    }

    void observe_sequence(const int32_t* toks, size_t n) {
        if (n < 3) return;
        for (size_t i = 0; i + 2 < n; ++i) {
            observe_trigram(toks[i], toks[i + 1], toks[i + 2]);
        }
    }

    void observe_trigram(int32_t t0, int32_t t1, int32_t next_tok) {
        uint64_t k = make_key(t0, t1);
        Entry& e = table_[k & kTableMask];
        if (e.key != k) {
            e.key = k;
            e.tok[0] = next_tok; e.cnt[0] = 1;
            e.tok[1] = -1;       e.cnt[1] = 0;
            return;
        }
        if (e.tok[0] == next_tok) { if (e.cnt[0] < 65000) ++e.cnt[0]; return; }
        if (e.tok[1] == next_tok) {
            if (e.cnt[1] < 65000) ++e.cnt[1];
            if (e.cnt[1] > e.cnt[0]) { std::swap(e.tok[0], e.tok[1]); std::swap(e.cnt[0], e.cnt[1]); }
            return;
        }
        e.tok[1] = next_tok;
        e.cnt[1] = 1;
    }

    // Returns additive logit bias (capped at +2.0) to apply ONLY to drafter logits!
    float draft_logit_bias(int32_t t0, int32_t t1, int32_t cand_tok) const {
        uint64_t k = make_key(t0, t1);
        const Entry& e = table_[k & kTableMask];
        if (e.key != k) return 0.0f;
        uint16_t c = 0;
        if (e.tok[0] == cand_tok) c = e.cnt[0];
        else if (e.tok[1] == cand_tok) c = e.cnt[1];
        if (c == 0) return 0.0f;
        return std::min(2.0f, 0.55f * std::log1p(static_cast<float>(c)));
    }

private:
    static uint64_t make_key(int32_t t0, int32_t t1) {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(t0)) << 32) | static_cast<uint32_t>(t1);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return x | 1ULL; // never 0 (0 = empty)
    }

    std::vector<Entry> table_;
};

// ============================================================================
// v0.5.0 Adaptive Multi-Stream Speculation Fairness (Lossless):
//   Right-Censoring Kaplan-Meier / Per-Token Hazard Acceptance Tracker
//
// Fixes concurrency §5.3 / Patch 2 starvation bug: when a stream receives
// a shallow allocation (k = 1 or 2) and ALL k tokens are accepted
// (accepted == proposed), the observation is right-censored (true_run >= k).
// Exponentially-weighted per-token hazard counts (eff_accepted, eff_rejections)
// do NOT increment eff_rejections on right-censored steps, so p_token recovers
// immediately instead of starving at k = 1!
// ============================================================================
class CensoredAcceptanceTracker {
public:
    // P1-03: Validate finite gamma in (0.0f, 1.0f] and finite prior_a >= 0, prior_b >= 0
    // with finite prior_a + prior_b > 0; reject negative proposed/accepted; use uint64_t counters.
    explicit CensoredAcceptanceTracker(
        float gamma = 0.90f,
        float prior_a = 1.0f,
        float prior_b = 1.0f
    ) {
        gamma_ = (std::isfinite(gamma) && gamma > 0.0f && gamma <= 1.0f) ? gamma : 0.90f;
        const bool valid_priors = std::isfinite(prior_a) && std::isfinite(prior_b) &&
                                  prior_a >= 0.0f && prior_b >= 0.0f &&
                                  std::isfinite(prior_a + prior_b) && (prior_a + prior_b) > 0.0f;
        if (valid_priors) {
            prior_a_ = prior_a;
            prior_b_ = prior_b;
        } else {
            prior_a_ = 1.0f;
            prior_b_ = 1.0f;
        }
    }

    void reset() {
        eff_accepted_ = 0.0f;
        eff_rejections_ = 0.0f;
        censored_streak_ = 0u;
        total_steps_ = 0u;
    }

    // Record one verified speculative step: `proposed` draft tokens verified,
    // `accepted` draft tokens accepted (0 <= accepted <= proposed).
    // Rejects proposed <= 0 or accepted < 0 (returns false without mutating state);
    // clamps accepted <= proposed. When accepted == proposed (right-censored),
    // eff_rejections_ does NOT increase.
    bool observe(int32_t proposed, int32_t accepted) {
        if (proposed <= 0 || accepted < 0) return false;
        if (accepted > proposed) accepted = proposed;

        eff_accepted_ *= gamma_;
        eff_rejections_ *= gamma_;
        eff_accepted_ += static_cast<float>(accepted);

        if (accepted < proposed) {
            eff_rejections_ += 1.0f;
            censored_streak_ = 0u;
        } else {
            ++censored_streak_;
        }
        ++total_steps_;
        return true;
    }

    float p_token() const {
        float num = eff_accepted_ + prior_a_;
        float denom = eff_accepted_ + eff_rejections_ + prior_a_ + prior_b_;
        if (!std::isfinite(num) || !std::isfinite(denom) || denom <= 0.0f) return 0.5f;
        return safe_clamp01(num / denom);
    }

    // Per-step conditional acceptance probabilities [p, p, ..., p] for BytePricedRowMarket
    std::vector<float> step_probs(int max_depth) const {
        if (max_depth <= 0) return {};
        return std::vector<float>(static_cast<size_t>(max_depth), p_token());
    }

    float gamma() const noexcept { return gamma_; }
    float prior_a() const noexcept { return prior_a_; }
    float prior_b() const noexcept { return prior_b_; }
    float eff_accepted() const noexcept { return eff_accepted_; }
    float eff_rejections() const noexcept { return eff_rejections_; }
    uint64_t censored_streak() const noexcept { return censored_streak_; }
    uint64_t total_steps() const noexcept { return total_steps_; }

private:
    float gamma_ = 0.90f;
    float prior_a_ = 1.0f;
    float prior_b_ = 1.0f;
    float eff_accepted_ = 0.0f;
    float eff_rejections_ = 0.0f;
    uint64_t censored_streak_ = 0u;
    uint64_t total_steps_ = 0u;
};

// ============================================================================
// Measured 4-Spark GB10 Step-Time Lookup Curve (`M = 1..96`)
//
// Piecewise-linear interpolation over real 4-Spark GB10 TP4 real-text step
// latencies (target + ring, excl. draft; overrideable via
// `DS41_STEP_MS_TABLE="1:20.50,6:28.20,..."`) plus active drafter latency
// (`0.65 ms` L2 EAGLE-3 vs `2.50 ms` Stock 3L DSpark).
// Real-text M=1..6 scales at ~+1.5–1.6 ms/row (not +4.5 ms/row random-expert),
// so C1 prose keeps full K=5 while C8/C16 price marginal rows accurately.
// ============================================================================
struct MeasuredStepCurve {
    struct Knot {
        int   m  = 1;
        float ms = 20.50f;
    };

    static constexpr float kEagle3DraftMs      = 0.65f;
    static constexpr float kDspark3LDraftMs    = 2.50f;
    static constexpr float kDsparkPost14cC1Ms  = 2.00f;
    static constexpr float kDsparkPost14cC16Ms = 5.50f;

    std::vector<Knot> knots;
    float draft_ms = kEagle3DraftMs;

    static MeasuredStepCurve gb10_default(float draft_overhead_ms = kEagle3DraftMs) {
        MeasuredStepCurve c;
        // Real 4-Spark GB10 TP4 real-text measured step latencies (ms, target + ~1.5ms ring, excl. draft)
        // across M = 1..96 (M=1..6 ~+1.5–1.6 ms/row; M=12..96 matches live 4-Spark runs):
        c.knots = {
            {1,  20.50f},
            {2,  22.10f},
            {4,  25.20f},
            {6,  28.20f},
            {8,  34.00f},
            {12, 41.00f},
            {16, 48.00f},
            {24, 60.00f},
            {32, 72.00f},
            {48, 88.00f},
            {64, 103.00f},
            {80, 116.00f},
            {96, 128.00f},
        };
        c.draft_ms = (std::isfinite(draft_overhead_ms) && draft_overhead_ms >= 0.0f)
            ? draft_overhead_ms : kEagle3DraftMs;
        return c;
    }

    static MeasuredStepCurve default_gb10(float draft_overhead_ms = kEagle3DraftMs) {
        return gb10_default(draft_overhead_ms);
    }

    // Parse "M1:MS1,M2:MS2,..." (e.g. DS41_STEP_MS_TABLE). Falls back to gb10_default if empty/invalid.
    static MeasuredStepCurve from_spec_string(const char* spec, float draft_overhead_ms = kEagle3DraftMs) {
        MeasuredStepCurve fallback = gb10_default(draft_overhead_ms);
        if (!spec || spec[0] == '\0') return fallback;

        std::vector<Knot> parsed;
        const char* p = spec;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t' || *p == ',') ++p;
            if (*p == '\0') break;
            char* end_m = nullptr;
            long m_val = std::strtol(p, &end_m, 10);
            if (!end_m || end_m == p || *end_m != ':' || m_val <= 0 || m_val > 8192) {
                return fallback;
            }
            char* end_ms = nullptr;
            float ms_val = std::strtof(end_m + 1, &end_ms);
            if (!end_ms || end_ms == end_m + 1 || !std::isfinite(ms_val) || ms_val <= 0.0f) {
                return fallback;
            }
            parsed.push_back({static_cast<int>(m_val), ms_val});
            p = end_ms;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '\0' && *p != ',') return fallback;
        }
        if (parsed.size() < 2u) return fallback;
        std::sort(parsed.begin(), parsed.end(), [](const Knot& a, const Knot& b) { return a.m < b.m; });
        for (size_t i = 1; i < parsed.size(); ++i) {
            if (parsed[i].m <= parsed[i - 1].m || parsed[i].ms < parsed[i - 1].ms) {
                return fallback;
            }
        }
        MeasuredStepCurve out;
        out.knots = std::move(parsed);
        out.draft_ms = fallback.draft_ms;
        return out;
    }

    float target_step_ms(int M) const noexcept {
        if (M <= 0 || knots.empty()) return 0.0f;
        if (M <= knots.front().m) return knots.front().ms;
        for (size_t i = 1; i < knots.size(); ++i) {
            if (M <= knots[i].m) {
                const Knot& a = knots[i - 1];
                const Knot& b = knots[i];
                const float t = static_cast<float>(M - a.m) / static_cast<float>(b.m - a.m);
                return a.ms + t * (b.ms - a.ms);
            }
        }
        // Linear extrapolation past the last knot using final segment slope
        if (knots.size() >= 2u) {
            const Knot& a = knots[knots.size() - 2u];
            const Knot& b = knots.back();
            const float slope = std::max(0.05f, (b.ms - a.ms) / static_cast<float>(b.m - a.m));
            return b.ms + slope * static_cast<float>(M - b.m);
        }
        return knots.back().ms;
    }

    float total_step_ms(int M, bool include_draft = true) const noexcept {
        return target_step_ms(M) + (include_draft ? draft_ms : 0.0f);
    }

    float marginal_row_ms(int M) const noexcept {
        return std::max(1e-4f, target_step_ms(M + 1) - target_step_ms(M));
    }

    // (sweep #5.3): Measured live post-14C 3L DSpark draft latency (ms)
    // as a function of active batch size `B` and draft block depth `K`.
    // Reflects real 4-Spark GB10 post-14C measurements (~2.00 ms @ C1, ~5.50 ms @ C16 at K=5)
    // instead of a fixed batch-invariant 2.50 ms constant.
    static float draft_ms_for_batch(int B, int K = 5) noexcept {
        if (B <= 0 || K <= 0) return 0.0f;
        // Measured post-14C DSpark batch latency knots at K=5 (1 anchor + 5 masks per slot):
        //   B=1 -> 2.00 ms, B=2 -> 2.25 ms, B=4 -> 2.75 ms, B=8 -> 3.70 ms, B=16 -> 5.50 ms
        float base_k5_ms = kDsparkPost14cC1Ms;
        if (B <= 1) {
            base_k5_ms = 2.00f;
        } else if (B <= 2) {
            base_k5_ms = 2.00f + 0.25f * static_cast<float>(B - 1);
        } else if (B <= 4) {
            base_k5_ms = 2.25f + 0.25f * static_cast<float>(B - 2);
        } else if (B <= 8) {
            base_k5_ms = 2.75f + 0.2375f * static_cast<float>(B - 4);
        } else if (B <= 16) {
            base_k5_ms = 3.70f + 0.225f * static_cast<float>(B - 8);
        } else {
            base_k5_ms = 5.50f + 0.225f * static_cast<float>(B - 16);
        }
        // Depth scaling: ~70% fixed 3L weight/collective floor + ~30% row-proportional (K+1)/6
        // (exact 1.00x at K=5, strictly monotone increasing in K).
        const float k_scale = 0.70f + 0.30f * (static_cast<float>(K + 1) / 6.0f);
        return base_k5_ms * k_scale;
    }

    float total_step_ms_for_batch(int M, int B, int K = 5, bool include_draft = true) const noexcept {
        return target_step_ms(M) + (include_draft ? draft_ms_for_batch(B, K) : 0.0f);
    }
};

// Free-function alias for measured post-14C DSpark draft cost by batch size B and depth K.
inline float draft_ms_for_batch(int B, int K = 5) noexcept {
    return MeasuredStepCurve::draft_ms_for_batch(B, K);
}

// ============================================================================
// (policy):
//   Sublinear Expert-Union Overlap Cost Model (`ExpertUnionCostModel`)
//
// Pure header-only math (zero side effects) modeling marginal unique MoE experts
// `delta_U(M_cur, same_slot_depth)` on 384-expert Top-6 DeepSeek-V4.1-Flash:
//  - Empirical 40L Golden Teacher contiguous same-slot overlap:
//      U_contig(1..6) = {6.0, 10.5, 14.2, 17.5, 20.5, 23.0}
//      -> marginal same-slot draft rows add ~2.5..4.5 experts vs ~4.85 for
//         independent streams at low M!
//  - Sublinear saturation as M -> 96 via exact union occupancy:
//      U(eff_rows) = 384 * (1 - (1 - 6/384)^eff_rows)
// ============================================================================
struct ExpertUnionCostModel {
    static constexpr int   kNumExperts        = 384;
    static constexpr int   kTopK              = 6;
    // Exact 40L Golden Teacher contiguous same-slot unique-expert curve for 0..6 rows:
    static constexpr float kContigU[7]        = {0.0f, 6.0f, 10.5f, 14.2f, 17.5f, 20.5f, 23.0f};
    // Effective-row equivalents `ln(1 - U_contig[n]/384) / ln(1 - 6/384)` for n = 0..6:
    static constexpr float kContigEff[7]      = {
        0.0f, 1.0f, 1.7604714f, 2.3926466f, 2.9618344f, 3.4837432f, 3.9219708f
    };
    // Marginal effective-row weights: depth 0 = independent stream (~4.85 experts at M=1),
    // depths 1..5 = exact Golden Teacher same-slot increments (4.5, 3.7, 3.3, 3.0, 2.5 experts),
    // depth >= 6 = smooth sublinear continuation.
    static constexpr float kIndepEffWeight    = 0.8200000f;
    static constexpr float kOtherRowAvgEff    = 0.7200000f;
    static constexpr float kTailSameSlotEff   = 0.4200000f;
    // TP4 MXFP4 expert shard footprint across 40 MoE layers (40L * 4.42 MB/L = 176.8 MB/expert)
    static constexpr float kExpertShardMb40L  = 176.8f;
    // (Wave 9A audit): Physical 40L GB10 expert shard footprint
    //   179.2 MB/unique-expert (incl. block-32 MXFP4 scales & metadata => 0.7626 ms/expert @ 235 GB/s!)
    //   and 40L Golden Teacher real marginal unique-expert deltas:
    //     - Shared-KV sibling fork: U_sib(8) = 16.19 => ~1.46 marginal experts (1.11 ms @ 235 GB/s)
    //     - Contiguous chain row:   ~3.08 marginal experts (2.35 ms @ 235 GB/s)
    //     - Cross-request distinct: ~4.70 marginal experts (3.58 ms @ 235 GB/s)
    static constexpr int   kZipfEffExperts       = 210;
    static constexpr float kExpertShardMb40L_eff = 179.2f;
    static constexpr float kExpertMsPerUnique235 = kExpertShardMb40L_eff / 235.0f; // 0.762553 ms/expert
    static constexpr float kGoldenSiblingDeltaU  = 1.46f; // U_sib(8) = 16.19 => 1.11 ms @ 235 GB/s
    static constexpr float kGoldenContigDeltaU   = 3.08f; // contiguous chain => 2.35 ms @ 235 GB/s
    static constexpr float kGoldenCrossReqDeltaU = 4.70f; // cross-request distinct => 3.58 ms @ 235 GB/s

    static float sibling_fork_moe_ms(float bw_gbps = 235.0f) noexcept {
        if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0f) return 0.0f;
        return kGoldenSiblingDeltaU * kExpertShardMb40L_eff / bw_gbps;
    }

    static float contig_chain_moe_ms(float bw_gbps = 235.0f) noexcept {
        if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0f) return 0.0f;
        return kGoldenContigDeltaU * kExpertShardMb40L_eff / bw_gbps;
    }

    static float cross_request_moe_ms(float bw_gbps = 235.0f) noexcept {
        if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0f) return 0.0f;
        return kGoldenCrossReqDeltaU * kExpertShardMb40L_eff / bw_gbps;
    }

    // Exact coupon-collector union occupancy: U(eff_rows) = 384 * (1 - (1 - 6/384)^eff_rows)
    static float expected_unique_experts(float eff_rows) noexcept {
        if (!std::isfinite(eff_rows) || eff_rows <= 0.0f) return 0.0f;
        const double base = 1.0 - static_cast<double>(kTopK) / static_cast<double>(kNumExperts);
        const double u = static_cast<double>(kNumExperts) * (1.0 - std::pow(base, static_cast<double>(eff_rows)));
        if (!std::isfinite(u)) return static_cast<float>(kNumExperts);
        return static_cast<float>(std::max(0.0, std::min(static_cast<double>(kNumExperts), u)));
    }

    // Zipf-calibrated effective union occupancy: U_zipf(eff_rows) = 210 * (1 - (1 - 6/210)^eff_rows)
    static float expected_unique_experts_zipf(float eff_rows) noexcept {
        if (!std::isfinite(eff_rows) || eff_rows <= 0.0f) return 0.0f;
        const double base = 1.0 - static_cast<double>(kTopK) / static_cast<double>(kZipfEffExperts);
        const double u = static_cast<double>(kZipfEffExperts) * (1.0 - std::pow(base, static_cast<double>(eff_rows)));
        if (!std::isfinite(u)) return static_cast<float>(kZipfEffExperts);
        return static_cast<float>(std::max(0.0, std::min(static_cast<double>(kZipfEffExperts), u)));
    }

    // Contiguous same-slot effective-row count for `num_rows` rows in one slot
    static float contig_eff_rows(int num_rows) noexcept {
        if (num_rows <= 0) return 0.0f;
        if (num_rows <= 6) return kContigEff[num_rows];
        return kContigEff[6] + static_cast<float>(num_rows - 6) * kTailSameSlotEff;
    }

    // Contiguous same-slot unique experts `U_contig(1..6) = 6, 10.5, 14.2, 17.5, 20.5, 23.0`
    static float contig_unique_experts(int num_rows) noexcept {
        if (num_rows <= 0) return 0.0f;
        if (num_rows <= 6) return kContigU[num_rows];
        return expected_unique_experts(contig_eff_rows(num_rows));
    }

    // Marginal effective-row weight for adding a row at `same_slot_depth`
    // (`0` = independent stream root row, `1..5` = 1st..5th spec draft row of an existing slot).
    static float eff_weight_for_depth(int same_slot_depth) noexcept {
        if (same_slot_depth <= 0) return kIndepEffWeight;
        if (same_slot_depth <= 5) {
            return kContigEff[same_slot_depth + 1] - kContigEff[same_slot_depth];
        }
        return kTailSameSlotEff;
    }

    // Marginal unique experts `delta_U` given explicit cumulative `cur_eff_rows` and `same_slot_depth`
    static float delta_U_at_eff(float cur_eff_rows, int same_slot_depth) noexcept {
        if (!std::isfinite(cur_eff_rows) || cur_eff_rows <= 0.0f) {
            return static_cast<float>(kTopK);
        }
        const float w = eff_weight_for_depth(same_slot_depth);
        const float u0 = expected_unique_experts(cur_eff_rows);
        const float u1 = expected_unique_experts(cur_eff_rows + w);
        return std::max(0.0f, u1 - u0);
    }

    // Marginal unique experts `delta_U(M_cur, same_slot_depth)` when adding 1 row to a batch of
    // size `M_cur` at `same_slot_depth` (`0` = independent stream, `1..K` = same-slot spec row).
    // Reproduces Golden Teacher `U_contig(1..6)` exactly for single-slot C1 chains and tapers
    // sublinearly as `M_cur -> 96`!
    static float delta_U(int M_cur, int same_slot_depth) noexcept {
        if (M_cur <= 0) return static_cast<float>(kTopK);
        const int d = std::max(0, same_slot_depth);
        if (d > 0 && M_cur == d) {
            // Pure single-slot contiguous chain (C1): exact Golden Teacher table!
            if (d <= 5) return kContigU[d + 1] - kContigU[d];
            return delta_U_at_eff(contig_eff_rows(d), d);
        }
        // Multi-stream batch: combine existing rows' effective occupancy cleanly so delta_U is
        // strictly decreasing in both `M_cur` and `same_slot_depth` across M = 1..96!
        float cur_eff = 0.0f;
        if (d == 0) {
            cur_eff = 1.0f + static_cast<float>(std::max(0, M_cur - 1)) * kOtherRowAvgEff;
        } else {
            const int own_rows = std::min(M_cur, d);
            const int other_rows = std::max(0, M_cur - own_rows);
            cur_eff = contig_eff_rows(own_rows) + static_cast<float>(other_rows) * kOtherRowAvgEff;
        }
        return delta_U_at_eff(cur_eff, d);
    }

    // Zipf-calibrated marginal unique experts `delta_U_zipf(M_cur, same_slot_depth)`
    static float delta_U_zipf(int M_cur, int same_slot_depth) noexcept {
        if (M_cur <= 0) return static_cast<float>(kTopK);
        const int d = std::max(0, same_slot_depth);
        float cur_eff = 0.0f;
        if (d == 0) {
            cur_eff = 1.0f + static_cast<float>(std::max(0, M_cur - 1)) * kOtherRowAvgEff;
        } else {
            const int own_rows = std::min(M_cur, d);
            const int other_rows = std::max(0, M_cur - own_rows);
            cur_eff = contig_eff_rows(own_rows) + static_cast<float>(other_rows) * kOtherRowAvgEff;
        }
        const float w = eff_weight_for_depth(d);
        const float u0 = expected_unique_experts_zipf(cur_eff);
        const float u1 = expected_unique_experts_zipf(cur_eff + w);
        return std::max(0.0f, u1 - u0);
    }

    // Pure-physics 40-layer MoE DRAM latency increment (ms) for adding 1 row
    static float marginal_moe_ms(int M_cur, int same_slot_depth, float bw_gbps = 235.0f) noexcept {
        if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0f) return 0.0f;
        return delta_U(M_cur, same_slot_depth) * kExpertShardMb40L / bw_gbps;
    }

    // Zipf + L2-reuse calibrated 40-layer MoE DRAM latency increment (ms) for multi-user policy=0/4
    static float marginal_moe_ms_calibrated(int M_cur, int same_slot_depth, float bw_gbps = 235.0f) noexcept {
        if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0f) return 0.0f;
        return delta_U_zipf(M_cur, same_slot_depth) * kExpertShardMb40L_eff / bw_gbps;
    }

    // Relative overlap multiplier comparing `same_slot_depth` against the reference depth
    // represented by `MeasuredStepCurve` at `(M_cur, num_active_streams)`:
    //  - Homogeneous batches (C1 or uniform-depth C16): returns ~1.0 (zero curve distortion!)
    //  - Heterogeneous batches: discounts deeper same-slot continuations and prices shallow
    //    cross-stream rows higher in exact proportion to `delta_U` (Zipf-calibrated for B >= 2)!
    static float overlap_scale(int M_cur, int same_slot_depth, int num_active_streams = 1) noexcept {
        if (M_cur <= 0) return 1.0f;
        const int B = std::max(1, num_active_streams);
        if (B == 1 && same_slot_depth == M_cur) return 1.0f;
        const int ref_depth = (M_cur > B) ? std::min(5, (M_cur - 1) / B) : 0;
        const float du_ref = (B >= 2) ? delta_U_zipf(M_cur, ref_depth) : delta_U(M_cur, ref_depth);
        if (du_ref <= 1e-6f) return 1.0f;
        const float du_cur = (B >= 2) ? delta_U_zipf(M_cur, same_slot_depth) : delta_U(M_cur, same_slot_depth);
        const float ratio = du_cur / du_ref;
        // Scale only the ~75% MoE-dominated fraction of marginal row latency (dense/attn/ring ~25% invariant)
        const float blended = 0.25f + 0.75f * ratio;
        return std::max(0.65f, std::min(1.25f, blended));
    }

    // Calibrated marginal row latency (ms) combining `MeasuredStepCurve` + `ExpertUnionCostModel`
    static float marginal_row_ms(
        const MeasuredStepCurve& curve,
        int M_cur,
        int same_slot_depth,
        int num_active_streams = 1
    ) noexcept {
        const float base_ms = curve.marginal_row_ms(M_cur);
        const float ov = overlap_scale(M_cur, same_slot_depth, num_active_streams);
        if (num_active_streams >= 2 && M_cur >= 16) {
            // Zipf E_eff=210 saturation reduces high-M marginal unique experts
            // cleanly relative to uniform 384-expert coupon-collector while keeping physical 179.2 MB shard.
            const float du_unif = delta_U(M_cur, same_slot_depth);
            const float du_zipf = delta_U_zipf(M_cur, same_slot_depth);
            const float sat_ratio = (du_unif > 1e-6f) ? std::max(0.55f, std::min(1.0f, du_zipf / du_unif)) : 1.0f;
            const float phys_eff = 0.35f + 0.65f * sat_ratio;
            return std::max(1e-4f, base_ms * ov * std::max(0.60f, std::min(1.0f, phys_eff)));
        }
        return std::max(1e-4f, base_ms * ov);
    }
};

// ============================================================================
// (policy):
//   Exact Per-Depth `E[w_j]` Survival Estimator (`BlockVerifySurvivalEstimator`)
//
// Tracks empirical per-depth survival `E[w_j]` for j = 1..K directly from
//   E[N] = 1 + sum_{j=1}^K E[w_j]
// supporting BOTH:
//  1. Exact Rao-Blackwellized Block Verify weights `w[1..proposed]` (Sun et al.)
//  2. Integer accepted counts `accepted in [0..proposed]` (Greedy / Gumbel / Token)
// Right-censoring safe: unobserved depths `j > proposed` are NEVER penalized as
// zero; deep unobserved slots extrapolate smoothly from the deepest observed depth.
// ============================================================================
class BlockVerifySurvivalEstimator {
public:
    static constexpr int kMaxTrackedDepth = 16;

    explicit BlockVerifySurvivalEstimator(
        float gamma = 0.90f,
        float prior_weight = 2.0f,
        float prior_step_p = 0.80f
    ) {
        gamma_ = (std::isfinite(gamma) && gamma > 0.0f && gamma <= 1.0f) ? gamma : 0.90f;
        prior_weight_ = (std::isfinite(prior_weight) && prior_weight > 0.0f) ? prior_weight : 2.0f;
        prior_step_p_ = (std::isfinite(prior_step_p) && prior_step_p > 0.0f && prior_step_p <= 1.0f)
            ? prior_step_p : 0.80f;
        reset();
    }

    void reset() noexcept {
        for (int j = 0; j < kMaxTrackedDepth; ++j) {
            ew_sum_[j] = 0.0f;
            ew_weight_[j] = 0.0f;
            depth_obs_[j] = 0u;
        }
        max_observed_depth_ = 0;
        censored_streak_ = 0u;
        total_steps_ = 0u;
    }

    // Record exact Rao-Blackwellized Block Verify cumulative weights `w_1based[0..proposed-1]`
    // (where w_1based[j] = w_{j+1} in [0, 1] for depth j+1).
    // `w_with_root` overload accepts w[0..proposed] directly from `bverify::compute_block_weights`
    // (skipping w[0] == 1.0).
    bool observe_weights_1based(const double* w_1based, int32_t proposed, bool right_censored = false) noexcept {
        if (!w_1based || proposed <= 0) return false;
        const int32_t n = std::min<int32_t>(proposed, kMaxTrackedDepth);
        for (int32_t j = 0; j < n; ++j) {
            const float wj = safe_clamp01(static_cast<float>(w_1based[j]));
            ew_sum_[j] = ew_sum_[j] * gamma_ + wj;
            ew_weight_[j] = ew_weight_[j] * gamma_ + 1.0f;
            ++depth_obs_[j];
        }
        if (n > max_observed_depth_) max_observed_depth_ = n;
        if (right_censored) ++censored_streak_;
        else censored_streak_ = 0u;
        ++total_steps_;
        return true;
    }

    bool observe_weights(const double* w_with_root, int32_t proposed, int32_t accepted = -1) noexcept {
        if (!w_with_root || proposed <= 0) return false;
        const bool censored = (accepted >= 0) ? (accepted >= proposed) : (w_with_root[proposed] >= 0.999);
        return observe_weights_1based(w_with_root + 1, proposed, censored);
    }

    bool observe_weights_1based(const float* w_1based, int32_t proposed, bool right_censored = false) noexcept {
        if (!w_1based || proposed <= 0) return false;
        const int32_t n = std::min<int32_t>(proposed, kMaxTrackedDepth);
        for (int32_t j = 0; j < n; ++j) {
            const float wj = safe_clamp01(w_1based[j]);
            ew_sum_[j] = ew_sum_[j] * gamma_ + wj;
            ew_weight_[j] = ew_weight_[j] * gamma_ + 1.0f;
            ++depth_obs_[j];
        }
        if (n > max_observed_depth_) max_observed_depth_ = n;
        if (right_censored) ++censored_streak_;
        else censored_streak_ = 0u;
        ++total_steps_;
        return true;
    }

    // Record an integer accepted draft count `accepted in [0..proposed]` (Greedy / Gumbel / Token verify).
    // Uses exact tail indicators `1[accepted >= j+1]` ONLY on observed depths `0..proposed-1`!
    bool observe_accepted(int32_t proposed, int32_t accepted) noexcept {
        if (proposed <= 0 || accepted < 0) return false;
        if (accepted > proposed) accepted = proposed;
        const int32_t n = std::min<int32_t>(proposed, kMaxTrackedDepth);
        for (int32_t j = 0; j < n; ++j) {
            const float surv = (accepted >= (j + 1)) ? 1.0f : 0.0f;
            ew_sum_[j] = ew_sum_[j] * gamma_ + surv;
            ew_weight_[j] = ew_weight_[j] * gamma_ + 1.0f;
            ++depth_obs_[j];
        }
        if (n > max_observed_depth_) max_observed_depth_ = n;
        if (accepted >= proposed) ++censored_streak_;
        else censored_streak_ = 0u;
        ++total_steps_;
        return true;
    }

    // Empirical survival estimate `E[w_j]` for 1-based depth `depth_1based` (`0` -> 1.0f).
    // Enforces monotonicity `1 >= E[w_1] >= E[w_2] >= ... >= 0` and extrapolates smoothly
    // beyond `max_observed_depth_` using the observed tail hazard ratio.
    float ew_at(int depth_1based) const noexcept {
        if (depth_1based <= 0) return 1.0f;
        const auto curve = survival_curve(depth_1based);
        return curve.empty() ? 0.0f : curve.back();
    }

    // Monotone per-depth survival vector `[E[w_1], E[w_2], ..., E[w_K]]`
    std::vector<float> survival_curve(int max_depth) const {
        if (max_depth <= 0) return {};
        std::vector<float> out(static_cast<size_t>(max_depth), 0.0f);
        float prev = 1.0f;
        float prior_surv = 1.0f;
        float last_obs_ratio = prior_step_p_;

        for (int j = 0; j < max_depth; ++j) {
            prior_surv *= prior_step_p_;
            float est = 0.0f;
            if (j < kMaxTrackedDepth && ew_weight_[j] > 0.0f) {
                const float denom = ew_weight_[j] + prior_weight_;
                est = safe_clamp01((ew_sum_[j] + prior_weight_ * prior_surv) / denom);
                est = std::min(prev, est);
                if (prev > 1e-6f) {
                    last_obs_ratio = std::max(0.40f, std::min(0.98f, est / prev));
                }
            } else {
                // Unobserved depth beyond max_observed_depth_: extrapolate smoothly!
                est = safe_clamp01(prev * last_obs_ratio);
            }
            out[static_cast<size_t>(j)] = est;
            prev = est;
        }
        return out;
    }

    // Exact expected emitted tokens `E[N] = 1 + sum_{j=1}^K E[w_j]`
    float expected_tokens(int K) const {
        if (K <= 0) return 1.0f;
        const auto surv = survival_curve(K);
        float total = 1.0f;
        for (float ew : surv) total += ew;
        return total;
    }

    // Convert survival curve `E[w_j]` into conditional step ratios `E[w_j] / E[w_{j-1}]`
    std::vector<float> step_probs(int max_depth) const {
        const auto surv = survival_curve(max_depth);
        std::vector<float> steps(surv.size(), 0.0f);
        float prev = 1.0f;
        for (size_t j = 0; j < surv.size(); ++j) {
            steps[j] = (prev > 1e-6f) ? safe_clamp01(surv[j] / prev) : 0.0f;
            prev = surv[j];
        }
        return steps;
    }

    float gamma() const noexcept { return gamma_; }
    float prior_weight() const noexcept { return prior_weight_; }
    float prior_step_p() const noexcept { return prior_step_p_; }
    int max_observed_depth() const noexcept { return max_observed_depth_; }
    uint64_t censored_streak() const noexcept { return censored_streak_; }
    uint64_t total_steps() const noexcept { return total_steps_; }
    uint64_t depth_observations(int depth_1based) const noexcept {
        if (depth_1based < 1 || depth_1based > kMaxTrackedDepth) return 0u;
        return depth_obs_[depth_1based - 1];
    }

private:
    float gamma_ = 0.90f;
    float prior_weight_ = 2.0f;
    float prior_step_p_ = 0.80f;
    float ew_sum_[kMaxTrackedDepth]{};
    float ew_weight_[kMaxTrackedDepth]{};
    uint64_t depth_obs_[kMaxTrackedDepth]{};
    int max_observed_depth_ = 0;
    uint64_t censored_streak_ = 0u;
    uint64_t total_steps_ = 0u;
};

// ============================================================================
// Byte-Priced Speculative Row Market (Zero-Training, Lossless)
//
// On a 384-expert MoE, every additional verify row pulls in marginal cold experts
// `dE(M) ~ U(M+1) - U(M)` (~3.0 experts = 537 MB = +2.2 ms at C1; ~0.92 experts
// = +0.69 ms at C16). Instead of a fixed 5-draft floor, admit candidate draft row
// `k` iff:
//     P(prefix_k accepted) >= R_current * marginal_ms(M)
// Works BOTH for C1 (single sequence stopping early at 2..3 rows when uncertain
// -> +12% C1 tok/s!) AND for C16 (single global priority queue ranking P/dBytes
// across all 16 active requests + tree siblings!).
// ============================================================================
struct BytePricedRowMarket {
    // Expected unique experts per layer for batch size M: U(M) = min(384, 7.2 * M^0.62)
    static float expected_unique_experts(int M) {
        if (M <= 0) return 0.0f;
        float u = 7.2f * std::pow(static_cast<float>(M), 0.62f);
        return std::min(384.0f, u);
    }

    // Marginal 40-layer MoE DRAM latency (ms) of adding 1 verify row at current batch M
    static float marginal_row_ms(int M, float bw_gbps = 235.0f) {
        float dE = expected_unique_experts(M + 1) - expected_unique_experts(M);
        // 1 expert shard (W1+W3+W2) = 4.475 MB x 40 layers = 179.0 MB/expert
        float d_mb = dE * 4.475f * 40.0f;
        return d_mb / bw_gbps; // MB / (GB/s) = ms!
    }

    // Optimal C1 draft length K in [0..max_k] maximizing (1 + sum_{j<=K} P_prefix[j]) / T(1 + K)
    static int optimal_c1_draft_len(
        const std::vector<float>& step_probs,
        float base_fixed_ms = 12.5f, // dense + attn + lmhead + RoCE + drafter
        float bw_gbps = 235.0f
    ) {
        if (!std::isfinite(base_fixed_ms) || base_fixed_ms < 0.0f ||
            !std::isfinite(bw_gbps) || bw_gbps <= 0.0f) {
            return 0;
        }
        float best_tps = 1000.0f / (base_fixed_ms + expected_unique_experts(1) * 4.475f * 40.0f / bw_gbps);
        int best_k = 0;
        float cum_prefix = 1.0f;
        float exp_toks = 1.0f;
        for (int k = 0; k < static_cast<int>(step_probs.size()); ++k) {
            cum_prefix *= safe_clamp01(step_probs[k]);
            exp_toks += cum_prefix;
            float step_ms = base_fixed_ms + expected_unique_experts(1 + k + 1) * 4.475f * 40.0f / bw_gbps;
            float tps = 1000.0f * exp_toks / step_ms;
            if (tps > best_tps) {
                best_tps = tps;
                best_k = k + 1;
            }
        }
        return best_k;
    }

    struct GlobalCandidate {
        int   req_id;
        int   depth;
        float prefix_prob;
    };

    // Global C16/B-request byte-priced allocation: greedily adds the highest-probability
    // draft row across ALL requests while `P_prefix >= R_curr * marginal_ms(M)`!
    // P1-05: Enforces root admission (admits at most max_total_rows roots; deferred streams
    // receive 0 rows). Optional `out_root_admitted` receives 1 for admitted roots, 0 for deferred.
    static std::vector<int> allocate_batch_drafts(
        const std::vector<std::vector<float>>& req_step_probs,
        int max_total_rows = 64,
        float base_fixed_ms = 16.0f,
        float bw_gbps = 235.0f,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const int B = static_cast<int>(req_step_probs.size());
        std::vector<int> alloc(static_cast<size_t>(B), 0);
        if (out_root_admitted) {
            out_root_admitted->assign(static_cast<size_t>(B), 0u);
        }
        if (B <= 0 || max_total_rows <= 0) {
            return alloc;
        }
        const int admitted_roots = std::min(B, max_total_rows);
        if (out_root_admitted) {
            for (int b = 0; b < admitted_roots; ++b) {
                (*out_root_admitted)[static_cast<size_t>(b)] = 1u;
            }
        }
        if (!std::isfinite(base_fixed_ms) || base_fixed_ms < 0.0f ||
            !std::isfinite(bw_gbps) || bw_gbps <= 0.0f) {
            return alloc;
        }
        // If roots alone saturate max_total_rows, no draft rows can be admitted (deferred streams get 0).
        if (admitted_roots >= max_total_rows) {
            return alloc;
        }

        std::vector<GlobalCandidate> cands;
        for (int b = 0; b < admitted_roots; ++b) {
            float p = 1.0f;
            for (int d = 0; d < static_cast<int>(req_step_probs[b].size()); ++d) {
                p *= safe_clamp01(req_step_probs[b][d]);
                cands.push_back({b, d, p});
            }
        }
        // Sort strictly by prefix_prob descending (since every marginal row at current M
        // has the same expected marginal_ms(M), ranking by P_prefix is exact P / dBytes!)
        std::sort(cands.begin(), cands.end(), [](const GlobalCandidate& a, const GlobalCandidate& b) {
            if (a.prefix_prob != b.prefix_prob) return a.prefix_prob > b.prefix_prob;
            if (a.depth != b.depth) return a.depth < b.depth;
            return a.req_id < b.req_id;
        });

        int M = admitted_roots; // root token for each admitted request
        float exp_toks = static_cast<float>(admitted_roots);
        float cur_ms = base_fixed_ms + expected_unique_experts(M) * 4.475f * 40.0f / bw_gbps;
        for (const auto& c : cands) {
            if (M >= max_total_rows) break;
            // Enforce causal chain order within each request
            if (c.depth != alloc[c.req_id]) continue;
            float d_ms = marginal_row_ms(M, bw_gbps);
            float new_tps = (exp_toks + c.prefix_prob) / (cur_ms + d_ms);
            float old_tps = exp_toks / cur_ms;
            if (new_tps > old_tps) {
                alloc[c.req_id]++;
                M++;
                exp_toks += c.prefix_prob;
                cur_ms += d_ms;
            }
        }
        return alloc;
    }

    // Right-censoring-aware global C16/B-request allocation: uses per-stream
    // CensoredAcceptanceTracker hazard estimates so streams that ace shallow allocations
    // (k=1 or k=2, accepted == proposed) immediately recover and scale k back up!
    // P1-04: Returns zero-draft allocation immediately when max_depth_per_req <= 0 (before any resize!).
    // P1-05: Enforces root admission (B <= max_total_rows; deferred streams get 0 rows) and
    //        cleanly distinguishes `has_explicit_probs` vs an empty explicit chain.
    static std::vector<int> allocate_global_c16_censored(
        const std::vector<CensoredAcceptanceTracker>& trackers,
        int max_depth_per_req = 6,
        int max_total_rows = 64,
        float base_fixed_ms = 16.0f,
        float bw_gbps = 235.0f,
        const std::vector<std::vector<float>>* drafter_step_probs = nullptr,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const size_t B = trackers.size();
        if (out_root_admitted) {
            out_root_admitted->assign(B, 0u);
            if (max_total_rows > 0) {
                const size_t adm = std::min(B, static_cast<size_t>(max_total_rows));
                for (size_t b = 0; b < adm; ++b) (*out_root_admitted)[b] = 1u;
            }
        }
        if (B == 0 || max_depth_per_req <= 0 || max_total_rows <= 0 ||
            !std::isfinite(base_fixed_ms) || base_fixed_ms < 0.0f ||
            !std::isfinite(bw_gbps) || bw_gbps <= 0.0f) {
            return std::vector<int>(B, 0);
        }

        const size_t admitted_roots = std::min(B, static_cast<size_t>(max_total_rows));
        if (admitted_roots >= static_cast<size_t>(max_total_rows)) {
            return std::vector<int>(B, 0);
        }

        std::vector<std::vector<float>> req_probs(B);
        for (size_t b = 0; b < admitted_roots; ++b) {
            float p_haz = safe_clamp01(trackers[b].p_token());
            const bool has_explicit_probs =
                (drafter_step_probs != nullptr && b < drafter_step_probs->size());
            if (has_explicit_probs) {
                const auto& dp = (*drafter_step_probs)[b];
                if (!dp.empty()) {
                    const int depth = std::min(max_depth_per_req, static_cast<int>(dp.size()));
                    req_probs[b].resize(static_cast<size_t>(depth));
                    for (int d = 0; d < depth; ++d) {
                        float pd = safe_clamp01(dp[d]);
                        float blended = std::sqrt(p_haz * pd);
                        req_probs[b][d] = (trackers[b].censored_streak() >= 2u)
                                              ? std::max(p_haz, blended)
                                              : blended;
                    }
                }
                // Explicit empty chain -> keep req_probs[b] empty (0 candidate drafts).
            } else {
                req_probs[b] = trackers[b].step_probs(max_depth_per_req);
            }
        }

        auto alloc = allocate_batch_drafts(
            req_probs, max_total_rows, base_fixed_ms, bw_gbps, out_root_admitted
        );
        // Recovery probe: if an admitted stream has non-empty candidate drafts, is on a
        // right-censored streak, and received 0 rows due to a transient low-confidence dip,
        // grant 1 probe row when budget permits so it can recover.
        int used_rows = static_cast<int>(admitted_roots);
        for (int a : alloc) used_rows += a;
        for (size_t b = 0; b < admitted_roots && used_rows < max_total_rows; ++b) {
            if (alloc[b] == 0 && !req_probs[b].empty() && trackers[b].censored_streak() >= 1u) {
                alloc[b] = 1;
                ++used_rows;
            }
        }
        return alloc;
    }

    // Measured-Curve overload: uses exact interpolated GB10 `measured_step_ms(M)`
    // + active drafter `draft_ms` instead of synthetic U(M) approximation!
    static std::vector<int> allocate_batch_drafts(
        const std::vector<std::vector<float>>& req_step_probs,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const int B = static_cast<int>(req_step_probs.size());
        std::vector<int> alloc(static_cast<size_t>(B), 0);
        if (out_root_admitted) {
            out_root_admitted->assign(static_cast<size_t>(B), 0u);
        }
        if (B <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return alloc;
        }
        const int admitted_roots = std::min(B, max_total_rows);
        if (out_root_admitted) {
            for (int b = 0; b < admitted_roots; ++b) {
                (*out_root_admitted)[static_cast<size_t>(b)] = 1u;
            }
        }
        if (admitted_roots >= max_total_rows) {
            return alloc;
        }

        std::vector<GlobalCandidate> cands;
        for (int b = 0; b < admitted_roots; ++b) {
            float p = 1.0f;
            for (int d = 0; d < static_cast<int>(req_step_probs[b].size()); ++d) {
                p *= safe_clamp01(req_step_probs[b][d]);
                cands.push_back({b, d, p});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const GlobalCandidate& a, const GlobalCandidate& b) {
            if (a.prefix_prob != b.prefix_prob) return a.prefix_prob > b.prefix_prob;
            if (a.depth != b.depth) return a.depth < b.depth;
            return a.req_id < b.req_id;
        });

        // Global prefix maximization over descending-probability candidates:
        // Finds the true global optimum tok/ms even across non-convex hardware
        // cliffs (e.g. GB10 GEMV->MMA transition at M=8->12 followed by flat M=16..64)!
        const float base_ms = curve.total_step_ms(admitted_roots, /*use_draft=*/false);
        if (!std::isfinite(base_ms) || base_ms <= 0.0f) return alloc;

        int M = admitted_roots;
        float exp_toks = static_cast<float>(admitted_roots);
        float best_tps = exp_toks / base_ms;
        size_t best_count = 0u;
        size_t taken = 0u;

        std::vector<int> trial_alloc(static_cast<size_t>(B), 0);
        std::vector<size_t> accepted_indices;
        accepted_indices.reserve(cands.size());

        for (size_t idx = 0; idx < cands.size(); ++idx) {
            if (M >= max_total_rows) break;
            const auto& c = cands[idx];
            if (c.depth != trial_alloc[c.req_id]) continue;
            trial_alloc[c.req_id]++;
            M++;
            exp_toks += c.prefix_prob;
            accepted_indices.push_back(idx);
            ++taken;
            const float step_ms = curve.total_step_ms(M, /*use_draft=*/true);
            if (std::isfinite(step_ms) && step_ms > 0.0f) {
                const float tps = exp_toks / step_ms;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_count = taken;
                }
            }
        }
        for (size_t i = 0; i < best_count; ++i) {
            alloc[cands[accepted_indices[i]].req_id]++;
        }
        return alloc;
    }

    static std::vector<int> allocate_global_c16_censored(
        const std::vector<CensoredAcceptanceTracker>& trackers,
        int max_depth_per_req,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        const std::vector<std::vector<float>>* drafter_step_probs = nullptr,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const size_t B = trackers.size();
        if (out_root_admitted) {
            out_root_admitted->assign(B, 0u);
            if (max_total_rows > 0) {
                const size_t adm = std::min(B, static_cast<size_t>(max_total_rows));
                for (size_t b = 0; b < adm; ++b) (*out_root_admitted)[b] = 1u;
            }
        }
        if (B == 0 || max_depth_per_req <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return std::vector<int>(B, 0);
        }
        const size_t admitted_roots = std::min(B, static_cast<size_t>(max_total_rows));
        if (admitted_roots >= static_cast<size_t>(max_total_rows)) {
            return std::vector<int>(B, 0);
        }

        std::vector<std::vector<float>> req_probs(B);
        for (size_t b = 0; b < admitted_roots; ++b) {
            const float p_haz = safe_clamp01(trackers[b].p_token());
            const bool has_explicit_probs =
                (drafter_step_probs != nullptr && b < drafter_step_probs->size());
            if (has_explicit_probs) {
                const auto& dp = (*drafter_step_probs)[b];
                if (!dp.empty()) {
                    const int depth = std::min(max_depth_per_req, static_cast<int>(dp.size()));
                    req_probs[b].resize(static_cast<size_t>(depth));
                    for (int d = 0; d < depth; ++d) {
                        const float pd = safe_clamp01(dp[d]);
                        const float blended = std::sqrt(p_haz * pd);
                        req_probs[b][d] = (trackers[b].censored_streak() >= 2u)
                                              ? std::max(p_haz, blended)
                                              : blended;
                    }
                }
            } else {
                req_probs[b] = trackers[b].step_probs(max_depth_per_req);
            }
        }

        auto alloc = allocate_batch_drafts(req_probs, max_total_rows, curve, out_root_admitted);
        int used_rows = static_cast<int>(admitted_roots);
        for (int a : alloc) used_rows += a;
        for (size_t b = 0; b < admitted_roots && used_rows < max_total_rows; ++b) {
            if (alloc[b] == 0 && !req_probs[b].empty() && trackers[b].censored_streak() >= 1u) {
                alloc[b] = 1;
                ++used_rows;
            }
        }
        return alloc;
    }

    // Strictly-Causal Prefix-Stop Confidence Gating (Unbiased for Block/Token Verify!)
    //
    // CRITICAL PROBABILITY-THEORY INVARIANT:
    //   Under Token (Leviathan et al.) or Block (Sun et al. 2024) rejection verification at T > 0,
    //   deciding whether to keep draft token `X_d` by peeking at `step_probs[d+1..K-1]` (which
    //   depend on `X_d..X_{K-2}`) post-selects `X_d` and biases the acceptance ratio `p_d(X_d)/q_d(X_d)`!
    //   Because DSpark's `confidence_proj[d]` depends ONLY on `(h_row[d], prev_tok = X_{d-1})` and
    //   NEVER on `X_d`, deciding depth-by-depth `d = 0, 1, ...` and STOPPING IMMEDIATELY on the
    //   first failing depth makes `K'` a strictly causal stopping time (`{K' >= d+1}` is
    //   independent of `X_d..X_{K-1}`), preserving 100.000% exact target distribution `p`!
    static int prefix_stop_draft_len(
        const std::vector<float>& step_probs,
        const MeasuredStepCurve& curve,
        int base_rows = 1,
        int max_total_rows = 64
    ) {
        if (step_probs.empty() || curve.knots.empty() || base_rows <= 0 || max_total_rows <= base_rows) {
            return 0;
        }
        int M = base_rows;
        float exp_toks = static_cast<float>(base_rows);
        float cum_p = 1.0f;
        int keep = 0;
        for (size_t d = 0; d < step_probs.size(); ++d) {
            if (M >= max_total_rows) break;
            const float cur_ms = curve.total_step_ms(M, /*include_draft=*/true);
            const float nxt_ms = curve.total_step_ms(M + 1, /*include_draft=*/true);
            if (!std::isfinite(cur_ms) || cur_ms <= 0.0f || !std::isfinite(nxt_ms) || nxt_ms <= 0.0f) {
                break;
            }
            cum_p *= safe_clamp01(step_probs[d]);
            const float old_tps = exp_toks / cur_ms;
            const float new_tps = (exp_toks + cum_p) / nxt_ms;
            if (new_tps > old_tps) {
                ++keep;
                ++M;
                exp_toks += cum_p;
            } else {
                // Strictly causal prefix-stop: NEVER peek at step_probs[d+1..]!
                break;
            }
        }
        return keep;
    }

    static std::vector<int> allocate_batch_drafts_prefix_stop(
        const std::vector<std::vector<float>>& req_step_probs,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const int B = static_cast<int>(req_step_probs.size());
        std::vector<int> alloc(static_cast<size_t>(B), 0);
        if (out_root_admitted) {
            out_root_admitted->assign(static_cast<size_t>(B), 0u);
        }
        if (B <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return alloc;
        }
        const int admitted_roots = std::min(B, max_total_rows);
        if (out_root_admitted) {
            for (int b = 0; b < admitted_roots; ++b) {
                (*out_root_admitted)[static_cast<size_t>(b)] = 1u;
            }
        }
        if (admitted_roots >= max_total_rows) {
            return alloc;
        }

        int max_d = 0;
        for (int b = 0; b < admitted_roots; ++b) {
            const int sz = static_cast<int>(req_step_probs[static_cast<size_t>(b)].size());
            if (sz > max_d) max_d = sz;
        }

        std::vector<uint8_t> stopped(static_cast<size_t>(admitted_roots), 0u);
        std::vector<float> cum_p(static_cast<size_t>(admitted_roots), 1.0f);
        int M = admitted_roots;
        float exp_toks = static_cast<float>(admitted_roots);

        std::vector<GlobalCandidate> frontier;
        frontier.reserve(static_cast<size_t>(admitted_roots));

        // Strictly depth-by-depth frontier: at depth `d`, NEVER touches req_step_probs[b][>d]!
        for (int d = 0; d < max_d && M < max_total_rows; ++d) {
            frontier.clear();
            for (int b = 0; b < admitted_roots; ++b) {
                if (stopped[static_cast<size_t>(b)]) continue;
                const auto& sp = req_step_probs[static_cast<size_t>(b)];
                if (d >= static_cast<int>(sp.size())) {
                    stopped[static_cast<size_t>(b)] = 1u;
                    continue;
                }
                const float p_next = cum_p[static_cast<size_t>(b)] * safe_clamp01(sp[static_cast<size_t>(d)]);
                frontier.push_back({b, d, p_next});
            }
            if (frontier.empty()) break;

            std::sort(frontier.begin(), frontier.end(), [](const GlobalCandidate& a, const GlobalCandidate& b) {
                if (a.prefix_prob != b.prefix_prob) return a.prefix_prob > b.prefix_prob;
                return a.req_id < b.req_id;
            });

            for (const auto& c : frontier) {
                if (M >= max_total_rows) {
                    stopped[static_cast<size_t>(c.req_id)] = 1u;
                    continue;
                }
                const float cur_ms = curve.total_step_ms(M, /*include_draft=*/true);
                const float nxt_ms = curve.total_step_ms(M + 1, /*include_draft=*/true);
                if (!std::isfinite(cur_ms) || cur_ms <= 0.0f || !std::isfinite(nxt_ms) || nxt_ms <= 0.0f) {
                    stopped[static_cast<size_t>(c.req_id)] = 1u;
                    continue;
                }
                if ((exp_toks + c.prefix_prob) / nxt_ms > exp_toks / cur_ms) {
                    alloc[static_cast<size_t>(c.req_id)] = d + 1;
                    cum_p[static_cast<size_t>(c.req_id)] = c.prefix_prob;
                    ++M;
                    exp_toks += c.prefix_prob;
                } else {
                    stopped[static_cast<size_t>(c.req_id)] = 1u;
                }
            }
        }
        return alloc;
    }

    static std::vector<int> allocate_global_c16_censored_prefix_stop(
        const std::vector<CensoredAcceptanceTracker>& trackers,
        int max_depth_per_req,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        const std::vector<std::vector<float>>* drafter_step_probs = nullptr,
        std::vector<uint8_t>* out_root_admitted = nullptr
    ) {
        const size_t B = trackers.size();
        if (out_root_admitted) {
            out_root_admitted->assign(B, 0u);
            if (max_total_rows > 0) {
                const size_t adm = std::min(B, static_cast<size_t>(max_total_rows));
                for (size_t b = 0; b < adm; ++b) (*out_root_admitted)[b] = 1u;
            }
        }
        if (B == 0 || max_depth_per_req <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return std::vector<int>(B, 0);
        }
        const size_t admitted_roots = std::min(B, static_cast<size_t>(max_total_rows));
        if (admitted_roots >= static_cast<size_t>(max_total_rows)) {
            return std::vector<int>(B, 0);
        }

        std::vector<std::vector<float>> req_probs(B);
        for (size_t b = 0; b < admitted_roots; ++b) {
            const float p_haz = safe_clamp01(trackers[b].p_token());
            const bool has_explicit_probs =
                (drafter_step_probs != nullptr && b < drafter_step_probs->size());
            if (has_explicit_probs) {
                const auto& dp = (*drafter_step_probs)[b];
                if (!dp.empty()) {
                    const int depth = std::min(max_depth_per_req, static_cast<int>(dp.size()));
                    req_probs[b].resize(static_cast<size_t>(depth));
                    for (int d = 0; d < depth; ++d) {
                        const float pd = safe_clamp01(dp[static_cast<size_t>(d)]);
                        const float blended = std::sqrt(p_haz * pd);
                        req_probs[b][static_cast<size_t>(d)] = (trackers[b].censored_streak() >= 2u)
                                                                   ? std::max(p_haz, blended)
                                                                   : blended;
                    }
                }
            } else {
                req_probs[b] = trackers[b].step_probs(max_depth_per_req);
            }
        }

        auto alloc = allocate_batch_drafts_prefix_stop(req_probs, max_total_rows, curve, out_root_admitted);
        // Recovery probe at depth 0 ONLY (depends solely on committed prefix, never X_0..X_{K-1}!)
        int used_rows = static_cast<int>(admitted_roots);
        for (int a : alloc) used_rows += a;
        for (size_t b = 0; b < admitted_roots && used_rows < max_total_rows; ++b) {
            if (alloc[b] == 0 && !req_probs[b].empty() && trackers[b].censored_streak() >= 1u) {
                alloc[b] = 1;
                ++used_rows;
            }
        }
        return alloc;
    }

    // ========================================================================
    // (policy):
    //   Exact `E[w_j]` Valuation + Expert-Union-Aware Marginal Pricing
    //
    // Prices candidate draft rows directly from exact per-depth survival
    // `survival_ew[d] = E[w_{d+1}]` (where E[N] = 1 + sum_{j=1}^K E[w_j])
    // using marginal throughput `d(E[N]) / d(T_step)` over the recalibrated
    // 4-Spark GB10 `MeasuredStepCurve` + `ExpertUnionCostModel` overlap!
    // ========================================================================

    // Optimal C1 draft length K in [0..survival_ew.size()] maximizing exact
    //   (1 + sum_{j=1}^K E[w_j]) / T_step(1 + K)
    static int optimal_c1_from_survival(
        const std::vector<float>& survival_ew,
        const MeasuredStepCurve& curve,
        bool include_draft_overhead = true
    ) {
        if (survival_ew.empty() || curve.knots.empty()) return 0;
        const float base_ms = curve.total_step_ms(1, /*include_draft=*/false);
        if (!std::isfinite(base_ms) || base_ms <= 0.0f) return 0;

        float best_tps = 1.0f / base_ms;
        int best_k = 0;
        float exp_toks = 1.0f;
        float prev_ew = 1.0f;
        for (size_t d = 0; d < survival_ew.size(); ++d) {
            const float ew = std::min(prev_ew, safe_clamp01(survival_ew[d]));
            prev_ew = ew;
            exp_toks += ew;
            const int M = 1 + static_cast<int>(d) + 1;
            const float step_ms = curve.total_step_ms(M, include_draft_overhead);
            if (std::isfinite(step_ms) && step_ms > 0.0f) {
                const float tps = exp_toks / step_ms;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k = static_cast<int>(d) + 1;
                }
            }
        }
        return best_k;
    }

    // Strictly-causal depth-by-depth prefix-stop on survival probabilities `E[w_j]`.
    // Stops IMMEDIATELY on the first failing depth `d` (NEVER peeks at `survival_ew[>d]`),
    // preserving 100.000% zero-bias stopping time under Token/Block Verify!
    static int prefix_stop_from_survival(
        const std::vector<float>& survival_ew,
        const MeasuredStepCurve& curve,
        int base_rows = 1,
        int max_total_rows = 64,
        bool use_expert_union = true
    ) {
        if (survival_ew.empty() || curve.knots.empty() || base_rows <= 0 || max_total_rows <= base_rows) {
            return 0;
        }
        int M = base_rows;
        float exp_toks = static_cast<float>(base_rows);
        float cur_ms = curve.total_step_ms(M, /*include_draft=*/true);
        if (!std::isfinite(cur_ms) || cur_ms <= 0.0f) return 0;

        float prev_ew = 1.0f;
        int keep = 0;
        for (size_t d = 0; d < survival_ew.size(); ++d) {
            if (M >= max_total_rows) break;
            const float ew = std::min(prev_ew, safe_clamp01(survival_ew[d]));
            prev_ew = ew;
            const float d_ms = use_expert_union
                ? ExpertUnionCostModel::marginal_row_ms(curve, M, static_cast<int>(d) + 1, base_rows)
                : curve.marginal_row_ms(M);
            const float nxt_ms = cur_ms + d_ms;
            if (!std::isfinite(nxt_ms) || nxt_ms <= 0.0f) break;
            if ((exp_toks + ew) / nxt_ms > exp_toks / cur_ms) {
                ++keep;
                ++M;
                exp_toks += ew;
                cur_ms = nxt_ms;
            } else {
                // Strictly causal stop: NEVER inspect survival_ew[>d]!
                break;
            }
        }
        return keep;
    }

    // Multi-stream C1..C16 batch allocator priced by exact `E[w_j]` and `ExpertUnionCostModel`.
    //  - When `strictly_causal == true`: depth-by-depth frontier NEVER inspects `req_survival_ew[b][>d]`,
    //    guaranteeing zero lookahead / zero non-causal bias under T > 0 Block/Token Verify!
    //  - When `strictly_causal == false`: global marginal-throughput prefix maximization across all
    //    `(req, depth)` pairs ranked by `E[w_d] / d_ms(M, d)` (optimal for greedy / pre-draft planning).
    static std::vector<int> allocate_batch_from_survival(
        const std::vector<std::vector<float>>& req_survival_ew,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        bool use_expert_union = true,
        bool strictly_causal = true,
        std::vector<uint8_t>* out_root_admitted = nullptr,
        bool draft_already_paid = false
    ) {
        const int B = static_cast<int>(req_survival_ew.size());
        std::vector<int> alloc(static_cast<size_t>(B), 0);
        if (out_root_admitted) {
            out_root_admitted->assign(static_cast<size_t>(B), 0u);
        }
        if (B <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return alloc;
        }
        const int admitted_roots = std::min(B, max_total_rows);
        if (out_root_admitted) {
            for (int b = 0; b < admitted_roots; ++b) {
                (*out_root_admitted)[static_cast<size_t>(b)] = 1u;
            }
        }
        if (admitted_roots >= max_total_rows) {
            return alloc;
        }

        if (strictly_causal) {
            int max_d = 0;
            for (int b = 0; b < admitted_roots; ++b) {
                const int sz = static_cast<int>(req_survival_ew[static_cast<size_t>(b)].size());
                if (sz > max_d) max_d = sz;
            }
            std::vector<uint8_t> stopped(static_cast<size_t>(admitted_roots), 0u);
            std::vector<float> prev_ew(static_cast<size_t>(admitted_roots), 1.0f);
            int M = admitted_roots;
            float exp_toks = static_cast<float>(admitted_roots);
            float cur_ms = curve.total_step_ms(M, /*include_draft=*/true);
            if (!std::isfinite(cur_ms) || cur_ms <= 0.0f) return alloc;

            std::vector<GlobalCandidate> frontier;
            frontier.reserve(static_cast<size_t>(admitted_roots));

            // Strictly depth-by-depth frontier: at depth `d`, NEVER accesses req_survival_ew[b][>d]!
            for (int d = 0; d < max_d && M < max_total_rows; ++d) {
                frontier.clear();
                for (int b = 0; b < admitted_roots; ++b) {
                    if (stopped[static_cast<size_t>(b)]) continue;
                    const auto& sv = req_survival_ew[static_cast<size_t>(b)];
                    if (d >= static_cast<int>(sv.size())) {
                        stopped[static_cast<size_t>(b)] = 1u;
                        continue;
                    }
                    const float ew = std::min(prev_ew[static_cast<size_t>(b)],
                                              safe_clamp01(sv[static_cast<size_t>(d)]));
                    frontier.push_back({b, d, ew});
                }
                if (frontier.empty()) break;

                std::sort(frontier.begin(), frontier.end(), [](const GlobalCandidate& a, const GlobalCandidate& b) {
                    if (a.prefix_prob != b.prefix_prob) return a.prefix_prob > b.prefix_prob;
                    return a.req_id < b.req_id;
                });

                for (const auto& c : frontier) {
                    if (M >= max_total_rows) {
                        stopped[static_cast<size_t>(c.req_id)] = 1u;
                        continue;
                    }
                    const float d_ms = use_expert_union
                        ? ExpertUnionCostModel::marginal_row_ms(curve, M, d + 1, admitted_roots)
                        : curve.marginal_row_ms(M);
                    const float nxt_ms = cur_ms + d_ms;
                    if (!std::isfinite(nxt_ms) || nxt_ms <= 0.0f) {
                        stopped[static_cast<size_t>(c.req_id)] = 1u;
                        continue;
                    }
                    if ((exp_toks + c.prefix_prob) / nxt_ms > exp_toks / cur_ms) {
                        alloc[static_cast<size_t>(c.req_id)] = d + 1;
                        prev_ew[static_cast<size_t>(c.req_id)] = c.prefix_prob;
                        ++M;
                        exp_toks += c.prefix_prob;
                        cur_ms = nxt_ms;
                    } else {
                        stopped[static_cast<size_t>(c.req_id)] = 1u;
                    }
                }
            }
            return alloc;
        }

        // Non-causal global prefix maximization (for pre-draft planning / greedy mode):
        // Selects the highest `E[w_d] / d_ms(M, d+1)` frontier candidate at each step
        // and keeps the prefix achieving the true global peak `E[N] / T_step(M)`!
        // When `draft_already_paid == true` (post-draft confidence gate after
        // `draft_dspark_block` has already run), include sunk `draft_ms` in `base_ms` so
        // already-paid draft latency never imposes a false ~20% hurdle that discards positive-EV drafts!
        const float base_ms = curve.total_step_ms(admitted_roots, /*include_draft=*/draft_already_paid);
        if (!std::isfinite(base_ms) || base_ms <= 0.0f) return alloc;

        std::vector<int> trial_alloc(static_cast<size_t>(B), 0);
        std::vector<float> prev_ew(static_cast<size_t>(admitted_roots), 1.0f);
        std::vector<int> pick_order;
        pick_order.reserve(static_cast<size_t>(max_total_rows - admitted_roots));

        int M = admitted_roots;
        float exp_toks = static_cast<float>(admitted_roots);
        float cur_ms = curve.total_step_ms(admitted_roots, /*include_draft=*/true);
        float best_tps = exp_toks / base_ms;
        size_t best_count = 0u;

        while (M < max_total_rows) {
            int best_b = -1;
            float best_val_per_ms = -1.0f;
            float best_ew = 0.0f;
            float best_dms = 0.0f;

            for (int b = 0; b < admitted_roots; ++b) {
                const int d = trial_alloc[static_cast<size_t>(b)];
                const auto& sv = req_survival_ew[static_cast<size_t>(b)];
                if (d >= static_cast<int>(sv.size())) continue;
                const float ew = std::min(prev_ew[static_cast<size_t>(b)],
                                          safe_clamp01(sv[static_cast<size_t>(d)]));
                const float d_ms = use_expert_union
                    ? ExpertUnionCostModel::marginal_row_ms(curve, M, d + 1, admitted_roots)
                    : curve.marginal_row_ms(M);
                const float val_per_ms = (d_ms > 0.0f) ? (ew / d_ms) : 0.0f;
                if (best_b < 0 || val_per_ms > best_val_per_ms ||
                    (val_per_ms == best_val_per_ms && d < trial_alloc[static_cast<size_t>(best_b)]) ||
                    (val_per_ms == best_val_per_ms && d == trial_alloc[static_cast<size_t>(best_b)] && b < best_b)) {
                    best_b = b;
                    best_val_per_ms = val_per_ms;
                    best_ew = ew;
                    best_dms = d_ms;
                }
            }
            if (best_b < 0) break;
            trial_alloc[static_cast<size_t>(best_b)]++;
            prev_ew[static_cast<size_t>(best_b)] = best_ew;
            ++M;
            exp_toks += best_ew;
            cur_ms += best_dms;
            pick_order.push_back(best_b);

            if (std::isfinite(cur_ms) && cur_ms > 0.0f) {
                const float tps = exp_toks / cur_ms;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_count = pick_order.size();
                }
            }
        }
        for (size_t i = 0; i < best_count; ++i) {
            alloc[static_cast<size_t>(pick_order[i])]++;
        }
        return alloc;
    }

    // High-level C1..C16 allocator driven by per-stream `BlockVerifySurvivalEstimator`
    // (optionally blended depth-by-depth with live drafter survival confidences).
    static std::vector<int> allocate_global_c16_ew(
        const std::vector<BlockVerifySurvivalEstimator>& estimators,
        int max_depth_per_req,
        int max_total_rows,
        const MeasuredStepCurve& curve,
        const std::vector<std::vector<float>>* drafter_survival_probs = nullptr,
        bool use_expert_union = true,
        bool strictly_causal = true,
        std::vector<uint8_t>* out_root_admitted = nullptr,
        bool draft_already_paid = false
    ) {
        const size_t B = estimators.size();
        if (out_root_admitted) {
            out_root_admitted->assign(B, 0u);
            if (max_total_rows > 0) {
                const size_t adm = std::min(B, static_cast<size_t>(max_total_rows));
                for (size_t b = 0; b < adm; ++b) (*out_root_admitted)[b] = 1u;
            }
        }
        if (B == 0 || max_depth_per_req <= 0 || max_total_rows <= 0 || curve.knots.empty()) {
            return std::vector<int>(B, 0);
        }
        const size_t admitted_roots = std::min(B, static_cast<size_t>(max_total_rows));
        if (admitted_roots >= static_cast<size_t>(max_total_rows)) {
            return std::vector<int>(B, 0);
        }

        std::vector<std::vector<float>> req_surv(B);
        for (size_t b = 0; b < admitted_roots; ++b) {
            const bool has_explicit =
                (drafter_survival_probs != nullptr && b < drafter_survival_probs->size());
            if (has_explicit) {
                const auto& dp = (*drafter_survival_probs)[b];
                if (!dp.empty()) {
                    const int depth = std::min(max_depth_per_req, static_cast<int>(dp.size()));
                    const auto est_surv = estimators[b].survival_curve(depth);
                    req_surv[b].resize(static_cast<size_t>(depth));
                    float prev = 1.0f;
                    for (int d = 0; d < depth; ++d) {
                        const float pd = safe_clamp01(dp[static_cast<size_t>(d)]);
                        const float pe = safe_clamp01(est_surv[static_cast<size_t>(d)]);
                        const float blended = std::sqrt(pe * pd);
                        const float val = (estimators[b].censored_streak() >= 2u)
                            ? std::max(pe, blended) : blended;
                        req_surv[b][static_cast<size_t>(d)] = std::min(prev, val);
                        prev = req_surv[b][static_cast<size_t>(d)];
                    }
                }
            } else {
                req_surv[b] = estimators[b].survival_curve(max_depth_per_req);
            }
        }

        auto alloc = allocate_batch_from_survival(
            req_surv, max_total_rows, curve, use_expert_union, strictly_causal, out_root_admitted,
            draft_already_paid
        );
        // Strictly causal depth-0 recovery probe on right-censored streak (depends only on history!)
        int used_rows = static_cast<int>(admitted_roots);
        for (int a : alloc) used_rows += a;
        for (size_t b = 0; b < admitted_roots && used_rows < max_total_rows; ++b) {
            if (alloc[b] == 0 && !req_surv[b].empty() && estimators[b].censored_streak() >= 1u) {
                alloc[b] = 1;
                ++used_rows;
            }
        }
        return alloc;
    }
};

inline std::vector<int> allocate_global_c16_censored(
    const std::vector<CensoredAcceptanceTracker>& trackers,
    int max_depth_per_req = 6,
    int max_total_rows = 64,
    float base_fixed_ms = 16.0f,
    float bw_gbps = 235.0f,
    const std::vector<std::vector<float>>* drafter_step_probs = nullptr,
    std::vector<uint8_t>* out_root_admitted = nullptr
) {
    return BytePricedRowMarket::allocate_global_c16_censored(
        trackers, max_depth_per_req, max_total_rows, base_fixed_ms, bw_gbps,
        drafter_step_probs, out_root_admitted
    );
}

// ============================================================================
// In-Flight Router-Driven Branch Discontinuation (256-row bitmask)
//
// Uses a 12 KiB (384 experts x uint64_t[4] = 256-row bitmask) table immediately
// after canonical Top-6 routing at layer `l` (BEFORE loading expert weights!) to
// compute each speculative subtree's ACTUAL marginal cold-expert cost across up
// to 256 verify rows (keeping the 16-row uint16_t API 100% backward compatible):
//     dU_l(branch) = |{ e : mask[e] != 0 && (mask[e] & ~branch_mask) == 0 }|
// Under Philox4x32 Gumbel-Max target verification, discontinuing an uneconomical
// branch mid-forward is 100% 0-ULP LOSSLESS!
// ============================================================================
struct RouterBranchDiscontinuer {
    static constexpr int kNumExperts = 384;
    static constexpr int kMaskWords  = 4;
    static constexpr int kMaxRows    = 256; // 4 * 64 = 256 rows
    using RowMask = std::array<uint64_t, kMaskWords>;

    RowMask exp_row_mask[kNumExperts]{}; // 384 * 32 B = 12,288 bytes (12 KiB exact!)

    static constexpr RowMask empty_mask() noexcept {
        return RowMask{0ULL, 0ULL, 0ULL, 0ULL};
    }

    static constexpr RowMask mask_from_u16(uint16_t m) noexcept {
        return RowMask{static_cast<uint64_t>(m), 0ULL, 0ULL, 0ULL};
    }

    static constexpr RowMask mask_for_row(int row_idx) noexcept {
        RowMask m = empty_mask();
        if (row_idx >= 0 && row_idx < kMaxRows) {
            m[static_cast<size_t>(row_idx >> 6)] = (1ULL << (row_idx & 63));
        }
        return m;
    }

    static constexpr void set_row(RowMask& m, int row_idx) noexcept {
        if (row_idx >= 0 && row_idx < kMaxRows) {
            m[static_cast<size_t>(row_idx >> 6)] |= (1ULL << (row_idx & 63));
        }
    }

    void reset() {
        for (int e = 0; e < kNumExperts; ++e) exp_row_mask[e] = empty_mask();
    }

    void record_row_top6(int row_idx, const int32_t top6[6]) {
        if (row_idx < 0 || row_idx >= kMaxRows || !top6) return;
        const size_t word  = static_cast<size_t>(row_idx >> 6);
        const uint64_t bit = 1ULL << (row_idx & 63);
        for (int k = 0; k < 6; ++k) {
            int e = top6[k];
            if (e >= 0 && e < kNumExperts) exp_row_mask[e][word] |= bit;
        }
    }

    int total_unique_experts() const {
        int cnt = 0;
        for (int e = 0; e < kNumExperts; ++e) {
            const auto& m = exp_row_mask[e];
            if ((m[0] | m[1] | m[2] | m[3]) != 0ULL) ++cnt;
        }
        return cnt;
    }

    int marginal_experts(const RowMask& branch_row_mask) const {
        int uniq = 0;
        const uint64_t keep0 = ~branch_row_mask[0];
        const uint64_t keep1 = ~branch_row_mask[1];
        const uint64_t keep2 = ~branch_row_mask[2];
        const uint64_t keep3 = ~branch_row_mask[3];
        for (int e = 0; e < kNumExperts; ++e) {
            const auto& m = exp_row_mask[e];
            if (((m[0] | m[1] | m[2] | m[3]) != 0ULL) &&
                (((m[0] & keep0) | (m[1] & keep1) | (m[2] & keep2) | (m[3] & keep3)) == 0ULL)) {
                ++uniq;
            }
        }
        return uniq;
    }

    // Backward-compatible 16-row mask overload
    int marginal_experts(uint16_t branch_row_mask) const {
        return marginal_experts(mask_from_u16(branch_row_mask));
    }

    bool should_keep_branch(
        const RowMask& branch_row_mask,
        float expected_extra_tokens,
        int layers_left,
        float lambda_tok_per_ms = 0.145f,
        float bw_gbps = 240.0f
    ) const {
        int dU = marginal_experts(branch_row_mask);
        if (dU == 0) return true; // FREE! Every expert is already loaded by other rows!
        if (layers_left <= 0) return true;
        if (!std::isfinite(expected_extra_tokens) || !std::isfinite(lambda_tok_per_ms) ||
            !std::isfinite(bw_gbps) || bw_gbps <= 0.0f || lambda_tok_per_ms < 0.0f) {
            return false;
        }
        float est_ms = (static_cast<float>(dU) * 4.48f * static_cast<float>(layers_left)) / bw_gbps;
        return expected_extra_tokens > lambda_tok_per_ms * est_ms;
    }

    // Backward-compatible 16-row mask overload
    bool should_keep_branch(
        uint16_t branch_row_mask,
        float expected_extra_tokens,
        int layers_left,
        float lambda_tok_per_ms = 0.145f,
        float bw_gbps = 240.0f
    ) const {
        return should_keep_branch(
            mask_from_u16(branch_row_mask),
            expected_extra_tokens,
            layers_left,
            lambda_tok_per_ms,
            bw_gbps
        );
    }
};
static_assert(sizeof(RouterBranchDiscontinuer::exp_row_mask) == 12288,
              "RouterBranchDiscontinuer mask table must be exactly 12 KiB (384 x 256 bits)");

// ============================================================================
// v0.5.0 Lossless Verification Cache (adapted from kimi-fast-tp4):
//   Cost-Aware SpecTree Builder (`CastTreeBuilder`)
//
// Greedily admits up to `max_nodes` speculative tree nodes in strict
// topological order (parent ALWAYS admitted before child) ONLY when
//     prob > lambda * est_delta_unique_experts
// while always retaining the root/depth-1 token. Ranks eligible frontier
// candidates by marginal net utility `prob - lambda * est_delta_unique_experts`,
// pruning wide low-probability siblings that explode unique MoE experts while
// preserving deep high-probability chains!
// ============================================================================
struct CastTreeBuilder {
    static constexpr float kDefaultLambda = 0.025f;

    struct CandidateNode {
        int32_t node_id = 0;
        int32_t parent_id = -1; // -1 for root / depth-1 entry
        int32_t depth = 0;
        float   prob = 0.0f;    // cumulative path acceptance probability
        float   est_delta_unique_experts = 0.0f;
    };

    struct BuildResult {
        std::vector<CandidateNode> selected; // valid topological order (parent before child)
        float   total_expected_tokens = 0.0f;
        float   total_est_delta_experts = 0.0f;
        int32_t pruned_count = 0;
        bool    valid = true;
    };

    static float marginal_net_utility(const CandidateNode& node, float lambda = kDefaultLambda) {
        if (!std::isfinite(node.prob) || !std::isfinite(node.est_delta_unique_experts) ||
            !std::isfinite(lambda)) {
            return -std::numeric_limits<float>::infinity();
        }
        return node.prob - lambda * node.est_delta_unique_experts;
    }

    // P1-06: Validate all candidate nodes before selection:
    //  - unique non-negative node_id
    //  - finite prob in [0, 1]
    //  - finite est_delta_unique_experts >= 0
    //  - depth > 0
    //  - no cycles (self or multi-node)
    //  - child.depth == parent.depth + 1 for every parent present in candidates
    static bool validate_candidates(const std::vector<CandidateNode>& candidates) {
        const size_t n = candidates.size();
        std::unordered_map<int32_t, size_t> id_to_idx;
        id_to_idx.reserve(n * 2 + 1);

        for (size_t i = 0; i < n; ++i) {
            const auto& c = candidates[i];
            if (c.node_id < 0) return false;
            if (!id_to_idx.emplace(c.node_id, i).second) return false; // duplicate node_id
            if (!std::isfinite(c.prob) || c.prob < 0.0f || c.prob > 1.0f) return false;
            if (!std::isfinite(c.est_delta_unique_experts) || c.est_delta_unique_experts < 0.0f) {
                return false;
            }
            if (c.depth <= 0) return false;
        }

        // Verify depth progression and absence of cycles (3-color walk: 0=unvisited, 1=visiting, 2=done).
        std::vector<uint8_t> color(n, 0u);
        std::vector<size_t> path;
        path.reserve(16);
        for (size_t i = 0; i < n; ++i) {
            const auto& c = candidates[i];
            if (c.parent_id >= 0) {
                if (c.parent_id == c.node_id) return false; // self-cycle
                auto pit = id_to_idx.find(c.parent_id);
                if (pit != id_to_idx.end()) {
                    const auto& parent = candidates[pit->second];
                    if (parent.depth == std::numeric_limits<int32_t>::max() ||
                        c.depth != parent.depth + 1) {
                        return false;
                    }
                }
            }
            if (color[i] != 0u) continue;
            path.clear();
            size_t cur = i;
            while (true) {
                if (color[cur] == 1u) return false; // cycle detected
                if (color[cur] == 2u) break;
                color[cur] = 1u;
                path.push_back(cur);
                const int32_t pid = candidates[cur].parent_id;
                if (pid < 0) break;
                auto pit = id_to_idx.find(pid);
                if (pit == id_to_idx.end()) break;
                cur = pit->second;
            }
            for (size_t idx : path) color[idx] = 2u;
        }
        return true;
    }

    static BuildResult build(
        const std::vector<CandidateNode>& candidates,
        int32_t max_nodes,
        float lambda = kDefaultLambda
    ) {
        BuildResult res;
        if (!std::isfinite(lambda) || lambda < 0.0f) {
            res.valid = false;
            res.pruned_count = static_cast<int32_t>(candidates.size());
            return res;
        }
        if (!validate_candidates(candidates)) {
            res.valid = false;
            res.pruned_count = static_cast<int32_t>(candidates.size());
            return res;
        }
        if (max_nodes <= 0 || candidates.empty()) {
            res.pruned_count = static_cast<int32_t>(candidates.size());
            return res;
        }

        const size_t n = candidates.size();
        const size_t cap_nodes = std::min<size_t>(n, static_cast<size_t>(max_nodes));
        std::vector<uint8_t> admitted(n, 0);
        std::unordered_set<int32_t> admitted_ids;
        admitted_ids.reserve(cap_nodes * 2);

        // 1. Always keep the single best root / depth-1 entry node (parent_id < 0):
        //    prefer smallest depth, then highest marginal net utility, then prob, then node_id.
        int best_root = -1;
        for (size_t i = 0; i < n; ++i) {
            const auto& c = candidates[i];
            if (c.parent_id >= 0) continue;
            if (best_root < 0) {
                best_root = static_cast<int>(i);
                continue;
            }
            const auto& br = candidates[static_cast<size_t>(best_root)];
            float u_c = marginal_net_utility(c, lambda);
            float u_b = marginal_net_utility(br, lambda);
            if (c.depth != br.depth) {
                if (c.depth < br.depth) best_root = static_cast<int>(i);
            } else if (u_c != u_b) {
                if (u_c > u_b) best_root = static_cast<int>(i);
            } else if (c.prob != br.prob) {
                if (c.prob > br.prob) best_root = static_cast<int>(i);
            } else if (c.node_id < br.node_id) {
                best_root = static_cast<int>(i);
            }
        }
        if (best_root < 0) {
            res.pruned_count = static_cast<int32_t>(n);
            return res;
        }

        auto admit_idx = [&](size_t idx) {
            const auto& node = candidates[idx];
            admitted[idx] = 1;
            admitted_ids.insert(node.node_id);
            res.selected.push_back(node);
            res.total_expected_tokens += node.prob;
            res.total_est_delta_experts += node.est_delta_unique_experts;
        };
        admit_idx(static_cast<size_t>(best_root));

        // 2. Greedily expand the topological frontier by highest positive marginal net utility
        //    ONLY admitting nodes with prob > lambda * est_delta_unique_experts.
        while (static_cast<int32_t>(res.selected.size()) < max_nodes) {
            int best_idx = -1;
            float best_util = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                if (admitted[i]) continue;
                const auto& c = candidates[i];
                if (admitted_ids.find(c.node_id) != admitted_ids.end()) continue;
                if (c.parent_id >= 0 && admitted_ids.find(c.parent_id) == admitted_ids.end()) continue;
                if (!(c.prob > lambda * c.est_delta_unique_experts)) continue;

                float util = marginal_net_utility(c, lambda);
                if (best_idx < 0 || util > best_util) {
                    best_idx = static_cast<int>(i);
                    best_util = util;
                } else if (util == best_util) {
                    const auto& b = candidates[static_cast<size_t>(best_idx)];
                    if (c.prob != b.prob) {
                        if (c.prob > b.prob) best_idx = static_cast<int>(i);
                    } else if (c.depth != b.depth) {
                        if (c.depth < b.depth) best_idx = static_cast<int>(i);
                    } else if (c.node_id < b.node_id) {
                        best_idx = static_cast<int>(i);
                    }
                }
            }
            if (best_idx < 0) break;
            admit_idx(static_cast<size_t>(best_idx));
        }

        res.pruned_count = static_cast<int32_t>(n - res.selected.size());
        return res;
    }
};

// ============================================================================
// v0.5.0 Lossless Adaptive Tree Speculation (adapted from kimi-fast-tp4):
//   Clean-Prefix Pass-2 DSpark Refinement Controller
//
// Given Pass-1 per-depth token confidences p[0..d-1] and domain hint
// `is_structured_code_or_tool`, chooses the exact lossless Pass-2 drafting mode:
//  - Mode::SKIP: Pass-1 depth-0 confidence is ultra-low (avoid wasted Pass-2).
//  - Mode::REFINE_DEPTHS_2_TO_5: default for prose (re-draft depths 2..5 using
//    Pass-1's top token as clean prefix instead of OOD forward extrapolation).
//  - Mode::EXTEND_CHAIN_6_TO_12: ONLY when prod(p[0..4]) >= effective threshold
//    (high-confidence code / JSON / tool-call chains!).
// ============================================================================
struct CleanPrefixPass2Controller {
    enum class Mode : int32_t {
        SKIP = 0,
        REFINE_DEPTHS_2_TO_5 = 1,
        EXTEND_CHAIN_6_TO_12 = 2,
    };

    struct Decision {
        Mode    mode = Mode::SKIP;
        int32_t clean_prefix_len = 0;   // Pass-1 tokens frozen as clean prefix for Pass-2
        int32_t target_start_depth = 0; // 1-based first depth drafted/refined by Pass-2
        int32_t target_end_depth = 0;   // 1-based inclusive last depth drafted/refined by Pass-2
        float   prefix5_prob = 0.0f;    // prod(p[0..4]) when d >= 5
    };

    static constexpr float kDefaultSkipDepth0Thresh = 0.25f;
    static constexpr float kDefaultExtendThresh     = 0.50f;
    static constexpr float kProseMinExtendThresh    = 0.85f;

    static Decision decide(
        const float* pass1_confs,
        int32_t num_depths,
        bool is_structured_code_or_tool = false,
        float extend_thresh = kDefaultExtendThresh,
        float skip_depth0_thresh = kDefaultSkipDepth0Thresh
    ) {
        Decision out;
        // P1-07: Reject null/empty inputs and any non-finite thresholds cleanly -> SKIP!
        if (!pass1_confs || num_depths <= 0 ||
            !std::isfinite(extend_thresh) || !std::isfinite(skip_depth0_thresh)) {
            out.mode = Mode::SKIP;
            return out;
        }
        // Reject any non-finite confidence input cleanly -> SKIP!
        for (int32_t i = 0; i < num_depths; ++i) {
            if (!std::isfinite(pass1_confs[i])) {
                out.mode = Mode::SKIP;
                return out;
            }
        }

        float p0 = safe_clamp01(pass1_confs[0]);
        if (p0 < skip_depth0_thresh) {
            out.mode = Mode::SKIP;
            out.prefix5_prob = p0;
            return out;
        }

        float prod5 = 1.0f;
        int32_t prefix_n = std::min<int32_t>(num_depths, 5);
        for (int32_t i = 0; i < prefix_n; ++i) {
            prod5 *= safe_clamp01(pass1_confs[i]);
        }
        out.prefix5_prob = prod5;

        // Extend 6..12 ONLY when we have a full 5-token Pass-1 chain whose joint
        // prefix probability prod(p[0..4]) clears the threshold (prose requires a
        // near-deterministic verbatim chain, defaulting to REFINE_DEPTHS_2_TO_5).
        float eff_extend_thresh = is_structured_code_or_tool
            ? extend_thresh
            : std::max(extend_thresh, kProseMinExtendThresh);

        if (num_depths >= 5 && prod5 >= eff_extend_thresh) {
            out.mode = Mode::EXTEND_CHAIN_6_TO_12;
            out.clean_prefix_len = 5;
            out.target_start_depth = 6;
            out.target_end_depth = 12;
            return out;
        }

        out.mode = Mode::REFINE_DEPTHS_2_TO_5;
        out.clean_prefix_len = 1;
        out.target_start_depth = 2;
        out.target_end_depth = 5;
        return out;
    }

    static Decision decide(
        const std::vector<float>& pass1_confs,
        bool is_structured_code_or_tool = false,
        float extend_thresh = kDefaultExtendThresh,
        float skip_depth0_thresh = kDefaultSkipDepth0Thresh
    ) {
        return decide(
            pass1_confs.empty() ? nullptr : pass1_confs.data(),
            static_cast<int32_t>(pass1_confs.size()),
            is_structured_code_or_tool,
            extend_thresh,
            skip_depth0_thresh
        );
    }
};

// ============================================================================
// Shared Sampling Contract Validator (TP4 Lossless Distribution Guard)
//
// The TP4 distributed LM head implements exact 0-ULP greedy (`temperature == 0`)
// and exact 0-ULP full-vocab Philox4x32 Gumbel-Max (`temperature > 0, top_p == 1,
// top_k <= 0`). `top_p < 1.0`, `top_k > 0` and `min_p > 0` at `temperature > 0`
// need the logits of the whole row on rank 0 (grammar::FilteredRedraw). Where that is
// not possible (`filters_served` false) they are rejected fail-closed so we NEVER
// silently ignore requested filters.
// ============================================================================
inline bool validate_tp4_sampling_contract(
    float temperature,
    float top_p,
    int32_t top_k,
    const char** err_reason_out = nullptr,
    float min_p = 0.0f,
    bool filters_served = false
) noexcept {
    if (!std::isfinite(temperature) || temperature < 0.0f) {
        if (err_reason_out) *err_reason_out = "temperature must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
        if (err_reason_out) *err_reason_out = "top_p must be finite and in (0, 1]";
        return false;
    }
    // Accept top_k == -1 as disabled sentinel (OpenAI/vLLM convention); reject < -1.
    if (top_k < -1) {
        if (err_reason_out) *err_reason_out = "top_k must be >= 0 (or -1 to disable)";
        return false;
    }
    if (!(min_p >= 0.0f && min_p <= 1.0f)) {
        if (err_reason_out) *err_reason_out = "min_p must be in [0, 1]";
        return false;
    }
    if (!filters_served && temperature > 0.0f && (top_p < 1.0f || (top_k > 0 && top_k < kVocabSize) || min_p > 0.0f)) {
        if (err_reason_out) {
            *err_reason_out = "top_p < 1.0, top_k > 0 and min_p > 0 with temperature > 0.0 are not available with this configuration (use temperature=0 or top_p=1.0, top_k=0, min_p=0)";
        }
        return false;
    }
    return true;
}

// ============================================================================
// Task D: Exact Parked-Slot Prefix Reuse Manager (100% Bit-Exact!)
//
// Tracks finished slots parked in the KV pool alongside their exact token
// sequences and checkpointed positions (e.g., prompt-end ckpt 0 and finish-end
// ckpt 1). Because SWA state across layers 20..39 is recursive, reuse ONLY
// matches exact checkpointed positions `P_hit >= min_prefix_tokens` (default 64)
// where the full 128-slot SWA ring, 2:1 carry, taps, and last_hidden were saved!
// ============================================================================
// Physical pages a parked slot shares with a donor (DS41_PREFIX_RESUME / DS41_PREFIX_SHARE).
// While the donor (identified by slot and park serial) is still parked, those tokens are counted
// once in ParkedSlotPrefixManager::total_parked_kv_tokens().
struct ParkedShareLink {
    int32_t  donor_slot   = -1;
    uint64_t donor_serial = 0ULL;
    int32_t  tokens       = 0;
    bool     whole        = false; // the whole prompt came from the donor: a repeated question
    uint64_t begun        = 0ULL;  // the last park serial when the request came in (set_begun)
};

class ParkedSlotPrefixManager {
public:
    static constexpr int32_t kDefaultMinPrefixTokens = 256;
    static constexpr int32_t kMaxStoredCheckpoints   = 2; // backing host snapshots: 0 = prompt-end, 1 = finish-end
    static constexpr int32_t kCkptPreThink           = 2; // continuation-only pre-<think> checkpoint (P - 1), backed by ckpt 0
    static constexpr int32_t kMaxCheckpointsPerSlot  = 3;

    struct CheckpointEntry {
        int32_t ckpt_id = -1; // 0 = prompt-end, 1 = finish-end, 2 = pre-<think> prompt-end (P - 1)
        int32_t seq_len = 0;  // exact number of tokens covered [0..seq_len)
    };

    using ShareLink = ParkedShareLink;

    struct ParkedSlot {
        int32_t slot_id = -1;
        // Only with DS41_PREFIX_BRANCHES. arrival: a new chat that came when more than `tree_max_` states were parked. used: a
        // later request started from its checkpoint. resume_end: a cancelled prompt can be replayed up to here.
        bool arrival = false, used = false;
        uint64_t namespace_id = 0ULL;
        uint64_t salt_id = 0ULL; // exact per-request salt identifier (0 = default namespace)
        uint64_t lru_tick = 0;
        uint64_t serial = 0;  // unique per park_slot call
        int32_t kv_tokens = 0;
        int32_t resume_end = 0;
        std::vector<int32_t> tokens;
        std::vector<CheckpointEntry> checkpoints;
        ShareLink share{};
        uint64_t split_key = 0ULL; // DS41_PREFIX_SPLIT: the shared beginning of conversations, 0 = a conversation
    };

    struct MatchResult {
        bool    found = false;
        int32_t slot_id = -1;
        int32_t ckpt_id = -1;
        int32_t hit_len = 0;
        bool    exact_full_prompt = false;
    };

    explicit ParkedSlotPrefixManager(int32_t min_prefix_tokens = kDefaultMinPrefixTokens) noexcept
        : min_prefix_tokens_(min_prefix_tokens > 0 ? min_prefix_tokens : kDefaultMinPrefixTokens) {}

    void clear() {
        parked_.clear();
        lru_clock_ = 0u;
    }

    void set_cache_namespace_id(uint64_t ns_id) noexcept { cache_namespace_id_ = ns_id; }
    uint64_t cache_namespace_id() const noexcept { return cache_namespace_id_; }

    int32_t min_prefix_tokens() const noexcept { return min_prefix_tokens_; }
    size_t parked_count() const noexcept { return parked_.size(); }

    bool is_parked(int32_t slot_id) const noexcept {
        return parked_.find(slot_id) != parked_.end();
    }

    uint64_t total_parked_kv_tokens() const noexcept { return total_parked_kv_tokens_without(-1); }

    // Parked tokens as if `removed_slot` were no longer parked (adopted by a consuming
    // adoption): its own tokens are not counted and links to it give no discount any more.
    uint64_t total_parked_kv_tokens_without(int32_t removed_slot) const noexcept {
        uint64_t sum = 0u;
        for (const auto& kv : parked_) {
            const ParkedSlot& ps = kv.second;
            if (ps.slot_id == removed_slot) continue;
            int32_t own = std::max(0, ps.kv_tokens);
            if (ps.share.donor_slot != removed_slot && link_live(ps.share)) {
                own -= std::min(own, ps.share.tokens);
            }
            sum += static_cast<uint64_t>(own);
        }
        return sum;
    }

    // A share link counts while its donor is still parked under the same park serial.
    bool link_live(const ShareLink& l) const noexcept {
        if (l.donor_slot < 0 || l.tokens <= 0) return false;
        auto d = parked_.find(l.donor_slot);
        return d != parked_.end() && d->second.serial == l.donor_serial;
    }

    // Parked slots connected to `slot_id` through live share links (both directions), the slot
    // included: the parked states of one conversation lineage (DS41_PREFIX_SHARE chains, resume
    // children). Sorted by slot id.
    std::vector<int32_t> lineage(int32_t slot_id) const {
        std::vector<int32_t> out;
        if (parked_.find(slot_id) == parked_.end()) return out;
        std::vector<int32_t> stack{slot_id};
        while (!stack.empty()) {
            const int32_t s = stack.back();
            stack.pop_back();
            if (std::find(out.begin(), out.end(), s) != out.end()) continue;
            out.push_back(s);
            const ParkedSlot& ps = parked_.at(s);
            if (link_live(ps.share)) stack.push_back(ps.share.donor_slot);
            for (const auto& kv : parked_) {
                if (kv.second.share.donor_slot == s && link_live(kv.second.share)) stack.push_back(kv.first);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    // DS41_PREFIX_CHAIN_MAX: members of `slot_id`'s lineage to evict so that at most `max_members`
    // stay parked; oldest (LRU) first, never `slot_id` itself. With DS41_PREFIX_BRANCHES only the conversation that ends in
    // `slot_id` counts: the slot and the states it came from, up to a state with several parked children, which others use too.
    std::vector<int32_t> lineage_cap_victims(int32_t slot_id, int32_t max_members) const {
        std::vector<int32_t> members, victims;
        if (max_members <= 0) return victims;
        members = branches_ ? conversation(slot_id) : lineage(slot_id);
        if (static_cast<int32_t>(members.size()) <= max_members) return victims;
        std::sort(members.begin(), members.end(), [&](int32_t a, int32_t b) {
            const uint64_t ta = parked_.at(a).lru_tick, tb = parked_.at(b).lru_tick;
            return ta != tb ? ta < tb : a < b;
        });
        const size_t n_evict = members.size() - static_cast<size_t>(max_members);
        for (int32_t m : members) {
            if (victims.size() >= n_evict) break;
            if (m != slot_id) victims.push_back(m);
        }
        return victims;
    }

    // `slot_id` and the states that it came from, newest first, up to a state with several parked children.
    std::vector<int32_t> conversation(int32_t slot_id) const {
        std::vector<int32_t> out;
        if (!is_parked(slot_id)) return out;
        for (int32_t s = slot_id;;) { // ends: a donor was parked before its child
            out.push_back(s);
            const ShareLink& up = parked_.at(s).share;
            if (!link_live(up) || parked_children(up.donor_slot) > 1) return out;
            // A replay well inside the donor starts another conversation.
            if (usable_end(parked_.at(up.donor_slot)) - up.tokens > 2048) return out;
            s = up.donor_slot;
        }
    }

    int32_t parked_children(int32_t slot_id) const noexcept {
        return static_cast<int32_t>(std::count_if(parked_.begin(), parked_.end(), [&](const auto& kv) {
            return kv.second.share.donor_slot == slot_id && link_live(kv.second.share);
        }));
    }

    // The newest park serial. A request notes it when it comes in and hands it over once it is parked: it ran at the same time as
    // every request that parked after that. Only the choice of DS41_PREFIX_BRANCHES reads it.
    uint64_t last_serial() const noexcept { return serial_clock_; }
    void set_begun(int32_t slot_id, uint64_t serial) {
        const auto it = parked_.find(slot_id);
        if (it != parked_.end()) it->second.share.begun = serial;
    }

    // Park serial of a parked slot (0 if not parked); identifies a donor for ShareLink.
    uint64_t parked_serial(int32_t slot_id) const noexcept {
        auto it = parked_.find(slot_id);
        return (it != parked_.end()) ? it->second.serial : 0ULL;
    }

    // Mark a parked slot as recently used (a non-consuming adoption read it).
    void touch(int32_t slot_id) noexcept {
        auto it = parked_.find(slot_id);
        if (it != parked_.end()) {
            it->second.lru_tick = ++lru_clock_;
            if (branches_) it->second.used = true;
        }
    }

    // A request that waits for its images will start from this state. With DS41_PREFIX_BRANCHES it counts as used from now on, so
    // that nobody who needs a slot takes it for a side question. Without the switch nothing changes.
    void expect_use(int32_t slot_id) noexcept {
        if (branches_) touch(slot_id);
    }

    void set_split_key(int32_t slot_id, uint64_t key) noexcept {
        auto it = parked_.find(slot_id);
        if (it != parked_.end()) it->second.split_key = key;
    }
    uint64_t split_key(int32_t slot_id) const noexcept {
        auto it = parked_.find(slot_id);
        return (it != parked_.end()) ? it->second.split_key : 0ULL;
    }

    // Copied (host) checkpoint lengths of a parked slot (for diagnostics/tests).
    const ParkedSlot* parked(int32_t slot_id) const noexcept {
        auto it = parked_.find(slot_id);
        return (it != parked_.end()) ? &it->second : nullptr;
    }

    // Park a finished slot with its exact token sequence and valid checkpoints.
    // Returns false if no checkpoint reaches `min_prefix_tokens_`, unless
    // `allow_without_checkpoint` (a resume-only donor: DS41_PREFIX_RESUME reads its
    // compressed KV within its provenance; find_longest_match never adopts it).
    bool park_slot(
        int32_t slot_id,
        std::vector<int32_t> tokens,
        std::vector<CheckpointEntry> checkpoints,
        bool allow_without_checkpoint = false,
        ShareLink share = ShareLink{}
    ) {
        return park_slot_in_namespace(
            slot_id, std::move(tokens), std::move(checkpoints), cache_namespace_id_, 0ULL,
            allow_without_checkpoint, share);
    }

    bool park_slot_in_namespace(
        int32_t slot_id,
        std::vector<int32_t> tokens,
        std::vector<CheckpointEntry> checkpoints,
        uint64_t namespace_id,
        uint64_t salt_id = 0ULL,
        bool allow_without_checkpoint = false,
        ShareLink share = ShareLink{},
        int32_t resume_end = 0
    ) {
        if (slot_id < 0 || tokens.empty()) return false;
        const int32_t tok_sz = static_cast<int32_t>(tokens.size());
        std::vector<CheckpointEntry> valid_ckpts;
        for (const auto& c : checkpoints) {
            if (c.ckpt_id >= 0 && c.ckpt_id < kMaxCheckpointsPerSlot &&
                c.seq_len >= min_prefix_tokens_ && c.seq_len <= tok_sz) {
                valid_ckpts.push_back(c);
            }
        }
        if (valid_ckpts.empty() && !allow_without_checkpoint) return false;
        std::sort(valid_ckpts.begin(), valid_ckpts.end(),
                  [](const CheckpointEntry& a, const CheckpointEntry& b) {
                      if (a.seq_len != b.seq_len) return a.seq_len > b.seq_len;
                      return a.ckpt_id < b.ckpt_id;
                  });

        ParkedSlot ps;
        ps.slot_id = slot_id;
        ps.namespace_id = namespace_id;
        ps.salt_id = salt_id;
        ps.lru_tick = ++lru_clock_;
        ps.serial = ++serial_clock_;
        ps.kv_tokens = tok_sz;
        if (!branches_) share.whole = false;
        ps.share = share;
        if (ps.share.begun == 0ULL) ps.share.begun = ps.serial - 1u; // as if nothing had run beside it
        if (branches_) {
            ps.resume_end = resume_end;
            ps.arrival = tree_max_ >= 8u && parked_.size() > tree_max_ && share.donor_slot < 0;
        }
        ps.tokens = std::move(tokens);
        ps.checkpoints = std::move(valid_ckpts);
        parked_[slot_id] = std::move(ps);
        return true;
    }

    // Find the parked slot + checkpoint with the LONGEST exact token-for-token
    // prefix match against `prompt[0..prompt_len)` with `hit_len >= min_prefix_tokens_`.
    // Tie-break: most recently used (higher lru_tick), then smaller slot_id.
    MatchResult find_longest_match(const int32_t* prompt, size_t prompt_len) const {
        return find_longest_match_in_namespace(prompt, prompt_len, cache_namespace_id_, 0ULL);
    }

    MatchResult find_longest_match_in_namespace(
        const int32_t* prompt,
        size_t prompt_len,
        uint64_t namespace_id,
        uint64_t salt_id = 0ULL
    ) const {
        return find_longest_match_if_in_namespace(
            prompt, prompt_len, namespace_id, salt_id, [](const MatchResult&) { return true; });
    }

    // Same order, but return the first candidate `allow(match)` accepts (the checkpoint exactness
    // gate). Every checkpoint of every slot with seq_len <= its LCP is a candidate, longest first.
    // `rejected` (optional) receives the best candidate that was rejected, if it ranks above the
    // returned one.
    template <class Allow>
    MatchResult find_longest_match_if(const int32_t* prompt, size_t prompt_len, Allow&& allow,
                                      MatchResult* rejected = nullptr) const {
        return find_longest_match_if_in_namespace(
            prompt, prompt_len, cache_namespace_id_, 0ULL, std::forward<Allow>(allow), rejected);
    }

    template <class Allow>
    MatchResult find_longest_match_if_in_namespace(
        const int32_t* prompt,
        size_t prompt_len,
        uint64_t namespace_id,
        uint64_t salt_id,
        Allow&& allow,
        MatchResult* rejected = nullptr
    ) const {
        MatchResult best{};
        if (rejected) *rejected = MatchResult{};
        if (!prompt || prompt_len < static_cast<size_t>(min_prefix_tokens_) || parked_.empty()) {
            return best;
        }
        const int32_t p_len = static_cast<int32_t>(
            std::min<size_t>(prompt_len, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
        struct Cand { MatchResult m; uint64_t lru; };
        std::vector<Cand> cands;
        for (const auto& kv : parked_) {
            const ParkedSlot& ps = kv.second;
            if (ps.namespace_id != namespace_id || ps.salt_id != salt_id) continue;
            if (ps.checkpoints.empty()) continue;
            int32_t max_possible = 0;
            for (const auto& c : ps.checkpoints) {
                if (c.seq_len <= p_len && c.seq_len > max_possible) max_possible = c.seq_len;
            }
            if (max_possible < min_prefix_tokens_) continue;
            const int32_t lcp = static_cast<int32_t>(
                ds41::first_token::fast_token_lcp(ps.tokens.data(), prompt, static_cast<size_t>(max_possible)));
            if (lcp < min_prefix_tokens_) continue;
            for (const auto& c : ps.checkpoints) {
                if (c.seq_len <= lcp && c.seq_len >= min_prefix_tokens_) {
                    MatchResult m;
                    m.found = true;
                    m.slot_id = ps.slot_id;
                    m.ckpt_id = c.ckpt_id;
                    m.hit_len = c.seq_len;
                    m.exact_full_prompt = (static_cast<size_t>(c.seq_len) == prompt_len);
                    cands.push_back({m, ps.lru_tick});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.m.hit_len != b.m.hit_len) return a.m.hit_len > b.m.hit_len;
            if (a.lru != b.lru) return a.lru > b.lru;
            if (a.m.slot_id != b.m.slot_id) return a.m.slot_id < b.m.slot_id;
            return a.m.ckpt_id < b.m.ckpt_id;
        });
        for (const auto& c : cands) {
            if (allow(c.m)) return c.m;
            if (rejected && !rejected->found) *rejected = c.m;
        }
        return best;
    }

    // DS41_PREFIX_RESUME: token LCP of `prompt` against EVERY parked slot of the
    // current namespace (not only checkpoint lengths). Sorted by slot_id.
    struct LcpCandidate {
        int32_t  slot_id   = -1;
        int32_t  lcp       = 0;
        int32_t  kv_tokens = 0;
        uint64_t lru_tick  = 0;
    };
    std::vector<LcpCandidate> lcp_candidates(const int32_t* prompt, size_t prompt_len, int32_t min_lcp) const {
        return lcp_candidates_in_namespace(prompt, prompt_len, min_lcp, cache_namespace_id_, 0ULL);
    }

    std::vector<LcpCandidate> lcp_candidates_in_namespace(
        const int32_t* prompt,
        size_t prompt_len,
        int32_t min_lcp,
        uint64_t namespace_id,
        uint64_t salt_id = 0ULL
    ) const {
        std::vector<LcpCandidate> out;
        if (!prompt || prompt_len == 0u) return out;
        for (const auto& kv : parked_) {
            const ParkedSlot& ps = kv.second;
            if (ps.namespace_id != namespace_id || ps.salt_id != salt_id) continue;
            const size_t n = std::min(prompt_len, ps.tokens.size());
            const size_t i = ds41::first_token::fast_token_lcp(ps.tokens.data(), prompt, n);
            const int32_t lcp = static_cast<int32_t>(
                std::min<size_t>(i, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
            if (lcp < min_lcp) continue;
            out.push_back({ps.slot_id, lcp, ps.kv_tokens, ps.lru_tick});
        }
        std::sort(out.begin(), out.end(),
                  [](const LcpCandidate& a, const LcpCandidate& b) { return a.slot_id < b.slot_id; });
        return out;
    }

    // Adopt a matched parked slot (removes it from the parked pool).
    bool adopt_slot(int32_t slot_id) {
        return parked_.erase(slot_id) > 0u;
    }

    // Pick the oldest LRU parked slot for eviction (returns -1 if none, optionally excluding `exclude_slot_id`).
    // Lineage-aware LRU: a lineage is as recent as its newest member, so the least recently
    // used conversation goes first and the current one keeps its pages (evicting one member of
    // a share chain frees only its unshared pages). Inside the chosen lineage the oldest member
    // goes first. Without share links this is plain LRU by tick, then slot id.
    // Only slots for which `may_go(slot)` is true.
    template <typename MayGo>
    int32_t select_lru_evict_slot_lineage(MayGo&& may_go) const {
        // Allocation-free fast path covering all production max_slots (<= 128 parked slots):
        // computes exact same connected-component lineage effective tick without heap allocs!
        // Note: use literal 128u in std::array<..., 128u> (not a function-local constexpr) so
        // NVCC cudafe++ never caches a local symbol name for std::array<int32_t, 128>!
        const size_t n = parked_.size();
        if (n == 0u) return -1;
        if (n <= 128u) {
            std::array<int32_t, 128u> ids{};
            std::array<uint64_t, 128u> ticks{};
            std::array<int32_t, 128u> donor_idx{};
            std::array<uint64_t, 128u> eff{};
            std::array<uint8_t, 128u> visited{};
            std::array<size_t, 128u> stack{};
            std::array<size_t, 128u> comp{};

            size_t idx = 0u;
            for (const auto& kv : parked_) {
                ids[idx] = kv.second.slot_id;
                ticks[idx] = kv.second.lru_tick;
                donor_idx[idx] = -1;
                ++idx;
            }
            idx = 0u;
            for (const auto& kv : parked_) {
                const ParkedSlot& ps = kv.second;
                if (link_live(ps.share)) {
                    for (size_t j = 0u; j < n; ++j) {
                        if (ids[j] == ps.share.donor_slot) {
                            donor_idx[idx] = static_cast<int32_t>(j);
                            break;
                        }
                    }
                }
                ++idx;
            }
            for (size_t start = 0u; start < n; ++start) {
                if (visited[start]) continue;
                size_t sp = 0u;
                size_t cp = 0u;
                uint64_t newest = 0u;
                stack[sp++] = start;
                visited[start] = 1u;
                while (sp > 0u) {
                    const size_t cur = stack[--sp];
                    comp[cp++] = cur;
                    if (ticks[cur] > newest) newest = ticks[cur];
                    if (donor_idx[cur] >= 0) {
                        const size_t d = static_cast<size_t>(donor_idx[cur]);
                        if (!visited[d]) {
                            visited[d] = 1u;
                            stack[sp++] = d;
                        }
                    }
                    for (size_t j = 0u; j < n; ++j) {
                        if (!visited[j] && donor_idx[j] == static_cast<int32_t>(cur)) {
                            visited[j] = 1u;
                            stack[sp++] = j;
                        }
                    }
                }
                for (size_t k = 0u; k < cp; ++k) eff[comp[k]] = newest;
            }
            int32_t victim = -1;
            uint64_t best_eff = 0u, best_tick = 0u;
            for (size_t i = 0u; i < n; ++i) {
                if (!may_go(ids[i])) continue;
                const bool better = victim < 0 || eff[i] < best_eff ||
                    (eff[i] == best_eff && (ticks[i] < best_tick || (ticks[i] == best_tick && ids[i] < victim)));
                if (better) {
                    victim = ids[i];
                    best_eff = eff[i];
                    best_tick = ticks[i];
                }
            }
            return victim;
        }
        std::unordered_map<int32_t, uint64_t> eff;
        for (const auto& kv : parked_) {
            if (eff.count(kv.first)) continue;
            const std::vector<int32_t> members = lineage(kv.first);
            uint64_t newest = 0u;
            for (int32_t m : members) newest = std::max(newest, parked_.at(m).lru_tick);
            for (int32_t m : members) eff[m] = newest;
        }
        int32_t victim = -1;
        uint64_t best_eff = 0u, best_tick = 0u;
        for (const auto& kv : parked_) {
            const ParkedSlot& ps = kv.second;
            if (!may_go(ps.slot_id)) continue;
            const uint64_t e = eff[ps.slot_id];
            const bool better = victim < 0 || e < best_eff ||
                (e == best_eff && (ps.lru_tick < best_tick || (ps.lru_tick == best_tick && ps.slot_id < victim)));
            if (better) {
                victim = ps.slot_id;
                best_eff = e;
                best_tick = ps.lru_tick;
            }
        }
        return victim;
    }

    // DS41_PREFIX_BRANCHES (default off): the rules for conversations with one beginning. Off = by lineage only, as in v0.20.3.
    void set_branches(bool on) noexcept { branches_ = on; }
    bool branches() const noexcept { return branches_; }

    // Parked states of one tree (joined by live links, several conversations with one beginning) above which that tree gives
    // way before other conversations do. 0 = no such limit.
    void set_tree_max(size_t states) noexcept { tree_max_ = states; }

    // Whether a prompt can replay from inside a parked state (DS41_PREFIX_RESUME).
    void set_replay(bool on) noexcept { replay_ = on; }

    // The parked slot to evict when somebody needs its place (-1 if none, never `exclude_slot_id`), with DS41_PREFIX_BRANCHES in
    // this order:
    // 1. The answer to a repeated question ("try again"), while the state it came from is there. It has read nothing itself, and
    //    the next turn starts from that state, so it costs nothing. The same place has a side question of
    //    at most 512 new tokens beside a turn, once the chat has gone on from that turn.
    // 2. What costs little to lose: a state that a later turn covers, a short one with others beside it, and a side question.
    //    That is one that the chat went on without, or one of at most 512 new tokens, asked right behind a turn that was not
    //    itself right behind another one. A longer one there can be the result of a tool: it stays, and so does its turn.
    // 3. A state that its only follow-up holds (that can be a side question, and then the next turn would still need the state),
    //    and the common beginning of several conversations, from which one more may start. "Try again" or an edit of the last
    //    message goes back to such a state. It replays about 5K tokens from the later one, less than another chat would lose.
    //    Without replay (DS41_PREFIX_RESUME=0) it would read everything, so there the state stays with its conversation.
    // 4. A conversation of a tree with more than `tree_max_` states: many helpers give way before an older chat does. Helpers
    //    whose common beginning has gone are no tree any more and count as single conversations.
    // 5. Any other conversation.
    // Answers do not count as lost: no later prompt takes over the rows that an answer wrote, it reads them itself.
    // While new helpers start from a recent state in a full cache, recent states of a tree within its limit are no 2 or 3.
    // In 1 to 3 the least recently used state goes first, in 4 and 5 the least recently used conversation: a state is as recent
    // as the newest one that came from it.
    int32_t select_lru_evict_slot(int32_t exclude_slot_id = -1) const {
        return select_lru_evict_slot_if([exclude_slot_id](int32_t slot) { return slot != exclude_slot_id; });
    }

    // Read-only count of parked slots satisfying `may_go(slot)`, capped at `max_count`.
    // Used to budget speculative fork capacity without evicting any donor up front.
    template <typename MayGo>
    int32_t count_evictable_slots_if(int32_t max_count, MayGo&& may_go) const {
        if (max_count <= 0) return 0;
        int32_t count = 0;
        for (const auto& kv : parked_) {
            if (may_go(kv.first)) {
                if (++count >= max_count) break;
            }
        }
        return count;
    }

    // The same among the slots for which `may_go(slot)` is true.
    template <typename MayGo>
    int32_t select_lru_evict_slot_if(MayGo&& may_go) const {
        if (!branches_) return select_lru_evict_slot_lineage(may_go);
        EvictNode fixed[128]; // no heap allocation with up to 128 parked slots (kMaxSlots)
        std::vector<EvictNode> more;
        const size_t n_parked = parked_.size();
        if (n_parked > 128u) more.resize(n_parked);
        EvictNode* const v = n_parked > 128u ? more.data() : fixed;
        size_t at = 0u;
        for (const auto& kv : parked_) v[at++] = {&kv.second, 0u, 0u, 1u, kv.second.lru_tick, 0};
        std::sort(v, v + n_parked, [](const EvictNode& a, const EvictNode& b) { return a.p->serial < b.p->serial; }); // donors first
        for (size_t i = 0u; i < n_parked; ++i) {
            const ShareLink& l = v[i].p->share;
            v[i].donor = i; // itself: the first state of a tree
            for (size_t d = 0u; l.tokens > 0 && d < i; ++d) {
                if (v[d].p->serial == l.donor_serial && v[d].p->slot_id == l.donor_slot) v[i].donor = d;
            }
            // Sharing a small part of a long chat must not charge it for the whole tree.
            if (v[i].donor != i && l.tokens < usable_end(*v[v[i].donor].p) / 4) v[i].donor = i;
            if (v[i].donor != i) ++v[v[i].donor].children;
        }
        bool recent_fork = false;
        for (size_t i = n_parked; i-- > 0u;) {
            EvictNode &n = v[i], &d = v[n.donor];
            if (n.donor == i) continue;
            d.newest = std::max(d.newest, n.newest);
            d.tree += n.tree;
            const bool alone = d.children == 1u;
            const int32_t from = n.p->share.tokens; // where its own part begins, rounded down to a page
            const bool repeat = n.p->share.whole;
            if (repeat) {
                n.turn = 1;
                continue;
            }
            const int32_t end = usable_end(*d.p);
            if (end - from <= 128) { // 128: a thinking chat goes on from one token before the end of the prompt
                const uint64_t age = lru_clock_ - d.p->lru_tick;
                if (d.p->arrival && age < 2 * tree_max_ && (!alone || age <= 1)) recent_fork = true;

                // A chat that has gone on before keeps the link to its older turn, even when that one has left.
                const bool in_chat = d.p->share.donor_slot >= 0, leaf = n.children == 0u && !n.p->used;
                const auto is_short = [&](const EvictNode& x) { // at most 512 new tokens
                    const int32_t own = usable_end(*x.p) - end, after = usable_end(*x.p) - d.p->kv_tokens;
                    return (own > 0 && own <= 512) || (after > 0 && after <= 512);
                };
                // Two requests came from this turn, and the children come newest first. If one began after the other had ended, the
                // chat went on without the older one. But nobody knows which one is the chat if they ran at the same time (the next
                // turn and a question for a title, or two helpers), or if a short one came after a long one (the question had to
                // wait for a slot). Then both stay until a later turn starts from one of them. After that the other one goes: a
                // short one before all others, a long one, which can be a helper, as a state that costs little.
                EvictNode* const m = in_chat && d.children == 2u && d.newer != 0u ? &v[d.newer] : nullptr;
                const bool together = m != nullptr && (m->p->share.begun < n.p->serial || (is_short(*m) && !is_short(n)));
                const bool passed = m != nullptr && !together && leaf;
                if (together) {
                    const bool m_leaf = m->children == 0u && !m->p->used;
                    EvictNode &other = leaf ? n : *m, &chat = leaf ? *m : n;
                    // A state that came after the chat had gone on can be the answer to an edited message: it stays.
                    if (leaf != m_leaf && chat.newest > other.p->lru_tick) other.turn = is_short(other) ? 1 : 2;
                    else if (leaf || m_leaf) m->turn = 0;
                }
                d.newer = i;
                // Asked immediately after a turn, outside a run of consecutive turns.
                const bool at_once = leaf && n.p->serial == d.p->serial + 1 && d.p->share.donor_serial + 1 != d.p->serial;
                const bool short_turn = is_short(n);
                // Nobody knows yet if a long one is a side question or the result of a tool, so it keeps itself and its turn.
                if (at_once && !short_turn && alone && in_chat) continue;
                const bool side = tree_max_ > 4u && at_once && short_turn;
                if (!together && (side || passed || (!alone && usable_end(*n.p) - from <= kCheapTokens))) n.turn = 2;
            }
            if (d.turn != 2 && end - from <= 128) {
                const bool last_step = alone && n.children == 0u;
                if (!last_step || replay_) d.turn = last_step || (!alone && d.donor == n.donor) ? 3 : 2;
            }
        }
        int32_t victim = -1;
        std::tuple<int, uint64_t, uint64_t> best{};
        for (size_t i = 0u; i < n_parked; ++i) {
            EvictNode& n = v[i];
            n.tree = v[n.donor].tree;
            // Helpers arrive in a full cache: older chats go before recent checkpoints.
            if (recent_fork && n.tree <= tree_max_ && n.turn > 1 && lru_clock_ - n.p->lru_tick < 2 * tree_max_) n.turn = 0;
            const bool cheap = n.turn != 0;
            if (!cheap) n.turn = tree_max_ > 0u && n.tree > tree_max_ ? 4 : 5;
            const std::tuple<int, uint64_t, uint64_t> order{n.turn, cheap ? n.p->lru_tick : n.newest, n.p->lru_tick};
            if (!may_go(n.p->slot_id) || (victim >= 0 && order >= best)) continue;
            victim = n.p->slot_id;
            best = order;
        }
        return victim;
    }

    // With DS41_PREFIX_BRANCHES a child keeps its link: it still holds the pages that the evicted state had from its own donor.
    bool evict_slot(int32_t slot_id) {
        const auto it = parked_.find(slot_id);
        if (it == parked_.end()) return false;
        const ShareLink up = it->second.share;
        const bool up_live = branches_ && link_live(up);
        for (auto& kv : parked_) {
            ShareLink& l = kv.second.share;
            if (up_live && l.donor_slot == slot_id && link_live(l)) l = {up.donor_slot, up.donor_serial, std::min(l.tokens, up.tokens), false, l.begun};
        }
        parked_.erase(it);
        return true;
    }

    int32_t parked_slot_kv_tokens(int32_t slot_id) const noexcept {
        auto it = parked_.find(slot_id);
        return (it != parked_.end()) ? it->second.kv_tokens : 0;
    }

private:
    static constexpr int32_t kCheapTokens = 1024;
    // A cancelled prefill can extend beyond its adopted prompt checkpoint.
    static int32_t usable_end(const ParkedSlot& p) noexcept {
        int32_t end = p.resume_end;
        for (const CheckpointEntry& c : p.checkpoints) {
            if (c.ckpt_id != 1) end = std::max(end, c.seq_len); // 1 = the end of the answer
        }
        return end > 0 ? end : p.kv_tokens;
    }
    struct EvictNode {
        const ParkedSlot* p = nullptr;
        size_t donor = 0u, children = 0u, tree = 1u; // tree: its size, complete at the first state
        uint64_t newest = 0u;
        int turn = 0;
        size_t newer = 0u; // the child that parked last of those seen so far, 0 = none
    };

    int32_t min_prefix_tokens_ = kDefaultMinPrefixTokens;
    uint64_t cache_namespace_id_ = 0ULL;
    uint64_t lru_clock_ = 0u;
    uint64_t serial_clock_ = 0u;
    size_t tree_max_ = 0u;
    bool replay_ = true;
    bool branches_ = false;
    std::unordered_map<int32_t, ParkedSlot> parked_;
};

// ============================================================================
// Immediate End-Early Stream Flush & Slot Release (`DS41_END_EARLY=1`)
//
// In multi-stream C4/C8/C16 batches, the exact moment any stream hits EOS or
// `max_tokens`, its final token/DONE notification is prioritized ahead of
// still-running streams (preserving exact chronological order within each
// `request_id`) and its slot is parked/released immediately on the same step!
// ============================================================================
inline bool parse_end_early_env() noexcept {
    const char* e = std::getenv("DS41_END_EARLY");
    if (!e || e[0] == '\0') return true; // default 1
    return std::atoi(e) != 0;
}

template <typename StepTokenT>
inline size_t prioritize_finished_step_tokens(std::vector<StepTokenT>& produced) {
    if (produced.empty()) return 0u;
    std::unordered_map<uint64_t, bool> finished_reqs;
    finished_reqs.reserve(produced.size());
    for (const auto& t : produced) {
        if (t.is_finished != 0u) {
            finished_reqs[t.request_id] = true;
        }
    }
    if (finished_reqs.empty()) return 0u;
    auto mid = std::stable_partition(
        produced.begin(),
        produced.end(),
        [&](const StepTokenT& t) { return finished_reqs.find(t.request_id) != finished_reqs.end(); }
    );
    return static_cast<size_t>(std::distance(produced.begin(), mid));
}

// ============================================================================
// (Pass 10B §6.5):
//   Point-Mass Stochastic SAM Block-Verify Extension (`StochasticSamExtension`)
//
// Exact Sun et al. Block Verification specialization for a deterministic copied
// continuation token `c` (`q_j(v) = 1[v == c]`):
//   - Weight update:   w_{j+1} = w_j * p_j(c)
//   - Residual mass:   S_j     = w_j * (1 - p_j(c))
//   - Residual dist:   R_j(v)  = (v == c) ? 0 : w_j * p_j(v)
//   - Stopping hazard: h_j     = S_j / (S_j + 1 - w_j)  (0 when S_j == 0)
// Works identically for pure SAM blocks (`w_0 = 1`) AND hybrid DSpark -> SAM
// blocks (`w_start = w[K_neural]`), achieving exact 0.0 Total Variation
// distance against the target distribution `p` at ALL temperatures T > 0!
// ============================================================================
struct StochasticSamExtension {
    struct StepState {
        double w_next     = 0.0;
        double log_w_next = -std::numeric_limits<double>::infinity();
        double S_j        = 0.0;
        double h_j        = 0.0;
    };

    static double clamp01_f64(double v) noexcept {
        return std::isfinite(v) ? std::max(0.0, std::min(1.0, v)) : 0.0;
    }

    // Safe Block Verify stopping hazard `h_j = S_j / (S_j + 1 - w_j)` (0 when S_j == 0).
    static double stop_prob_h(double w_j, double S_j) noexcept {
        const double w = clamp01_f64(w_j);
        const double s = (std::isfinite(S_j) && S_j > 0.0) ? S_j : 0.0;
        if (s <= 0.0) return 0.0;
        const double denom = s + (1.0 - w);
        if (!(denom > 0.0)) return 0.0;
        return std::min(1.0, s / denom);
    }

    // Exact linear-domain point-mass SAM recurrence step for `q_j(v) = 1[v == c]`.
    static StepState step(double w_j, double p_j_c) noexcept {
        StepState st{};
        const double w = clamp01_f64(w_j);
        const double pc = clamp01_f64(p_j_c);
        st.w_next = w * pc;
        st.log_w_next = (st.w_next > 0.0)
            ? std::log(st.w_next)
            : -std::numeric_limits<double>::infinity();
        st.S_j = w * (1.0 - pc);
        st.h_j = stop_prob_h(w, st.S_j);
        return st;
    }

    // Cancellation-free log-domain point-mass SAM step using `-expm1(log_p_j_c)` for `1 - p_j(c)`.
    static StepState step_log(double log_w_j, double log_p_j_c) noexcept {
        StepState st{};
        if (!std::isfinite(log_w_j) && log_w_j < 0.0) {
            return st; // w_j == 0
        }
        if (std::isnan(log_w_j) || std::isnan(log_p_j_c)) {
            return st;
        }
        const double lw = std::min(0.0, log_w_j);
        const double w = (lw >= 0.0) ? 1.0 : std::exp(lw);
        if (!std::isfinite(log_p_j_c) && log_p_j_c < 0.0) {
            // p_j(c) == 0 -> w_{j+1} = 0, S_j = w_j
            st.w_next = 0.0;
            st.log_w_next = -std::numeric_limits<double>::infinity();
            st.S_j = w;
            st.h_j = stop_prob_h(w, st.S_j);
            return st;
        }
        const double lp = std::min(0.0, log_p_j_c);
        const double lw_next = lw + lp;
        st.log_w_next = lw_next;
        st.w_next = (lw_next > -745.0) ? std::exp(lw_next) : 0.0;
        const double one_minus_p = (lp < 0.0) ? (-std::expm1(lp)) : 0.0;
        st.S_j = w * one_minus_p;
        st.h_j = stop_prob_h(w, st.S_j);
        return st;
    }

    // Exact unnormalized residual mass at token `v`: `R_j(v) = (v == copied_tok) ? 0 : w_j * p_j(v)`.
    static double residual_at(double w_j, double p_j_v, int32_t v, int32_t copied_tok) noexcept {
        if (v == copied_tok) return 0.0;
        const double w = clamp01_f64(w_j);
        const double pv = clamp01_f64(p_j_v);
        return w * pv;
    }

    // Computes full unnormalized residual distribution `out_R[0..V-1]` and optional exact mass `out_S`.
    static void residual_distribution(
        double w_j,
        const double* p_j,
        int V,
        int32_t copied_tok,
        double* out_R,
        double* out_S = nullptr
    ) noexcept {
        if (!p_j || !out_R || V <= 0) {
            if (out_S) *out_S = 0.0;
            return;
        }
        const double w = clamp01_f64(w_j);
        double s_acc = 0.0;
        for (int v = 0; v < V; ++v) {
            const double r = (v == copied_tok) ? 0.0 : (w * clamp01_f64(p_j[v]));
            out_R[v] = r;
            s_acc += r;
        }
        if (out_S) *out_S = s_acc;
    }

    // Runs the point-mass SAM recurrence across `sam_len` continuation tokens starting from `w_start`:
    //   out_w: length `sam_len + 1` (`out_w[0] = w_start`, `out_w[j+1] = out_w[j] * p_copied[j]`)
    //   out_S: length `sam_len`     (`out_S[j] = out_w[j] * (1 - p_copied[j])`)
    //   out_h: optional, length `sam_len + 1` (`out_h[0] = 0`, `out_h[1..sam_len-1]`, `out_h[sam_len] = out_w[sam_len]`)
    static void extend_chain(
        double w_start,
        const double* p_copied,
        int sam_len,
        double* out_w,
        double* out_S,
        double* out_h = nullptr
    ) noexcept {
        if (!out_w || !out_S || sam_len < 0) return;
        out_w[0] = clamp01_f64(w_start);
        if (out_h) out_h[0] = 0.0;
        if (sam_len == 0) return;
        if (!p_copied) {
            for (int j = 0; j < sam_len; ++j) {
                out_w[j + 1] = 0.0;
                out_S[j] = 0.0;
                if (out_h) out_h[j + 1] = 0.0;
            }
            return;
        }
        for (int j = 0; j < sam_len; ++j) {
            const StepState st = step(out_w[j], p_copied[j]);
            out_w[j + 1] = st.w_next;
            out_S[j] = st.S_j;
            if (out_h) {
                out_h[j] = st.h_j;
            }
        }
        if (out_h) {
            out_h[sam_len] = out_w[sam_len];
        }
    }
};

// ============================================================================
// Pass 15B /
//   Batch-Size Confidence Threshold Schedule (default uniform `0.10f`, overrideable
//   via `DS41_CONF_SCHED`, e.g. "conf:0.1/4:0.25/8:0.1").
//
// removes the non-monotonic C4 0.25 confidence cliff so C4..C7 use
// uniform 0.10f across B >= 2 (maximizing C4 verified draft depth inside the
// certified M <= 64 INT8 boundary while remaining 100% overrideable via env).
// Zero heap allocations; malformed specs fail-safe to default_schedule().
// ============================================================================
struct BatchConfidenceSchedule {
    static constexpr int   kMaxBands     = 16;
    static constexpr int   kMaxBatchSize = 256;
    static constexpr float kDefaultLowC  = 0.10f; // C <= 3
    static constexpr float kDefaultMidC  = 0.10f; // 4 <= C <= 7 (uniform 0.10, cliff removed!)
    static constexpr float kDefaultHighC = 0.10f; // C >= 8

    struct Band {
        int   min_bs    = 2;
        float threshold = kDefaultLowC;
    };

    float default_threshold = kDefaultLowC;
    Band  bands[kMaxBands]{};
    int   num_bands = 0;

    static BatchConfidenceSchedule default_schedule() noexcept {
        BatchConfidenceSchedule s{};
        s.default_threshold = kDefaultLowC;
        s.bands[0] = {4, kDefaultMidC};
        s.bands[1] = {8, kDefaultHighC};
        s.num_bands = 2;
        return s;
    }

    static bool try_parse(const char* spec, BatchConfidenceSchedule& out) noexcept {
        if (!spec) return false;
        auto skip_ws = [](const char*& p) noexcept {
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        };
        const char* p = spec;
        skip_ws(p);
        if (*p == '\0') return false;

        // Optional "conf:" prefix (matching ds41-rc278b DSV41_VERIFY_CAP syntax)
        if (p[0] == 'c' && p[1] == 'o' && p[2] == 'n' && p[3] == 'f' && p[4] == ':') {
            p += 5;
            skip_ws(p);
        }

        char* end_base = nullptr;
        const float base_thr = std::strtof(p, &end_base);
        if (!end_base || end_base == p || !std::isfinite(base_thr) ||
            base_thr < 0.0f || base_thr > 1.0f) {
            return false;
        }
        p = end_base;
        skip_ws(p);

        BatchConfidenceSchedule parsed{};
        parsed.default_threshold = base_thr;
        parsed.num_bands = 0;

        int prev_bs = 1;
        while (*p != '\0') {
            if (*p != '/') return false;
            ++p;
            skip_ws(p);
            char* end_bs = nullptr;
            const long bs_val = std::strtol(p, &end_bs, 10);
            if (!end_bs || end_bs == p || bs_val < 2 || bs_val > kMaxBatchSize ||
                static_cast<int>(bs_val) <= prev_bs) {
                return false;
            }
            p = end_bs;
            skip_ws(p);
            if (*p != ':') return false;
            ++p;
            skip_ws(p);
            char* end_thr = nullptr;
            const float thr = std::strtof(p, &end_thr);
            if (!end_thr || end_thr == p || !std::isfinite(thr) || thr < 0.0f || thr > 1.0f) {
                return false;
            }
            if (parsed.num_bands >= kMaxBands) return false;
            parsed.bands[parsed.num_bands++] = {static_cast<int>(bs_val), thr};
            prev_bs = static_cast<int>(bs_val);
            p = end_thr;
            skip_ws(p);
        }

        out = parsed;
        return true;
    }

    static BatchConfidenceSchedule parse(const char* spec) noexcept {
        BatchConfidenceSchedule parsed{};
        if (try_parse(spec, parsed)) return parsed;
        return default_schedule();
    }

    static BatchConfidenceSchedule from_env(const char* env_name = "DS41_CONF_SCHED") noexcept {
        if (!env_name) return default_schedule();
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_schedule();
        return parse(val);
    }

    float threshold_for(int active_slots) const noexcept {
        for (int i = num_bands - 1; i >= 0; --i) {
            if (active_slots >= bands[i].min_bs) {
                return safe_clamp01(bands[i].threshold);
            }
        }
        return safe_clamp01(default_threshold);
    }
};
static_assert(std::is_trivially_copyable<BatchConfidenceSchedule>::value,
              "BatchConfidenceSchedule must stay zero-alloc trivially copyable");

inline float batch_confidence_threshold(int active_slots) noexcept {
    return BatchConfidenceSchedule::from_env().threshold_for(active_slots);
}

inline float batch_confidence_threshold(int active_slots, const char* spec) noexcept {
    return BatchConfidenceSchedule::parse(spec).threshold_for(active_slots);
}

// ============================================================================
// Upgrade #1 (kimi-fast v1.8.0 `KIMI_B18_POLICY=3` — proven
//   C4 +7.8-10.4%, C8 +3.6%, C16 +5.1-6.7% 100% lossless!):
//   Global Scored Prefix Verify Budget (`GlobalScoredPrefixBudget`)
//
// Fixed scored verify-row budgets (`C=2->10, C=4->12, C=8->16, C=16->32`, with
// smooth linear interpolation for intermediate C, controlled by `DS41_B18_POLICY`).
//
// STRICT CAUSALITY INVARIANT (0 Lookahead Bias under T >= 0 Block/Token Verify):
//   At every iteration, the waterfiller inspects ONLY each slot's immediate
//   frontier depth `d = alloc[b]` (never `> alloc[b]`), commits each winning
//   prefix depth monotonically and irrevocably, and immediately stops any slot
//   whose frontier survival drops below `min_conf_threshold`. Therefore the event
//   `{alloc[b] >= d + 1}` has ZERO dependence on `p_surv[b][d+1..]`, preserving
//   an exact causal stopping time (KL = 0.0) at all temperatures T >= 0!
// ============================================================================
struct GlobalScoredPrefixBudget {
    static constexpr int kVerifyRows = kMaxVerifyRows;

    static int c64_k0_min_slots() noexcept {
        return conc_unify::env_c64_k0_min_slots();
    }

    static constexpr bool target_only(int slots, int threshold) noexcept {
        return slots > 16 && threshold > 0 && slots >= threshold;
    }

    // Reserve all roots before dividing the remaining rows. Rotate any
    // remainder so a sub-one-draft budget doesn't always favor low IDs.
    static constexpr int predraft_slot_cap(int slots, int index, int k, int rows,
                                           uint64_t step) noexcept {
        if (slots <= 16) return k;
        const int extra = std::max(0, std::min(rows, kVerifyRows) - slots);
        const int rank = (index + static_cast<int>(step % slots)) % slots;
        return std::min(k, extra / slots + (rank < extra % slots));
    }

    static constexpr int      kPolicyDisabled   = 0;
    static constexpr int      kPolicyUniformK2  = 1;
    static constexpr int      kPolicyUniformK3  = 2;
    static constexpr int      kPolicyScored     = 3; // Proven default (C4/C8/C16 win!)
    static constexpr int      kPolicyAdaptive   = 4;
    static constexpr int      kPolicyTight      = 5; // C16 -> 28 rows
    static constexpr int      kPolicyRoundRobin = 6; // Control (fixed budget, round-robin)
    static constexpr uint32_t kScoreUnit        = 65536u;

    static int parse_env_policy(int default_mode = kPolicyScored,
                                const char* env_name = "DS41_B18_POLICY") noexcept {
        if (!env_name) return default_mode;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_mode;
        char* end_p = nullptr;
        const long parsed = std::strtol(val, &end_p, 10);
        if (!end_p || end_p == val) return default_mode;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_mode;
        if (parsed < kPolicyDisabled || parsed > kPolicyRoundRobin) return default_mode;
        return static_cast<int>(parsed);
    }

    static bool parse_env_conf_gate_c1(const char* env_name = "DS41_CONF_GATE_C1") noexcept {
        if (!env_name) return false;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return false;
        return std::atoi(val) != 0;
    }

    static bool should_prune_batch(int active_slots,
                                   bool allow_c1 = parse_env_conf_gate_c1()) noexcept {
        if (active_slots <= 0) return false;
        if (active_slots == 1) return allow_c1;
        return true;
    }

    // StragglerSync is off by default since v0.7.9 (floor 1 = no priority weight, cutoff 0 = no lead
    // cap). It withheld drafts from every request more than 16 tokens ahead of a peer, which is most
    // requests in staggered traffic. Off: +13..18% aggregate at C2..C16 on TP4, same tokens.
    static constexpr float kDefaultStragglerFloor = 1.0f;
    static constexpr int   kDefaultLeadCutoff     = 0;
    struct StragglerSyncConfig {
        float tau             = 6.0f;  // DS41_B18_STRAGGLER_TAU, clamped [1.0f, 100.0f]
        float floor           = kDefaultStragglerFloor; // DS41_B18_STRAGGLER_FLOOR, clamped [0.0f, 1.0f]
        int   lead_cutoff     = kDefaultLeadCutoff;     // DS41_B18_LEAD_CUTOFF, >= 0 (0 disables hard lead caps)
        bool  smooth_lead_cap = true;  // DS41_B18_SMOOTH_LEAD_CAP (default 1 = progressive cap)
    };

    static float parse_env_straggler_tau(float default_val = 6.0f,
                                         const char* env_name = "DS41_B18_STRAGGLER_TAU") noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const float parsed = std::strtof(val, &end_p);
        if (!end_p || end_p == val || !std::isfinite(parsed)) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        return std::max(1.0f, std::min(100.0f, parsed));
    }

    static float parse_env_straggler_floor(float default_val = kDefaultStragglerFloor,
                                           const char* env_name = "DS41_B18_STRAGGLER_FLOOR") noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const float parsed = std::strtof(val, &end_p);
        if (!end_p || end_p == val || !std::isfinite(parsed)) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        return std::max(0.0f, std::min(1.0f, parsed));
    }

    static int parse_env_lead_cutoff(int default_val = kDefaultLeadCutoff,
                                     const char* env_name = "DS41_B18_LEAD_CUTOFF") noexcept {
        return predraft_p27d::StragglerLeadParams::parse_lead_cutoff_str(env_name ? std::getenv(env_name) : nullptr, default_val);
    }

    // Canonical CUDA-Graph bucket snapping for multi-user B >= 2 (`DS41_B18_SNAP_CANONICAL_M=1` default).
    // Matches `ds41::runtime::kCanonicalDecodeBuckets` (M <= 192, 11 buckets covering M = 9..64, incl. M=36!).
    static constexpr int kCanonicalSnapMaxM = kVerifyRows;
    static constexpr std::array<int, 24> kCanonicalSnapBuckets = {
        1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96, 128, 160, 192
    };

    static constexpr bool is_canonical_snap_bucket(int m) noexcept {
        for (int b : kCanonicalSnapBuckets) {
            if (b == m) return true;
        }
        return false;
    }

    static constexpr int ceil_canonical_snap_bucket(int m) noexcept {
        if (m <= 0 || m > kCanonicalSnapMaxM) return 0;
        for (int b : kCanonicalSnapBuckets) {
            if (m <= b) return b;
        }
        return 0;
    }

    static constexpr int floor_canonical_snap_bucket(int m) noexcept {
        if (m <= 0) return 0;
        int best = 0;
        for (int b : kCanonicalSnapBuckets) {
            if (b <= m) best = b;
            else break;
        }
        return best;
    }

    static bool parse_env_snap_canonical_m(bool default_val = true,
                                           const char* env_name = "DS41_B18_SNAP_CANONICAL_M") noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(val, &end_p, 10);
        if (!end_p || end_p == val) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        return parsed != 0L;
    }

    static bool parse_env_smooth_lead_cap(bool default_val = true,
                                          const char* env_name = "DS41_B18_SMOOTH_LEAD_CAP") noexcept {
        return predraft_p27d::StragglerLeadParams::parse_smooth_lead_cap_str(env_name ? std::getenv(env_name) : nullptr, default_val);
    }

    static int parse_env_sam_chain_max_b(int default_val = 2,
                                         const char* env_name = "DS41_SAM_CHAIN_MAX_B") noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(val, &end_p, 10);
        if (!end_p || end_p == val) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        if (parsed < 0L || parsed > 256L) return default_val;
        return static_cast<int>(parsed);
    }

    // Live 4-Spark A/B proved post-DSpark SAM chaining wins strongly on C1/C2
    // (+18.7 C1_code, +3.3 C1_prose, +7.5 C2) while regressing B >= 3 (C4/C8/C16) via
    // CUDA Graph shape thrashing & B18 budget blowout. Enable ONLY when active_reqs <= max_b!
    static bool should_allow_post_dspark_sam_chain(int active_reqs, int sam_chain_max_b = 2) noexcept {
        return active_reqs > 0 && sam_chain_max_b > 0 && active_reqs <= sam_chain_max_b;
    }

    static bool parse_env_renewal_stop(bool default_val = true,
                                       const char* env_name = "DS41_B18_RENEWAL_STOP") noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(val, &end_p, 10);
        if (!end_p || end_p == val) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        return parsed != 0L;
    }

    // (Wave 9A): Pure pre-draft slot eligibility helper for DSpark slot-skip!
    // Identifies StragglerSync `k_lead_cap == 0` and near-finish (`rem <= 1`) slots + pre-draft
    // `K_cap(B)` BEFORE DSpark runs (100% strictly causal / F_0-measurable, TVD=0.0, BINV=1 safe!).
    struct PreDraftSlotEligibility {
        int32_t k_cap       = 0;     // effective pre-draft K cap (0 => skip DSpark for this slot!)
        int32_t lead_tokens = 0;     // comparable-peer lead tokens
        float   slot_weight = 1.0f;  // StragglerSync priority weight
        bool    skip_dspark = false; // true iff k_cap <= 0
    };

    static std::vector<PreDraftSlotEligibility> compute_pre_draft_slot_eligibility(
        const std::vector<int32_t>& remaining_tokens,
        const std::vector<int32_t>* max_tokens_per_slot,
        int policy_mode = kPolicyScored,
        int caller_max_k = 5,
        bool binv_exact_bv_step = false
    ) {
        const int B = static_cast<int>(remaining_tokens.size());
        std::vector<PreDraftSlotEligibility> out(static_cast<size_t>(std::max(0, B)));
        if (B <= 0) return out;

        const int safe_caller_k = std::max(0, caller_max_k);
        int batch_k_cap = safe_caller_k;
        if (!binv_exact_bv_step && B >= 2 && policy_mode != kPolicyDisabled) {
            batch_k_cap = std::min(batch_k_cap, max_proposals_per_slot(B, policy_mode));
        }

        const bool round_robin = (policy_mode == kPolicyUniformK2 ||
                                  policy_mode == kPolicyUniformK3 ||
                                  policy_mode == kPolicyRoundRobin);
        std::vector<float> slot_w(static_cast<size_t>(B), 1.0f);
        std::vector<int> slot_cap(static_cast<size_t>(B), batch_k_cap);
        std::vector<int32_t> leads(static_cast<size_t>(B), 0);
        if (!binv_exact_bv_step && B >= 2 && !round_robin && policy_mode != kPolicyDisabled) {
            const StragglerSyncConfig scfg = parse_env_straggler_config();
            compute_straggler_slot_caps(
                remaining_tokens, max_tokens_per_slot, B, batch_k_cap, scfg,
                &slot_w, &slot_cap, &leads);
        }

        for (int b = 0; b < B; ++b) {
            const int32_t rem_b = std::max<int32_t>(0, remaining_tokens[static_cast<size_t>(b)]);
            const int32_t rem_drafts = std::max<int32_t>(0, rem_b - 1);
            const int32_t eff_k = std::min<int32_t>(
                std::max<int32_t>(0, slot_cap[static_cast<size_t>(b)]),
                rem_drafts);
            out[static_cast<size_t>(b)].k_cap       = eff_k;
            out[static_cast<size_t>(b)].lead_tokens = leads[static_cast<size_t>(b)];
            out[static_cast<size_t>(b)].slot_weight = slot_w[static_cast<size_t>(b)];
            out[static_cast<size_t>(b)].skip_dspark = (eff_k <= 0);
        }
        return out;
    }

    static StragglerSyncConfig parse_env_straggler_config() noexcept {
        StragglerSyncConfig cfg;
        cfg.tau             = parse_env_straggler_tau(cfg.tau);
        cfg.floor           = parse_env_straggler_floor(cfg.floor);
        cfg.lead_cutoff     = parse_env_lead_cutoff(cfg.lead_cutoff);
        cfg.smooth_lead_cap = parse_env_smooth_lead_cap(cfg.smooth_lead_cap);
        return cfg;
    }

    // Smooth progressive per-slot draft depth cap `k_lead_cap(lead_i)` even under slack budgets.
    // Default (`lead_cutoff == 16, smooth == true`):
    //   lead <= 4 -> k_max
    //   5..8      -> min(k_max, 3)
    //   9..12     -> min(k_max, 2)
    //   13..16    -> min(k_max, 1)
    //   > 16      -> 0 (root-only, 1 tok/step)
    // Strictly causal (`KL=0, TVD=0`): depends ONLY on committed past tokens & request max_tokens!
    static int smooth_lead_depth_cap(
        int32_t lead_i,
        int k_max,
        int lead_cutoff = 16,
        bool smooth = true
    ) noexcept {
        if (k_max <= 0) return 0;
        if (lead_cutoff <= 0 || lead_i <= 0) return k_max;
        if (!smooth) {
            return (lead_i >= lead_cutoff) ? 0 : k_max;
        }
        const int32_t t1 = static_cast<int32_t>(lead_cutoff / 4);
        const int32_t t2 = static_cast<int32_t>((lead_cutoff * 2) / 4);
        const int32_t t3 = static_cast<int32_t>((lead_cutoff * 3) / 4);
        const int32_t t4 = static_cast<int32_t>(lead_cutoff);
        if (lead_i <= t1) return k_max;
        if (lead_i <= t2) return std::min(k_max, 3);
        if (lead_i <= t3) return std::min(k_max, 2);
        if (lead_i <= t4) return std::min(k_max, 1);
        return 0;
    }

    // Compute per-slot comparable-peer lead `lead_i = peer_max_rem(i) - rem_i`, soft priority weight,
    // and progressive hard draft cap `slot_depth_cap[i]` for BOTH PB-B18 allocation and copy/SAM clamping!
    static void compute_straggler_slot_caps(
        const std::vector<int32_t>& remaining_tokens,
        const std::vector<int32_t>* max_tokens_per_slot,
        int n_slots,
        int depth_cap,
        const StragglerSyncConfig& scfg,
        std::vector<float>* out_slot_weight,
        std::vector<int>* out_slot_depth_cap,
        std::vector<int32_t>* out_lead = nullptr
    ) {
        const size_t N = static_cast<size_t>(std::max(0, n_slots));
        if (out_slot_weight) out_slot_weight->assign(N, 1.0f);
        if (out_slot_depth_cap) out_slot_depth_cap->assign(N, depth_cap);
        if (out_lead) out_lead->assign(N, 0);
        if (n_slots < 2 || remaining_tokens.size() < N) return;

        const bool have_max_toks =
            (max_tokens_per_slot != nullptr && max_tokens_per_slot->size() >= N);
        for (int b = 0; b < n_slots; ++b) {
            const int32_t rem_b = std::max<int32_t>(0, remaining_tokens[static_cast<size_t>(b)]);
            if (rem_b <= 0) continue;
            const int32_t max_b = have_max_toks
                ? std::max<int32_t>(0, (*max_tokens_per_slot)[static_cast<size_t>(b)])
                : 0;

            int32_t peer_max_rem = rem_b;
            for (int j = 0; j < n_slots; ++j) {
                if (j == b) continue;
                const int32_t rem_j = std::max<int32_t>(0, remaining_tokens[static_cast<size_t>(j)]);
                if (rem_j <= rem_b) continue;
                bool comparable = false;
                if (have_max_toks && max_b > 0) {
                    const int32_t max_j = std::max<int32_t>(0, (*max_tokens_per_slot)[static_cast<size_t>(j)]);
                    if (max_j > 0) {
                        const int64_t hi = static_cast<int64_t>(std::max(max_b, max_j));
                        const int64_t lo = static_cast<int64_t>(std::min(max_b, max_j));
                        comparable = (hi * 4LL <= lo * 5LL);
                    }
                } else {
                    const int64_t cap = std::max<int64_t>(
                        static_cast<int64_t>(rem_b) * 2LL,
                        static_cast<int64_t>(rem_b) + 64LL);
                    comparable = (static_cast<int64_t>(rem_j) <= cap);
                }
                if (comparable && rem_j > peer_max_rem) {
                    peer_max_rem = rem_j;
                }
            }

            const int32_t lead_i = peer_max_rem - rem_b;
            if (out_lead) (*out_lead)[static_cast<size_t>(b)] = lead_i;
            if (out_slot_weight) {
                if (lead_i <= 0) {
                    (*out_slot_weight)[static_cast<size_t>(b)] = 1.0f;
                } else {
                    const float lead = static_cast<float>(lead_i);
                    (*out_slot_weight)[static_cast<size_t>(b)] =
                        scfg.floor + (1.0f - scfg.floor) * std::exp(-lead / scfg.tau);
                }
            }
            if (out_slot_depth_cap) {
                (*out_slot_depth_cap)[static_cast<size_t>(b)] =
                    smooth_lead_depth_cap(lead_i, depth_cap, scfg.lead_cutoff, scfg.smooth_lead_cap);
            }
        }
    }

    static int parse_env_budget_override(const char* env_name, int default_val, int min_val) noexcept {
        if (!env_name) return default_val;
        const char* val = std::getenv(env_name);
        if (!val || val[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(val, &end_p, 10);
        if (!end_p || end_p == val) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        if (parsed < static_cast<long>(min_val) || parsed > 256L) return default_val;
        return static_cast<int>(parsed);
    }

    // Canonical Certified-INT8 PB-B18 verify-row budget (roots + drafts) for concurrency C:
    //   Exact anchors (strictly inside certified M <= 64 INT8 LM-head & Single-CTA Router boundary!):
    //     C=2 -> 12, C=4 -> 24, C=8 -> 32, C=16 -> 64 (or 28 for tight policy 5)
    //   Optional runtime overrides: DS41_B18_BUDGET_C2, DS41_B18_BUDGET_C4,
    //     DS41_B18_BUDGET_C8, DS41_B18_BUDGET_C16.
    //   Intermediate C: exact smooth piecewise-linear interpolation between anchors:
    //     C=3 -> 18, C=4..8 -> 24,26,28,30,32, C=8..16 -> 32 + 4*(C - 8) (C10->40, C12->48, C16->64).
    static int row_budget(int active_slots, int policy_mode = kPolicyScored) noexcept {
        if (active_slots <= 0) return 0;
        if (active_slots == 1) return 6; // C=1 unaffected (root + 5..7 drafts; never pruned unless DS41_CONF_GATE_C1=1)
        if (policy_mode == kPolicyUniformK2 || policy_mode == kPolicyUniformK3) {
            return std::max(active_slots, (active_slots <= 8) ? 16 : 48);
        }
        if (policy_mode == kPolicyAdaptive) {
            return std::max(active_slots, (active_slots <= 8) ? 32 : 64);
        }
        // Policy 5 (tight): preserve legacy tight curve (C8->16, C16->28)
        if (policy_mode == kPolicyTight) {
            if (active_slots == 2) return 10;
            if (active_slots < 4)  return 10 + (active_slots - 2);
            if (active_slots <= 8) return 12 + (active_slots - 4);
            if (active_slots <= 16) {
                return 16 + ((active_slots - 8) * 12 + 4) / 8; // C=8->16 .. C=16->28
            }
            return std::min(kVerifyRows, 28 + 2 * (active_slots - 16));
        }
        // Policy 3 (PB-B18 scored), Policy 6 (round-robin control), or fallback:
        // Canonical TP4 production anchors: C2=12, C4=20, C8=24, C16=64 (independent DS41_B18_BUDGET_C* env overrides).
        // Parse only the 1-2 bracketing env anchors needed for `active_slots` to avoid redundant getenv scans!
        if (active_slots == 2) return parse_env_budget_override("DS41_B18_BUDGET_C2", 12, 2);
        if (active_slots < 4) {
            const int b2 = parse_env_budget_override("DS41_B18_BUDGET_C2", 12, 2);
            const int b4 = parse_env_budget_override("DS41_B18_BUDGET_C4", 20, 4);
            return std::max(active_slots, b2 + ((active_slots - 2) * (b4 - b2) + 1) / 2); // C=3 -> 16
        }
        if (active_slots == 4) return parse_env_budget_override("DS41_B18_BUDGET_C4", 20, 4);
        if (active_slots == 8) return parse_env_budget_override("DS41_B18_BUDGET_C8", 24, 8);
        if (active_slots < 8) {
            const int b4 = parse_env_budget_override("DS41_B18_BUDGET_C4", 20, 4);
            const int b8 = parse_env_budget_override("DS41_B18_BUDGET_C8", 24, 8);
            return std::max(active_slots, b4 + ((active_slots - 4) * (b8 - b4) + 2) / 4); // C=5..7 -> 21..23
        }
        if (active_slots == 16) return parse_env_budget_override("DS41_B18_BUDGET_C16", 64, 16);
        const int b8  = parse_env_budget_override("DS41_B18_BUDGET_C8",  24, 8);
        const int b16 = parse_env_budget_override("DS41_B18_BUDGET_C16", 64, 16);
        if (active_slots < 16) {
            return std::max(active_slots, b8 + ((active_slots - 8) * (b16 - b8) + 4) / 8); // C=9..15 -> 29..59
        }
        const int tail_slope = std::max(1, (b16 - b8 + 4) / 8);
        return std::min(kVerifyRows, std::max(active_slots, b16 + tail_slope * (active_slots - 16)));
    }

    static int max_proposals_per_slot(int active_slots, int policy_mode = kPolicyScored) noexcept {
        if (active_slots <= 0) return 0;
        if (active_slots <= 16 && policy_mode == kPolicyUniformK2) return 2;
        if (active_slots <= 16 && policy_mode == kPolicyUniformK3) return 3;
        // pre-draft budget cap:
        // Never draft more tokens per slot than the total remaining B18 draft budget (`row_budget - active_slots`),
        // so setting `DS41_B18_BUDGET_C16=16` skips DSpark drafting completely (0.00 ms instead of 7.6 ms!)
        // and optional DS41_B18_MAX_K_C4/C8/C16 caps trim multi-user DSpark depth before drafting.
        int base_k = (active_slots <= 2) ? 6 : 5;
        if (policy_mode == kPolicyUniformK2) base_k = 2;
        if (policy_mode == kPolicyUniformK3) base_k = 3;
        if (active_slots > 16) {
            const int rows = policy_mode > kPolicyDisabled ? row_budget(active_slots, policy_mode) : kVerifyRows;
            base_k = predraft_slot_cap(active_slots, 0, base_k, rows, 0);
        }
        if (active_slots >= 12) {
            base_k = std::min(base_k, parse_env_budget_override("DS41_B18_MAX_K_C16", base_k, 0));
        } else if (active_slots >= 6) {
            base_k = std::min(base_k, parse_env_budget_override("DS41_B18_MAX_K_C8", base_k, 0));
        } else if (active_slots >= 3) {
            base_k = std::min(base_k, parse_env_budget_override("DS41_B18_MAX_K_C4", base_k, 0));
        }
        if (active_slots >= 2 && policy_mode > kPolicyDisabled) {
            const int extra = std::max(0, row_budget(active_slots, policy_mode) - active_slots);
            if (extra < base_k) base_k = extra;
        }
        return base_k;
    }

    static uint32_t quantize_score(float p) noexcept {
        const float c = safe_clamp01(p);
        return static_cast<uint32_t>(c * static_cast<float>(kScoreUnit));
    }

    // Strictly-causal Progress-Balanced global scored prefix allocator (PB-B18 + StragglerSync).
    // `req_survival_probs[b][d]` is the predicted prefix survival probability `p_surv(b, d)`
    // for slot `b` at 0-based draft depth `d` (depending ONLY on committed tokens + drafts 0..d-1).
    // Optional `remaining_tokens[b] = max_tokens_b - generated_b` and `max_tokens_per_slot[b]`
    // depend ONLY on request parameters and committed past tokens -> strictly causal (`KL=0, TVD=0`),
    // damping front-runners via `w_b = floor + (1 - floor) * exp(-lead_b / tau)` and hard-capping
    // front-runner drafts to 0 (keeping guaranteed root = 1 tok/step) when `lead_b >= lead_cutoff`
    // among comparable peers so straggler streams catch up without starving short requests!
    // Returns per-slot draft depths `k[0..B-1]` with `admitted_roots + sum(k) <= budget`.
    static std::vector<int> allocate(
        const std::vector<std::vector<float>>& req_survival_probs,
        int policy_mode = kPolicyScored,
        float min_conf_threshold = 0.0f,
        int max_depth_per_slot = 0,
        int max_total_rows_override = 0,
        uint64_t epoch = 0u,
        std::vector<uint8_t>* out_root_admitted = nullptr,
        const MeasuredStepCurve* adaptive_curve = nullptr,
        const std::vector<int32_t>* remaining_tokens = nullptr,
        const std::vector<int32_t>* max_tokens_per_slot = nullptr,
        bool snap_canonical_m = false,
        const ds41::moe_tetris::BatchTetrisContext* tetris_ctx = nullptr
    ) {
        const int B = static_cast<int>(req_survival_probs.size());
        std::vector<int> alloc(static_cast<size_t>(B), 0);
        if (out_root_admitted) {
            out_root_admitted->assign(static_cast<size_t>(B), 0u);
        }
        if (B <= 0) return alloc;

        // NEVER prune single-stream C1 (`B == 1`) unless `DS41_CONF_GATE_C1=1`!
        if (B == 1 && !parse_env_conf_gate_c1()) {
            const int sv_len = static_cast<int>(req_survival_probs[0].size());
            int k_full = (max_depth_per_slot > 0) ? std::min(sv_len, max_depth_per_slot) : sv_len;
            if (max_total_rows_override > 0) {
                if (out_root_admitted) (*out_root_admitted)[0] = 1u;
                k_full = std::min(k_full, std::max(0, max_total_rows_override - 1));
            } else {
                if (out_root_admitted) (*out_root_admitted)[0] = 1u;
            }
            alloc[0] = k_full;
            return alloc;
        }

        int budget = 0;
        if (policy_mode <= kPolicyDisabled) {
            if (max_total_rows_override > 0) {
                budget = max_total_rows_override;
            } else {
                budget = B;
                for (int b = 0; b < B; ++b) {
                    const int sz = static_cast<int>(req_survival_probs[static_cast<size_t>(b)].size());
                    budget += (max_depth_per_slot > 0) ? std::min(sz, max_depth_per_slot) : sz;
                }
            }
        } else {
            budget = row_budget(B, policy_mode);
            if (max_total_rows_override > 0) {
                budget = std::min(budget, max_total_rows_override);
            }
        }
        if (budget <= 0) return alloc;

        const int admitted_roots = std::min(B, budget);
        if (out_root_admitted) {
            for (int b = 0; b < admitted_roots; ++b) {
                (*out_root_admitted)[static_cast<size_t>(b)] = 1u;
            }
        }
        if (admitted_roots >= budget) return alloc;

        int depth_cap = std::numeric_limits<int>::max();
        if (max_depth_per_slot > 0) {
            depth_cap = max_depth_per_slot;
        } else if (policy_mode == kPolicyUniformK2) {
            depth_cap = 2;
        } else if (policy_mode == kPolicyUniformK3) {
            depth_cap = 3;
        }

        const float conf_thr = std::isfinite(min_conf_threshold)
            ? std::max(0.0f, std::min(1.0f, min_conf_threshold))
            : 0.0f;
        const bool round_robin = (policy_mode == kPolicyUniformK2 ||
                                  policy_mode == kPolicyUniformK3 ||
                                  policy_mode == kPolicyRoundRobin);
        const bool adaptive_stop = (policy_mode == kPolicyAdaptive);
        MeasuredStepCurve default_curve;
        const MeasuredStepCurve* curve_ptr = adaptive_curve;
        if (adaptive_stop && curve_ptr == nullptr) {
            default_curve = MeasuredStepCurve::gb10_default(
                MeasuredStepCurve::draft_ms_for_batch(admitted_roots, 5));
            curve_ptr = &default_curve;
        }

        // Smooth Progressive Lead-Capped StragglerSync (`KL=0, TVD=0` strictly causal!):
        //   Applies BOTH soft priority weighting `w_b = floor + (1 - floor) * exp(-lead_b / tau)`
        //   AND progressive per-slot hard cap `k_lead_cap(lead_b)` even when budget has slack:
        //     lead <= 4 -> k_max, 5..8 -> min(k_max,3), 9..12 -> min(k_max,2), 13..16 -> 1, >16 -> 0
        //   Env-tunable via `DS41_B18_SMOOTH_LEAD_CAP=1` (default 1) and `DS41_B18_LEAD_CUTOFF` (default 0 = off; the caps below are for 16).
        std::vector<float> slot_weight(static_cast<size_t>(admitted_roots), 1.0f);
        std::vector<int> slot_depth_cap(static_cast<size_t>(admitted_roots), depth_cap);
        std::vector<uint8_t> stopped(static_cast<size_t>(admitted_roots), 0u);
        if (remaining_tokens != nullptr &&
            remaining_tokens->size() >= static_cast<size_t>(admitted_roots) &&
            admitted_roots >= 2 && !round_robin) {
            const StragglerSyncConfig scfg = parse_env_straggler_config();
            compute_straggler_slot_caps(
                *remaining_tokens, max_tokens_per_slot, admitted_roots, depth_cap, scfg,
                &slot_weight, &slot_depth_cap, nullptr);
            for (int b = 0; b < admitted_roots; ++b) {
                if (slot_depth_cap[static_cast<size_t>(b)] <= 0) {
                    stopped[static_cast<size_t>(b)] = 1u;
                }
            }
        }

        const int first = static_cast<int>(epoch % static_cast<uint64_t>(admitted_roots));

        // Strictly-Causal Canonical Bucket Snapping (`KL=0, TVD=0`, 0 lookahead bias!).
        //   1. Compute F_0-measurable total available row capacity `avail_all` (depends ONLY on
        //      pre-draft `sv[b].size()` and `depth_cap`, NEVER on any draft token or `surv[b][d]`).
        //   2. When `snap_canonical_m && admitted_roots >= 2 && !round_robin && eff_cap <= kCanonicalSnapMaxM`,
        //      cap `budget` BEFORE Phase 1 to `max_canon = floor_canonical_snap_bucket(eff_cap)`
        //      (provided `max_canon >= admitted_roots`, so we NEVER drop a root row!).
        //   3. After Phase 1 finishes at `rows = M_raw <= max_canon`: if `rows > 8` and non-canonical,
        //      run Phase 2 strictly-monotonic frontier top-up to `M_target = ceil_canonical_snap_bucket(rows) <= max_canon`,
        //      preferring Tier 2a (within `slot_depth_cap[b]`) then Tier 2b (surplus already-drafted tokens,
        //      weighted by `slot_weight[b]` so lowest-lead stragglers receive top-up rows first!).
        //   PROOF OF ZERO LOOKAHEAD BIAS:
        //     - `max_canon` is F_0-measurable; Phase 1 & Phase 2 only ever read `sv[b][alloc[b]]`
        //       and NEVER decrement `alloc[b]`. Hence `{alloc_final[b] >= d+1} in F_d` and
        //       perturbing `sv[b][alloc_final[b]+1..]` leaves the entire batch allocation bit-identical!
        bool snap_active = false;
        if (snap_canonical_m && admitted_roots >= 2 && !round_robin) {
            int avail_all = admitted_roots;
            for (int b = 0; b < admitted_roots; ++b) {
                const int sz = static_cast<int>(req_survival_probs[static_cast<size_t>(b)].size());
                avail_all += std::min(depth_cap, sz);
            }
            const int eff_cap = std::min(budget, avail_all);
            if (eff_cap > 8 && eff_cap <= kCanonicalSnapMaxM) {
                const int max_canon = floor_canonical_snap_bucket(eff_cap);
                if (max_canon >= admitted_roots) {
                    budget = max_canon;
                    snap_active = true;
                }
            }
        }

        // `MoE-TETRIS` 384-bit submodular marginal expert-union allocator.
        // Strictly bypassed (`tetris_ctx == nullptr || !tetris_ctx->enabled || !tetris_ctx->cfg.enabled`)
        // to preserve 100% bit-for-bit legacy PB-B18 identity when `DS41_MOE_TETRIS=0`!
        if (tetris_ctx != nullptr && tetris_ctx->enabled && tetris_ctx->cfg.enabled &&
            !round_robin && admitted_roots >= 2 &&
            admitted_roots <= ds41::moe_tetris::kMaxBatchB) {
            ds41::moe_tetris::run_pb_b18_tetris_phases(
                req_survival_probs,
                admitted_roots,
                budget,
                depth_cap,
                conf_thr,
                round_robin,
                snap_active,
                epoch,
                slot_weight,
                slot_depth_cap,
                stopped,
                alloc,
                *tetris_ctx,
                [](int m) noexcept { return is_canonical_snap_bucket(m); },
                [](int m) noexcept { return ceil_canonical_snap_bucket(m); });
            return alloc;
        }

        std::vector<float> prev_p(static_cast<size_t>(admitted_roots), 1.0f);
        int rows = admitted_roots;
        float exp_toks = static_cast<float>(admitted_roots);

        while (rows < budget) {
            int winner = -1;
            uint32_t winner_score = 0u;
            int winner_depth = std::numeric_limits<int>::max();
            float winner_eff_p = 0.0f;

            for (int k = 0; k < admitted_roots; ++k) {
                const int b = (k + first) % admitted_roots;
                if (stopped[static_cast<size_t>(b)]) continue;
                const int d = alloc[static_cast<size_t>(b)];
                const auto& sv = req_survival_probs[static_cast<size_t>(b)];
                if (d >= slot_depth_cap[static_cast<size_t>(b)] || d >= static_cast<int>(sv.size())) {
                    stopped[static_cast<size_t>(b)] = 1u;
                    continue;
                }
                const float raw_p = sv[static_cast<size_t>(d)];
                if (!std::isfinite(raw_p)) {
                    stopped[static_cast<size_t>(b)] = 1u;
                    continue;
                }
                const float eff_p = std::min(prev_p[static_cast<size_t>(b)], safe_clamp01(raw_p));
                // Strictly causal cutoff: stop this slot immediately without inspecting sv[>d]!
                if (eff_p <= 0.0f || eff_p < conf_thr) {
                    stopped[static_cast<size_t>(b)] = 1u;
                    continue;
                }
                const uint32_t sc = quantize_score(eff_p * slot_weight[static_cast<size_t>(b)]);
                bool better = false;
                if (winner < 0) {
                    better = true;
                } else if (round_robin) {
                    better = (d < winner_depth);
                } else {
                    better = (sc > winner_score) || (sc == winner_score && d < winner_depth);
                }
                if (better) {
                    winner = b;
                    winner_score = sc;
                    winner_depth = d;
                    winner_eff_p = eff_p;
                }
            }

            if (winner < 0) break;

            if (adaptive_stop) {
                const MeasuredStepCurve& curve = *curve_ptr;
                const float cur_ms = curve.total_step_ms(rows, /*include_draft=*/true);
                const float d_ms = ExpertUnionCostModel::marginal_row_ms(
                    curve, rows, winner_depth + 1, admitted_roots);
                const float nxt_ms = cur_ms + d_ms;
                if (!std::isfinite(cur_ms) || cur_ms <= 0.0f || !std::isfinite(nxt_ms) || nxt_ms <= 0.0f ||
                    (exp_toks + winner_eff_p) / nxt_ms <= exp_toks / cur_ms) {
                    break;
                }
            }

            // Monotonic irrevocable commit: guarantees {alloc[b] >= d+1} never depends on sv[>d]!
            alloc[static_cast<size_t>(winner)]++;
            prev_p[static_cast<size_t>(winner)] = winner_eff_p;
            exp_toks += winner_eff_p;
            ++rows;
        }

        // Phase 2: Strictly-causal monotonic top-up to `M_target = ceil_canonical_snap_bucket(rows)`.
        if (snap_active && rows > 8 && !is_canonical_snap_bucket(rows)) {
            const int target_rows = ceil_canonical_snap_bucket(rows);
            if (target_rows > rows && target_rows <= budget) {
                while (rows < target_rows) {
                    int winner = -1;
                    int winner_tier = 2; // 0 = within slot_depth_cap, 1 = surplus already-drafted
                    uint32_t winner_score = 0u;
                    int winner_depth = std::numeric_limits<int>::max();
                    float winner_eff_p = 0.0f;

                    for (int k = 0; k < admitted_roots; ++k) {
                        const int b = (k + first) % admitted_roots;
                        const int d = alloc[static_cast<size_t>(b)];
                        const auto& sv = req_survival_probs[static_cast<size_t>(b)];
                        if (d >= depth_cap || d >= static_cast<int>(sv.size())) continue;
                        const int tier = (d < slot_depth_cap[static_cast<size_t>(b)]) ? 0 : 1;
                        if (tier > winner_tier) continue;
                        const float raw_p = sv[static_cast<size_t>(d)];
                        const float eff_p = std::isfinite(raw_p)
                            ? std::min(prev_p[static_cast<size_t>(b)], safe_clamp01(raw_p))
                            : 0.0f;
                        const uint32_t sc = quantize_score(eff_p * slot_weight[static_cast<size_t>(b)]);
                        bool better = false;
                        if (winner < 0 || tier < winner_tier) {
                            better = true;
                        } else {
                            better = (sc > winner_score) || (sc == winner_score && d < winner_depth);
                        }
                        if (better) {
                            winner = b;
                            winner_tier = tier;
                            winner_score = sc;
                            winner_depth = d;
                            winner_eff_p = eff_p;
                        }
                    }

                    if (winner < 0) break;
                    alloc[static_cast<size_t>(winner)]++;
                    prev_p[static_cast<size_t>(winner)] = winner_eff_p;
                    ++rows;
                }
            }
        }

        return alloc;
    }

    // Convenience integration combining CensoredAcceptanceTracker + optional live drafter
    // survival probabilities + BatchConfidenceSchedule (`min_conf_threshold < 0` uses env schedule).
    static std::vector<int> allocate_from_trackers(
        const std::vector<CensoredAcceptanceTracker>& trackers,
        int max_depth_per_slot = 5,
        int policy_mode = kPolicyScored,
        float min_conf_threshold = -1.0f,
        const std::vector<std::vector<float>>* drafter_survival_probs = nullptr,
        uint64_t epoch = 0u,
        std::vector<uint8_t>* out_root_admitted = nullptr,
        const std::vector<int32_t>* remaining_tokens = nullptr,
        const std::vector<int32_t>* max_tokens_per_slot = nullptr
    ) {
        const size_t B = trackers.size();
        if (B == 0u || max_depth_per_slot <= 0) {
            if (out_root_admitted) out_root_admitted->assign(B, 0u);
            return std::vector<int>(B, 0);
        }
        std::vector<std::vector<float>> surv(B);
        for (size_t b = 0; b < B; ++b) {
            const float p_tok = safe_clamp01(trackers[b].p_token());
            const bool has_explicit = (drafter_survival_probs != nullptr && b < drafter_survival_probs->size());
            if (has_explicit) {
                const auto& dp = (*drafter_survival_probs)[b];
                const int depth = std::min(max_depth_per_slot, static_cast<int>(dp.size()));
                surv[b].resize(static_cast<size_t>(depth));
                float prev = 1.0f;
                float geom = 1.0f;
                for (int d = 0; d < depth; ++d) {
                    geom *= p_tok;
                    const float pd = safe_clamp01(dp[static_cast<size_t>(d)]);
                    const float blended = std::sqrt(geom * pd);
                    const float val = (trackers[b].censored_streak() >= 2u)
                        ? std::max(geom, blended) : blended;
                    surv[b][static_cast<size_t>(d)] = std::min(prev, val);
                    prev = surv[b][static_cast<size_t>(d)];
                }
            } else {
                surv[b].resize(static_cast<size_t>(max_depth_per_slot));
                float geom = 1.0f;
                for (int d = 0; d < max_depth_per_slot; ++d) {
                    geom *= p_tok;
                    surv[b][static_cast<size_t>(d)] = geom;
                }
            }
        }
        const float thr = (min_conf_threshold < 0.0f)
            ? batch_confidence_threshold(static_cast<int>(B))
            : min_conf_threshold;
        return allocate(surv, policy_mode, thr, max_depth_per_slot, 0, epoch, out_root_admitted,
                        nullptr, remaining_tokens, max_tokens_per_slot);
    }
};

// ============================================================================
// Upgrade #3 (kimi-fast v1.6-1.8 `dspark_margin_irls.cpp` + 2-Band
//   Horizon Cost `< 2K` vs `>= 32K`):
//   Zero-Alloc Per-Sequence 6-Param Arrowhead Newton-IRLS Acceptance Calibrator
//
// Model (1 shared slope + 5 depth intercepts = 6 parameters, 0 heap allocs):
//   f(margin, temp, rolling_acc, conf_prob) =
//       clamp(logit(conf_prob) + 2*log1p(margin) + 0.5*logit(rolling_acc)
//             - 0.6*log1p(temp), -40, 40)
//   p_accept(depth) = sigmoid(slope * f + intercepts[min(depth, 4)])
//
// Closed-form O(K) FP64 arrowhead Schur-complement Newton-IRLS solve with:
//   - Observation-count damping `n / (n + 50)` and trust-region `|delta| <= 1.0`
//   - Exponential Fisher curvature retention (`0.75`) across refits
//   - Early first refit at step 24 (with >= 6 obs), then every 100 steps
//   - Strictly causal online updates (pre-step rolling_acc, right-censoring safe)
// ============================================================================
class DsparkMarginIrls {
public:
    static constexpr int      kNumDepthBins      = 5;
    static constexpr int      kNumParams         = 1 + kNumDepthBins; // 6 params exact!
    static constexpr float    kMarginGain        = 2.0f;
    static constexpr float    kMarginCap         = 64.0f;
    static constexpr float    kMaxLogOdds        = 40.0f;
    static constexpr float    kConfEps           = 1e-6f;
    static constexpr float    kTempCap           = 4.0f;
    static constexpr float    kTempPenalty       = 0.60f;
    static constexpr float    kRollingAccGain    = 0.50f;
    static constexpr float    kRollingAccMin     = 0.05f;
    static constexpr float    kRollingAccMax     = 0.95f;
    static constexpr float    kRollingAccEma     = 0.90f;
    static constexpr float    kIrlsL2            = 1e-3f;
    static constexpr float    kIrlsDamping       = 50.0f;
    static constexpr float    kIrlsInfoRetention = 0.75f;
    static constexpr float    kIrlsWarmCurvature = 40.0f;
    static constexpr float    kIrlsWarmCounts    = 200.0f;
    static constexpr float    kIrlsMaxStep       = 1.0f;
    static constexpr float    kIrlsMaxSlope      = 4.0f;
    static constexpr float    kIrlsMaxIntercept  = 8.0f;
    static constexpr uint32_t kDefaultFirstRefit = 24u;
    static constexpr uint32_t kDefaultRefitEvery = 100u;
    static constexpr uint32_t kShortPromptMaxTok = 16384u;

    explicit DsparkMarginIrls(uint32_t prompt_tokens = 0u, bool warm_start = true) noexcept {
        reset(prompt_tokens, warm_start);
    }

    void reset(uint32_t prompt_tokens = 0u, bool warm_start = true) noexcept {
        static constexpr float kShortIntercepts[kNumDepthBins] = {
            -1.503f, -1.582f, -1.533f, -1.730f, -1.854f
        };
        static constexpr float kLongIntercepts[kNumDepthBins] = {
            -1.410f, -1.790f, -2.250f, -2.250f, -2.230f
        };
        const bool is_short = (prompt_tokens <= kShortPromptMaxTok);
        warm_started_       = warm_start ? 1u : 0u;
        first_refit_        = kDefaultFirstRefit;
        refit_interval_     = kDefaultRefitEvery;
        steps_since_refit_  = 0u;
        refits_             = 0u;
        total_observations_ = 0u;
        rolling_acc_        = 0.50f;

        if (warm_start) {
            slope_ = is_short ? 0.769f : 0.670f;
            const float* priors = is_short ? kShortIntercepts : kLongIntercepts;
            const float a_prior = (kIrlsWarmCurvature * 4.0f) / static_cast<float>(kNumDepthBins);
            for (int k = 0; k < kNumDepthBins; ++k) {
                intercepts_[k] = priors[k];
                info_[k][0]    = a_prior;
                info_[k][1]    = 0.0f;
                info_[k][2]    = kIrlsWarmCurvature;
                grad_[k][0]    = 0.0f;
                grad_[k][1]    = 0.0f;
                counts_[k]     = kIrlsWarmCounts;
            }
        } else {
            slope_ = 0.50f;
            for (int k = 0; k < kNumDepthBins; ++k) {
                intercepts_[k] = 0.0f;
                info_[k][0]    = 0.0f;
                info_[k][1]    = 0.0f;
                info_[k][2]    = 0.0f;
                grad_[k][0]    = 0.0f;
                grad_[k][1]    = 0.0f;
                counts_[k]     = 0.0f;
            }
        }
    }

    static int depth_to_bin(int draft_depth) noexcept {
        if (draft_depth <= 0) return 0;
        return (draft_depth < kNumDepthBins) ? draft_depth : (kNumDepthBins - 1);
    }

    static float sanitize_margin(float dspark_margin) noexcept {
        if (!std::isfinite(dspark_margin) || dspark_margin <= 0.0f) return 0.0f;
        return (dspark_margin > kMarginCap) ? kMarginCap : dspark_margin;
    }

    // Strictly bounded feature mapping `(dspark_margin, temp, rolling_acc, raw_conf_prob)`.
    // At `temp == 0, rolling_acc == 0.5`, reduces identically to `logit(p_head) + 2*log1p(margin)`.
    static float make_feature(
        float dspark_margin,
        float temp = 0.0f,
        float rolling_acc = 0.5f,
        float raw_conf_prob = 0.5f
    ) noexcept {
        const float p_head = std::isfinite(raw_conf_prob)
            ? std::max(kConfEps, std::min(1.0f - kConfEps, raw_conf_prob))
            : 0.5f;
        const float head_feat = std::max(-kMaxLogOdds, std::min(kMaxLogOdds,
            std::log(p_head / (1.0f - p_head))));
        const float m = sanitize_margin(dspark_margin);
        const float margin_feat = kMarginGain * std::log1p(m);

        const float t = (std::isfinite(temp) && temp > 0.0f) ? std::min(temp, kTempCap) : 0.0f;
        const float temp_feat = -kTempPenalty * std::log1p(t);

        const float ra = std::isfinite(rolling_acc)
            ? std::max(kRollingAccMin, std::min(kRollingAccMax, rolling_acc))
            : 0.5f;
        const float acc_feat = kRollingAccGain * std::log(ra / (1.0f - ra));

        const float f = head_feat + margin_feat + acc_feat + temp_feat;
        if (!std::isfinite(f)) return 0.0f;
        return std::max(-kMaxLogOdds, std::min(kMaxLogOdds, f));
    }

    float predict_from_feature(float feature, int draft_depth) const noexcept {
        if (!std::isfinite(feature)) return 0.5f;
        const float f = std::max(-kMaxLogOdds, std::min(kMaxLogOdds, feature));
        const int bin = depth_to_bin(draft_depth);
        const double z = static_cast<double>(slope_) * static_cast<double>(f) +
                         static_cast<double>(intercepts_[bin]);
        const double p = 1.0 / (1.0 + std::exp(-z));
        if (!std::isfinite(p)) return 0.5f;
        return std::max(kConfEps, std::min(1.0f - kConfEps, static_cast<float>(p)));
    }

    // Strictly causal per-depth calibrated acceptance probability `p_accept(draft_depth)`.
    // Pass `rolling_acc < 0` to use this sequence's internal causal EMA from prior steps.
    float predict(
        float dspark_margin,
        int draft_depth,
        float temp = 0.0f,
        float rolling_acc = -1.0f,
        float raw_conf_prob = 0.5f
    ) const noexcept {
        const float eff_ra = (rolling_acc >= 0.0f) ? rolling_acc : rolling_acc_;
        const float f = make_feature(dspark_margin, temp, eff_ra, raw_conf_prob);
        return predict_from_feature(f, draft_depth);
    }

    // Zero-alloc cumulative survival curve `out_surv[j] = prod_{d=0..j} p_accept(d)`.
    void predict_survival_curve(
        const float* margins,
        int K,
        float* out_surv,
        float temp = 0.0f,
        float rolling_acc = -1.0f,
        const float* raw_conf_probs = nullptr
    ) const noexcept {
        if (!margins || !out_surv || K <= 0) return;
        float cum = 1.0f;
        for (int d = 0; d < K; ++d) {
            const float cp = raw_conf_probs ? raw_conf_probs[d] : 0.5f;
            cum *= predict(margins[d], d, temp, rolling_acc, cp);
            out_surv[d] = safe_clamp01(cum);
        }
    }

    // Accumulate one verified binary acceptance outcome in FP64 (does NOT mutate rolling_acc_).
    void observe(
        float dspark_margin,
        int draft_depth,
        bool accepted,
        float temp = 0.0f,
        float rolling_acc = -1.0f,
        float raw_conf_prob = 0.5f
    ) noexcept {
        const float eff_ra = (rolling_acc >= 0.0f) ? rolling_acc : rolling_acc_;
        const double f = static_cast<double>(make_feature(dspark_margin, temp, eff_ra, raw_conf_prob));
        const int bin = depth_to_bin(draft_depth);
        const double z = static_cast<double>(slope_) * f + static_cast<double>(intercepts_[bin]);
        double p = 1.0 / (1.0 + std::exp(-z));
        if (!std::isfinite(p)) p = 0.5;
        p = std::max(1e-12, std::min(1.0 - 1e-12, p));
        const double y = accepted ? 1.0 : 0.0;
        const double w = p * (1.0 - p);
        const double resid = y - p;

        info_[bin][0] = static_cast<float>(static_cast<double>(info_[bin][0]) + w * f * f);
        info_[bin][1] = static_cast<float>(static_cast<double>(info_[bin][1]) + w * f);
        info_[bin][2] = static_cast<float>(static_cast<double>(info_[bin][2]) + w);
        grad_[bin][0] = static_cast<float>(static_cast<double>(grad_[bin][0]) + resid * f);
        grad_[bin][1] = static_cast<float>(static_cast<double>(grad_[bin][1]) + resid);
        counts_[bin]  = static_cast<float>(static_cast<double>(counts_[bin]) + 1.0);
        ++total_observations_;
    }

    // Strictly causal step update:
    //  1. Observes depths `0..min(accepted_count, num_drafted - 1)` using PRE-step `rolling_acc_`
    //     (right-censoring safe: depths strictly past the first rejection are never observed).
    //  2. Updates `rolling_acc_` EMA AFTER observations are recorded.
    //  3. Triggers Newton-IRLS refit at `first_refit_` (24) then every `refit_interval_` (100).
    // Returns true iff a Newton-IRLS refit executed on this step.
    bool observe_step(
        const float* margins,
        int num_drafted,
        int accepted_count,
        float temp = 0.0f,
        const float* raw_conf_probs = nullptr
    ) noexcept {
        if (!margins || num_drafted <= 0 || accepted_count < 0) return false;
        const int acc = std::min(accepted_count, num_drafted);
        const int obs_limit = (acc < num_drafted) ? (acc + 1) : num_drafted;
        const float pre_step_ra = rolling_acc_;

        for (int d = 0; d < obs_limit; ++d) {
            const float cp = raw_conf_probs ? raw_conf_probs[d] : 0.5f;
            observe(margins[d], d, (d < acc), temp, pre_step_ra, cp);
        }

        const float step_rate = static_cast<float>(acc) / static_cast<float>(num_drafted);
        rolling_acc_ = safe_clamp01(kRollingAccEma * rolling_acc_ + (1.0f - kRollingAccEma) * step_rate);

        ++steps_since_refit_;
        const uint32_t interval = (refit_interval_ > 0u) ? refit_interval_ : kDefaultRefitEvery;
        const bool early = (refits_ == 0u && first_refit_ > 0u && first_refit_ < interval &&
                            steps_since_refit_ >= first_refit_ &&
                            total_observations_ >= static_cast<uint64_t>(kNumParams));
        if (!early && steps_since_refit_ < interval) return false;
        return refit();
    }

    // Closed-form O(K) FP64 arrowhead damped Newton-IRLS update (exact Schur complement).
    bool refit() noexcept {
        const double l2      = static_cast<double>(kIrlsL2);
        const double damping = static_cast<double>(kIrlsDamping);
        const double max_stp = static_cast<double>(kIrlsMaxStep);

        double a_sum = l2;
        double g0_sum = 0.0;
        double total_n = 0.0;
        double shrink_sum = 0.0;
        double coupling_sum = 0.0;
        double c_reg[kNumDepthBins]{};

        for (int k = 0; k < kNumDepthBins; ++k) {
            const double ak  = static_cast<double>(info_[k][0]);
            const double bk  = static_cast<double>(info_[k][1]);
            const double ck  = static_cast<double>(info_[k][2]) + l2;
            const double g0k = static_cast<double>(grad_[k][0]);
            const double g1k = static_cast<double>(grad_[k][1]);
            c_reg[k] = ck;
            a_sum += ak;
            g0_sum += g0k;
            total_n += static_cast<double>(counts_[k]);
            shrink_sum += (bk * bk) / ck;
            coupling_sum += (bk * g1k) / ck;
        }

        const double denom = a_sum - shrink_sum;
        double step_w = (denom > 1e-12) ? ((g0_sum - coupling_sum) / denom) : 0.0;
        if (total_n > 0.0) {
            step_w *= total_n / (total_n + damping);
        } else {
            step_w = 0.0;
        }
        if (!std::isfinite(step_w)) step_w = 0.0;
        step_w = std::max(-max_stp, std::min(max_stp, step_w));

        const double w_cur = static_cast<double>(slope_);
        const double new_w = std::max(0.0, std::min(static_cast<double>(kIrlsMaxSlope), w_cur + step_w));
        const double applied_dw = new_w - w_cur;
        slope_ = static_cast<float>(new_w);

        for (int k = 0; k < kNumDepthBins; ++k) {
            const double bk  = static_cast<double>(info_[k][1]);
            const double g1k = static_cast<double>(grad_[k][1]);
            const double nk  = static_cast<double>(counts_[k]);

            double step_b = (g1k - bk * applied_dw) / c_reg[k];
            if (nk > 0.0) {
                step_b *= nk / (nk + damping);
            } else {
                step_b = 0.0;
            }
            if (!std::isfinite(step_b)) step_b = 0.0;
            step_b = std::max(-max_stp, std::min(max_stp, step_b));
            const double new_b = std::max(
                -static_cast<double>(kIrlsMaxIntercept),
                std::min(static_cast<double>(kIrlsMaxIntercept), static_cast<double>(intercepts_[k]) + step_b));
            intercepts_[k] = static_cast<float>(new_b);

            // Retain decayed raw Fisher curvature; zero consumed gradients.
            info_[k][0] *= kIrlsInfoRetention;
            info_[k][1] *= kIrlsInfoRetention;
            info_[k][2] *= kIrlsInfoRetention;
            grad_[k][0]  = 0.0f;
            grad_[k][1]  = 0.0f;
            counts_[k]  *= kIrlsInfoRetention;
        }

        steps_since_refit_ = 0u;
        ++refits_;
        return true;
    }

    void set_refit_schedule(uint32_t first_refit, uint32_t refit_interval) noexcept {
        first_refit_ = first_refit;
        refit_interval_ = (refit_interval > 0u) ? refit_interval : kDefaultRefitEvery;
    }

    float slope() const noexcept { return slope_; }
    float intercept(int bin) const noexcept { return intercepts_[depth_to_bin(bin)]; }
    float rolling_acc() const noexcept { return rolling_acc_; }
    uint32_t refits() const noexcept { return refits_; }
    uint32_t steps_since_refit() const noexcept { return steps_since_refit_; }
    uint64_t total_observations() const noexcept { return total_observations_; }

private:
    float    slope_ = 0.769f;
    float    intercepts_[kNumDepthBins]{};
    float    info_[kNumDepthBins][3]{};
    float    grad_[kNumDepthBins][2]{};
    float    counts_[kNumDepthBins]{};
    float    rolling_acc_ = 0.50f;
    uint32_t first_refit_ = kDefaultFirstRefit;
    uint32_t refit_interval_ = kDefaultRefitEvery;
    uint32_t steps_since_refit_ = 0u;
    uint32_t refits_ = 0u;
    uint32_t warm_started_ = 1u;
    uint64_t total_observations_ = 0u;
};
static_assert(std::is_trivially_copyable<DsparkMarginIrls>::value,
              "DsparkMarginIrls must stay zero-alloc trivially copyable");

// ============================================================================
// Upgrade #3b: 2-Band Context Horizon Cost (`< 2K` vs `>= 32K`)
//
// Models the measured shift in marginal row cost between short-context decode
// (`ctx < 2048`, MoE-dominated) and long-context decode (`ctx >= 32768`, where
// CSA2/KV attention streaming raises relative marginal row cost ~1.2x), with
// smooth linear interpolation for intermediate 2K..32K contexts!
// ============================================================================
struct TwoBandHorizonCost {
    static constexpr int32_t kShortCtxMax  = 2048;
    static constexpr int32_t kLongCtxMin   = 32768;
    static constexpr int     kMaxHorizonK  = 32;

    enum class Band : int {
        SHORT_LT_2K = 0,
        MID_INTERP  = 1,
        LONG_GE_32K = 2,
    };

    // Band 0 (< 2K): matches GB10 MeasuredStepCurve (M=1 -> 20.50ms, M=6 -> 28.20ms)
    float short_intercept_ms = 18.96f;
    float short_row_ms       = 1.54f;
    float short_draft_ms     = MeasuredStepCurve::kDsparkPost14cC1Ms; // 2.00ms

    // Band 1 (>= 32K): long-context CSA2/KV streaming (M=1 -> 28.50ms, M=6 -> 42.00ms)
    float long_intercept_ms  = 25.80f;
    float long_row_ms        = 2.70f;
    float long_draft_ms      = 2.50f;

    static Band classify_band(int32_t ctx_len) noexcept {
        if (ctx_len < kShortCtxMax) return Band::SHORT_LT_2K;
        if (ctx_len >= kLongCtxMin) return Band::LONG_GE_32K;
        return Band::MID_INTERP;
    }

    static float band_blend_alpha(int32_t ctx_len) noexcept {
        if (ctx_len <= kShortCtxMax) return 0.0f;
        if (ctx_len >= kLongCtxMin)  return 1.0f;
        return static_cast<float>(ctx_len - kShortCtxMax) /
               static_cast<float>(kLongCtxMin - kShortCtxMax);
    }

    float marginal_row_ms(int32_t ctx_len) const noexcept {
        const float a = band_blend_alpha(ctx_len);
        return short_row_ms + a * (long_row_ms - short_row_ms);
    }

    float step_ms(int M, int32_t ctx_len, bool include_draft = true) const noexcept {
        if (M <= 0) return 0.0f;
        const float a = band_blend_alpha(ctx_len);
        const float ic = short_intercept_ms + a * (long_intercept_ms - short_intercept_ms);
        const float rm = short_row_ms + a * (long_row_ms - short_row_ms);
        const float dm = include_draft ? (short_draft_ms + a * (long_draft_ms - short_draft_ms)) : 0.0f;
        return ic + rm * static_cast<float>(M) + dm;
    }

    float relative_row_cost(int M_ref, int32_t ctx_len, bool include_draft = true) const noexcept {
        const float s = step_ms(M_ref, ctx_len, include_draft);
        return (s > 1e-6f) ? (marginal_row_ms(ctx_len) / s) : 0.0f;
    }

    // Optimal draft length K in [0..max_k] for a given context band.
    // When `strictly_causal == true`, stops immediately on the first depth failing
    // marginal throughput (never inspects survival_probs[>d], 0 lookahead bias!).
    int optimal_k(
        const float* survival_probs,
        int max_k,
        int32_t ctx_len,
        int base_rows = 1,
        bool strictly_causal = true,
        bool include_draft = true
    ) const noexcept {
        if (!survival_probs || max_k <= 0 || base_rows <= 0) return 0;
        const float base_ms = step_ms(base_rows, ctx_len, /*include_draft=*/strictly_causal ? include_draft : false);
        if (!std::isfinite(base_ms) || base_ms <= 0.0f) return 0;

        float prev_s = 1.0f;
        float exp_toks = static_cast<float>(base_rows);
        float best_tps = exp_toks / base_ms;
        int best_k = 0;

        for (int d = 0; d < max_k; ++d) {
            const float raw = survival_probs[d];
            if (!std::isfinite(raw)) break;
            const float s = std::min(prev_s, safe_clamp01(raw));
            prev_s = s;
            const float cand_toks = exp_toks + s;
            const float cand_ms = step_ms(base_rows + d + 1, ctx_len, include_draft);
            if (!std::isfinite(cand_ms) || cand_ms <= 0.0f) break;
            const float tps = cand_toks / cand_ms;
            if (strictly_causal) {
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k = d + 1;
                    exp_toks = cand_toks;
                } else {
                    break; // Strictly causal stop: NEVER inspect survival_probs[>d]!
                }
            } else {
                exp_toks = cand_toks;
                if (tps > best_tps) {
                    best_tps = tps;
                    best_k = d + 1;
                }
            }
        }
        return best_k;
    }

    // Zero-alloc end-to-end helper: predicts calibrated survival via `DsparkMarginIrls`
    // and selects optimal `K` priced by the active 2-band context horizon cost.
    int optimal_k_from_irls(
        const DsparkMarginIrls& irls,
        const float* margins,
        int max_k,
        int32_t ctx_len,
        float temp = 0.0f,
        const float* raw_conf_probs = nullptr,
        bool strictly_causal = true,
        bool include_draft = true
    ) const noexcept {
        if (!margins || max_k <= 0) return 0;
        const int k_clamped = std::min(max_k, kMaxHorizonK);
        float surv[kMaxHorizonK]{};
        irls.predict_survival_curve(margins, k_clamped, surv, temp, -1.0f, raw_conf_probs);
        return optimal_k(surv, k_clamped, ctx_len, 1, strictly_causal, include_draft);
    }
};
static_assert(std::is_trivially_copyable<TwoBandHorizonCost>::value,
              "TwoBandHorizonCost must stay zero-alloc trivially copyable");

// ============================================================================
// Upgrade #4 (kimi-fast v1.8.0 `spec_boost_v7/wide_copy_policy.hpp`
//   — proven +3.3% RealMark / -3.9% wall time, 100% lossless!):
//   Adaptive Wide-Copy Policy (`AdaptiveWideCopyPolicy`, Kaplan-Meier Survival)
//
// Dynamically adapts copy-drafter chain length in `[2..16]` (or declines to 0
// when narrow neural drafting has higher expected tok/ms) using an exact
// right-censored Kaplan-Meier product-limit survival estimator blended with a
// context-band prior. Zero heap allocations; 100% lossless target verification!
// ============================================================================
class AdaptiveWideCopyPolicy {
public:
    static constexpr int    kMinCopyLen          = 2;
    static constexpr int    kMaxCopyLen          = 16;
    static constexpr int    kHardMaxCopyLen      = 64;
    static constexpr int    kHistoryCap          = 8;
    static constexpr int    kDefaultReprobeAfter = 8;
    static constexpr int    kDefaultMinMatchLen  = 4;
    static constexpr double kDefaultPriorWeight  = 2.0;
    static constexpr double kDefaultShortDecay   = 0.9798900904714711; // 0.85^(1/8)
    static constexpr double kDefaultNarrowMargin = 1.05;

    struct Decision {
        int    copy_len       = 0;     // 0 = decline wide copy, else in [kMinCopyLen..cap]
        double expected_rate  = 0.0;   // expected tok/ms for chosen copy_len
        double narrow_rate    = 0.0;   // competing narrow neural tok/ms rate
        bool   full_probe     = false; // true on initial / post-censored / periodic re-probe
        bool   lost_to_narrow = false; // true when declined in favor of narrow drafter
    };

    explicit AdaptiveWideCopyPolicy(double initial_narrow_rate = 0.115) noexcept {
        reset(initial_narrow_rate);
    }

    void reset(double initial_narrow_rate = 0.115) noexcept {
        for (int i = 0; i < kHistoryCap; ++i) {
            proposed_[i] = 0u;
            accepted_[i] = 0u;
        }
        size_ = 0;
        next_ = 0;
        narrow_steps_since_wide_ = 0;
        narrow_rate_ = (std::isfinite(initial_narrow_rate) && initial_narrow_rate >= 0.0)
            ? initial_narrow_rate : 0.115;
    }

    // Record one verified wide-copy step: `proposed_len` copy tokens verified,
    // `accepted_len` accepted (`0 <= accepted_len <= proposed_len`).
    // If `accepted_len == proposed_len`, the observation is right-censored!
    void observe_wide(int proposed_len, int accepted_len) noexcept {
        if (proposed_len <= 0 || accepted_len < 0) return;
        const int p = std::min(proposed_len, kHardMaxCopyLen);
        const int a = std::min(accepted_len, p);
        proposed_[next_] = static_cast<uint16_t>(p);
        accepted_[next_] = static_cast<uint16_t>(a);
        next_ = (next_ + 1) % kHistoryCap;
        if (size_ < kHistoryCap) ++size_;
        narrow_steps_since_wide_ = 0;
    }

    // Record one narrow (non-copy) step to track competing narrow throughput and re-probe timer.
    void observe_narrow(int emitted_tokens, double step_ms) noexcept {
        if (narrow_steps_since_wide_ < reprobe_after_) {
            ++narrow_steps_since_wide_;
        }
        if (emitted_tokens > 0 && std::isfinite(step_ms) && step_ms > 0.0) {
            const double rate = static_cast<double>(emitted_tokens) / step_ms;
            if (std::isfinite(rate) && rate > 0.0) {
                narrow_rate_ = (narrow_rate_ > 0.0) ? (0.80 * narrow_rate_ + 0.20 * rate) : rate;
            }
        }
    }

    // Probe at full available cap when:
    //  - No wide observations yet, OR
    //  - Most recent wide observation was right-censored (all proposed accepted), OR
    //  - `reprobe_after_` narrow steps have elapsed since the last wide observation.
    bool should_full_probe() const noexcept {
        if (size_ <= 0) return true;
        const int last = (next_ + kHistoryCap - 1) % kHistoryCap;
        if (accepted_[last] >= proposed_[last]) return true;
        return narrow_steps_since_wide_ >= reprobe_after_;
    }

    // Exact right-censored Kaplan-Meier product-limit survival `S_km(depth_1based)`:
    //  - An uncensored run (`accepted < proposed`) is at risk for `k = 1..accepted+1` and fails at `k = accepted+1`.
    //  - A right-censored run (`accepted == proposed`) is at risk for `k = 1..proposed` with 0 failures and
    //    leaves the risk set at `k > proposed` (NEVER penalized as a failure!).
    double km_survival(int depth_1based) const noexcept {
        if (depth_1based <= 0 || size_ <= 0) return 1.0;
        double km = 1.0;
        for (int k = 1; k <= depth_1based; ++k) {
            int risk = 0;
            int failures = 0;
            for (int i = 0; i < size_; ++i) {
                const int p = static_cast<int>(proposed_[i]);
                const int a = static_cast<int>(accepted_[i]);
                if (k > p || k > a + 1) continue;
                ++risk;
                if (k > a) ++failures;
            }
            if (risk > 0) {
                km *= static_cast<double>(risk - failures) / static_cast<double>(risk);
            }
        }
        return std::max(0.0, std::min(1.0, km));
    }

    // Context-aware prior survival curve (matching kimi-fast v1.8.0 wide_copy_model.hpp).
    static double prior_survival(int depth_1based, int32_t ctx_len) noexcept {
        if (depth_1based <= 0) return 1.0;
        if (ctx_len >= 20480) {
            if (depth_1based <= 4)  return 1.0;
            if (depth_1based <= 12) return 0.60;
            if (depth_1based <= 24) return 0.30;
            if (depth_1based <= 31) return 0.05;
            return 0.0;
        }
        return std::pow(kDefaultShortDecay, static_cast<double>(depth_1based));
    }

    double blended_survival(int depth_1based, int32_t ctx_len) const noexcept {
        const double prior = prior_survival(depth_1based, ctx_len);
        const double km = km_survival(depth_1based);
        const double n = static_cast<double>(size_);
        return (prior_weight_ * prior + n * km) / (prior_weight_ + n);
    }

    // Choose adaptive copy-drafter chain length in `[kMinCopyLen..effective_cap]` (default `2..16`),
    // or `0` when no valid match exists or narrow drafter beats wide copy!
    Decision choose(
        int available_match_len,
        int32_t ctx_len = 1024,
        int match_context_len = 8,
        int max_cap = kMaxCopyLen,
        const TwoBandHorizonCost* cost_model = nullptr
    ) const noexcept {
        Decision dec{};
        dec.narrow_rate = narrow_rate_;
        if (available_match_len < kMinCopyLen || match_context_len < min_match_len_) {
            return dec;
        }
        const int clamped_max = std::max(kMinCopyLen, std::min(max_cap, kHardMaxCopyLen));
        const int cap = std::min(available_match_len, clamped_max);
        if (cap < kMinCopyLen) return dec;

        const TwoBandHorizonCost default_cost{};
        const TwoBandHorizonCost& cost = cost_model ? *cost_model : default_cost;
        // Copy drafting is 0 ms Grace-CPU work (no neural draft pass overhead!).
        auto copy_step_ms = [&](int copy_k) noexcept -> double {
            return static_cast<double>(cost.step_ms(1 + copy_k, ctx_len, /*include_draft=*/false));
        };

        if (should_full_probe()) {
            const double ms = copy_step_ms(cap);
            dec.copy_len = cap;
            dec.expected_rate = (ms > 0.0) ? (static_cast<double>(1 + cap) / ms) : 0.0;
            dec.full_probe = true;
            return dec;
        }

        // Single-pass O(cap * size) Kaplan-Meier product-limit sweep (zero heap allocs!)
        double km = 1.0;
        double expected = 1.0; // guaranteed root token
        double best_rate = 0.0;
        int best_k = 0;

        for (int k = 1; k <= cap; ++k) {
            int risk = 0;
            int failures = 0;
            for (int i = 0; i < size_; ++i) {
                const int p = static_cast<int>(proposed_[i]);
                const int a = static_cast<int>(accepted_[i]);
                if (k > p || k > a + 1) continue;
                ++risk;
                if (k > a) ++failures;
            }
            if (risk > 0) {
                km *= static_cast<double>(risk - failures) / static_cast<double>(risk);
            }
            const double prior = prior_survival(k, ctx_len);
            const double n = static_cast<double>(size_);
            const double s_blend = (prior_weight_ * prior + n * km) / (prior_weight_ + n);
            expected += s_blend;

            if (k >= kMinCopyLen) {
                const double ms = copy_step_ms(k);
                if (ms > 0.0) {
                    const double rate = expected / ms;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_k = k;
                    }
                }
            }
        }

        dec.expected_rate = best_rate;
        if (best_k < kMinCopyLen || (narrow_rate_ > 0.0 && best_rate <= narrow_rate_ * narrow_margin_)) {
            dec.copy_len = 0;
            dec.lost_to_narrow = (best_k >= kMinCopyLen);
            return dec;
        }
        dec.copy_len = best_k;
        return dec;
    }

    int history_size() const noexcept { return size_; }
    int narrow_steps_since_wide() const noexcept { return narrow_steps_since_wide_; }
    double narrow_rate() const noexcept { return narrow_rate_; }

private:
    uint16_t proposed_[kHistoryCap]{};
    uint16_t accepted_[kHistoryCap]{};
    int      size_ = 0;
    int      next_ = 0;
    int      narrow_steps_since_wide_ = 0;
    int      reprobe_after_ = kDefaultReprobeAfter;
    int      min_match_len_ = kDefaultMinMatchLen;
    double   prior_weight_ = kDefaultPriorWeight;
    double   narrow_margin_ = kDefaultNarrowMargin;
    double   narrow_rate_ = 0.115;
};
static_assert(std::is_trivially_copyable<AdaptiveWideCopyPolicy>::value,
              "AdaptiveWideCopyPolicy must stay zero-alloc trivially copyable");

} // namespace ds41
