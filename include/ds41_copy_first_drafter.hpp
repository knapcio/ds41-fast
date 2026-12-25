#pragma once

// ============================================================================
// ds41_copy_first_drafter.hpp — Stage B W3: Zero-GPU-Cost `COPY_FIRST`
//                               Fast-Path Drafter & Exact 0-ULP / TVD=0
//                               Coupled Verification Helpers
//
// Credits & Upstream Attribution:
//   - Compact Suffix Automaton / 2-4-gram History Table (`RadSamSpTable`),
//     suffix-grafting (`ngram_draft_suffix`), and Keyed Gumbel-Max Coupling
//     (`verify_coupled_gumbel_token`):
//       Carsen Klock / metaspartan (`metaspartan/RAD`, MIT License —
//       `crates/rad-dsv41/src/mtp.rs:635-965`, `engine.rs:349-415`).
//   - `COPY_FIRST` DSpark Bypass & OpenAI `prediction` Copy-Drafting +
//     FP64 Exact Maximal Coupling (`EMC`, 3 independent keyed salts):
//       MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
//       Apache-2.0 — `patches-upstream/0071`, `0072`, `0040`, `0043`).
//   - Tool-Schema Boilerplate Proposer:
//       Ash Hart / TensorFold (`ashhart/TensorFold`, Apache-2.0 —
//       `zig/src/server/tool_boilerplate_draft.zig`).
//   - 8-Stride 8-Gram CopyDrafter with 14-Bit Generation Tag (up to 23 toks):
//       Christopher Owen (`christopherowen/spark-ds41f`, Apache-2.0 —
//       `sampling/copy_drafts.py`).
//
// Invariants:
//   - 100% Native Lossless (`0-ULP` at T=0; provable `TVD = 0.0` at T>0 via
//     Exact Point-Mass BlockVerify, Keyed Gumbel-Max Coupling, or FP64 EMC).
//   - OpenAI `prediction` tokens NEVER enter KV cache, prompt, or penalties.
//   - Strictly per-request isolated state (`BINV = 1`).
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::copy_first {

inline constexpr uint32_t kMaxCopyDraftTokens = 23u; // Christopher Owen `copy_drafts_max_drafts=23`
inline constexpr uint32_t kMaxSpecDraftK      = 8u;  // Standard DSpark verify slot cap

// Independent keyed RNG salts for FP64 Exact Maximal Coupling (credit: MiaAI-Lab 0040/0043).
// Disjoint from `DS41`, `BVU1`, `BVR1`, `BVB1`, `SMM1`.
inline constexpr uint32_t kEmcDraftSalt = 0x454D4344u; // "EMCD"
inline constexpr uint32_t kEmcAccSalt   = 0x454D4341u; // "EMCA"
inline constexpr uint32_t kEmcResSalt   = 0x454D4352u; // "EMCR"
inline constexpr uint32_t kGumbelCplSalt = 0x474D4331u; // "GMC1"

enum class ProposalSource : uint8_t {
    None            = 0,
    OpenAiPrediction = 1,
    ToolBoilerplate = 2,
    RadSamSpTable   = 3,
    CopyDrafter8Gram = 4,
};

struct CopyProposal {
    ProposalSource source       = ProposalSource::None;
    uint32_t       length       = 0u;
    uint32_t       match_order  = 0u;
    float          confidence   = 0.0f;
    std::array<int32_t, kMaxCopyDraftTokens> tokens{};

    bool valid(uint32_t min_len = 2u) const noexcept {
        return source != ProposalSource::None && length >= min_len;
    }
};

namespace detail {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_ngram(const int32_t* toks, size_t n) noexcept {
    uint64_t h = 0x100000001b3ULL ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0u; i < n; ++i) {
        h = splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(toks[i])));
    }
    return h ? h : 1ULL;
}

} // namespace detail

// ============================================================================
// 1. RadSamSpTable — Compact 512-Entry 2..4-Gram Suffix Table + Suffix-Grafting
//    (Credit: Carsen Klock / RAD `mtp.rs`, 14-bit generation tag: C. Owen)
// ============================================================================

class RadSamSpTable {
public:
    static constexpr size_t   kCapacity    = 512u;
    static constexpr size_t   kMask        = kCapacity - 1u;
    static constexpr uint16_t kGenMask     = 0x3FFFu; // 14-bit generation tag (1..16383)
    static constexpr uint32_t kMaxProbe    = 16u;

    RadSamSpTable() { hard_clear(); }

    // O(1) slot reset via 14-bit generation bump; full zero only once per 16,383 resets!
    void reset() noexcept {
        gen_ = static_cast<uint16_t>((gen_ + 1u) & kGenMask);
        if (gen_ == 0u) {
            hard_clear();
            gen_ = 1u;
        }
        seq_pos_ = 0u;
    }

    uint16_t generation() const noexcept { return gen_; }

    void ingest(const int32_t* tokens, size_t n) noexcept {
        if (!tokens || n < 2u) return;
        for (size_t i = 0u; i + 1u < n; ++i) {
            const int32_t next_tok = tokens[i + 1u];
            const uint32_t pos = ++seq_pos_;
            // Insert 2-gram, 3-gram, and 4-gram keys ending at `i` -> `next_tok`.
            for (size_t ord = 2u; ord <= 4u; ++ord) {
                if (i + 1u < ord) break;
                const uint64_t key = detail::hash_ngram(tokens + (i + 1u - ord), ord);
                insert_entry(key, next_tok, static_cast<uint8_t>(ord), pos);
            }
        }
    }

    // Query longest matching n-gram (4 -> 3 -> 2) and roll out up to `max_k` tokens.
    CopyProposal propose(const int32_t* history, size_t hist_len, uint32_t max_k) const noexcept {
        CopyProposal out{};
        if (!history || hist_len < 2u || max_k == 0u) return out;
        const uint32_t cap = std::min<uint32_t>(max_k, kMaxCopyDraftTokens);

        // Maintain small rolling context window of last 4 tokens.
        int32_t ctx[4]{};
        size_t ctx_len = std::min<size_t>(hist_len, 4u);
        for (size_t i = 0u; i < ctx_len; ++i) {
            ctx[i] = history[hist_len - ctx_len + i];
        }

        uint32_t first_order = 0u;
        for (uint32_t step = 0u; step < cap; ++step) {
            int32_t pred = -1;
            uint32_t matched_ord = 0u;
            for (size_t ord = std::min<size_t>(ctx_len, 4u); ord >= 2u; --ord) {
                const uint64_t key = detail::hash_ngram(ctx + (ctx_len - ord), ord);
                if (lookup_entry(key, static_cast<uint8_t>(ord), pred)) {
                    matched_ord = static_cast<uint32_t>(ord);
                    break;
                }
            }
            if (matched_ord == 0u || pred < 0) break;
            if (step == 0u) first_order = matched_ord;
            out.tokens[out.length++] = pred;

            // Shift rolling context
            if (ctx_len < 4u) {
                ctx[ctx_len++] = pred;
            } else {
                ctx[0] = ctx[1];
                ctx[1] = ctx[2];
                ctx[2] = ctx[3];
                ctx[3] = pred;
            }
        }

        if (out.length > 0u) {
            out.source      = ProposalSource::RadSamSpTable;
            out.match_order = first_order;
            out.confidence  = (first_order >= 4u) ? 0.92f : ((first_order == 3u) ? 0.80f : 0.65f);
        }
        return out;
    }

    // Suffix-grafting onto the tail of neural DSpark drafts (`extra` tokens up to `cap_ext`,
    // credit: Carsen Klock / RAD `ngram_draft_suffix`).
    uint32_t graft_suffix(
        const int32_t* history,
        size_t hist_len,
        const int32_t* neural_drafts,
        uint32_t neural_k,
        uint32_t max_extra,
        int32_t* out_extra_tokens,
        uint32_t* out_match_order = nullptr
    ) const noexcept {
        if (!out_extra_tokens || max_extra == 0u) return 0u;
        // Assemble the last 4 tokens across (history || neural_drafts[0..neural_k-1]).
        int32_t tail[4]{};
        size_t tail_len = 0u;
        const size_t total = hist_len + static_cast<size_t>(neural_k);
        if (total < 2u) return 0u;
        const size_t start = (total > 4u) ? (total - 4u) : 0u;
        for (size_t idx = start; idx < total; ++idx) {
            tail[tail_len++] = (idx < hist_len)
                ? history[idx]
                : neural_drafts[idx - hist_len];
        }
        const CopyProposal p = propose(tail, tail_len, max_extra);
        if (p.length == 0u) return 0u;
        for (uint32_t i = 0u; i < p.length; ++i) out_extra_tokens[i] = p.tokens[i];
        if (out_match_order) *out_match_order = p.match_order;
        return p.length;
    }

private:
    struct Entry {
        uint64_t key      = 0ULL;
        int32_t  next_tok = -1;
        uint32_t pos      = 0u;
        uint16_t gen      = 0u;
        uint8_t  order    = 0u;
        uint8_t  pad      = 0u;
    };

    void hard_clear() noexcept {
        for (auto& e : table_) e = Entry{};
        gen_ = 1u;
        seq_pos_ = 0u;
    }

    void insert_entry(uint64_t key, int32_t next_tok, uint8_t order, uint32_t pos) noexcept {
        const size_t start = static_cast<size_t>(key) & kMask;
        size_t victim = start;
        uint32_t oldest_pos = 0xFFFFFFFFu;
        for (uint32_t p = 0u; p < kMaxProbe; ++p) {
            const size_t idx = (start + p) & kMask;
            Entry& e = table_[idx];
            if (e.gen != gen_) {
                e = Entry{key, next_tok, pos, gen_, order, 0u};
                return;
            }
            if (e.key == key && e.order == order) {
                e.next_tok = next_tok;
                e.pos      = pos;
                return;
            }
            if (e.pos < oldest_pos) {
                oldest_pos = e.pos;
                victim = idx;
            }
        }
        table_[victim] = Entry{key, next_tok, pos, gen_, order, 0u};
    }

    bool lookup_entry(uint64_t key, uint8_t order, int32_t& out_tok) const noexcept {
        const size_t start = static_cast<size_t>(key) & kMask;
        for (uint32_t p = 0u; p < kMaxProbe; ++p) {
            const size_t idx = (start + p) & kMask;
            const Entry& e = table_[idx];
            if (e.gen != gen_) return false;
            if (e.key == key && e.order == order) {
                out_tok = e.next_tok;
                return true;
            }
        }
        return false;
    }

    std::array<Entry, kCapacity> table_{};
    uint16_t gen_     = 1u;
    uint32_t seq_pos_ = 0u;
};

// ============================================================================
// 2. OpenAI `prediction` Copy-Draft Buffer (Credit: MiaAI-Lab 0072)
//    NEVER enters KV cache, prompt, or repetition penalties!
// ============================================================================

class PredictionBuffer {
public:
    void clear() noexcept {
        tokens_.clear();
        cursor_ = 0u;
    }

    void set_prediction_tokens(const int32_t* toks, size_t n) {
        tokens_.clear();
        cursor_ = 0u;
        if (toks && n > 0u) {
            tokens_.assign(toks, toks + n);
        }
    }

    bool active() const noexcept { return !tokens_.empty(); }
    size_t size() const noexcept { return tokens_.size(); }
    size_t cursor() const noexcept { return cursor_; }

    // Match the recent committed tail against the isolated prediction buffer and propose up to
    // `max_k` verbatim continuation tokens (preferring forward matches at/after cursor_).
    CopyProposal propose(const int32_t* history, size_t hist_len, uint32_t max_k) noexcept {
        CopyProposal out{};
        if (tokens_.empty() || !history || hist_len == 0u || max_k == 0u) return out;
        const uint32_t cap = std::min<uint32_t>(max_k, kMaxCopyDraftTokens);

        // Try longest suffix anchor length 4 -> 3 -> 2 -> 1 (preferring forward progress from cursor_).
        const size_t max_ord = std::min<size_t>({hist_len, tokens_.size(), 4u});
        size_t best_pos = tokens_.size();
        size_t best_ord = 0u;

        for (size_t ord = max_ord; ord >= 2u; --ord) {
            // Search [cursor_ .. size - ord] first, then fallback [0 .. cursor_).
            auto scan_range = [&](size_t lo, size_t hi) noexcept -> bool {
                for (size_t i = lo; i + ord < hi; ++i) {
                    bool eq = true;
                    for (size_t j = 0u; j < ord; ++j) {
                        if (tokens_[i + j] != history[hist_len - ord + j]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        best_pos = i + ord;
                        best_ord = ord;
                        return true;
                    }
                }
                return false;
            };
            const size_t c_lo = std::min(cursor_, tokens_.size());
            if (scan_range(c_lo, tokens_.size()) || scan_range(0u, std::min(tokens_.size(), c_lo + ord))) {
                break;
            }
        }

        if (best_ord == 0u || best_pos >= tokens_.size()) return out;
        const uint32_t avail = static_cast<uint32_t>(tokens_.size() - best_pos);
        const uint32_t take  = std::min<uint32_t>(cap, avail);
        for (uint32_t i = 0u; i < take; ++i) {
            out.tokens[i] = tokens_[best_pos + i];
        }
        out.source      = ProposalSource::OpenAiPrediction;
        out.length      = take;
        out.match_order = static_cast<uint32_t>(std::max<size_t>(best_ord, 5u));
        out.confidence  = (best_ord >= 3u) ? 0.96f : 0.85f;
        cursor_         = best_pos;
        return out;
    }

private:
    std::vector<int32_t> tokens_;
    size_t cursor_ = 0u;
};

// ============================================================================
// 3. Tool-Schema Boilerplate Proposer (Credit: Ash Hart / TensorFold)
// ============================================================================

class ToolBoilerplateProposer {
public:
    void clear() noexcept { templates_.clear(); }

    void add_template(const int32_t* toks, size_t n) {
        if (toks && n >= 3u) {
            templates_.emplace_back(toks, toks + n);
        }
    }

    bool active() const noexcept { return !templates_.empty(); }
    size_t num_templates() const noexcept { return templates_.size(); }

    // Match the committed tail against pre-tokenized tool-call envelopes (`<tool_call>`, tool names,
    // JSON/DSML parameter keys, `</tool_call>`) and emit deterministic continuation tokens.
    CopyProposal propose(const int32_t* history, size_t hist_len, uint32_t max_k) const noexcept {
        CopyProposal out{};
        if (templates_.empty() || !history || hist_len < 2u || max_k == 0u) return out;
        const uint32_t cap = std::min<uint32_t>(max_k, kMaxCopyDraftTokens);

        size_t best_ord = 0u;
        size_t best_tpl = templates_.size();
        size_t best_pos = 0u;

        for (size_t ti = 0u; ti < templates_.size(); ++ti) {
            const auto& tpl = templates_[ti];
            const size_t max_ord = std::min<size_t>({hist_len, tpl.size() - 1u, 8u});
            for (size_t ord = max_ord; ord >= 2u; --ord) {
                if (ord <= best_ord) break;
                for (size_t i = 0u; i + ord < tpl.size(); ++i) {
                    bool eq = true;
                    for (size_t j = 0u; j < ord; ++j) {
                        if (tpl[i + j] != history[hist_len - ord + j]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        best_ord = ord;
                        best_tpl = ti;
                        best_pos = i + ord;
                        break;
                    }
                }
            }
        }

        if (best_ord < 2u || best_tpl >= templates_.size()) return out;
        const auto& tpl = templates_[best_tpl];
        const uint32_t avail = static_cast<uint32_t>(tpl.size() - best_pos);
        const uint32_t take  = std::min<uint32_t>(cap, avail);
        for (uint32_t i = 0u; i < take; ++i) {
            out.tokens[i] = tpl[best_pos + i];
        }
        out.source      = ProposalSource::ToolBoilerplate;
        out.length      = take;
        out.match_order = static_cast<uint32_t>(std::max<size_t>(best_ord, 5u));
        out.confidence  = (best_ord >= 3u) ? 0.94f : 0.84f;
        return out;
    }

private:
    std::vector<std::vector<int32_t>> templates_;
};

// ============================================================================
// 4. 8-Stride 8-Gram CopyDrafter with 14-Bit Generation Tag (Credit: C. Owen)
// ============================================================================

class GpuCopyDrafter8Gram {
public:
    static constexpr size_t   kTableSize = 2048u;
    static constexpr size_t   kTableMask = kTableSize - 1u;
    static constexpr uint16_t kGenMask   = 0x3FFFu; // 14-bit generation tag
    static constexpr size_t   kGramLen   = 8u;

    GpuCopyDrafter8Gram() { hard_clear(); }

    void reset() noexcept {
        gen_ = static_cast<uint16_t>((gen_ + 1u) & kGenMask);
        if (gen_ == 0u) {
            hard_clear();
            gen_ = 1u;
        }
        ring_.clear();
    }

    uint16_t generation() const noexcept { return gen_; }

    void ingest(const int32_t* tokens, size_t n) {
        if (!tokens || n == 0u) return;
        const size_t old_sz = ring_.size();
        ring_.insert(ring_.end(), tokens, tokens + n);
        if (ring_.size() <= kGramLen) return;
        const size_t start = (old_sz > kGramLen) ? (old_sz - kGramLen) : 0u;
        for (size_t i = start; i + kGramLen < ring_.size(); ++i) {
            const uint64_t h = detail::hash_ngram(ring_.data() + i, kGramLen);
            const size_t slot = static_cast<size_t>(h) & kTableMask;
            table_[slot] = Entry{h, static_cast<uint32_t>(i + kGramLen), gen_, 0u};
        }
    }

    CopyProposal propose(const int32_t* history, size_t hist_len, uint32_t max_k) const noexcept {
        CopyProposal out{};
        if (!history || hist_len < kGramLen || ring_.size() <= kGramLen || max_k == 0u) return out;
        const uint32_t cap = std::min<uint32_t>(max_k, kMaxCopyDraftTokens);
        const uint64_t h = detail::hash_ngram(history + (hist_len - kGramLen), kGramLen);
        const Entry& e = table_[static_cast<size_t>(h) & kTableMask];
        if (e.gen != gen_ || e.key != h) return out;
        if (e.next_pos < kGramLen || e.next_pos >= ring_.size()) return out;
        // Verify exact 8-gram match (zero hash collisions!)
        for (size_t j = 0u; j < kGramLen; ++j) {
            if (ring_[e.next_pos - kGramLen + j] != history[hist_len - kGramLen + j]) {
                return out;
            }
        }
        const uint32_t avail = static_cast<uint32_t>(ring_.size() - e.next_pos);
        const uint32_t take  = std::min<uint32_t>(cap, avail);
        for (uint32_t i = 0u; i < take; ++i) {
            out.tokens[i] = ring_[e.next_pos + i];
        }
        out.source      = ProposalSource::CopyDrafter8Gram;
        out.length      = take;
        out.match_order = static_cast<uint32_t>(kGramLen);
        out.confidence  = 0.97f;
        return out;
    }

private:
    struct Entry {
        uint64_t key      = 0ULL;
        uint32_t next_pos = 0u;
        uint16_t gen      = 0u;
        uint16_t pad      = 0u;
    };

    void hard_clear() noexcept {
        for (auto& e : table_) e = Entry{};
        gen_ = 1u;
        ring_.clear();
    }

    std::array<Entry, kTableSize> table_{};
    uint16_t gen_ = 1u;
    std::vector<int32_t> ring_;
};

// ============================================================================
// 5. Unified Per-Request `CopyFirstDrafter` + Batch `COPY_FIRST` Bypass Gate
// ============================================================================

struct CopyFirstConfig {
    // DS41_COPY_FIRST, default 0. At T=0 two repeated tokens are enough for a copy, and most such copies fail:
    // on one and two Sparks they took the place of better neural drafts and made decoding slower.
    bool     enabled             = false;
    uint32_t min_bypass_len      = 2u;    // Minimum copy tokens to bypass GPU DSpark
    uint32_t min_sam_order_t_pos = 4u;    // Minimum n-gram order for T>0 point-mass bypass
    bool     allow_suffix_graft  = true;  // Graft RadSamSpTable onto neural DSpark tails

    static CopyFirstConfig from_env() noexcept {
        CopyFirstConfig cfg{};
        if (const char* e = std::getenv("DS41_COPY_FIRST"); e && *e) {
            cfg.enabled = (std::atoi(e) != 0);
        }
        if (const char* m = std::getenv("DS41_COPY_FIRST_MIN_LEN"); m && *m) {
            const int v = std::atoi(m);
            if (v >= 1 && v <= static_cast<int>(kMaxCopyDraftTokens)) {
                cfg.min_bypass_len = static_cast<uint32_t>(v);
            }
        }
        return cfg;
    }
};

class CopyFirstDrafter {
public:
    void reset() noexcept {
        rad_sam_.reset();
        pred_buf_.clear();
        boilerplate_.clear();
        copy8_.reset();
    }

    void set_prediction(const int32_t* toks, size_t n) {
        pred_buf_.set_prediction_tokens(toks, n);
    }

    void add_tool_boilerplate(const int32_t* toks, size_t n) {
        boilerplate_.add_template(toks, n);
    }

    void on_committed_tokens(const int32_t* toks, size_t n) {
        rad_sam_.ingest(toks, n);
        copy8_.ingest(toks, n);
    }

    // Query zero-GPU-cost drafters in priority order:
    //   1. OpenAI `prediction` buffer
    //   2. Tool-schema boilerplate proposer
    //   3. 8-stride 8-gram CopyDrafter (exact high-order repeat)
    //   4. Compact 512-entry `RadSamSpTable` (2..4-gram history)
    CopyProposal propose_copy_first(
        const int32_t* history,
        size_t hist_len,
        uint32_t max_k,
        float temperature,
        const CopyFirstConfig& cfg = CopyFirstConfig{}
    ) noexcept {
        if (!cfg.enabled || !history || hist_len == 0u || max_k == 0u) return CopyProposal{};
        const bool is_stochastic = (temperature > 0.0f);

        auto accept_prop = [&](const CopyProposal& p) noexcept -> bool {
            if (!p.valid(cfg.min_bypass_len)) return false;
            if (is_stochastic && p.source == ProposalSource::RadSamSpTable &&
                p.match_order < cfg.min_sam_order_t_pos) {
                return false;
            }
            return true;
        };

        if (pred_buf_.active()) {
            CopyProposal p = pred_buf_.propose(history, hist_len, max_k);
            if (accept_prop(p)) return p;
        }
        if (boilerplate_.active()) {
            CopyProposal p = boilerplate_.propose(history, hist_len, max_k);
            if (accept_prop(p)) return p;
        }
        {
            CopyProposal p = copy8_.propose(history, hist_len, max_k);
            if (accept_prop(p)) return p;
        }
        {
            CopyProposal p = rad_sam_.propose(history, hist_len, max_k);
            if (accept_prop(p)) return p;
        }
        return CopyProposal{};
    }

    uint32_t graft_neural_tail(
        const int32_t* history,
        size_t hist_len,
        const int32_t* neural_drafts,
        uint32_t neural_k,
        uint32_t max_extra,
        int32_t* out_extra,
        uint32_t* out_match_order = nullptr
    ) const noexcept {
        return rad_sam_.graft_suffix(history, hist_len, neural_drafts, neural_k,
                                     max_extra, out_extra, out_match_order);
    }

    const RadSamSpTable& rad_sam() const noexcept { return rad_sam_; }
    const PredictionBuffer& prediction() const noexcept { return pred_buf_; }
    const ToolBoilerplateProposer& boilerplate() const noexcept { return boilerplate_; }
    const GpuCopyDrafter8Gram& copy8() const noexcept { return copy8_; }

private:
    RadSamSpTable           rad_sam_{};
    PredictionBuffer        pred_buf_{};
    ToolBoilerplateProposer boilerplate_{};
    GpuCopyDrafter8Gram     copy8_{};
};

// Returns true iff ALL active streams with k_slot > 0 have priced zero-GPU-cost copy hits,
// enabling complete GPU DSpark forward + RoCE argmax bypass (`-1.5 to -4.0 ms/step`)!
inline bool should_bypass_dspark_gpu(
    const CopyProposal* proposals,
    const uint32_t* slot_k,
    size_t n_slots,
    uint32_t min_bypass_len = 2u
) noexcept {
    if (!proposals || !slot_k || n_slots == 0u) return false;
    bool any_spec = false;
    for (size_t i = 0u; i < n_slots; ++i) {
        if (slot_k[i] == 0u) continue;
        any_spec = true;
        if (!proposals[i].valid(min_bypass_len)) return false;
    }
    return any_spec;
}

// ============================================================================
// 6. Exact Lossless Stochastic Verification (TVD = 0.0 at T > 0!)
//    - Keyed Gumbel-Max Coupling for point-mass copy/n-gram drafts (Credit: RAD)
//    - FP64 Exact Maximal Coupling with 3 independent Philox4x32-10 salts
//      (`EMC_DRAFT_SALT`, `EMC_ACC_SALT`, `EMC_RES_SALT`; Credit: MiaAI-Lab)
// ============================================================================

struct CoupledVerifyStepResult {
    bool    accepted      = false;
    int32_t emitted_token = 0;
    double  p_draft       = 0.0;
};

// Keyed Gumbel-Max Coupling for a point-mass copy/suffix draft token `d` (q = delta_d)
// against exact target distribution `p` (logits / T):
//   Draw u_acc ~ U(0, 1) from Philox4x32-10(seed, pos, kGumbelCplSalt).
//   - Accept `d` iff u_acc < p(d)  (exact probability p(d)).
//   - On reject, sample from exact residual `p(v) / (1 - p(d))` for `v != d` using
//     Gumbel-Max with independent keyed Philox4x32-10(seed, pos, kEmcResSalt) (v != d).
//   Marginal emission probability for EVERY token v in {0..V-1}:
//     P(emit = d) = p(d)
//     P(emit = v != d) = (1 - p(d)) * p(v) / (1 - p(d)) = p(v)
//   => Provably EXACT TVD = 0.000000 at ANY temperature T > 0!
inline CoupledVerifyStepResult verify_coupled_gumbel_point_mass_f64(
    const float* target_logits,
    int32_t vocab_size,
    int32_t draft_tok,
    double temperature,
    uint64_t seed,
    uint64_t pos
) noexcept {
    CoupledVerifyStepResult res{};
    if (!target_logits || vocab_size <= 0) return res;
    if (!(temperature > 0.0) || !std::isfinite(temperature)) {
        // Greedy 0-ULP exact
        int32_t best_v = 0;
        float best_l = target_logits[0];
        for (int32_t v = 1; v < vocab_size; ++v) {
            if (target_logits[v] > best_l) {
                best_l = target_logits[v];
                best_v = v;
            }
        }
        res.accepted      = (best_v == draft_tok);
        res.emitted_token = best_v;
        res.p_draft       = res.accepted ? 1.0 : 0.0;
        return res;
    }

    const double inv_t = 1.0 / temperature;
    double max_s = -1e300;
    for (int32_t v = 0; v < vocab_size; ++v) {
        const double s = static_cast<double>(target_logits[v]) * inv_t;
        if (s > max_s) max_s = s;
    }
    double sum_e = 0.0;
    for (int32_t v = 0; v < vocab_size; ++v) {
        const double d = static_cast<double>(target_logits[v]) * inv_t - max_s;
        if (d > -745.0) sum_e += std::exp(d);
    }
    const double log_z = max_s + std::log(std::max(1e-300, sum_e));

    double p_d = 0.0;
    if (draft_tok >= 0 && draft_tok < vocab_size) {
        const double lp = static_cast<double>(target_logits[draft_tok]) * inv_t - log_z;
        p_d = (lp > -745.0) ? std::clamp(std::exp(lp), 0.0, 1.0) : 0.0;
    }
    res.p_draft = p_d;

    // Independent acceptance draw using Philox4x32-10 with kGumbelCplSalt
    const double u_acc = ds41::bverify::philox_verify_uniform_f64(seed, pos, 0u, kGumbelCplSalt);
    if (draft_tok >= 0 && draft_tok < vocab_size && u_acc < p_d) {
        res.accepted      = true;
        res.emitted_token = draft_tok;
        return res;
    }

    // Residual Gumbel-Max over strictly `v != draft_tok` using independent kEmcResSalt
    int32_t best_v = -1;
    double best_score = -1e300;
    for (int32_t v = 0; v < vocab_size; ++v) {
        if (v == draft_tok) continue;
        const double log_p = static_cast<double>(target_logits[v]) * inv_t - log_z;
        const double g_v   = ds41::bverify::philox_verify_gumbel_f64(seed, pos, static_cast<uint32_t>(v), kEmcResSalt);
        const double sc    = log_p + g_v;
        if (best_v < 0 || sc > best_score) {
            best_score = sc;
            best_v     = v;
        }
    }
    res.accepted      = false;
    res.emitted_token = (best_v >= 0) ? best_v : std::max<int32_t>(0, draft_tok);
    return res;
}

// General FP64 Exact Maximal Coupling (Leviathan et al. 2023; MiaAI-Lab 0040/0043)
// for arbitrary proposal distribution q (including point-mass and mixtures) using
// 3 strictly independent Philox4x32-10 salts (`kEmcDraftSalt`, `kEmcAccSalt`, `kEmcResSalt`).
inline CoupledVerifyStepResult verify_exact_maximal_coupling_f64(
    const double* target_probs,  // normalized p[0..V-1], sum == 1
    const double* draft_probs,   // normalized q[0..V-1], sum == 1
    int32_t vocab_size,
    int32_t draft_tok,
    uint64_t seed,
    uint64_t pos
) noexcept {
    CoupledVerifyStepResult res{};
    if (!target_probs || !draft_probs || vocab_size <= 0 || draft_tok < 0 || draft_tok >= vocab_size) {
        return res;
    }
    const double p_d = std::clamp(target_probs[draft_tok], 0.0, 1.0);
    const double q_d = std::clamp(draft_probs[draft_tok], 0.0, 1.0);
    res.p_draft = p_d;

    const double acc_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
    const double u_acc = ds41::bverify::philox_verify_uniform_f64(seed, pos, 0u, kEmcAccSalt);
    if (u_acc < acc_prob) {
        res.accepted      = true;
        res.emitted_token = draft_tok;
        return res;
    }

    // Residual r(v) = max(0, p(v) - q(v)) / Z_res sampled via inverse CDF with independent kEmcResSalt.
    double z_res = 0.0;
    for (int32_t v = 0; v < vocab_size; ++v) {
        const double d = target_probs[v] - draft_probs[v];
        if (d > 0.0) z_res += d;
    }
    if (!(z_res > 0.0)) {
        res.accepted      = true;
        res.emitted_token = draft_tok;
        return res;
    }
    const double u_res = ds41::bverify::philox_verify_uniform_f64(seed, pos, 0u, kEmcResSalt) * z_res;
    double cdf = 0.0;
    int32_t chosen = vocab_size - 1;
    for (int32_t v = 0; v < vocab_size; ++v) {
        const double d = target_probs[v] - draft_probs[v];
        if (d > 0.0) {
            cdf += d;
            if (u_res <= cdf) {
                chosen = v;
                break;
            }
        }
    }
    res.accepted      = false;
    res.emitted_token = chosen;
    return res;
}

} // namespace ds41::copy_first
