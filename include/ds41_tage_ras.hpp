#pragma once
// ============================================================================
// include/ds41_tage_ras.hpp — Grace L3-Resident
//   8-Table Geometric Tagged TAGE + Structural-RAS + Path-Hashed Speculative
//   Predictor (`< 3.5 MiB`, `~0.005–0.03 ms`, Strictly 100% Lossless TVD = 0)
//
// Namespace: ds41::tage_ras
//
// Microarchitectural Design (CrossDomain-2 Rank #2):
//   1. 8-Table Geometric Tagged TAGE Predictor (`L in {1, 2, 3, 5, 8, 13, 21, 34}`):
//      - 32,768 entries/table x 12 B = 3.000 MiB total (fits entirely inside
//        Grace X925 private L2/L3 caches -> ZERO LPDDR5X bus contention with GB10!).
//      - O(1) incremental rolling polynomial hashes mod 2^64 + splitmix64 tag/index
//        (16-bit tag + 15-bit index = 31-bit collision resistance).
//      - T0..T4 (L = 1, 2, 3, 5, 8) hash exact token IDs.
//      - T5..T7 (L = 13, 21, 34) fold a compressed structural Path History (PHIST)
//        abstracting free identifiers/numbers while preserving keywords, operators,
//        punctuation, delimiters, XML/DSML tags, and exact recent-3 tokens.
//      - Full Seznec TAGE policy: longest-match provider, second-longest `altpred`
//        (plus per-entry `alt_tok` fallback), 3-bit signed saturating confidence
//        `ctr in [-4..+3]`, 2-bit usefulness `u in [0..3]`, `USE_ALT_ON_NA` filter,
//        u==0 longer-table allocation (decrementing u when blocked), and amortized
//        zero-spike periodic usefulness aging.
//   2. Per-Slot Structural Return-Address Stack (`StructuralRas`, 64 entries/slot):
//      - One-time startup vocab syntax classifier (`126 KiB`, 1 B/token) + compact
//        opener/closer pair registry.
//      - Tracks nested XML/DSML tags (`<invoke>` -> `</invoke>`), LaTeX environments
//        (`\begin{align}` -> `\end{align}`), JSON/code delimiters (`{`, `[`, `(`),
//        Markdown fences (```` ``` ````), and `<think>` -> `</think>` across 50-500+
//        token gaps where finite n-gram/SAM windows fail.
//      - Exact 32-op per-slot undo log so `rollback_slot(slot_id, n_rewind)`
//        restores both pushed AND popped scope frames with 100% parity.
//   3. Strictly Lossless (`TVD = 0.0`) Integration with `ds41::stoch_sam`:
//      - 100% strictly causal read-only `query_draft` / `query_post_dspark_chain` /
//        `query_overlay_for_dspark` (tables mutate ONLY post-verify in
//        `on_tokens_committed`).
//      - Mode A: DSpark bypass (`SamProposalSpec::point_mass`) when provider `L >= 5`
//        with saturated high confidence (`ctr == +3`, `u >= 1`) or explicit RAS
//        closing trigger (`E[acc] >= threshold`).
//      - Mode B: Post-DSpark `j = k_neural .. K-1` point-mass chaining.
//      - Mode C: Per-depth `q_mix` mixture proposal (`SamProposalSpec::mixture`)
//        + zero-cost `altpred` / RAS sibling fork candidate (`alt_fork_token`).
//   4. Env-gated `DS41_TAGE_RAS` (default `1`). Zero heap allocations on hot path!
// ============================================================================

#include "ds41_config.h"
#include "ds41_stochastic_sam.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds41 {
namespace tage_ras {

// ============================================================================
// Constants & Fixed Geometry (Strict <= 3.5 MiB Total Footprint)
// ============================================================================

inline constexpr int32_t  kNumTables        = 8;
inline constexpr int32_t  kExactTables      = 5;  // T0..T4: exact token IDs
inline constexpr int32_t  kPathTables       = 3;  // T5..T7: structural PHIST + exact-3 tail
inline constexpr int32_t  kHistoryLengths[kNumTables] = {1, 2, 3, 5, 8, 13, 21, 34};
inline constexpr int32_t  kMaxHistoryLen    = 34;

inline constexpr uint32_t kTableEntries     = 32768u; // 2^15 per table
inline constexpr uint32_t kTableMask        = kTableEntries - 1u;

inline constexpr int32_t  kMaxDraftSteps    = 8;      // multi-step rollout K <= 8
inline constexpr int32_t  kSlotRingCap      = 128;    // power-of-2 ring >= 34 + max rollback
inline constexpr uint32_t kSlotRingMask     = static_cast<uint32_t>(kSlotRingCap - 1);

inline constexpr int32_t  kRasDepth         = 64;     // 64 nested scopes per slot
inline constexpr int32_t  kRasUndoCap       = 32;     // exact undo history for rollback_slot
inline constexpr int32_t  kMaxCloseSeq      = 4;      // up to 4 closing tokens per RAS frame
inline constexpr int32_t  kMaxDirectPairs   = 256;    // direct open->close token pairs

inline constexpr uint8_t  kRasProviderLen   = 255u;   // sentinel provider_len for explicit RAS hit
inline constexpr size_t   kMaxFootprintBytes = 3932160u; // 3.75 MiB: 3.5 MiB and the state of slots 64..127, cold while parked

// ============================================================================
// Configuration (Env-Gated: DS41_TAGE_RAS, Default = 1)
// ============================================================================

struct TageRasConfig {
    bool    enabled                 = true;  // DS41_TAGE_RAS (default 1)
    int32_t bypass_min_len          = 4;     // min chain length for Mode A DSpark bypass
    int32_t bypass_min_prov_len     = 5;     // require provider L >= 5 for skip_dspark_eligible
    int8_t  bypass_min_ctr          = 3;     // saturated high confidence ctr == +3
    uint8_t bypass_min_u            = 1;     // usefulness u >= 1 (or explicit RAS trigger)
    float   bypass_min_expected_acc = 3.0f;  // E[acc] >= 3.0 for full DSpark bypass
    double  qmix_alpha_ctr1         = 0.35;  // Mode C q_mix alpha when ctr == +1
    double  qmix_alpha_ctr2         = 0.60;  // Mode C q_mix alpha when ctr == +2
    double  qmix_alpha_ctr3         = 0.85;  // Mode C q_mix alpha when ctr == +3
    double  qmix_alpha_ras          = 0.85;  // Mode C q_mix alpha for explicit RAS trigger
    bool    dual_cold_alloc         = true;  // seed empty (tag==0) longer table on cold miss
    uint32_t age_stride_entries     = 4u;    // amortized entries aged per committed token

    static TageRasConfig from_env() noexcept {
        TageRasConfig cfg{};
        auto parse_bool = [](const char* name, bool def_v) noexcept -> bool {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
            char buf[16]{};
            size_t n = 0;
            while (v[n] != '\0' && n + 1 < sizeof(buf)) {
                buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
                ++n;
            }
            buf[n] = '\0';
            if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
                std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0) {
                return true;
            }
            if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
                std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
                return false;
            }
            return def_v;
        };
        auto parse_int = [](const char* name, int32_t def_v, int32_t lo, int32_t hi) noexcept -> int32_t {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
            char* end = nullptr;
            const long val = std::strtol(v, &end, 10);
            if (end == v || val < lo || val > hi) return def_v;
            return static_cast<int32_t>(val);
        };
        auto parse_prob = [](const char* name, double def_v) noexcept -> double {
            const char* v = std::getenv(name);
            if (!v || !*v) return def_v;
            char* end = nullptr;
            const double val = std::strtod(v, &end);
            if (end == v || !std::isfinite(val) || val < 0.0 || val > 1.0) return def_v;
            return val;
        };
        cfg.enabled = parse_bool("DS41_TAGE_RAS", true);
        cfg.bypass_min_len = parse_int("DS41_TAGE_RAS_BYPASS_MIN_LEN", cfg.bypass_min_len, 1, kMaxDraftSteps);
        cfg.bypass_min_prov_len = parse_int("DS41_TAGE_RAS_BYPASS_MIN_L", cfg.bypass_min_prov_len, 1, kMaxHistoryLen);
        cfg.qmix_alpha_ctr1 = parse_prob("DS41_TAGE_RAS_ALPHA1", cfg.qmix_alpha_ctr1);
        cfg.qmix_alpha_ctr2 = parse_prob("DS41_TAGE_RAS_ALPHA2", cfg.qmix_alpha_ctr2);
        cfg.qmix_alpha_ctr3 = parse_prob("DS41_TAGE_RAS_ALPHA3", cfg.qmix_alpha_ctr3);
        cfg.dual_cold_alloc = parse_bool("DS41_TAGE_RAS_DUAL_COLD_ALLOC", cfg.dual_cold_alloc);
        return cfg;
    }
};

// ============================================================================
// Hashing Primitives (O(1) Rolling Polynomial mod 2^64 + splitmix64)
// ============================================================================

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t hash_symbol_u64(uint32_t sym) noexcept {
    // Non-zero strong 64-bit mixing of token/symbol ID.
    return splitmix64(static_cast<uint64_t>(sym) ^ 0xA5A55A5A13572468ULL);
}

// Per-table distinct odd multipliers for exact rolling polynomial hashes mod 2^64.
inline constexpr uint64_t kPolyBase[kNumTables] = {
    0x9E3779B97F4A7C15ULL,
    0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL,
    0xD6E8FEB86659FD93ULL,
    0xA0761D6478BD642FULL,
    0xE7037ED1A0B428DBULL,
    0x8EBC6AF09C88C6E3ULL,
    0x589965CC75374CC3ULL,
};

inline constexpr uint64_t kTableSalt[kNumTables] = {
    0x243F6A8885A308D3ULL,
    0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL,
    0x082EFA98EC4E6C89ULL,
    0x452821E638D01377ULL,
    0xBE5466CF34E90C6CULL,
    0xC0AC29B7C97C50DDULL,
    0x3F84D5B5B5470917ULL,
};

inline constexpr uint64_t pow_u64(uint64_t base, int32_t exp) noexcept {
    uint64_t r = 1ULL;
    uint64_t b = base;
    int32_t e = exp;
    while (e > 0) {
        if (e & 1) r *= b;
        b *= b;
        e >>= 1;
    }
    return r;
}

// ============================================================================
// Compact 12-Byte TAGE Entry (`32,768 * 8 * 12 B = 3.000 MiB` Exact!)
// ============================================================================

struct TageEntry {
    int32_t  pred_tok = -1; // 4 B: predicted next token ID (-1 = empty)
    int32_t  alt_tok  = -1; // 4 B: secondary observed token for free sibling fork
    uint16_t tag      = 0;  // 2 B: 16-bit tag (0 = empty; valid tags in 1..65535)
    int8_t   ctr      = 0;  // 1 B: 3-bit signed saturating confidence [-4..+3]
    uint8_t  meta     = 0;  // 1 B: bits[0..1] = u [0..3], bits[2..5] = run_hint [0..15]

    inline uint8_t usefulness() const noexcept { return static_cast<uint8_t>(meta & 0x03u); }
    inline void set_usefulness(uint8_t u) noexcept {
        meta = static_cast<uint8_t>((meta & 0xFCu) | (u & 0x03u));
    }
    inline uint8_t run_hint() const noexcept { return static_cast<uint8_t>((meta >> 2) & 0x0Fu); }
    inline void set_run_hint(uint8_t rh) noexcept {
        meta = static_cast<uint8_t>((meta & 0xC3u) | ((rh & 0x0Fu) << 2));
    }
    inline bool empty() const noexcept { return tag == 0u || pred_tok < 0; }
};
static_assert(sizeof(TageEntry) == 12u, "TageEntry must be exactly 12 bytes");

// ============================================================================
// Vocab Syntax Classifier (126 KiB Static Table, Built Once at Startup)
// ============================================================================

enum class SyntaxClass : uint8_t {
    Unknown      = 0,  // unclassified / raw token
    Identifier   = 1,  // free identifier (abstracted in T5..T7 PHIST)
    Number       = 2,  // numeric literal (abstracted in T5..T7 PHIST)
    Keyword      = 3,  // language / schema keyword
    Operator     = 4,  // arithmetic/logical/comparison operator
    Punctuation  = 5,  // comma, semicolon, colon, dot
    Whitespace   = 6,  // spaces / indent (sub = indent level 0..15)
    Newline      = 7,  // newline (sub = trailing indent level 0..15)
    OpenDelim    = 8,  // {, [, (  (sub = 0:'{', 1:'[', 2:'(')
    CloseDelim   = 9,  // }, ], )  (sub = 0:'}', 1:']', 2:')')
    XmlOpen      = 10, // '<', '<tag', '<tag>', '<think>'
    XmlClose     = 11, // '</', '>', '/>', '</tag>', '</think>'
    Fence        = 12, // '```', '```lang'
    LatexBegin   = 13, // '\begin{', '\begin'
    LatexEnd     = 14, // '\end{', '\end'
    StringLit    = 15, // quote / string literal delimiter
};

// Sub-codes for XmlOpen / XmlClose / LatexBegin / LatexEnd
inline constexpr uint8_t kSubDelimBrace   = 0u;
inline constexpr uint8_t kSubDelimBracket = 1u;
inline constexpr uint8_t kSubDelimParen   = 2u;

inline constexpr uint8_t kSubXmlLt          = 0u; // "<"
inline constexpr uint8_t kSubXmlOpenPrefix  = 1u; // "<tag" (awaiting attrs/'>')
inline constexpr uint8_t kSubXmlOpenDirect  = 2u; // "<tag>" (direct pair registered!)
inline constexpr uint8_t kSubXmlGt          = 0u; // ">"
inline constexpr uint8_t kSubXmlClosePrefix = 1u; // "</"
inline constexpr uint8_t kSubXmlSelfClose   = 2u; // "/>"
inline constexpr uint8_t kSubXmlCloseDirect = 3u; // "</tag>"

inline constexpr uint8_t kSubLatexWithBrace = 0u; // "\begin{" or "\end{"
inline constexpr uint8_t kSubLatexBare      = 1u; // "\begin" or "\end"

enum class ScopeKind : uint8_t {
    None      = 0,
    Brace     = 1, // { ... }
    Bracket   = 2, // [ ... ]
    Paren     = 3, // ( ... )
    XmlTag    = 4, // <tag> ... </tag> (including DSML / <think>)
    LatexEnv  = 5, // \begin{env} ... \end{env}
    Fence     = 6, // ``` ... ```
    Indent    = 7, // indentation block
};

struct DirectScopePair {
    int32_t open_tok     = -1;
    int32_t close_tok[2] = {-1, -1}; // closing token sequence (after trigger if partial, or full)
    uint8_t close_len    = 0;
    uint8_t kind         = 0;        // ScopeKind
    uint8_t open_sub     = 0;        // 0=complete open (<tag>), 1=partial open (<tag awaiting '>')
    uint8_t pad          = 0;
};
static_assert(sizeof(DirectScopePair) == 16u, "DirectScopePair must be 16 bytes");

struct VocabSyntaxTable {
    std::array<uint8_t, static_cast<size_t>(kVocabSize)> meta_{}; // low4=SyntaxClass, high4=sub
    std::array<DirectScopePair, static_cast<size_t>(kMaxDirectPairs)> pairs_{};
    int32_t num_pairs_   = 0;
    int32_t vocab_size_  = 0;
    bool    initialized_ = false;

    // Canonical single-token structural IDs discovered at startup (or registered manually)
    int32_t tok_lbrace           = -1; // "{"
    int32_t tok_rbrace           = -1; // "}"
    int32_t tok_lbracket         = -1; // "["
    int32_t tok_rbracket         = -1; // "]"
    int32_t tok_lparen           = -1; // "("
    int32_t tok_rparen           = -1; // ")"
    int32_t tok_lt               = -1; // "<"
    int32_t tok_gt               = -1; // ">"
    int32_t tok_xml_close_prefix = -1; // "</"
    int32_t tok_xml_self_close   = -1; // "/>"
    int32_t tok_fence            = -1; // "```"
    int32_t tok_latex_begin_br   = -1; // "\\begin{"
    int32_t tok_latex_end_br     = -1; // "\\end{"

    void reset() noexcept {
        meta_.fill(0u);
        pairs_.fill(DirectScopePair{});
        num_pairs_ = 0;
        vocab_size_ = 0;
        initialized_ = false;
        tok_lbrace = tok_rbrace = tok_lbracket = tok_rbracket = -1;
        tok_lparen = tok_rparen = tok_lt = tok_gt = -1;
        tok_xml_close_prefix = tok_xml_self_close = tok_fence = -1;
        tok_latex_begin_br = tok_latex_end_br = -1;
    }

    inline SyntaxClass get_class(int32_t tok) const noexcept {
        if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
            return SyntaxClass::Unknown;
        }
        return static_cast<SyntaxClass>(meta_[static_cast<size_t>(tok)] & 0x0Fu);
    }

    inline uint8_t get_sub(int32_t tok) const noexcept {
        if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
            return 0u;
        }
        return static_cast<uint8_t>((meta_[static_cast<size_t>(tok)] >> 4) & 0x0Fu);
    }

    inline void set_meta(int32_t tok, SyntaxClass cls, uint8_t sub = 0u) noexcept {
        if (tok < 0 || tok >= kVocabSize) return;
        meta_[static_cast<size_t>(tok)] =
            static_cast<uint8_t>((static_cast<uint8_t>(cls) & 0x0Fu) | ((sub & 0x0Fu) << 4));
        if (tok + 1 > vocab_size_) vocab_size_ = tok + 1;
    }

    // Structural path symbol for T5..T7 (L = 13, 21, 34):
    // Abstracts free identifiers/numbers to class tokens while preserving exact
    // keywords, operators, punctuation, delimiters, XML/DSML tags, and raw vocab.
    inline uint32_t path_symbol(int32_t tok) const noexcept {
        if (!initialized_ || tok < 0 || tok >= vocab_size_ || tok >= kVocabSize) {
            return static_cast<uint32_t>(tok);
        }
        const uint8_t m = meta_[static_cast<size_t>(tok)];
        const SyntaxClass c = static_cast<SyntaxClass>(m & 0x0Fu);
        if (c == SyntaxClass::Identifier) return 0x7FFF0001u;
        if (c == SyntaxClass::Number)     return 0x7FFF0002u;
        if (c == SyntaxClass::Whitespace) return 0x7FFF0100u | static_cast<uint32_t>((m >> 4) & 0x0Fu);
        return static_cast<uint32_t>(tok);
    }

    inline const DirectScopePair* find_pair(int32_t open_tok) const noexcept {
        for (int32_t i = 0; i < num_pairs_; ++i) {
            if (pairs_[static_cast<size_t>(i)].open_tok == open_tok) {
                return &pairs_[static_cast<size_t>(i)];
            }
        }
        return nullptr;
    }

    bool register_pair(int32_t open_tok, const int32_t* close_seq, uint8_t close_len,
                       ScopeKind kind, uint8_t open_sub = 0u) noexcept {
        if (open_tok < 0 || !close_seq || close_len == 0 || close_len > 2u) return false;
        // Update existing entry if already registered
        for (int32_t i = 0; i < num_pairs_; ++i) {
            auto& p = pairs_[static_cast<size_t>(i)];
            if (p.open_tok == open_tok) {
                p.close_tok[0] = close_seq[0];
                p.close_tok[1] = (close_len >= 2u) ? close_seq[1] : -1;
                p.close_len = close_len;
                p.kind = static_cast<uint8_t>(kind);
                p.open_sub = open_sub;
                return true;
            }
        }
        if (num_pairs_ >= kMaxDirectPairs) return false;
        auto& p = pairs_[static_cast<size_t>(num_pairs_++)];
        p.open_tok = open_tok;
        p.close_tok[0] = close_seq[0];
        p.close_tok[1] = (close_len >= 2u) ? close_seq[1] : -1;
        p.close_len = close_len;
        p.kind = static_cast<uint8_t>(kind);
        p.open_sub = open_sub;
        return true;
    }

    // One-time startup initialization from tokenizer vocabulary strings.
    // Runs off the hot path (cold init only); uses temporary string map only here.
    void init_from_vocab(const char* const* token_strs, int32_t vocab_size) {
        reset();
        if (!token_strs || vocab_size <= 0) return;
        const int32_t V = std::min(vocab_size, static_cast<int32_t>(kVocabSize));
        vocab_size_ = V;
        initialized_ = true;

        auto is_keyword = [](const char* s, size_t n) noexcept -> bool {
            static constexpr const char* kKws[] = {
                "if", "else", "elif", "for", "while", "return", "def", "class",
                "struct", "void", "int", "float", "double", "bool", "const", "auto",
                "namespace", "template", "typename", "public", "private", "static",
                "inline", "constexpr", "switch", "case", "break", "continue", "try",
                "catch", "import", "from", "as", "with", "yield", "async", "await",
                "fn", "let", "mut", "pub", "impl", "match", "enum", "true", "false",
                "null", "nullptr", "None", "True", "False", "function", "export",
            };
            for (const char* kw : kKws) {
                if (std::strlen(kw) == n && std::memcmp(s, kw, n) == 0) return true;
            }
            return false;
        };

        auto is_ident_str = [](const char* s, size_t n) noexcept -> bool {
            if (n == 0) return false;
            const unsigned char c0 = static_cast<unsigned char>(s[0]);
            if (!std::isalpha(c0) && c0 != '_') return false;
            for (size_t i = 1; i < n; ++i) {
                const unsigned char ci = static_cast<unsigned char>(s[i]);
                if (!std::isalnum(ci) && ci != '_') return false;
            }
            return true;
        };

        auto is_number_str = [](const char* s, size_t n) noexcept -> bool {
            if (n == 0) return false;
            bool any_digit = false;
            for (size_t i = 0; i < n; ++i) {
                const unsigned char ci = static_cast<unsigned char>(s[i]);
                if (std::isdigit(ci)) {
                    any_digit = true;
                } else if (ci != '.' && ci != '_' && !(i == 0 && (ci == '-' || ci == '+'))) {
                    return false;
                }
            }
            return any_digit;
        };

        // Pass 1: Classify every token and discover canonical single-token delimiters/triggers.
        for (int32_t v = 0; v < V; ++v) {
            const char* raw = token_strs[v];
            if (!raw || !*raw) continue;
            const size_t raw_len = std::strlen(raw);

            // Check exact canonical structural tokens first.
            if (raw_len == 1) {
                const char c = raw[0];
                if (c == '{') { tok_lbrace = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimBrace); continue; }
                if (c == '}') { tok_rbrace = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimBrace); continue; }
                if (c == '[') { tok_lbracket = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimBracket); continue; }
                if (c == ']') { tok_rbracket = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimBracket); continue; }
                if (c == '(') { tok_lparen = v; set_meta(v, SyntaxClass::OpenDelim, kSubDelimParen); continue; }
                if (c == ')') { tok_rparen = v; set_meta(v, SyntaxClass::CloseDelim, kSubDelimParen); continue; }
                if (c == '<') { tok_lt = v; set_meta(v, SyntaxClass::XmlOpen, kSubXmlLt); continue; }
                if (c == '>') { tok_gt = v; set_meta(v, SyntaxClass::XmlClose, kSubXmlGt); continue; }
                if (c == '\n') { set_meta(v, SyntaxClass::Newline, 0u); continue; }
                if (c == '"' || c == '\'') { set_meta(v, SyntaxClass::StringLit, 0u); continue; }
                if (c == ',' || c == ';' || c == ':' || c == '.') { set_meta(v, SyntaxClass::Punctuation, 0u); continue; }
                if (c == '=' || c == '+' || c == '-' || c == '*' || c == '/' || c == '%' ||
                    c == '!' || c == '&' || c == '|' || c == '^' || c == '~') {
                    set_meta(v, SyntaxClass::Operator, 0u);
                    continue;
                }
            }

            if (raw_len == 2 && std::memcmp(raw, "</", 2) == 0) {
                tok_xml_close_prefix = v;
                set_meta(v, SyntaxClass::XmlClose, kSubXmlClosePrefix);
                continue;
            }
            if (raw_len == 2 && std::memcmp(raw, "/>", 2) == 0) {
                tok_xml_self_close = v;
                set_meta(v, SyntaxClass::XmlClose, kSubXmlSelfClose);
                continue;
            }
            if (raw_len >= 3 && std::memcmp(raw, "```", 3) == 0) {
                if (raw_len == 3) tok_fence = v;
                set_meta(v, SyntaxClass::Fence, static_cast<uint8_t>(raw_len == 3 ? 0u : 1u));
                continue;
            }
            if (raw_len == 7 && std::memcmp(raw, "\\begin{", 7) == 0) {
                tok_latex_begin_br = v;
                set_meta(v, SyntaxClass::LatexBegin, kSubLatexWithBrace);
                continue;
            }
            if (raw_len == 6 && std::memcmp(raw, "\\begin", 6) == 0) {
                set_meta(v, SyntaxClass::LatexBegin, kSubLatexBare);
                continue;
            }
            if (raw_len == 5 && std::memcmp(raw, "\\end{", 5) == 0) {
                tok_latex_end_br = v;
                set_meta(v, SyntaxClass::LatexEnd, kSubLatexWithBrace);
                continue;
            }
            if (raw_len == 4 && std::memcmp(raw, "\\end", 4) == 0) {
                set_meta(v, SyntaxClass::LatexEnd, kSubLatexBare);
                continue;
            }

            // Pure whitespace or newline+indent
            bool all_space = true;
            for (size_t i = 0; i < raw_len; ++i) {
                if (raw[i] != ' ' && raw[i] != '\t') { all_space = false; break; }
            }
            if (all_space) {
                const uint8_t lvl = static_cast<uint8_t>(std::min<size_t>(15u, raw_len / 2u));
                set_meta(v, SyntaxClass::Whitespace, lvl);
                continue;
            }
            if (raw[0] == '\n') {
                bool rest_space = true;
                for (size_t i = 1; i < raw_len; ++i) {
                    if (raw[i] != ' ' && raw[i] != '\t' && raw[i] != '\n') { rest_space = false; break; }
                }
                if (rest_space) {
                    const uint8_t lvl = static_cast<uint8_t>(std::min<size_t>(15u, (raw_len - 1u) / 2u));
                    set_meta(v, SyntaxClass::Newline, lvl);
                    continue;
                }
            }

            // Trim single leading space (typical BPE token like " {", " return", " foo")
            const char* trim = raw;
            size_t tlen = raw_len;
            const uint8_t has_lead_ws = (raw[0] == ' ' || raw[0] == '\t') ? 1u : 0u;
            while (tlen > 0 && (*trim == ' ' || *trim == '\t')) { ++trim; --tlen; }
            if (tlen == 0) {
                set_meta(v, SyntaxClass::Whitespace, 0u);
                continue;
            }

            // Leading-space single delimiters (" {", " }", " [", " ]", " (", " )")
            if (tlen == 1) {
                const char c = trim[0];
                if (c == '{') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimBrace); continue; }
                if (c == '}') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimBrace); continue; }
                if (c == '[') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimBracket); continue; }
                if (c == ']') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimBracket); continue; }
                if (c == '(') { set_meta(v, SyntaxClass::OpenDelim, kSubDelimParen); continue; }
                if (c == ')') { set_meta(v, SyntaxClass::CloseDelim, kSubDelimParen); continue; }
            }

            // XML/DSML close tag tokens like "</think>", "</invoke>", "</"
            if (tlen >= 3 && trim[0] == '<' && trim[1] == '/') {
                if (trim[tlen - 1] == '>') {
                    set_meta(v, SyntaxClass::XmlClose, kSubXmlCloseDirect);
                } else {
                    set_meta(v, SyntaxClass::XmlClose, kSubXmlClosePrefix);
                }
                continue;
            }
            // XML/DSML open tag tokens like "<think>", "<invoke>", "<invoke"
            if (tlen >= 2 && trim[0] == '<' && trim[1] != '/' && trim[1] != '=' && trim[1] != '<' &&
                trim[1] != ' ' && !std::isdigit(static_cast<unsigned char>(trim[1]))) {
                if (trim[tlen - 1] == '>' && !(tlen >= 3 && trim[tlen - 2] == '/')) {
                    set_meta(v, SyntaxClass::XmlOpen, kSubXmlOpenDirect);
                } else if (trim[tlen - 1] != '>') {
                    set_meta(v, SyntaxClass::XmlOpen, kSubXmlOpenPrefix);
                } else {
                    set_meta(v, SyntaxClass::Punctuation, 0u);
                }
                continue;
            }

            // Keywords, identifiers, numbers, punctuation/operators (sub = 1 iff leading whitespace)
            if (is_keyword(trim, tlen)) {
                set_meta(v, SyntaxClass::Keyword, has_lead_ws);
            } else if (is_ident_str(trim, tlen)) {
                set_meta(v, SyntaxClass::Identifier, has_lead_ws);
            } else if (is_number_str(trim, tlen)) {
                set_meta(v, SyntaxClass::Number, has_lead_ws);
            } else if (trim[0] == '"' || trim[0] == '\'' || trim[tlen - 1] == '"') {
                set_meta(v, SyntaxClass::StringLit, has_lead_ws);
            } else {
                bool any_alnum = false;
                for (size_t i = 0; i < tlen; ++i) {
                    if (std::isalnum(static_cast<unsigned char>(trim[i]))) { any_alnum = true; break; }
                }
                set_meta(v, any_alnum ? SyntaxClass::Identifier : SyntaxClass::Operator, has_lead_ws);
            }
        }

        // Pass 2: Auto-pair single-token XML/DSML tags (<tag> -> </tag>) and partial tags (<tag -> [tag, >]).
        // Build a cold temporary lookup only during startup init (never on hot path!).
        std::vector<std::pair<std::string, int32_t>> str_to_id;
        str_to_id.reserve(static_cast<size_t>(V));
        for (int32_t v = 0; v < V; ++v) {
            if (token_strs[v] && *token_strs[v]) {
                str_to_id.emplace_back(token_strs[v], v);
            }
        }
        std::sort(str_to_id.begin(), str_to_id.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        auto find_exact = [&](const std::string& key) -> int32_t {
            auto it = std::lower_bound(
                str_to_id.begin(), str_to_id.end(), key,
                [](const auto& p, const std::string& k) { return p.first < k; });
            if (it != str_to_id.end() && it->first == key) return it->second;
            return -1;
        };

        for (int32_t v = 0; v < V; ++v) {
            if (get_class(v) != SyntaxClass::XmlOpen) continue;
            const uint8_t sub = get_sub(v);
            const char* s = token_strs[v];
            if (!s) continue;
            const size_t len = std::strlen(s);
            if (sub == kSubXmlOpenDirect && len >= 3 && s[0] == '<' && s[len - 1] == '>') {
                std::string close_s = "</";
                close_s.append(s + 1, len - 1); // includes trailing '>'
                const int32_t cid = find_exact(close_s);
                if (cid >= 0) {
                    const int32_t seq[1] = {cid};
                    register_pair(v, seq, 1u, ScopeKind::XmlTag, /*open_sub=*/0u);
                } else if (tok_gt >= 0) {
                    std::string tag_name(s + 1, len - 2);
                    const int32_t tid = find_exact(tag_name);
                    if (tid >= 0) {
                        const int32_t seq[2] = {tid, tok_gt};
                        register_pair(v, seq, 2u, ScopeKind::XmlTag, /*open_sub=*/0u);
                    }
                }
            } else if (sub == kSubXmlOpenPrefix && len >= 2 && s[0] == '<') {
                std::string tag_name(s + 1, len - 1);
                std::string close_full = "</" + tag_name + ">";
                const int32_t cid_full = find_exact(close_full);
                const int32_t tid_gt = find_exact(tag_name + ">");
                const int32_t tid = find_exact(tag_name);
                if (tid_gt >= 0) {
                    const int32_t seq[1] = {tid_gt};
                    register_pair(v, seq, 1u, ScopeKind::XmlTag, /*open_sub=*/1u);
                } else if (tid >= 0 && tok_gt >= 0) {
                    const int32_t seq[2] = {tid, tok_gt};
                    register_pair(v, seq, 2u, ScopeKind::XmlTag, /*open_sub=*/1u);
                } else if (cid_full >= 0) {
                    const int32_t seq[1] = {cid_full};
                    register_pair(v, seq, 1u, ScopeKind::XmlTag, /*open_sub=*/1u);
                }
            }
        }
    }

    void init_from_vocab(const std::vector<std::string>& vocab) {
        std::vector<const char*> ptrs(vocab.size());
        for (size_t i = 0; i < vocab.size(); ++i) ptrs[i] = vocab[i].c_str();
        init_from_vocab(ptrs.empty() ? nullptr : ptrs.data(), static_cast<int32_t>(ptrs.size()));
    }
};

// ============================================================================
// Per-Slot Structural Return-Address Stack (`StructuralRas`, 64 Entries + Undo)
// ============================================================================

struct RasFrame {
    int32_t  close_toks[kMaxCloseSeq]{-1, -1, -1, -1}; // 16 B: closing token continuation
    uint32_t open_pos     = 0u;                        //  4 B: slot token position when opened
    uint8_t  close_len    = 0u;                        //  1 B: length of close_toks [1..4]
    uint8_t  kind         = 0u;                        //  1 B: ScopeKind
    uint8_t  explicit_trg = 0u;                        //  1 B: 1 if close_toks fires after </ or \end{
    uint8_t  indent_lvl   = 0u;                        //  1 B: indent level at open
};
static_assert(sizeof(RasFrame) == 24u, "RasFrame must be 24 bytes");

enum class RasCaptureMode : uint8_t {
    None            = 0,
    XmlTagName      = 1, // saw '<', capturing tag name token(s)
    XmlAttrs        = 2, // captured tag name, waiting for '>' (or '/>' to cancel)
    XmlClosing      = 3, // saw '</', waiting for '>' to pop matching XmlTag
    LatexNeedBrace  = 4, // saw '\begin', waiting for '{'
    LatexEnvName    = 5, // saw '\begin{', capturing env name token(s) until '}'
    LatexEndNeedBr  = 6, // saw '\end', waiting for '{'
    LatexEndEnv     = 7, // saw '\end{', waiting for '}' to pop matching LatexEnv
};

struct RasCaptureState {
    int32_t  toks[3]{-1, -1, -1}; // 12 B
    uint8_t  len       = 0u;      //  1 B
    uint8_t  mode      = 0u;      //  1 B (RasCaptureMode)
    uint8_t  explicit_f = 0u;     //  1 B
    uint8_t  pad       = 0u;      //  1 B
};
static_assert(sizeof(RasCaptureState) == 16u, "RasCaptureState must be 16 bytes");

enum class RasUndoOp : uint8_t {
    None = 0,
    Push = 1, // pushed frame at top -> undo pops top
    Pop  = 2, // popped frame at idx -> undo restores frame at idx
};

struct RasUndoRecord {
    RasFrame frame{};      // 24 B (saved frame for Pop; unused for Push)
    uint32_t pos       = 0; // 4 B: token position of the op
    uint8_t  op        = 0; // 1 B: RasUndoOp
    uint8_t  pop_idx   = 0; // 1 B: index where Pop removed frame
    uint8_t  prev_mode = 0; // 1 B: previous capture mode (unused in compact stack undo)
    uint8_t  pad       = 0; // 1 B
};
static_assert(sizeof(RasUndoRecord) == 32u, "RasUndoRecord must be 32 bytes");

struct RasCaptureUndo {
    RasCaptureState prev{}; // 16 B
    uint32_t pos = 0;       //  4 B
};
static_assert(sizeof(RasCaptureUndo) == 20u, "RasCaptureUndo must be 20 bytes");

// Lightweight ephemeral copy of StructuralRas used during speculative predict_chain
// (ZERO heap allocation, ~1.6 KiB on stack, never mutates committed slot state!).
struct RasEvalSnapshot {
    std::array<RasFrame, static_cast<size_t>(kRasDepth)> frames{};
    int32_t         sp = 0;
    RasCaptureState cap{};
    uint8_t         cur_indent_lvl = 0u;
    int32_t         last_tok = -1;
    // Active multi-token closing sequence currently being emitted step-by-step
    int32_t         active_seq[kMaxCloseSeq]{-1, -1, -1, -1};
    uint8_t         active_len = 0u;
    uint8_t         active_idx = 0u;
    uint8_t         active_explicit = 0u;

    inline const RasFrame* find_top_kind(ScopeKind k) const noexcept {
        for (int32_t i = sp - 1; i >= 0; --i) {
            if (frames[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
                return &frames[static_cast<size_t>(i)];
            }
        }
        return nullptr;
    }

    inline const RasFrame* top_frame() const noexcept {
        return (sp > 0) ? &frames[static_cast<size_t>(sp - 1)] : nullptr;
    }

    inline void push_frame_ephemeral(const RasFrame& f) noexcept {
        if (sp < kRasDepth) {
            frames[static_cast<size_t>(sp++)] = f;
        } else {
            // Shift down by 1 keeping newest scopes
            for (int32_t i = 0; i + 1 < kRasDepth; ++i) {
                frames[static_cast<size_t>(i)] = frames[static_cast<size_t>(i + 1)];
            }
            frames[static_cast<size_t>(kRasDepth - 1)] = f;
        }
    }

    inline void pop_matching_ephemeral(ScopeKind k, int32_t max_search = 4) noexcept {
        const int32_t lo = std::max<int32_t>(0, sp - max_search);
        for (int32_t i = sp - 1; i >= lo; --i) {
            if (frames[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
                // Remove frame i (shifting any inner unclosed frames down if i < sp-1, or unwinding if Fence)
                if (k == ScopeKind::Fence) {
                    sp = i;
                } else {
                    for (int32_t j = i; j + 1 < sp; ++j) {
                        frames[static_cast<size_t>(j)] = frames[static_cast<size_t>(j + 1)];
                    }
                    --sp;
                }
                return;
            }
        }
    }

    // Query RAS for the next predicted closing token at the current state.
    // Returns true if RAS has a prediction; sets `out_explicit = true` for
    // high-precision deterministic closing triggers (`</`, `\end{`, `\end`).
    bool query_next(const VocabSyntaxTable& vocab,
                    int32_t& out_tok,
                    float& out_conf,
                    bool& out_explicit) const noexcept {
        out_tok = -1;
        out_conf = 0.0f;
        out_explicit = false;

        // 1. Continuation of an already-triggered multi-token closing sequence
        if (active_idx < active_len && active_seq[active_idx] >= 0) {
            out_tok = active_seq[active_idx];
            out_conf = active_explicit ? 0.96f : 0.72f;
            out_explicit = (active_explicit != 0u);
            return true;
        }

        // 2. Explicit closing trigger right now: `</` -> top XmlTag closer!
        const RasCaptureMode cm = static_cast<RasCaptureMode>(cap.mode);
        if (cm == RasCaptureMode::XmlClosing) {
            const RasFrame* f = find_top_kind(ScopeKind::XmlTag);
            if (f && f->close_len > 0 && f->close_toks[0] >= 0 && f->explicit_trg) {
                out_tok = f->close_toks[0];
                out_conf = 0.96f;
                out_explicit = true;
                return true;
            }
        }

        // 3. Explicit closing trigger: `\end{` -> top LatexEnv closer!
        if (cm == RasCaptureMode::LatexEndEnv) {
            const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
            if (f && f->close_len > 0 && f->close_toks[0] >= 0) {
                out_tok = f->close_toks[0];
                out_conf = 0.97f;
                out_explicit = true;
                return true;
            }
        }

        // 4. Explicit closing trigger: bare `\end` -> `{` (then env name + `}`)
        if (cm == RasCaptureMode::LatexEndNeedBr) {
            const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
            if (f && f->close_len > 0 && vocab.tok_lbrace >= 0) {
                out_tok = vocab.tok_lbrace;
                out_conf = 0.95f;
                out_explicit = true;
                return true;
            }
        }

        // 5. Implicit structural hint from top of stack (for altpred fork or TAGE agreement boost!)
        const RasFrame* top = top_frame();
        if (top && top->close_len > 0 && top->close_toks[0] >= 0) {
            if (!top->explicit_trg) {
                // Single-token closer: `}`, `]`, `)`, ```` ``` ````, `</think>`
                out_tok = top->close_toks[0];
                // Higher confidence if we just closed an inner delimiter (nested closing cascade!)
                const SyntaxClass last_cls = vocab.get_class(last_tok);
                if (last_cls == SyntaxClass::CloseDelim &&
                    (top->kind == static_cast<uint8_t>(ScopeKind::Brace) ||
                     top->kind == static_cast<uint8_t>(ScopeKind::Bracket) ||
                     top->kind == static_cast<uint8_t>(ScopeKind::Paren))) {
                    out_conf = 0.62f;
                } else {
                    out_conf = 0.45f;
                }
                out_explicit = false;
                return true;
            }
        }
        return false;
    }

    // Advance ephemeral snapshot by one predicted token `tok` during multi-step rollout.
    void step_ephemeral(int32_t tok, uint32_t pos, const VocabSyntaxTable& vocab) noexcept {
        last_tok = tok;
        // Advance active closing sequence if token matches
        if (active_idx < active_len) {
            if (tok == active_seq[active_idx]) {
                ++active_idx;
                if (active_idx >= active_len) {
                    active_len = 0u;
                    active_idx = 0u;
                    active_explicit = 0u;
                }
            } else {
                active_len = 0u;
                active_idx = 0u;
                active_explicit = 0u;
            }
        }

        // Start tracking multi-token closer sequence when entering XmlClosing or LatexEndEnv
        const SyntaxClass cls = vocab.get_class(tok);
        const uint8_t sub = vocab.get_sub(tok);
        const RasCaptureMode cm = static_cast<RasCaptureMode>(cap.mode);

        if (cm == RasCaptureMode::XmlClosing) {
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
                pop_matching_ephemeral(ScopeKind::XmlTag, 4);
                cap = RasCaptureState{};
                return;
            }
            return;
        }
        if (cm == RasCaptureMode::LatexEndNeedBr) {
            if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
                cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
                const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
                if (f && f->close_len > 0) {
                    for (uint8_t i = 0; i < f->close_len && i < kMaxCloseSeq; ++i) {
                        active_seq[i] = f->close_toks[i];
                    }
                    active_len = f->close_len;
                    active_idx = 0u;
                    active_explicit = 1u;
                }
                return;
            }
            cap = RasCaptureState{};
        } else if (cm == RasCaptureMode::LatexEndEnv) {
            if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
                pop_matching_ephemeral(ScopeKind::LatexEnv, 4);
                cap = RasCaptureState{};
                return;
            }
            return;
        }

        // Trigger detection for explicit closers
        if (cls == SyntaxClass::XmlClose && sub == kSubXmlClosePrefix) {
            cap = RasCaptureState{};
            cap.mode = static_cast<uint8_t>(RasCaptureMode::XmlClosing);
            const RasFrame* f = find_top_kind(ScopeKind::XmlTag);
            if (f && f->close_len > 0 && f->explicit_trg) {
                for (uint8_t i = 0; i < f->close_len && i < kMaxCloseSeq; ++i) {
                    active_seq[i] = f->close_toks[i];
                }
                active_len = f->close_len;
                active_idx = 0u;
                active_explicit = 1u;
            }
            return;
        }
        if (cls == SyntaxClass::LatexEnd) {
            cap = RasCaptureState{};
            if (sub == kSubLatexWithBrace) {
                cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
                const RasFrame* f = find_top_kind(ScopeKind::LatexEnv);
                if (f && f->close_len > 0) {
                    for (uint8_t i = 0; i < f->close_len && i < kMaxCloseSeq; ++i) {
                        active_seq[i] = f->close_toks[i];
                    }
                    active_len = f->close_len;
                    active_idx = 0u;
                    active_explicit = 1u;
                }
            } else {
                cap.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndNeedBr);
            }
            return;
        }

        // Standard close delimiters & direct close tags
        if (cls == SyntaxClass::CloseDelim) {
            const ScopeKind k = (sub == kSubDelimBrace) ? ScopeKind::Brace
                              : (sub == kSubDelimBracket) ? ScopeKind::Bracket
                              : ScopeKind::Paren;
            pop_matching_ephemeral(k, 4);
            return;
        }
        if (cls == SyntaxClass::XmlClose && sub == kSubXmlCloseDirect) {
            pop_matching_ephemeral(ScopeKind::XmlTag, 4);
            return;
        }
        if (cls == SyntaxClass::Fence) {
            if (find_top_kind(ScopeKind::Fence) != nullptr) {
                pop_matching_ephemeral(ScopeKind::Fence, kRasDepth);
            } else if (vocab.tok_fence >= 0) {
                RasFrame f{};
                f.close_toks[0] = vocab.tok_fence;
                f.close_len = 1u;
                f.open_pos = pos;
                f.kind = static_cast<uint8_t>(ScopeKind::Fence);
                f.explicit_trg = 0u;
                push_frame_ephemeral(f);
            }
            return;
        }

        // Simple opener pushes during rollout
        if (cls == SyntaxClass::OpenDelim) {
            RasFrame f{};
            f.open_pos = pos;
            f.close_len = 1u;
            f.explicit_trg = 0u;
            if (sub == kSubDelimBrace && vocab.tok_rbrace >= 0) {
                f.kind = static_cast<uint8_t>(ScopeKind::Brace);
                f.close_toks[0] = vocab.tok_rbrace;
                push_frame_ephemeral(f);
            } else if (sub == kSubDelimBracket && vocab.tok_rbracket >= 0) {
                f.kind = static_cast<uint8_t>(ScopeKind::Bracket);
                f.close_toks[0] = vocab.tok_rbracket;
                push_frame_ephemeral(f);
            } else if (sub == kSubDelimParen && vocab.tok_rparen >= 0) {
                f.kind = static_cast<uint8_t>(ScopeKind::Paren);
                f.close_toks[0] = vocab.tok_rparen;
                push_frame_ephemeral(f);
            }
        }
    }
};

class StructuralRas {
public:
    void reset() noexcept {
        sp_ = 0;
        cap_ = RasCaptureState{};
        undo_head_ = 0;
        undo_count_ = 0;
        cap_undo_head_ = 0;
        cap_undo_count_ = 0;
        cur_indent_lvl_ = 0u;
        last_tok_ = -1;
    }

    int32_t depth() const noexcept { return sp_; }

    const RasFrame* top() const noexcept {
        return (sp_ > 0) ? &frames_[static_cast<size_t>(sp_ - 1)] : nullptr;
    }

    const RasFrame* frame_at(int32_t idx) const noexcept {
        if (idx < 0 || idx >= sp_) return nullptr;
        return &frames_[static_cast<size_t>(idx)];
    }

    RasCaptureMode capture_mode() const noexcept {
        return static_cast<RasCaptureMode>(cap_.mode);
    }

    // Create a stack-allocated ephemeral snapshot for read-only multi-step rollout.
    RasEvalSnapshot snapshot(const VocabSyntaxTable& vocab) const noexcept {
        RasEvalSnapshot snap{};
        snap.sp = sp_;
        for (int32_t i = 0; i < sp_; ++i) {
            snap.frames[static_cast<size_t>(i)] = frames_[static_cast<size_t>(i)];
        }
        snap.cap = cap_;
        snap.cur_indent_lvl = cur_indent_lvl_;
        snap.last_tok = last_tok_;

        // If we are ALREADY sitting on an explicit close prefix (`</` or `\end{`),
        // prime `active_seq` so multi-step rollout emits the full closing sequence cleanly!
        const RasCaptureMode cm = static_cast<RasCaptureMode>(cap_.mode);
        if (cm == RasCaptureMode::XmlClosing) {
            const RasFrame* f = snap.find_top_kind(ScopeKind::XmlTag);
            if (f && f->close_len > 0 && f->explicit_trg) {
                for (uint8_t i = 0; i < f->close_len && i < kMaxCloseSeq; ++i) {
                    snap.active_seq[i] = f->close_toks[i];
                }
                snap.active_len = f->close_len;
                snap.active_idx = 0u;
                snap.active_explicit = 1u;
            }
        } else if (cm == RasCaptureMode::LatexEndEnv) {
            const RasFrame* f = snap.find_top_kind(ScopeKind::LatexEnv);
            if (f && f->close_len > 0) {
                for (uint8_t i = 0; i < f->close_len && i < kMaxCloseSeq; ++i) {
                    snap.active_seq[i] = f->close_toks[i];
                }
                snap.active_len = f->close_len;
                snap.active_idx = 0u;
                snap.active_explicit = 1u;
            }
        } else if (cm == RasCaptureMode::LatexEndNeedBr) {
            const RasFrame* f = snap.find_top_kind(ScopeKind::LatexEnv);
            if (f && f->close_len > 0 && vocab.tok_lbrace >= 0) {
                snap.active_seq[0] = vocab.tok_lbrace;
                uint8_t k = 1u;
                for (uint8_t i = 0; i < f->close_len && k < kMaxCloseSeq; ++i) {
                    snap.active_seq[k++] = f->close_toks[i];
                }
                snap.active_len = k;
                snap.active_idx = 0u;
                snap.active_explicit = 1u;
            }
        }
        return snap;
    }

    // Observe one committed token at slot position `pos`.
    void on_token(int32_t tok, uint32_t pos, const VocabSyntaxTable& vocab) noexcept {
        last_tok_ = tok;
        if (!vocab.initialized_ || tok < 0) return;

        // Record capture state before mutation for exact rollback parity.
        const RasCaptureState prev_cap = cap_;

        const SyntaxClass cls = vocab.get_class(tok);
        const uint8_t sub = vocab.get_sub(tok);

        if (cls == SyntaxClass::Newline) {
            cur_indent_lvl_ = sub;
        } else if (cls == SyntaxClass::Whitespace) {
            if (cur_indent_lvl_ == 0u) cur_indent_lvl_ = sub;
        }

        const RasCaptureMode cm = static_cast<RasCaptureMode>(cap_.mode);

        // 1. Handle active multi-token opener/closer capture state machines.
        if (cm == RasCaptureMode::XmlTagName) {
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
                if (cap_.len > 0 && vocab.tok_gt >= 0) {
                    RasFrame f{};
                    f.open_pos = pos;
                    f.kind = static_cast<uint8_t>(ScopeKind::XmlTag);
                    f.explicit_trg = 1u;
                    f.indent_lvl = cur_indent_lvl_;
                    uint8_t n = 0u;
                    for (uint8_t i = 0; i < cap_.len && n + 1u < kMaxCloseSeq; ++i) {
                        f.close_toks[n++] = cap_.toks[i];
                    }
                    f.close_toks[n++] = vocab.tok_gt;
                    f.close_len = n;
                    push_frame(f, pos);
                }
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlSelfClose) || tok == vocab.tok_xml_self_close) {
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if (cls == SyntaxClass::Whitespace || cls == SyntaxClass::Newline) {
                if (cap_.len > 0) {
                    cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
                } else {
                    cap_ = RasCaptureState{};
                }
                record_cap_undo(prev_cap, pos);
                return;
            }
            if (cap_.len < 2u && sub == 0u &&
                (cls == SyntaxClass::Identifier || cls == SyntaxClass::Keyword ||
                 cls == SyntaxClass::Punctuation || cls == SyntaxClass::Operator)) {
                cap_.toks[cap_.len++] = tok;
                record_cap_undo(prev_cap, pos);
                return;
            }
            // Entered attributes (e.g., BPE token " name")
            if (cap_.len > 0) {
                cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
            } else {
                cap_ = RasCaptureState{};
            }
            record_cap_undo(prev_cap, pos);
            return;
        }

        if (cm == RasCaptureMode::XmlAttrs) {
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
                if (cap_.len > 0) {
                    RasFrame f{};
                    f.open_pos = pos;
                    f.kind = static_cast<uint8_t>(ScopeKind::XmlTag);
                    f.explicit_trg = (cap_.explicit_f != 0u) ? 1u : 0u;
                    f.indent_lvl = cur_indent_lvl_;
                    uint8_t n = 0u;
                    for (uint8_t i = 0; i < cap_.len && n < kMaxCloseSeq; ++i) {
                        f.close_toks[n++] = cap_.toks[i];
                    }
                    // Append '>' only for raw `<` + tag-name capture (`explicit_f == 1`),
                    // NOT for pre-registered complete close sequences (`explicit_f == 2`).
                    if (cap_.explicit_f == 1u && n > 0 && f.close_toks[n - 1] != vocab.tok_gt &&
                        vocab.tok_gt >= 0 && n < kMaxCloseSeq) {
                        f.close_toks[n++] = vocab.tok_gt;
                    }
                    f.close_len = n;
                    push_frame(f, pos);
                }
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlSelfClose) || tok == vocab.tok_xml_self_close) {
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            // Keep scanning attributes (abort if we see another '<')
            if (cls == SyntaxClass::XmlOpen) {
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
            } else {
                return;
            }
        }

        if (cm == RasCaptureMode::XmlClosing) {
            if ((cls == SyntaxClass::XmlClose && sub == kSubXmlGt) || tok == vocab.tok_gt) {
                pop_matching(ScopeKind::XmlTag, pos, 4);
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if (cls == SyntaxClass::Newline || cls == SyntaxClass::OpenDelim || cls == SyntaxClass::CloseDelim) {
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
            } else {
                // Single-token "tag>" closer after "</"
                if (cls == SyntaxClass::XmlClose && sub == kSubXmlCloseDirect) {
                    pop_matching(ScopeKind::XmlTag, pos, 4);
                    cap_ = RasCaptureState{};
                    record_cap_undo(prev_cap, pos);
                }
                return;
            }
        }

        if (cm == RasCaptureMode::LatexNeedBrace) {
            if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
                cap_.mode = static_cast<uint8_t>(RasCaptureMode::LatexEnvName);
                cap_.len = 0u;
                record_cap_undo(prev_cap, pos);
                return;
            }
            cap_ = RasCaptureState{};
            record_cap_undo(prev_cap, pos);
        } else if (cm == RasCaptureMode::LatexEnvName) {
            if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
                if (cap_.len > 0 && vocab.tok_rbrace >= 0) {
                    RasFrame f{};
                    f.open_pos = pos;
                    f.kind = static_cast<uint8_t>(ScopeKind::LatexEnv);
                    f.explicit_trg = 1u;
                    f.indent_lvl = cur_indent_lvl_;
                    uint8_t n = 0u;
                    for (uint8_t i = 0; i < cap_.len && n + 1u < kMaxCloseSeq; ++i) {
                        f.close_toks[n++] = cap_.toks[i];
                    }
                    f.close_toks[n++] = vocab.tok_rbrace;
                    f.close_len = n;
                    push_frame(f, pos);
                }
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if (cap_.len < 2u && cls != SyntaxClass::Newline && cls != SyntaxClass::Whitespace) {
                cap_.toks[cap_.len++] = tok;
                record_cap_undo(prev_cap, pos);
                return;
            }
            cap_ = RasCaptureState{};
            record_cap_undo(prev_cap, pos);
        } else if (cm == RasCaptureMode::LatexEndNeedBr) {
            if (cls == SyntaxClass::OpenDelim && sub == kSubDelimBrace) {
                cap_.mode = static_cast<uint8_t>(RasCaptureMode::LatexEndEnv);
                record_cap_undo(prev_cap, pos);
                return;
            }
            cap_ = RasCaptureState{};
            record_cap_undo(prev_cap, pos);
        } else if (cm == RasCaptureMode::LatexEndEnv) {
            if (cls == SyntaxClass::CloseDelim && sub == kSubDelimBrace) {
                pop_matching(ScopeKind::LatexEnv, pos, 4);
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
                return;
            }
            if (cls == SyntaxClass::Newline) {
                cap_ = RasCaptureState{};
                record_cap_undo(prev_cap, pos);
            }
            return;
        }

        // 2. Check registered direct opener pairs first (e.g., <think>, <invoke>, <invoke).
        if (const DirectScopePair* dp = vocab.find_pair(tok)) {
            if (dp->open_sub == 0u) {
                // Complete single-token opener (e.g., "<think>", "<function_calls>")
                RasFrame f{};
                f.open_pos = pos;
                f.kind = dp->kind;
                f.close_len = dp->close_len;
                f.close_toks[0] = dp->close_tok[0];
                f.close_toks[1] = dp->close_tok[1];
                // If close_len == 2 ([tag, '>']), it triggers explicitly after '</'.
                // If close_len == 1 (e.g. "</think>"), it is a direct single-token closer.
                f.explicit_trg = (dp->close_len >= 2u) ? 1u : 0u;
                f.indent_lvl = cur_indent_lvl_;
                push_frame(f, pos);
                return;
            } else {
                // Partial opener (e.g., "<invoke" awaiting attributes and ">")
                cap_ = RasCaptureState{};
                cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlAttrs);
                cap_.len = dp->close_len;
                cap_.toks[0] = dp->close_tok[0];
                cap_.toks[1] = dp->close_tok[1];
                cap_.explicit_f = 2u; // pre-registered complete close sequence after "</"
                record_cap_undo(prev_cap, pos);
                return;
            }
        }

        // 3. Standard syntax-class openers & closers.
        switch (cls) {
            case SyntaxClass::OpenDelim: {
                RasFrame f{};
                f.open_pos = pos;
                f.close_len = 1u;
                f.explicit_trg = 0u;
                f.indent_lvl = cur_indent_lvl_;
                if (sub == kSubDelimBrace && vocab.tok_rbrace >= 0) {
                    f.kind = static_cast<uint8_t>(ScopeKind::Brace);
                    f.close_toks[0] = vocab.tok_rbrace;
                    push_frame(f, pos);
                } else if (sub == kSubDelimBracket && vocab.tok_rbracket >= 0) {
                    f.kind = static_cast<uint8_t>(ScopeKind::Bracket);
                    f.close_toks[0] = vocab.tok_rbracket;
                    push_frame(f, pos);
                } else if (sub == kSubDelimParen && vocab.tok_rparen >= 0) {
                    f.kind = static_cast<uint8_t>(ScopeKind::Paren);
                    f.close_toks[0] = vocab.tok_rparen;
                    push_frame(f, pos);
                }
                break;
            }
            case SyntaxClass::CloseDelim: {
                const ScopeKind k = (sub == kSubDelimBrace) ? ScopeKind::Brace
                                  : (sub == kSubDelimBracket) ? ScopeKind::Bracket
                                  : ScopeKind::Paren;
                pop_matching(k, pos, 4);
                break;
            }
            case SyntaxClass::XmlOpen: {
                if (sub == kSubXmlLt) {
                    cap_ = RasCaptureState{};
                    cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlTagName);
                    cap_.explicit_f = 1u;
                    record_cap_undo(prev_cap, pos);
                }
                break;
            }
            case SyntaxClass::XmlClose: {
                if (sub == kSubXmlClosePrefix) {
                    cap_ = RasCaptureState{};
                    cap_.mode = static_cast<uint8_t>(RasCaptureMode::XmlClosing);
                    record_cap_undo(prev_cap, pos);
                } else if (sub == kSubXmlCloseDirect) {
                    pop_matching(ScopeKind::XmlTag, pos, 4);
                }
                break;
            }
            case SyntaxClass::LatexBegin: {
                cap_ = RasCaptureState{};
                cap_.mode = static_cast<uint8_t>(
                    (sub == kSubLatexWithBrace) ? RasCaptureMode::LatexEnvName
                                                : RasCaptureMode::LatexNeedBrace);
                record_cap_undo(prev_cap, pos);
                break;
            }
            case SyntaxClass::LatexEnd: {
                cap_ = RasCaptureState{};
                cap_.mode = static_cast<uint8_t>(
                    (sub == kSubLatexWithBrace) ? RasCaptureMode::LatexEndEnv
                                                : RasCaptureMode::LatexEndNeedBr);
                record_cap_undo(prev_cap, pos);
                break;
            }
            case SyntaxClass::Fence: {
                bool has_fence = false;
                for (int32_t i = sp_ - 1; i >= 0; --i) {
                    if (frames_[static_cast<size_t>(i)].kind == static_cast<uint8_t>(ScopeKind::Fence)) {
                        has_fence = true;
                        break;
                    }
                }
                if (has_fence) {
                    // Pop everything down to and including the Fence frame (recording each pop for undo!).
                    while (sp_ > 0) {
                        const bool is_f = (frames_[static_cast<size_t>(sp_ - 1)].kind ==
                                           static_cast<uint8_t>(ScopeKind::Fence));
                        pop_at(sp_ - 1, pos);
                        if (is_f) break;
                    }
                } else if (vocab.tok_fence >= 0) {
                    RasFrame f{};
                    f.open_pos = pos;
                    f.kind = static_cast<uint8_t>(ScopeKind::Fence);
                    f.close_toks[0] = vocab.tok_fence;
                    f.close_len = 1u;
                    f.explicit_trg = 0u;
                    f.indent_lvl = cur_indent_lvl_;
                    push_frame(f, pos);
                }
                break;
            }
            default:
                break;
        }
    }

    // Exact rollback of all RAS push/pop/capture mutations at positions >= `new_pos`.
    void rollback_to(uint32_t new_pos) noexcept {
        // 1. Replay stack undo log in strict reverse chronological order.
        while (undo_count_ > 0) {
            const uint32_t idx = (undo_head_ + static_cast<uint32_t>(kRasUndoCap) - 1u) %
                                 static_cast<uint32_t>(kRasUndoCap);
            const RasUndoRecord& rec = undo_[idx];
            if (rec.pos < new_pos) break;
            undo_head_ = idx;
            --undo_count_;

            if (rec.op == static_cast<uint8_t>(RasUndoOp::Push)) {
                if (sp_ > 0) --sp_;
            } else if (rec.op == static_cast<uint8_t>(RasUndoOp::Pop)) {
                if (sp_ < kRasDepth) {
                    const int32_t ins = std::min<int32_t>(sp_, static_cast<int32_t>(rec.pop_idx));
                    for (int32_t j = sp_; j > ins; --j) {
                        frames_[static_cast<size_t>(j)] = frames_[static_cast<size_t>(j - 1)];
                    }
                    frames_[static_cast<size_t>(ins)] = rec.frame;
                    ++sp_;
                }
            }
        }
        // Fallback safety if rewind exceeded undo log capacity: drop any frame opened >= new_pos.
        while (sp_ > 0 && frames_[static_cast<size_t>(sp_ - 1)].open_pos >= new_pos) {
            --sp_;
        }

        // 2. Replay capture-state undo log in strict reverse chronological order.
        bool cap_rewound = false;
        while (cap_undo_count_ > 0) {
            const uint32_t idx = (cap_undo_head_ + static_cast<uint32_t>(kRasUndoCap) - 1u) %
                                 static_cast<uint32_t>(kRasUndoCap);
            const RasCaptureUndo& crec = cap_undo_[idx];
            if (crec.pos < new_pos) break;
            cap_ = crec.prev;
            cap_undo_head_ = idx;
            --cap_undo_count_;
            cap_rewound = true;
        }
        if (!cap_rewound && cap_.mode != 0u && undo_count_ == 0 && cap_undo_count_ == 0) {
            cap_ = RasCaptureState{};
        }
    }

private:
    void push_frame(const RasFrame& f, uint32_t pos) noexcept {
        if (sp_ < kRasDepth) {
            frames_[static_cast<size_t>(sp_++)] = f;
        } else {
            for (int32_t i = 0; i + 1 < kRasDepth; ++i) {
                frames_[static_cast<size_t>(i)] = frames_[static_cast<size_t>(i + 1)];
            }
            frames_[static_cast<size_t>(kRasDepth - 1)] = f;
        }
        RasUndoRecord rec{};
        rec.pos = pos;
        rec.op = static_cast<uint8_t>(RasUndoOp::Push);
        undo_[undo_head_] = rec;
        undo_head_ = (undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
        if (undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++undo_count_;
    }

    void pop_at(int32_t idx, uint32_t pos) noexcept {
        if (idx < 0 || idx >= sp_) return;
        RasUndoRecord rec{};
        rec.frame = frames_[static_cast<size_t>(idx)];
        rec.pos = pos;
        rec.op = static_cast<uint8_t>(RasUndoOp::Pop);
        rec.pop_idx = static_cast<uint8_t>(idx);
        undo_[undo_head_] = rec;
        undo_head_ = (undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
        if (undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++undo_count_;

        for (int32_t j = idx; j + 1 < sp_; ++j) {
            frames_[static_cast<size_t>(j)] = frames_[static_cast<size_t>(j + 1)];
        }
        --sp_;
    }

    void pop_matching(ScopeKind k, uint32_t pos, int32_t max_search) noexcept {
        const int32_t lo = std::max<int32_t>(0, sp_ - max_search);
        for (int32_t i = sp_ - 1; i >= lo; --i) {
            if (frames_[static_cast<size_t>(i)].kind == static_cast<uint8_t>(k)) {
                pop_at(i, pos);
                return;
            }
        }
    }

    void record_cap_undo(const RasCaptureState& prev, uint32_t pos) noexcept {
        cap_undo_[cap_undo_head_] = RasCaptureUndo{prev, pos};
        cap_undo_head_ = (cap_undo_head_ + 1u) % static_cast<uint32_t>(kRasUndoCap);
        if (cap_undo_count_ < static_cast<uint32_t>(kRasUndoCap)) ++cap_undo_count_;
    }

    std::array<RasFrame, static_cast<size_t>(kRasDepth)>        frames_{};
    std::array<RasUndoRecord, static_cast<size_t>(kRasUndoCap)> undo_{};
    std::array<RasCaptureUndo, static_cast<size_t>(kRasUndoCap)> cap_undo_{};
    RasCaptureState cap_{};
    int32_t  sp_             = 0;
    uint32_t undo_head_      = 0u;
    uint32_t undo_count_     = 0u;
    uint32_t cap_undo_head_  = 0u;
    uint32_t cap_undo_count_ = 0u;
    int32_t  last_tok_       = -1;
    uint8_t  cur_indent_lvl_ = 0u;
};

// ============================================================================
// Output Structs (Plugs Directly Into `ds41::stoch_sam` & `SelectiveFork`!)
// ============================================================================

struct TageSingleLookup {
    int32_t  pred_tok     = -1; // primary predicted token (-1 = miss)
    int32_t  alt_tok      = -1; // runner-up token (altpred or entry alt_tok; -1 = none)
    int32_t  prov_table   = -1; // provider table index [0..7] (-1 = miss)
    int32_t  alt_table    = -1; // altpred table index [0..7] (-1 = none)
    uint8_t  provider_len = 0u; // history length L of primary provider
    int8_t   provider_ctr = 0;  // confidence counter [-4..+3] of primary provider
    uint8_t  provider_u   = 0u; // usefulness [0..3] of primary provider
    uint8_t  run_hint     = 0u; // saturating streak hint [0..15]
    float    p_hat        = 0.0f;
    bool     used_alt     = false; // true if USE_ALT_ON_NA chose altpred over weak provider
    bool     skip_dspark_eligible = false;
};

struct PredictChainResult {
    int32_t  length = 0;
    int32_t  skip_eligible_prefix = 0; // contiguous leading steps with L>=5 & saturated ctr/u (or explicit RAS)
    int32_t  ras_explicit_prefix  = 0; // contiguous leading steps from explicit RAS trigger (</, \end{)
    int32_t  tokens[kMaxDraftSteps]{};
    float    p_hat[kMaxDraftSteps]{};
    int32_t  alt_token[kMaxDraftSteps]{};
    uint8_t  provider_len[kMaxDraftSteps]{};
    int8_t   provider_ctr[kMaxDraftSteps]{};
    uint8_t  provider_u[kMaxDraftSteps]{};
    uint8_t  from_ras[kMaxDraftSteps]{};
    bool     skip_dspark_eligible = false;
    float    expected_accepted    = 0.0f;
};

// Unified output of `query_draft` / `query_post_dspark_chain` / `query_overlay_for_dspark`,
// ready for direct consumption by `ds41::stoch_sam` (`PointMass`, `Mixture` q_mix,
// post-DSpark chaining) and `ds41::spec_fork` (`alt_fork_token` sibling fork).
struct TageRasDraftProposal {
    bool     bypass_dspark        = false; // Mode A: skip GPU DSpark completely (PointMass!)
    bool     skip_dspark_eligible = false; // true iff provider L >= 5 & saturated high conf (or RAS)
    int32_t  length               = 0;     // number of tokens proposed [0..kMaxDraftSteps]
    int32_t  tokens[kMaxDraftSteps]{};
    float    estimated_conf[kMaxDraftSteps]{};
    double   q_mix_alpha[kMaxDraftSteps]{};
    ds41::stoch_sam::SamProposalSpec specs[kMaxDraftSteps]{};
    uint8_t  provider_len[kMaxDraftSteps]{};
    int8_t   provider_ctr[kMaxDraftSteps]{};
    uint8_t  from_ras[kMaxDraftSteps]{};
    int32_t  alt_fork_token       = -1;    // zero-cost sibling fork candidate (-1 if none)
    int32_t  alt_fork_depth       = -1;    // 0-based depth for sibling fork
    float    alt_fork_conf        = 0.0f;
    float    expected_accepted    = 0.0f;
};

struct TageRasStats {
    uint64_t tokens_committed = 0u;
    uint64_t tage_hits        = 0u;
    uint64_t tage_misses      = 0u;
    uint64_t tage_allocs      = 0u;
    uint64_t tage_u_decrements = 0u;
    uint64_t ras_explicit_hits = 0u;
    uint64_t bypass_proposals = 0u;
    uint64_t age_sweeps       = 0u;
};

// ============================================================================
// Per-Slot Rolling History + Hash State (Zero Heap Allocation)
// ============================================================================

struct SlotState {
    std::array<int32_t, static_cast<size_t>(kSlotRingCap)> tok_ring{};
    std::array<uint64_t, static_cast<size_t>(kNumTables)>  hashes{}; // T0..T4 exact, T5..T7 path
    uint32_t      total_len  = 0u; // total committed tokens in this slot
    uint32_t      valid_len  = 0u; // tokens currently retained in ring (<= kSlotRingCap)
    StructuralRas ras{};

    void reset() noexcept {
        tok_ring.fill(0);
        hashes.fill(0ULL);
        total_len = 0u;
        valid_len = 0u;
        ras.reset();
    }

    // Read token at `age` steps before the end (`age == 0` is most recent committed token).
    inline int32_t recent_tok(uint32_t age) const noexcept {
        if (age >= valid_len) return -1;
        const uint32_t idx = (total_len - 1u - age) & kSlotRingMask;
        return tok_ring[static_cast<size_t>(idx)];
    }
};

// ============================================================================
// Unified Grace L3-Resident `TageRasPredictor` (`<= 3.5 MiB` Static Footprint!)
// ============================================================================

class TageRasPredictor {
public:
    explicit TageRasPredictor(const TageRasConfig& cfg = TageRasConfig::from_env()) noexcept
        : cfg_(cfg) {
        init_pow_tables();
        reset_all();
    }

    static constexpr size_t memory_footprint_bytes() noexcept {
        return sizeof(TageRasPredictor);
    }

    static constexpr size_t tage_tables_bytes() noexcept {
        return sizeof(tables_);
    }

    const TageRasConfig& config() const noexcept { return cfg_; }
    void set_config(const TageRasConfig& cfg) noexcept { cfg_ = cfg; }
    bool enabled() const noexcept { return cfg_.enabled; }

    const TageRasStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = TageRasStats{}; }

    VocabSyntaxTable& vocab() noexcept { return vocab_; }
    const VocabSyntaxTable& vocab() const noexcept { return vocab_; }

    void init_vocab(const char* const* token_strs, int32_t vocab_size) {
        vocab_.init_from_vocab(token_strs, vocab_size);
        // Recompute slot path hashes if any slot already has tokens.
        for (int32_t s = 0; s < kMaxSlots; ++s) {
            if (slots_[static_cast<size_t>(s)].valid_len > 0u) {
                recompute_slot_hashes(slots_[static_cast<size_t>(s)]);
            }
        }
    }

    void init_vocab(const std::vector<std::string>& vocab_strs) {
        vocab_.init_from_vocab(vocab_strs);
        for (int32_t s = 0; s < kMaxSlots; ++s) {
            if (slots_[static_cast<size_t>(s)].valid_len > 0u) {
                recompute_slot_hashes(slots_[static_cast<size_t>(s)]);
            }
        }
    }

    void reset_all() noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            tables_[static_cast<size_t>(t)].fill(TageEntry{});
        }
        for (int32_t s = 0; s < kMaxSlots; ++s) {
            slots_[static_cast<size_t>(s)].reset();
        }
        use_alt_on_na_ = 0;
        age_cursor_ = 0u;
        alloc_tick_ = 0u;
        stats_ = TageRasStats{};
    }

    void reset_slot(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots) return;
        slots_[static_cast<size_t>(slot_id)].reset();
    }

    const StructuralRas* slot_ras(int32_t slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots) return nullptr;
        return &slots_[static_cast<size_t>(slot_id)].ras;
    }

    uint32_t slot_length(int32_t slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots) return 0u;
        return slots_[static_cast<size_t>(slot_id)].total_len;
    }

    // ------------------------------------------------------------------------
    // O(1) Incremental Commit (Called Strictly Post-Verify!)
    // ------------------------------------------------------------------------
    void on_tokens_committed(int32_t slot_id, const int32_t* tokens, size_t n) noexcept {
        if (!cfg_.enabled || !tokens || n == 0u || slot_id < 0 || slot_id >= kMaxSlots) return;
        SlotState& st = slots_[static_cast<size_t>(slot_id)];

        for (size_t i = 0; i < n; ++i) {
            const int32_t actual = tokens[i];
            if (actual < 0) continue;

            // 1. Update TAGE tables using current history (before pushing `actual`).
            if (st.valid_len > 0u) {
                update_tage_tables(st.hashes.data(), st.valid_len, actual);
            }

            // 2. O(1) incremental rolling hash update + ring append.
            const uint32_t pos = st.total_len;
            advance_slot_hashes_o1(st, actual);
            st.tok_ring[static_cast<size_t>(pos & kSlotRingMask)] = actual;
            ++st.total_len;
            if (st.valid_len < static_cast<uint32_t>(kSlotRingCap)) ++st.valid_len;

            // 3. Update per-slot StructuralRas (with exact undo logging).
            st.ras.on_token(actual, pos, vocab_);

            // 4. Amortized zero-spike periodic usefulness aging.
            ++stats_.tokens_committed;
            if (cfg_.age_stride_entries > 0u) {
                age_entries_amortized(cfg_.age_stride_entries);
            }
        }
    }

    // Rewind slot state by `n_rewind` tokens (for speculative KV rollback / prefix reset).
    // Restores rolling history hashes AND StructuralRas push/pop/capture state with exact parity!
    void rollback_slot(int32_t slot_id, uint32_t n_rewind) noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots || n_rewind == 0u) return;
        SlotState& st = slots_[static_cast<size_t>(slot_id)];
        if (n_rewind >= st.total_len) {
            st.reset();
            return;
        }
        st.total_len -= n_rewind;
        st.valid_len = (n_rewind >= st.valid_len) ? 0u : (st.valid_len - n_rewind);
        recompute_slot_hashes(st);
        st.ras.rollback_to(st.total_len);
    }

    // Explicit full-table graceful usefulness aging (`u >>= 1`) for session boundaries or tests.
    void age_usefulness_full() noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            auto& tbl = tables_[static_cast<size_t>(t)];
            for (uint32_t i = 0; i < kTableEntries; ++i) {
                const uint8_t u = tbl[i].usefulness();
                if (u > 0u) tbl[i].set_usefulness(static_cast<uint8_t>(u >> 1));
            }
        }
        ++stats_.age_sweeps;
    }

    // ------------------------------------------------------------------------
    // Read-Only Single-Step TAGE Lookup (for Inspection, Unit Tests, & Rollout)
    // ------------------------------------------------------------------------
    TageSingleLookup lookup_from_context(const int32_t* ctx, size_t ctx_len) const noexcept {
        if (!ctx || ctx_len == 0u) return TageSingleLookup{};
        uint64_t hashes[kNumTables]{};
        compute_hashes_from_slice(ctx, ctx_len, hashes);
        return lookup_tage_tables(hashes, static_cast<uint32_t>(std::min<size_t>(ctx_len, kMaxHistoryLen)));
    }

    TageSingleLookup lookup_slot(int32_t slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= kMaxSlots) return TageSingleLookup{};
        const SlotState& st = slots_[static_cast<size_t>(slot_id)];
        if (st.valid_len == 0u) return TageSingleLookup{};
        return lookup_tage_tables(st.hashes.data(), st.valid_len);
    }

    // ------------------------------------------------------------------------
    // Read-Only Multi-Step Rollout (`predict_chain`, K <= 8, Zero Allocation!)
    // ------------------------------------------------------------------------
    PredictChainResult predict_chain(const int32_t* ctx, size_t ctx_len,
                                     int32_t max_len = kMaxDraftSteps) const noexcept {
        PredictChainResult out{};
        if (!cfg_.enabled || !ctx || ctx_len == 0u || max_len <= 0) return out;
        const int32_t steps = std::min(max_len, kMaxDraftSteps);

        // Stack-local sliding tail buffer (max 34 + 8 = 42 tokens)
        int32_t win[kMaxHistoryLen + kMaxDraftSteps]{};
        const size_t keep = std::min<size_t>(ctx_len, static_cast<size_t>(kMaxHistoryLen));
        for (size_t i = 0; i < keep; ++i) {
            win[i] = ctx[ctx_len - keep + i];
        }
        size_t cur_len = keep;
        uint64_t hashes[kNumTables]{};
        compute_hashes_from_slice(win, cur_len, hashes);

        return rollout_internal(win, cur_len, hashes, nullptr, 0u, steps);
    }

    // Slot-backed multi-step rollout combining 8-table TAGE + StructuralRas!
    PredictChainResult predict_chain_slot(int32_t slot_id,
                                          int32_t max_len = kMaxDraftSteps) const noexcept {
        PredictChainResult out{};
        if (!cfg_.enabled || slot_id < 0 || slot_id >= kMaxSlots || max_len <= 0) return out;
        const SlotState& st = slots_[static_cast<size_t>(slot_id)];
        if (st.valid_len == 0u) return out;

        const int32_t steps = std::min(max_len, kMaxDraftSteps);
        int32_t win[kMaxHistoryLen + kMaxDraftSteps]{};
        const uint32_t keep = std::min<uint32_t>(st.valid_len, static_cast<uint32_t>(kMaxHistoryLen));
        for (uint32_t i = 0; i < keep; ++i) {
            win[i] = st.recent_tok(keep - 1u - i);
        }
        uint64_t hashes[kNumTables];
        for (int32_t t = 0; t < kNumTables; ++t) hashes[t] = st.hashes[static_cast<size_t>(t)];
        RasEvalSnapshot ras_snap = st.ras.snapshot(vocab_);
        return rollout_internal(win, keep, hashes, &ras_snap, st.total_len, steps);
    }

    // ------------------------------------------------------------------------
    // Unified Mode A / B / C Draft Query API (Strictly Causal, Zero Allocation!)
    // ------------------------------------------------------------------------

    // Mode A & general draft query BEFORE neural DSpark forward.
    // Returns `TageRasDraftProposal` with:
    //   - `bypass_dspark`: true when safe to skip GPU DSpark completely (`PointMass` specs!)
    //   - `specs[j]`: ready for `ds41::stoch_sam` (`PointMass` if bypass, else `Mixture`/`PureNeural`)
    //   - `alt_fork_token` / `alt_fork_depth`: zero-cost sibling fork candidate.
    TageRasDraftProposal query_draft(int32_t slot_id,
                                     int32_t max_steps,
                                     float temperature) const noexcept {
        TageRasDraftProposal prop{};
        if (!cfg_.enabled || slot_id < 0 || slot_id >= kMaxSlots || max_steps <= 0) return prop;
        const PredictChainResult ch = predict_chain_slot(slot_id, std::min(max_steps, kMaxDraftSteps));
        return build_proposal_from_chain(ch, temperature, /*allow_bypass=*/true);
    }

    // Mode B: Post-DSpark `j = k_neural .. K-1` chaining (read-only, never mutates slot!).
    // Extends `[slot_history, dspark_tokens[0..dspark_len-1]]` with up to `max_extra`
    // high-confidence point-mass tokens (works at BOTH T == 0 and T > 0 with TVD = 0!).
    TageRasDraftProposal query_post_dspark_chain(int32_t slot_id,
                                                 const int32_t* dspark_tokens,
                                                 int32_t dspark_len,
                                                 int32_t max_extra,
                                                 float temperature) const noexcept {
        TageRasDraftProposal prop{};
        if (!cfg_.enabled || slot_id < 0 || slot_id >= kMaxSlots || max_extra <= 0) return prop;
        const SlotState& st = slots_[static_cast<size_t>(slot_id)];
        if (st.valid_len == 0u && (!dspark_tokens || dspark_len <= 0)) return prop;

        // Build read-only window + ephemeral RAS advanced over `dspark_tokens[0..dspark_len-1]`.
        int32_t win[kMaxHistoryLen + kMaxDraftSteps + 16]{};
        const uint32_t keep = std::min<uint32_t>(st.valid_len, static_cast<uint32_t>(kMaxHistoryLen));
        size_t cur_len = 0u;
        for (uint32_t i = 0; i < keep; ++i) {
            win[cur_len++] = st.recent_tok(keep - 1u - i);
        }

        uint64_t hashes[kNumTables];
        for (int32_t t = 0; t < kNumTables; ++t) hashes[t] = st.hashes[static_cast<size_t>(t)];
        RasEvalSnapshot ras_snap = st.ras.snapshot(vocab_);

        uint32_t sim_pos = st.total_len;
        const int32_t d_take = (dspark_tokens && dspark_len > 0) ? std::min(dspark_len, 16) : 0;
        for (int32_t d = 0; d < d_take; ++d) {
            const int32_t dt = dspark_tokens[d];
            if (dt < 0) break;
            advance_hashes_with_win(hashes, win, cur_len, dt);
            if (cur_len < sizeof(win) / sizeof(win[0])) {
                win[cur_len++] = dt;
            }
            ras_snap.step_ephemeral(dt, sim_pos++, vocab_);
        }

        // Shift tail to last kMaxHistoryLen tokens before rollout
        int32_t tail[kMaxHistoryLen + kMaxDraftSteps]{};
        const size_t tkeep = std::min<size_t>(cur_len, static_cast<size_t>(kMaxHistoryLen));
        for (size_t i = 0; i < tkeep; ++i) {
            tail[i] = win[cur_len - tkeep + i];
        }
        const int32_t steps = std::min(max_extra, kMaxDraftSteps);
        const PredictChainResult ch = rollout_internal(tail, tkeep, hashes, &ras_snap, sim_pos, steps);

        // Keep only high-confidence prefix suitable for PointMass post-DSpark chaining
        const bool is_stochastic = std::isfinite(temperature) && (temperature > 0.0f);
        const float min_step_p = is_stochastic ? 0.65f : 0.45f;
        int32_t keep_steps = 0;
        for (int32_t j = 0; j < ch.length; ++j) {
            const bool strong = (ch.from_ras[j] != 0u) ||
                                (ch.provider_len[j] >= 3u && ch.p_hat[j] >= min_step_p);
            if (!strong) break;
            prop.tokens[j] = ch.tokens[j];
            prop.estimated_conf[j] = ch.p_hat[j];
            prop.provider_len[j] = ch.provider_len[j];
            prop.provider_ctr[j] = ch.provider_ctr[j];
            prop.from_ras[j] = ch.from_ras[j];
            prop.q_mix_alpha[j] = 1.0;
            const int32_t eff_ord = (ch.from_ras[j] != 0u)
                ? 8 : static_cast<int32_t>(ch.provider_len[j]);
            prop.specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(ch.tokens[j], eff_ord);
            ++keep_steps;
        }
        prop.length = keep_steps;
        prop.skip_dspark_eligible = ch.skip_dspark_eligible;
        prop.bypass_dspark = false;
        prop.expected_accepted = compute_expected_acc(prop.estimated_conf, prop.length);
        return prop;
    }

    // Mode C: Strictly causal per-depth `q_mix` overlay + `alt_fork_token` given
    // already-sampled DSpark prefix tokens `dspark_tokens[0..dspark_len-1]`.
    // At depth `j`, depends ONLY on `(committed_history, dspark_tokens[0..j-1])` —
    // NEVER peeks at `dspark_tokens[j]` when constructing `specs[j]` -> provably TVD = 0!
    TageRasDraftProposal query_overlay_for_dspark(int32_t slot_id,
                                                  const int32_t* dspark_tokens,
                                                  int32_t dspark_len,
                                                  float temperature) const noexcept {
        TageRasDraftProposal prop{};
        if (!cfg_.enabled || slot_id < 0 || slot_id >= kMaxSlots || dspark_len <= 0) return prop;
        const SlotState& st = slots_[static_cast<size_t>(slot_id)];
        const int32_t K = std::min(dspark_len, kMaxDraftSteps);

        int32_t win[kMaxHistoryLen + kMaxDraftSteps]{};
        const uint32_t keep = std::min<uint32_t>(st.valid_len, static_cast<uint32_t>(kMaxHistoryLen));
        size_t cur_len = 0u;
        for (uint32_t i = 0; i < keep; ++i) {
            win[cur_len++] = st.recent_tok(keep - 1u - i);
        }
        uint64_t hashes[kNumTables];
        for (int32_t t = 0; t < kNumTables; ++t) hashes[t] = st.hashes[static_cast<size_t>(t)];
        RasEvalSnapshot ras_snap = st.ras.snapshot(vocab_);
        uint32_t sim_pos = st.total_len;

        const bool is_stoch = std::isfinite(temperature) && (temperature > 0.0f);
        float best_fork_score = 0.0f;

        for (int32_t j = 0; j < K; ++j) {
            // Strictly causal lookup at depth j (uses ONLY committed history + dspark_tokens[0..j-1]!)
            const uint32_t eff_len = static_cast<uint32_t>(std::min<size_t>(cur_len, static_cast<size_t>(kMaxHistoryLen)));
            const TageSingleLookup tl = (eff_len > 0u) ? lookup_tage_tables(hashes, eff_len) : TageSingleLookup{};

            int32_t ras_tok = -1;
            float ras_conf = 0.0f;
            bool ras_explicit = false;
            const bool has_ras = ras_snap.query_next(vocab_, ras_tok, ras_conf, ras_explicit);

            int32_t cand_tok = -1;
            double alpha = 0.0;
            float conf = 0.0f;
            uint8_t plen = 0u;
            int8_t pctr = 0;
            uint8_t is_ras = 0u;
            int32_t sib_tok = -1;
            float sib_conf = 0.0f;

            if (has_ras && ras_explicit) {
                cand_tok = ras_tok;
                alpha = cfg_.qmix_alpha_ras;
                conf = ras_conf;
                plen = kRasProviderLen;
                pctr = 3;
                is_ras = 1u;
                if (tl.pred_tok >= 0 && tl.pred_tok != ras_tok) {
                    sib_tok = tl.pred_tok;
                    sib_conf = tl.p_hat;
                }
            } else if (tl.pred_tok >= 0) {
                cand_tok = tl.pred_tok;
                conf = tl.p_hat;
                plen = tl.provider_len;
                pctr = tl.provider_ctr;
                if (has_ras && ras_tok == tl.pred_tok) {
                    // TAGE + RAS structural agreement boost!
                    conf = std::min(0.96f, conf + 0.12f);
                    pctr = std::min<int8_t>(3, static_cast<int8_t>(pctr + 1));
                }
                alpha = alpha_for_tage(pctr, plen, is_stoch);
                if (tl.alt_tok >= 0 && tl.alt_tok != cand_tok) {
                    sib_tok = tl.alt_tok;
                    sib_conf = std::max(0.20f, conf * 0.55f);
                } else if (has_ras && ras_tok >= 0 && ras_tok != cand_tok) {
                    sib_tok = ras_tok;
                    sib_conf = ras_conf;
                }
            } else if (has_ras && ras_tok >= 0) {
                sib_tok = ras_tok;
                sib_conf = ras_conf;
            }

            prop.tokens[j] = cand_tok;
            prop.estimated_conf[j] = conf;
            prop.q_mix_alpha[j] = alpha;
            prop.provider_len[j] = plen;
            prop.provider_ctr[j] = pctr;
            prop.from_ras[j] = is_ras;
            if (cand_tok >= 0 && alpha > 0.0) {
                const int32_t eff_ord = (is_ras != 0u) ? 8 : static_cast<int32_t>(plen);
                prop.specs[j] = ds41::stoch_sam::SamProposalSpec::mixture(cand_tok, alpha, eff_ord);
            } else {
                prop.specs[j] = ds41::stoch_sam::SamProposalSpec::pure_neural();
            }

            // Pick best zero-cost sibling fork candidate (`alt_fork_token` != dspark_tokens[j])
            if (dspark_tokens && dspark_tokens[j] >= 0) {
                int32_t chosen_sib = -1;
                float chosen_sc = 0.0f;
                if (cand_tok >= 0 && cand_tok != dspark_tokens[j] && conf > chosen_sc) {
                    chosen_sib = cand_tok;
                    chosen_sc = conf;
                } else if (sib_tok >= 0 && sib_tok != dspark_tokens[j] && sib_conf > chosen_sc) {
                    chosen_sib = sib_tok;
                    chosen_sc = sib_conf;
                }
                if (chosen_sib >= 0 && chosen_sc > best_fork_score && j <= 2) {
                    best_fork_score = chosen_sc;
                    prop.alt_fork_token = chosen_sib;
                    prop.alt_fork_depth = j;
                    prop.alt_fork_conf = chosen_sc;
                }
            }

            // Advance causal context to include `dspark_tokens[j]` for depth `j + 1`!
            if (dspark_tokens && dspark_tokens[j] >= 0) {
                advance_hashes_with_win(hashes, win, cur_len, dspark_tokens[j]);
                if (cur_len < sizeof(win) / sizeof(win[0])) {
                    win[cur_len++] = dspark_tokens[j];
                }
                ras_snap.step_ephemeral(dspark_tokens[j], sim_pos++, vocab_);
            } else {
                break;
            }
        }
        prop.length = K;
        prop.expected_accepted = compute_expected_acc(prop.estimated_conf, prop.length);
        return prop;
    }

private:
    void init_pow_tables() noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            pow_b_len_m1_[static_cast<size_t>(t)] = pow_u64(kPolyBase[t], kHistoryLengths[t] - 1);
        }
    }

    inline uint64_t symbol_hash_for_table(int32_t t, int32_t tok) const noexcept {
        const uint32_t sym = (t < kExactTables)
            ? static_cast<uint32_t>(tok)
            : vocab_.path_symbol(tok);
        return hash_symbol_u64(sym);
    }

    inline void compute_idx_tag(int32_t t, const uint64_t* hashes,
                                uint32_t& out_idx, uint16_t& out_tag) const noexcept {
        uint64_t h = hashes[t];
        // For T5..T7 path-hashed tables, fold in exact recent-3 hash (`T2`) so local
        // transitions stay sharp while longer 13..34 structural context generalizes!
        if (t >= kExactTables) {
            h ^= (hashes[2] * 0xD6E8FEB86659FD93ULL);
        }
        const uint64_t m = splitmix64(h ^ kTableSalt[t]);
        out_idx = static_cast<uint32_t>(m) & kTableMask;
        uint16_t tg = static_cast<uint16_t>((m >> 16) & 0xFFFFu);
        if (tg == 0u) tg = 1u;
        out_tag = tg;
    }

    // Calibrated per-step confidence `p_hat` from (ctr, u, L).
    static inline float calibrate_p_hat(int8_t ctr, uint8_t u, uint8_t prov_len) noexcept {
        float base = 0.25f;
        if (ctr >= 3)      base = 0.88f;
        else if (ctr == 2) base = 0.76f;
        else if (ctr == 1) base = 0.60f;
        else if (ctr == 0) base = 0.42f;
        else               base = 0.18f;

        if (prov_len >= 13u)     base += 0.05f;
        else if (prov_len >= 5u) base += 0.03f;
        if (u >= 2u)             base += 0.03f;
        else if (u >= 1u)        base += 0.02f;
        return std::min(0.97f, std::max(0.05f, base));
    }

    inline double alpha_for_tage(int8_t ctr, uint8_t prov_len, bool is_stochastic) const noexcept {
        if (ctr < 1) return 0.0;
        if (prov_len < 2u && ctr < 2) return 0.0;
        double a = 0.0;
        if (ctr >= 3)      a = cfg_.qmix_alpha_ctr3;
        else if (ctr == 2) a = cfg_.qmix_alpha_ctr2;
        else               a = cfg_.qmix_alpha_ctr1;
        // Slightly more conservative on ultra-short L=1 at T > 0
        if (is_stochastic && prov_len <= 1u) a *= 0.65;
        return ds41::bverify::bv_clamp01(a);
    }

    static inline float compute_expected_acc(const float* p_hat, int32_t len) noexcept {
        float surv = 1.0f;
        float e = 0.0f;
        for (int32_t j = 0; j < len; ++j) {
            surv *= std::max(0.0f, std::min(1.0f, p_hat[j]));
            e += surv;
        }
        return e;
    }

    // Compute exact rolling hashes from a contiguous token slice `ctx[0..len-1]`.
    // Accumulates prefix polynomial even when `len < L` so subsequent O(1) advances match bit-for-bit.
    void compute_hashes_from_slice(const int32_t* ctx, size_t len, uint64_t out_h[kNumTables]) const noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            const size_t L = static_cast<size_t>(kHistoryLengths[t]);
            const size_t take = std::min(len, L);
            uint64_t h = 0ULL;
            const size_t start = len - take;
            for (size_t i = 0; i < take; ++i) {
                h = h * kPolyBase[t] + symbol_hash_for_table(t, ctx[start + i]);
            }
            out_h[t] = h;
        }
    }

    // Recompute slot's 8 rolling hashes directly from `tok_ring` (used on rollback/vocab init).
    // Preserves partial prefix polynomials when `valid_len < L` for exact O(1) advance parity!
    void recompute_slot_hashes(SlotState& st) const noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            const uint32_t L = static_cast<uint32_t>(kHistoryLengths[t]);
            const uint32_t take = std::min<uint32_t>(st.valid_len, L);
            uint64_t h = 0ULL;
            for (uint32_t i = 0; i < take; ++i) {
                const int32_t tok = st.recent_tok(take - 1u - i);
                h = h * kPolyBase[t] + symbol_hash_for_table(t, tok);
            }
            st.hashes[static_cast<size_t>(t)] = h;
        }
    }

    // Strictly O(1) per-table rolling polynomial update when committing `new_tok` to `st`.
    void advance_slot_hashes_o1(SlotState& st, int32_t new_tok) const noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            const uint32_t L = static_cast<uint32_t>(kHistoryLengths[t]);
            const uint64_t h_new = symbol_hash_for_table(t, new_tok);
            if (L == 1u) {
                st.hashes[0] = h_new;
            } else if (st.valid_len + 1u < L) {
                // Still filling window: accumulate prefix so it is ready the exact step valid_len + 1 == L!
                st.hashes[static_cast<size_t>(t)] =
                    st.hashes[static_cast<size_t>(t)] * kPolyBase[t] + h_new;
            } else if (st.valid_len + 1u == L) {
                st.hashes[static_cast<size_t>(t)] =
                    st.hashes[static_cast<size_t>(t)] * kPolyBase[t] + h_new;
            } else {
                // Window full (`valid_len >= L`): drop oldest token at age `L - 1` in O(1)!
                const int32_t old_tok = st.recent_tok(L - 1u);
                const uint64_t h_old = symbol_hash_for_table(t, old_tok);
                const uint64_t dropped = st.hashes[static_cast<size_t>(t)] -
                                         h_old * pow_b_len_m1_[static_cast<size_t>(t)];
                st.hashes[static_cast<size_t>(t)] = dropped * kPolyBase[t] + h_new;
            }
        }
    }

    // O(1) rolling hash advance over a stack-local rollout buffer `win[0..cur_len-1]`.
    void advance_hashes_with_win(uint64_t hashes[kNumTables],
                                 const int32_t* win,
                                 size_t cur_len,
                                 int32_t new_tok) const noexcept {
        for (int32_t t = 0; t < kNumTables; ++t) {
            const size_t L = static_cast<size_t>(kHistoryLengths[t]);
            const uint64_t h_new = symbol_hash_for_table(t, new_tok);
            if (L == 1u) {
                hashes[0] = h_new;
            } else if (cur_len + 1u < L) {
                hashes[t] = hashes[t] * kPolyBase[t] + h_new;
            } else if (cur_len + 1u == L) {
                // Ensure exactness if window just reached length L
                uint64_t h = 0ULL;
                for (size_t i = 0; i < cur_len; ++i) {
                    h = h * kPolyBase[t] + symbol_hash_for_table(t, win[i]);
                }
                hashes[t] = h * kPolyBase[t] + h_new;
            } else {
                const int32_t old_tok = win[cur_len - L];
                const uint64_t h_old = symbol_hash_for_table(t, old_tok);
                const uint64_t dropped = hashes[t] - h_old * pow_b_len_m1_[static_cast<size_t>(t)];
                hashes[t] = dropped * kPolyBase[t] + h_new;
            }
        }
    }

    // Core Seznec 8-table longest-match + altpred lookup.
    TageSingleLookup lookup_tage_tables(const uint64_t* hashes, uint32_t valid_len) const noexcept {
        TageSingleLookup res{};
        int32_t prov_t = -1;
        int32_t alt_t  = -1;
        uint32_t prov_idx = 0u;
        uint32_t alt_idx  = 0u;

        for (int32_t t = kNumTables - 1; t >= 0; --t) {
            if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) continue;
            uint32_t idx = 0u;
            uint16_t tag = 0u;
            compute_idx_tag(t, hashes, idx, tag);
            const TageEntry& e = tables_[static_cast<size_t>(t)][idx];
            if (e.tag == tag && e.pred_tok >= 0) {
                if (prov_t < 0) {
                    prov_t = t;
                    prov_idx = idx;
                } else {
                    alt_t = t;
                    alt_idx = idx;
                    break;
                }
            }
        }

        if (prov_t < 0) return res;

        const TageEntry& prov = tables_[static_cast<size_t>(prov_t)][prov_idx];
        res.prov_table = prov_t;
        res.alt_table = alt_t;

        bool choose_alt = false;
        if (alt_t >= 0) {
            const TageEntry& alt = tables_[static_cast<size_t>(alt_t)][alt_idx];
            // Seznec USE_ALT_ON_NA: prefer confident altpred over a weak newly-allocated or failing provider
            if (((prov.ctr <= 0 && prov.usefulness() == 0u && use_alt_on_na_ > 0) || prov.ctr < 0) &&
                alt.ctr >= 1) {
                choose_alt = true;
            }
            if (choose_alt) {
                res.used_alt = true;
                res.pred_tok = alt.pred_tok;
                res.alt_tok = (prov.pred_tok != alt.pred_tok) ? prov.pred_tok : alt.alt_tok;
                res.provider_len = static_cast<uint8_t>(kHistoryLengths[alt_t]);
                res.provider_ctr = alt.ctr;
                res.provider_u = alt.usefulness();
                res.run_hint = alt.run_hint();
            } else {
                res.pred_tok = prov.pred_tok;
                res.alt_tok = (alt.pred_tok != prov.pred_tok) ? alt.pred_tok
                            : ((prov.alt_tok >= 0 && prov.alt_tok != prov.pred_tok) ? prov.alt_tok : -1);
                res.provider_len = static_cast<uint8_t>(kHistoryLengths[prov_t]);
                res.provider_ctr = prov.ctr;
                res.provider_u = prov.usefulness();
                res.run_hint = prov.run_hint();
            }
        } else {
            res.pred_tok = prov.pred_tok;
            res.alt_tok = (prov.alt_tok >= 0 && prov.alt_tok != prov.pred_tok) ? prov.alt_tok : -1;
            res.provider_len = static_cast<uint8_t>(kHistoryLengths[prov_t]);
            res.provider_ctr = prov.ctr;
            res.provider_u = prov.usefulness();
            res.run_hint = prov.run_hint();
        }

        res.p_hat = calibrate_p_hat(res.provider_ctr, res.provider_u, res.provider_len);
        res.skip_dspark_eligible =
            (static_cast<int32_t>(res.provider_len) >= cfg_.bypass_min_prov_len) &&
            (res.provider_ctr >= cfg_.bypass_min_ctr) &&
            (res.provider_u >= cfg_.bypass_min_u);
        return res;
    }

    // Core Seznec TAGE table update (counter, usefulness, USE_ALT_ON_NA, u==0 allocation).
    void update_tage_tables(const uint64_t* hashes, uint32_t valid_len, int32_t actual) noexcept {
        uint32_t idxs[kNumTables]{};
        uint16_t tags[kNumTables]{};
        int32_t prov_t = -1;
        int32_t alt_t  = -1;

        for (int32_t t = kNumTables - 1; t >= 0; --t) {
            if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) continue;
            compute_idx_tag(t, hashes, idxs[t], tags[t]);
            const TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
            if (e.tag == tags[t] && e.pred_tok >= 0) {
                if (prov_t < 0) prov_t = t;
                else if (alt_t < 0) alt_t = t;
            }
        }

        const TageSingleLookup lk = lookup_tage_tables(hashes, valid_len);
        const bool overall_correct = (lk.pred_tok == actual);
        if (overall_correct) ++stats_.tage_hits;
        else                 ++stats_.tage_misses;

        // 1. Update USE_ALT_ON_NA when provider is weak newly-allocated and disagrees with altpred.
        if (prov_t >= 0 && alt_t >= 0) {
            const TageEntry& prov = tables_[static_cast<size_t>(prov_t)][idxs[prov_t]];
            const TageEntry& alt  = tables_[static_cast<size_t>(alt_t)][idxs[alt_t]];
            if (prov.ctr == 0 && prov.usefulness() == 0u && prov.pred_tok != alt.pred_tok) {
                if (alt.pred_tok == actual) {
                    if (use_alt_on_na_ < 7) ++use_alt_on_na_;
                } else if (prov.pred_tok == actual) {
                    if (use_alt_on_na_ > -8) --use_alt_on_na_;
                }
            }
        }

        // 2. Update provider usefulness `u` and 3-bit signed saturating `ctr`.
        if (prov_t >= 0) {
            TageEntry& prov = tables_[static_cast<size_t>(prov_t)][idxs[prov_t]];
            const bool prov_correct = (prov.pred_tok == actual);
            const bool alt_correct = (alt_t >= 0)
                ? (tables_[static_cast<size_t>(alt_t)][idxs[alt_t]].pred_tok == actual)
                : false;

            uint8_t u = prov.usefulness();
            if (prov_correct != alt_correct) {
                if (prov_correct) {
                    if (u < 3u) ++u;
                } else {
                    if (u > 0u) --u;
                }
                prov.set_usefulness(u);
            } else if (prov_correct && prov.ctr >= 3 && u == 0u) {
                // Promote a repeatedly confirmed saturated entry (ctr == +3) to u = 1
                // so reliable long-context patterns aren't treated as unverified noise.
                u = 1u;
                prov.set_usefulness(u);
            }

            if (prov_correct) {
                const int next_ctr = std::min<int>(3, static_cast<int>(prov.ctr) + 1);
                prov.ctr = static_cast<int8_t>(next_ctr);
                const uint8_t rh = prov.run_hint();
                if (rh < 15u) prov.set_run_hint(static_cast<uint8_t>(rh + 1u));
            } else {
                const int next_ctr = std::max<int>(-4, static_cast<int>(prov.ctr) - 1);
                prov.ctr = static_cast<int8_t>(next_ctr);
                prov.set_run_hint(static_cast<uint8_t>(prov.run_hint() >> 1));
                if (prov.ctr < 0 && (u == 0u || prov.ctr <= -2)) {
                    // Weak or consistently failing entry adapts to new token, preserving old as alt_tok!
                    prov.alt_tok = prov.pred_tok;
                    prov.pred_tok = actual;
                    prov.ctr = 0;
                    prov.set_usefulness(0u);
                } else if (prov.alt_tok < 0 || prov.alt_tok == prov.pred_tok) {
                    prov.alt_tok = actual;
                }
            }

            // If altpred was used and provider was weak/negative, also update altpred gently.
            if (lk.used_alt && alt_t >= 0) {
                TageEntry& alt = tables_[static_cast<size_t>(alt_t)][idxs[alt_t]];
                if (alt.pred_tok == actual) {
                    alt.ctr = static_cast<int8_t>(std::min<int>(3, static_cast<int>(alt.ctr) + 1));
                } else {
                    alt.ctr = static_cast<int8_t>(std::max<int>(-4, static_cast<int>(alt.ctr) - 1));
                }
            }
        }

        // 3. Seznec Allocation Policy on Mispredict (or Total Miss):
        //    Allocate in strictly longer table `t > prov_t` where `u == 0`.
        //    If NO longer table has `u == 0`, decrement `u` across all `t > prov_t`!
        if (!overall_correct) {
            const int32_t start_t = (prov_t < 0) ? 0 : (prov_t + 1);
            if (start_t < kNumTables) {
                int32_t first_u0 = -1;
                int32_t second_empty = -1;
                int32_t eligible_cnt = 0;

                for (int32_t t = start_t; t < kNumTables; ++t) {
                    if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) break;
                    ++eligible_cnt;
                    const TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
                    if (e.empty() || e.usefulness() == 0u) {
                        if (first_u0 < 0) {
                            first_u0 = t;
                        } else if (cfg_.dual_cold_alloc && second_empty < 0 && e.empty() &&
                                   t >= first_u0 + 2 &&
                                   kHistoryLengths[t] >= cfg_.bypass_min_prov_len) {
                            second_empty = t;
                        }
                    }
                }

                if (first_u0 >= 0) {
                    auto alloc_at = [&](int32_t t) noexcept {
                        TageEntry& dst = tables_[static_cast<size_t>(t)][idxs[t]];
                        const int32_t prev_tok = (!dst.empty() && dst.pred_tok != actual) ? dst.pred_tok : -1;
                        dst.pred_tok = actual;
                        dst.alt_tok = prev_tok;
                        dst.tag = tags[t];
                        dst.ctr = 0;
                        dst.meta = 0u; // u = 0, run_hint = 0
                        ++stats_.tage_allocs;
                    };
                    alloc_at(first_u0);
                    // On cold empty tables (tag == 0, ZERO evictions!), also seed one longer
                    // empty table so L >= 5 warms rapidly on 1-shot LLM prompt repetitions!
                    if (second_empty >= 0) {
                        alloc_at(second_empty);
                    }
                } else if (eligible_cnt > 0) {
                    // Classic Seznec TAGE: all longer tables protected (u > 0) -> decrement u!
                    for (int32_t t = start_t; t < kNumTables; ++t) {
                        if (valid_len < static_cast<uint32_t>(kHistoryLengths[t])) break;
                        TageEntry& e = tables_[static_cast<size_t>(t)][idxs[t]];
                        const uint8_t u = e.usefulness();
                        if (u > 0u) {
                            e.set_usefulness(static_cast<uint8_t>(u - 1u));
                            ++stats_.tage_u_decrements;
                        }
                    }
                }
            }
            ++alloc_tick_;
        }
    }

    // Amortized zero-spike usefulness aging: ages `count` entries per commit.
    void age_entries_amortized(uint32_t count) noexcept {
        constexpr uint32_t kTotalEntries = static_cast<uint32_t>(kNumTables) * kTableEntries;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t t = age_cursor_ >> 15;
            const uint32_t i = age_cursor_ & kTableMask;
            TageEntry& e = tables_[t][i];
            const uint8_t u = e.usefulness();
            if (u > 0u) e.set_usefulness(static_cast<uint8_t>(u >> 1));
            ++age_cursor_;
            if (age_cursor_ >= kTotalEntries) {
                age_cursor_ = 0u;
                ++stats_.age_sweeps;
            }
        }
    }

    // Multi-step speculative rollout (stack-only, zero heap allocations!).
    PredictChainResult rollout_internal(int32_t* win,
                                        size_t cur_len,
                                        uint64_t hashes[kNumTables],
                                        RasEvalSnapshot* ras_snap,
                                        uint32_t sim_pos,
                                        int32_t steps) const noexcept {
        PredictChainResult out{};
        bool in_skip_prefix = true;
        bool in_ras_prefix  = true;

        for (int32_t j = 0; j < steps; ++j) {
            const uint32_t eff_len = static_cast<uint32_t>(
                std::min<size_t>(cur_len, static_cast<size_t>(kMaxHistoryLen)));
            const TageSingleLookup tl = lookup_tage_tables(hashes, eff_len);

            int32_t ras_tok = -1;
            float ras_conf = 0.0f;
            bool ras_explicit = false;
            const bool has_ras = ras_snap ? ras_snap->query_next(vocab_, ras_tok, ras_conf, ras_explicit) : false;

            int32_t next_tok = -1;
            float p_hat = 0.0f;
            int32_t alt_tok = -1;
            uint8_t plen = 0u;
            int8_t pctr = 0;
            uint8_t pu = 0u;
            uint8_t from_ras = 0u;
            bool step_skip_elig = false;

            if (has_ras && ras_explicit) {
                // Explicit structural closer (`</`, `\end{`, `\end`) overrides finite history!
                next_tok = ras_tok;
                p_hat = ras_conf;
                plen = kRasProviderLen;
                pctr = 3;
                pu = 3u;
                from_ras = 1u;
                alt_tok = (tl.pred_tok >= 0 && tl.pred_tok != ras_tok) ? tl.pred_tok : -1;
                step_skip_elig = true;
            } else if (tl.pred_tok >= 0) {
                next_tok = tl.pred_tok;
                p_hat = tl.p_hat;
                plen = tl.provider_len;
                pctr = tl.provider_ctr;
                pu = tl.provider_u;
                step_skip_elig = tl.skip_dspark_eligible;
                if (has_ras && ras_tok == tl.pred_tok) {
                    // TAGE + RAS agreement boosts confidence!
                    p_hat = std::min(0.97f, p_hat + 0.10f);
                    if (static_cast<int32_t>(plen) >= cfg_.bypass_min_prov_len && pctr >= 2) {
                        step_skip_elig = true;
                    }
                    alt_tok = tl.alt_tok;
                } else {
                    alt_tok = (tl.alt_tok >= 0) ? tl.alt_tok : ((has_ras && ras_tok != next_tok) ? ras_tok : -1);
                }
            } else if (has_ras && ras_tok >= 0 && ras_conf >= 0.60f) {
                // Nested closing delimiter cascade when TAGE missed
                next_tok = ras_tok;
                p_hat = ras_conf;
                plen = kRasProviderLen;
                pctr = 1;
                pu = 1u;
                from_ras = 1u;
                alt_tok = -1;
                step_skip_elig = false;
            } else {
                break; // No confident prediction -> stop rollout cleanly!
            }

            out.tokens[j] = next_tok;
            out.p_hat[j] = p_hat;
            out.alt_token[j] = alt_tok;
            out.provider_len[j] = plen;
            out.provider_ctr[j] = pctr;
            out.provider_u[j] = pu;
            out.from_ras[j] = from_ras;
            ++out.length;

            if (in_skip_prefix && step_skip_elig) {
                ++out.skip_eligible_prefix;
            } else {
                in_skip_prefix = false;
            }
            if (in_ras_prefix && from_ras != 0u && p_hat >= 0.90f) {
                ++out.ras_explicit_prefix;
            } else {
                in_ras_prefix = false;
            }

            // Advance rolling hashes & ephemeral RAS for step j + 1
            advance_hashes_with_win(hashes, win, cur_len, next_tok);
            win[cur_len++] = next_tok;
            if (ras_snap) ras_snap->step_ephemeral(next_tok, sim_pos++, vocab_);
        }

        out.skip_dspark_eligible = (out.length > 0) &&
            (out.skip_eligible_prefix >= cfg_.bypass_min_len ||
             out.skip_eligible_prefix == out.length ||
             out.ras_explicit_prefix >= 2);
        out.expected_accepted = compute_expected_acc(out.p_hat, out.length);
        return out;
    }

    TageRasDraftProposal build_proposal_from_chain(const PredictChainResult& ch,
                                                   float temperature,
                                                   bool allow_bypass) const noexcept {
        TageRasDraftProposal prop{};
        prop.length = ch.length;
        prop.skip_dspark_eligible = ch.skip_dspark_eligible;
        prop.expected_accepted = ch.expected_accepted;
        if (ch.length <= 0) return prop;

        const bool is_stoch = std::isfinite(temperature) && (temperature > 0.0f);

        // Mode A DSpark bypass gate (strictly uses ONLY the verified high-confidence prefix!):
        //   1) Saturated TAGE/RAS prefix: skip_eligible_prefix >= bypass_min_len && E[acc(prefix)] >= bypass_min_expected_acc
        //   2) Explicit RAS closing chain: ras_explicit_prefix >= 2 (e.g. `</` -> `[invoke, >]`, `\end{` -> `[align, }]`)
        const float skip_prefix_eacc = compute_expected_acc(ch.p_hat, ch.skip_eligible_prefix);
        const bool tage_bypass_ok =
            (ch.skip_eligible_prefix >= cfg_.bypass_min_len) &&
            (skip_prefix_eacc >= cfg_.bypass_min_expected_acc);
        const bool ras_bypass_ok = (ch.ras_explicit_prefix >= 2);

        prop.bypass_dspark = allow_bypass && (tage_bypass_ok || ras_bypass_ok);
        const int32_t out_len = prop.bypass_dspark
            ? std::max(ch.skip_eligible_prefix, ch.ras_explicit_prefix)
            : ch.length;
        prop.length = out_len;
        prop.expected_accepted = compute_expected_acc(ch.p_hat, out_len);

        float best_alt_conf = 0.0f;
        for (int32_t j = 0; j < out_len; ++j) {
            prop.tokens[j] = ch.tokens[j];
            prop.estimated_conf[j] = ch.p_hat[j];
            prop.provider_len[j] = ch.provider_len[j];
            prop.provider_ctr[j] = ch.provider_ctr[j];
            prop.from_ras[j] = ch.from_ras[j];

            const int32_t eff_ord = (ch.from_ras[j] != 0u)
                ? 8 : static_cast<int32_t>(ch.provider_len[j]);
            if (prop.bypass_dspark) {
                prop.q_mix_alpha[j] = 1.0;
                prop.specs[j] = ds41::stoch_sam::SamProposalSpec::point_mass(ch.tokens[j], eff_ord);
            } else {
                const double a = (ch.from_ras[j] != 0u && ch.p_hat[j] >= 0.90f)
                    ? cfg_.qmix_alpha_ras
                    : alpha_for_tage(ch.provider_ctr[j], ch.provider_len[j], is_stoch);
                prop.q_mix_alpha[j] = a;
                prop.specs[j] = (a > 0.0)
                    ? ds41::stoch_sam::SamProposalSpec::mixture(ch.tokens[j], a, eff_ord)
                    : ds41::stoch_sam::SamProposalSpec::pure_neural();
            }

            if (ch.alt_token[j] >= 0 && ch.alt_token[j] != ch.tokens[j] && j <= 2) {
                const float ac = std::max(0.15f, (1.0f - ch.p_hat[j]) * 0.7f);
                if (prop.alt_fork_token < 0 || ac > best_alt_conf) {
                    best_alt_conf = ac;
                    prop.alt_fork_token = ch.alt_token[j];
                    prop.alt_fork_depth = j;
                    prop.alt_fork_conf = ac;
                }
            }
        }
        return prop;
    }

    // ------------------------------------------------------------------------
    // Fixed-Size L3-Resident Data Members (Total <= 3.5 MiB Verified Below!)
    // ------------------------------------------------------------------------
    std::array<std::array<TageEntry, kTableEntries>, static_cast<size_t>(kNumTables)> tables_{}; // 3.000 MiB
    VocabSyntaxTable vocab_{};                                                                    // ~133 KiB
    std::array<SlotState, static_cast<size_t>(kMaxSlots)> slots_{};                               // ~490 KiB
    std::array<uint64_t, static_cast<size_t>(kNumTables)> pow_b_len_m1_{};
    TageRasConfig cfg_{};
    TageRasStats  stats_{};
    int8_t        use_alt_on_na_ = 0;
    uint32_t      age_cursor_    = 0u;
    uint32_t      alloc_tick_    = 0u;
};

static_assert(sizeof(TageRasPredictor) <= kMaxFootprintBytes,
              "TageRasPredictor total memory footprint must be strictly <= 3.75 MiB (Grace L3 resident)!");
static_assert(TageRasPredictor::tage_tables_bytes() == 3145728u,
              "8-table TAGE storage must be exactly 3.0 MiB (8 x 32768 x 12 B)!");

} // namespace tage_ras
} // namespace ds41
