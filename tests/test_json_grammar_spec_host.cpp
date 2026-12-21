#include "ds41_fast.h"
#include "ds41_grammar_mask.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

// Minimal deterministic finite-state JSON-object grammar for C++ host verification:
//   Optional thinking phase (defer_until == kThinkEnd), then strict JSON object `{"a":<digit>}`
//   Token table (vocab_size = 128, cleanly divisible by TP4 world_size = 4 => V_local = 32):
//     1  = EOS
//     10 = '{'
//     42 = '"a"'  (rank 1 shard: [32..64))
//     74 = ':'    (rank 2 shard: [64..96))
//     98 = '1'    (rank 3 shard: [96..128))
//     99 = '2'    (rank 3 shard: [96..128))
//     12 = '}'    (rank 0 shard: [0..32))
//     15 = 'X'    (always invalid inside JSON; valid while thinking)
//     50 = 't'    (thinking token)
//     80 = '</think>' (defer_until trigger)
constexpr int32_t kTestVocab   = 128;
constexpr int32_t kTokEos      = 1;
constexpr int32_t kTokLBrace   = 10;
constexpr int32_t kTokRBrace   = 12;
constexpr int32_t kTokBad      = 15;
constexpr int32_t kTokKeyA     = 42;
constexpr int32_t kTokThink    = 50;
constexpr int32_t kTokColon    = 74;
constexpr int32_t kTokThinkEnd = 80;
constexpr int32_t kTokDigit1   = 98;
constexpr int32_t kTokDigit2   = 99;

struct ToyGrammarCtx {
    int  state       = 0;     // 0:expect '{', 1:expect '"a"', 2:expect ':', 3:expect '1'|'2', 4:expect '}', 5:complete
    bool armed       = true;
    int32_t defer_tok = -1;
    std::atomic<int>* destroy_count = nullptr;
    int build_calls  = 0;
    int advance_calls = 0;

    static void set_bit(uint32_t* mask, uint32_t words, int32_t tid) {
        const uint32_t u = static_cast<uint32_t>(tid);
        if ((u >> 5) < words) {
            mask[u >> 5] |= (1u << (u & 31u));
        }
    }

    static bool fill_allowed(int st, uint32_t* mask, uint32_t words) {
        std::memset(mask, 0, static_cast<size_t>(words) * sizeof(uint32_t));
        switch (st) {
            case 0: set_bit(mask, words, kTokLBrace); return true;
            case 1: set_bit(mask, words, kTokKeyA);   return true;
            case 2: set_bit(mask, words, kTokColon);  return true;
            case 3:
                set_bit(mask, words, kTokDigit1);
                set_bit(mask, words, kTokDigit2);
                return true;
            case 4: set_bit(mask, words, kTokRBrace); return true;
            default: return false;
        }
    }

    static int step_state(int st, int32_t tok) {
        if (st == 0 && tok == kTokLBrace) return 1;
        if (st == 1 && tok == kTokKeyA)   return 2;
        if (st == 2 && tok == kTokColon)  return 3;
        if (st == 3 && (tok == kTokDigit1 || tok == kTokDigit2)) return 4;
        if (st == 4 && tok == kTokRBrace) return 5;
        return -1;
    }

    static int32_t c_build(
        void* user_ctx,
        const int32_t* draft_tokens,
        size_t num_drafts,
        uint32_t vocab_words,
        uint32_t* out_masks,
        uint8_t* out_row_active
    ) {
        auto* self = static_cast<ToyGrammarCtx*>(user_ctx);
        self->build_calls++;
        const size_t m = num_drafts + 1u;
        std::memset(out_row_active, 0, m);
        std::memset(out_masks, 0, m * static_cast<size_t>(vocab_words) * sizeof(uint32_t));

        int  st    = self->state;
        bool armed = self->armed;
        if (armed) {
            if (fill_allowed(st, out_masks, vocab_words)) {
                out_row_active[0] = 1u;
            } else {
                return 0;
            }
        }
        for (size_t i = 0u; i < num_drafts; ++i) {
            const int32_t d = draft_tokens[i];
            if (!armed) {
                if (self->defer_tok >= 0 && d == self->defer_tok) {
                    armed = true;
                }
            } else {
                const int ns = step_state(st, d);
                if (ns < 0 || ns == 5) {
                    break; // rejected or complete mid-round
                }
                st = ns;
            }
            if (armed) {
                if (fill_allowed(st, out_masks + (i + 1u) * static_cast<size_t>(vocab_words), vocab_words)) {
                    out_row_active[i + 1u] = 1u;
                } else {
                    break;
                }
            }
        }
        return 0;
    }

    static int32_t c_advance(void* user_ctx, const int32_t* tokens, size_t num_tokens) {
        auto* self = static_cast<ToyGrammarCtx*>(user_ctx);
        self->advance_calls++;
        for (size_t i = 0u; i < num_tokens; ++i) {
            const int32_t tok = tokens[i];
            if (!self->armed) {
                if (self->defer_tok >= 0 && tok == self->defer_tok) {
                    self->armed = true;
                }
                continue;
            }
            const int ns = step_state(self->state, tok);
            if (ns < 0) return ds41::grammar::kAdvanceDeadEnd;
            self->state = ns;
            if (ns == 5) return ds41::grammar::kAdvanceComplete;
        }
        return ds41::grammar::kAdvanceContinue;
    }

    static void c_destroy(void* user_ctx) {
        auto* self = static_cast<ToyGrammarCtx*>(user_ctx);
        if (self->destroy_count) self->destroy_count->fetch_add(1);
        delete self;
    }

    static ds41_grammar_hooks_t make_hooks(int32_t defer_tok, std::atomic<int>* destroy_ctr) {
        auto* ctx = new ToyGrammarCtx{};
        ctx->defer_tok     = defer_tok;
        ctx->armed         = (defer_tok < 0);
        ctx->destroy_count = destroy_ctr;
        ds41_grammar_hooks_t h{};
        h.user_ctx           = ctx;
        h.build_verify_masks = &ToyGrammarCtx::c_build;
        h.advance_committed  = &ToyGrammarCtx::c_advance;
        h.destroy            = &ToyGrammarCtx::c_destroy;
        return h;
    }
};

void test_controller_raii_and_wire_packing() {
    std::atomic<int> destroyed{0};
    {
        ds41::grammar::GrammarController gc;
        assert(!gc.active());
        auto h1 = ToyGrammarCtx::make_hooks(-1, &destroyed);
        assert(gc.install(&h1));
        assert(gc.active());
        // Move construction transfers ownership without double-destroy
        ds41::grammar::GrammarController gc2(std::move(gc));
        assert(!gc.active());
        assert(gc2.active());
        assert(destroyed.load() == 0);
        // Replace destroys old ctx exactly once
        auto h2 = ToyGrammarCtx::make_hooks(-1, &destroyed);
        assert(gc2.install(&h2));
        assert(destroyed.load() == 1);
        // Invalid hooks rejected without destroying existing
        ds41_grammar_hooks_t bad{};
        assert(!gc2.install(&bad));
        assert(destroyed.load() == 1);
        // Null clears and destroys h2
        assert(gc2.install(nullptr));
        assert(destroyed.load() == 2);
    }
    assert(destroyed.load() == 2);

    // Compact active-row wire packing round-trip
    const uint32_t words = ds41::grammar::vocab_words(ds41::kVocabSize);
    ds41::grammar::StagedGrammarMasks src;
    src.reset(6, words);
    src.row_active[1] = 1u;
    src.row_active[4] = 1u;
    src.row_ptr(1)[0] = 0xDEADBEEFu;
    src.row_ptr(1)[words - 1] = 0x12345678u;
    src.row_ptr(4)[17] = 0xCAFEBABEu;
    assert(src.active_row_count() == 2);
    assert(src.packed_wire_bytes() == 6u + 2u * static_cast<size_t>(words) * sizeof(uint32_t));

    std::vector<uint8_t> wire(src.packed_wire_bytes());
    src.pack_wire_payload(wire.data());

    ds41::grammar::StagedGrammarMasks dst;
    assert(dst.unpack_wire_payload(6, words, wire.data(), wire.size()));
    assert(dst.row_active == src.row_active);
    assert(dst.masks == src.masks);
    // Truncated payload must fail closed
    assert(!dst.unpack_wire_payload(6, words, wire.data(), wire.size() - 1u));
}

void test_ced_forced_token_predicate_integration() {
    const uint32_t words = ds41::grammar::vocab_words(kTestVocab);
    std::vector<uint32_t> m_forced0(words, 0u);
    std::vector<uint32_t> m_forced1(words, 0u);
    std::vector<uint32_t> m_multi(words, 0u);
    ToyGrammarCtx::set_bit(m_forced0.data(), words, kTokLBrace);
    ToyGrammarCtx::set_bit(m_forced1.data(), words, kTokKeyA);
    ToyGrammarCtx::set_bit(m_multi.data(), words, kTokDigit1);
    ToyGrammarCtx::set_bit(m_multi.data(), words, kTokDigit2);

    assert(ds41::grammar::find_single_forced_token(m_forced0.data(), kTestVocab) == kTokLBrace);
    assert(ds41::grammar::find_single_forced_token(m_forced1.data(), kTestVocab) == kTokKeyA);
    assert(ds41::grammar::find_single_forced_token(m_multi.data(), kTestVocab) == -1);

    int32_t cur_tok = -1, next_tok = -1;
    assert(ds41::grammar::row_pair_ced_half_depth_eligible(
        m_forced0.data(), m_forced1.data(), kTestVocab, /*needs_full_logits=*/false, &cur_tok, &next_tok));
    assert(cur_tok == kTokLBrace && next_tok == kTokKeyA);
    // Disabled when full logits are requested or when next token has >=2 choices
    assert(!ds41::grammar::row_pair_ced_half_depth_eligible(
        m_forced0.data(), m_forced1.data(), kTestVocab, /*needs_full_logits=*/true));
    assert(!ds41::grammar::row_pair_ced_half_depth_eligible(
        m_forced0.data(), m_multi.data(), kTestVocab, /*needs_full_logits=*/false));
}

void test_tp4_sharded_masked_argmax_0ulp_parity_and_fault_guard() {
    const uint32_t words = ds41::grammar::vocab_words(kTestVocab);
    std::vector<float> logits(kTestVocab, 0.0f);
    for (int i = 0; i < kTestVocab; ++i) {
        logits[static_cast<size_t>(i)] = static_cast<float>((i * 37) % 100) * 0.1f - 5.0f;
    }
    // Put highest unconstrained logit on disallowed kTokBad (rank 0), while ONLY kTokColon (rank 2) is allowed!
    logits[kTokBad]   = 25.0f;
    logits[kTokColon] = -3.5f;
    std::vector<uint32_t> mask(words, 0u);
    ToyGrammarCtx::set_bit(mask.data(), words, kTokColon); // ONLY rank 2 has an allowed token!

    for (float temp : {0.0f, 0.7f, 1.0f}) {
        ds41::SampleParams sp{12345ULL, temp, 1.0f, 0};
        auto r1 = ds41::grammar::sample_masked_token_exact(logits.data(), kTestVocab, 77ULL, sp, mask.data(), words, 1);
        auto r4 = ds41::grammar::sample_masked_token_exact(logits.data(), kTestVocab, 77ULL, sp, mask.data(), words, 4);
        assert(!r1.faulted && !r4.faulted);
        assert(r1.token_id == kTokColon && r4.token_id == kTokColon);
        assert(r1.score == r4.score);
    }

    // All-zero mask must fault cleanly across both W=1 and W=4
    std::vector<uint32_t> empty_mask(words, 0u);
    ds41::SampleParams sp0{1ULL, 0.0f, 1.0f, 0};
    assert(ds41::grammar::sample_masked_token_exact(logits.data(), kTestVocab, 1ULL, sp0, empty_mask.data(), words, 4).faulted);

    // NaN logit in another rank's shard must still trigger numerical quarantine!
    logits[120] = std::numeric_limits<float>::quiet_NaN();
    assert(ds41::grammar::sample_masked_token_exact(logits.data(), kTestVocab, 1ULL, sp0, mask.data(), words, 4).faulted);

    // P2-03: Pin `run_spec_verify_step_reference` Philox position to production anchor `committed_prefix.size() - 1`!
    {
        std::atomic<int> pin_d{0};
        ds41::grammar::GrammarController pin_g;
        auto pin_h = ToyGrammarCtx::make_hooks(-1, &pin_d);
        assert(pin_g.install(&pin_h));
        // Advance to digit position (`{"a":`) where both kTokDigit1 (98) and kTokDigit2 (99) are allowed
        const int32_t pref[3] = {kTokLBrace, kTokKeyA, kTokColon};
        assert(pin_g.advance_committed(pref, 3u) == ds41::grammar::kAdvanceContinue);
        const std::vector<int32_t> committed = {0, 5, kTokLBrace, kTokKeyA, kTokColon}; // anchor pos == 4
        const uint64_t expected_anchor_pos = static_cast<uint64_t>(committed.size() - 1u);
        std::vector<float> flat(static_cast<size_t>(kTestVocab), 0.0f);
        flat[kTokDigit1] = 1.0f;
        flat[kTokDigit2] = 1.0f;
        std::vector<uint32_t> dmask(words, 0u);
        dmask[kTokDigit1 >> 5] |= 1u << (kTokDigit1 & 31);
        dmask[kTokDigit2 >> 5] |= 1u << (kTokDigit2 & 31);
        // Find a seed where anchor_pos vs anchor_pos+1 disagree so any position shift is caught!
        uint64_t test_seed = 1ULL;
        int32_t expected_tok = -1;
        for (; test_seed < 256ULL; ++test_seed) {
            const ds41::SampleParams spt{test_seed, 1.0f, 1.0f, 0};
            const int32_t t_anchor = ds41::grammar::sample_masked_token_exact(
                flat.data(), kTestVocab, expected_anchor_pos, spt, dmask.data(), words, 4).token_id;
            const int32_t t_shifted = ds41::grammar::sample_masked_token_exact(
                flat.data(), kTestVocab, expected_anchor_pos + 1ULL, spt, dmask.data(), words, 4).token_id;
            if (t_anchor != t_shifted) {
                expected_tok = t_anchor;
                break;
            }
        }
        assert(expected_tok == kTokDigit1 || expected_tok == kTokDigit2);
        const ds41::SampleParams spt{test_seed, 1.0f, 1.0f, 0};
        auto pin_res = ds41::grammar::run_spec_verify_step_reference(
            pin_g, committed, {}, kTestVocab, spt, 4, kTokEos, 4,
            [&](const std::vector<int32_t>&, std::vector<float>& out) { out = flat; });
        assert(pin_res.emitted.size() == 1u && pin_res.emitted[0] == expected_tok);
    }
}

void test_exact_equivalence_m1_vs_m6_tp4_with_rejection_and_think() {
    // Prefix-dependent deterministic logits oracle
    auto logits_fn = [](const std::vector<int32_t>& seq, std::vector<float>& out) {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (int32_t t : seq) {
            h = (h * 11400714819323198485ULL) ^ static_cast<uint64_t>(t + 7);
        }
        for (int i = 0; i < kTestVocab; ++i) {
            uint64_t x = h + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            out[static_cast<size_t>(i)] = static_cast<float>(x & 0xFFFFu) / 65535.0f * 4.0f - 2.0f;
        }
        // Poison any row after a closing '}' with NaN to prove unreachable bonus rows
        // NEVER fault an already-completed structured document (P2-01)!
        if (!seq.empty() && seq.back() == kTokRBrace) {
            out[0] = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        // Make unconstrained model want kTokBad everywhere inside JSON so masking is truly exercised!
        out[kTokBad] = 30.0f;
        if (seq.size() == 2u) {
            out[kTokThink] = 40.0f;
        } else if (seq.size() == 3u) {
            out[kTokThinkEnd] = 40.0f;
        }
    };

    const int32_t defer_cases[2] = {-1, kTokThinkEnd};
    const float   temp_cases[2]  = {0.0f, 1.0f};
    const int     world_cases[2] = {1, 4};

    for (int32_t defer_tok : defer_cases) {
        for (float temp : temp_cases) {
            for (int world : world_cases) {
                std::atomic<int> d1{0}, d6{0};
                ds41::grammar::GrammarController g1, g6;
                auto h1 = ToyGrammarCtx::make_hooks(defer_tok, &d1);
                auto h6 = ToyGrammarCtx::make_hooks(defer_tok, &d6);
                assert(g1.install(&h1));
                assert(g6.install(&h6));

                const ds41::SampleParams sp{0xCAFE0001ULL + static_cast<uint64_t>(world), temp, 1.0f, 0};

                // Run M=1 reference
                std::vector<int32_t> seq1 = {0, 5};
                std::vector<int32_t> out1;
                for (int step = 0; step < 20; ++step) {
                    auto res = ds41::grammar::run_spec_verify_step_reference(
                        g1, seq1, {}, kTestVocab, sp, 32 - static_cast<int32_t>(out1.size()),
                        kTokEos, world, logits_fn);
                    for (int32_t tok : res.emitted) {
                        out1.push_back(tok);
                        seq1.push_back(tok);
                    }
                    if (res.finished) {
                        assert(res.finish_reason == 1u);
                        break;
                    }
                }

                // Run M=6 speculative with mixed right + wrong drafts (forcing rejection rollback
                // AND mid-round </think> arming AND mid-round completion truncation with poisoned bonus row!)
                std::vector<int32_t> seq6 = {0, 5};
                std::vector<int32_t> out6;
                int total_acc = 0;
                bool saw_mid_round_complete = false;
                const int32_t expected_digit = out1[out1.size() - 2u];
                for (int step = 0; step < 20; ++step) {
                    std::vector<int32_t> drafts;
                    if (step == 0 && defer_tok == kTokThinkEnd) {
                        // Mid-round </think> arming + valid JSON drafts + wrong draft at j=4!
                        // Accepts 4 drafts ({think, </think>, {, "a"}), rejects kTokBad -> emits ':' correction!
                        drafts = {kTokThink, kTokThinkEnd, kTokLBrace, kTokKeyA, kTokBad};
                    } else if (step == 0) {
                        // Valid prefix + wrong draft at j=2 (triggers exact rollback!)
                        // Accepts 2 drafts ({, "a"}), rejects kTokBad -> emits ':' correction!
                        drafts = {kTokLBrace, kTokKeyA, kTokBad, expected_digit, kTokRBrace};
                    } else {
                        // Step 1 starts right after ':' -> draft matching digit + closing '}' + garbage!
                        // Must accept BOTH digit and '}', complete mid-round, and ignore poisoned bonus row!
                        drafts = {expected_digit, kTokRBrace, kTokBad, kTokBad, kTokBad};
                    }
                    auto res = ds41::grammar::run_spec_verify_step_reference(
                        g6, seq6, drafts, kTestVocab, sp, 32 - static_cast<int32_t>(out6.size()),
                        kTokEos, world, logits_fn);
                    total_acc += res.accepted_drafts;
                    if (step == 1) {
                        assert(res.accepted_drafts == 2);
                        assert(res.emitted.size() == 2u);
                        assert(res.emitted[0] == expected_digit);
                        assert(res.emitted[1] == kTokRBrace);
                        assert(res.finished && res.finish_reason == 1u);
                        saw_mid_round_complete = true;
                    }
                    for (int32_t tok : res.emitted) {
                        out6.push_back(tok);
                        seq6.push_back(tok);
                    }
                    if (res.finished) {
                        assert(res.finish_reason == 1u);
                        break;
                    }
                }

                assert(saw_mid_round_complete);
                assert(out6 == out1);
                assert(total_acc >= (defer_tok == kTokThinkEnd ? 6 : 4));
                // Verify exact JSON suffix after optional </think>
                const size_t start = (defer_tok == kTokThinkEnd) ? 2u : 0u;
                assert(out6.size() == start + 5u);
                if (defer_tok == kTokThinkEnd) {
                    assert(out6[0] == kTokThink);
                    assert(out6[1] == kTokThinkEnd);
                }
                assert(out6[start + 0] == kTokLBrace);
                assert(out6[start + 1] == kTokKeyA);
                assert(out6[start + 2] == kTokColon);
                assert(out6[start + 3] == kTokDigit1 || out6[start + 3] == kTokDigit2);
                assert(out6[start + 4] == kTokRBrace);
            }
        }
    }
}

void test_mock_engine_c_api_grammar_lifecycle() {
    ds41_init_cfg_t cfg{};
    cfg.abi_version   = DS41_ABI_VERSION;
    cfg.rank          = 0;
    cfg.world_size    = 1;
    cfg.max_model_len = 4096;
    cfg.kv_pool_tokens = 8192;
    cfg.max_slots     = 4;

    ds41_engine_t* eng = nullptr;
    assert(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);

    ds41_engine_info_t info{};
    assert(ds41_engine_info(eng, &info) == DS41_OK);
    assert((info.capabilities & DS41_CAP_GRAMMAR_MASK) != 0ULL);

    // Not found when request_id does not exist
    std::atomic<int> d_ctr{0};
    auto h_nf = ToyGrammarCtx::make_hooks(-1, &d_ctr);
    assert(ds41_engine_set_request_grammar(eng, 9999ULL, &h_nf) == DS41_ERR_NOT_FOUND);
    assert(d_ctr.load() == 0); // engine must NOT destroy on failure
    ToyGrammarCtx::c_destroy(h_nf.user_ctx);
    assert(d_ctr.load() == 1);

    // Submit request, attach grammar, verify completion and destroy-on-finish
    ds41_req_params_t p{};
    p.request_id = 42ULL;
    p.seed       = 7ULL;
    p.temperature = 0.0f;
    p.top_p      = 1.0f;
    p.max_tokens = 16;
    const int32_t prompt[2] = {0, 10};
    assert(ds41_engine_submit(eng, &p, prompt, 2) == DS41_OK);
    auto h_ok = ToyGrammarCtx::make_hooks(-1, &d_ctr);
    assert(ds41_engine_set_request_grammar(eng, 42ULL, &h_ok) == DS41_OK);

    std::vector<int32_t> emitted;
    bool finished = false;
    for (int step = 0; step < 16 && !finished; ++step) {
        ds41_step_token_t out[8]{};
        size_t n = 0;
        assert(ds41_engine_step(eng, out, 8, &n) == DS41_OK);
        for (size_t i = 0; i < n; ++i) {
            if (out[i].request_id == 42ULL) {
                emitted.push_back(out[i].token_id);
                if (out[i].is_finished) {
                    assert(out[i].finish_reason == 1u);
                    finished = true;
                }
            }
        }
    }
    assert(finished);
    assert(emitted.size() == 5u);
    assert(emitted[0] == kTokLBrace && emitted[1] == kTokKeyA && emitted[2] == kTokColon &&
           (emitted[3] == kTokDigit1 || emitted[3] == kTokDigit2) && emitted[4] == kTokRBrace);
    assert(d_ctr.load() == 2); // destroy called automatically when finished!

    // P1-03 & P2-12: Reject self-reinstall and non-null user_ctx with null destroy!
    {
        std::atomic<int> guard_ctr{0};
        ds41::grammar::GrammarController gc;
        auto h_nodest = ToyGrammarCtx::make_hooks(-1, &guard_ctr);
        h_nodest.destroy = nullptr;
        assert(!gc.install(&h_nodest));
        assert(guard_ctr.load() == 0);
        ToyGrammarCtx::c_destroy(h_nodest.user_ctx);
        assert(guard_ctr.load() == 1);

        auto h_self = ToyGrammarCtx::make_hooks(-1, &guard_ctr);
        assert(gc.install(&h_self));
        assert(!gc.install(&h_self)); // self-reinstall rejected without destroying live ctx
        assert(guard_ctr.load() == 1);
        gc.reset();
        assert(guard_ctr.load() == 2);
    }

    // P0-01 & P2-06: Throwing foreign C++ callbacks must NEVER terminate the process, and
    // unexpected advance_committed return codes must fail closed (`kAdvanceDeadEnd`)!
    {
        static auto throw_build = [](void*, const int32_t*, size_t, uint32_t, uint32_t*, uint8_t*) -> int32_t {
            throw std::bad_alloc();
        };
        static auto throw_adv = [](void*, const int32_t*, size_t) -> int32_t {
            throw std::runtime_error("boom advance");
        };
        static auto bad_rc_adv = [](void*, const int32_t*, size_t) -> int32_t {
            return -2;
        };
        static auto pos_rc_adv = [](void*, const int32_t*, size_t) -> int32_t {
            return 7;
        };
        static auto throw_dest = [](void* ctx) {
            delete static_cast<int*>(ctx);
            throw std::runtime_error("boom destroy");
        };

        ds41_grammar_hooks_t h_throw{};
        h_throw.user_ctx           = new int(1);
        h_throw.build_verify_masks = +throw_build;
        h_throw.advance_committed  = +throw_adv;
        h_throw.destroy            = +throw_dest;

        ds41::grammar::GrammarController gc;
        assert(gc.install(&h_throw));
        uint32_t m_buf[2]{};
        uint8_t  act[1]{};
        assert(!gc.build_verify_masks(nullptr, 0u, 2u, m_buf, act));
        int32_t tok = 10;
        assert(gc.advance_committed(&tok, 1u) == ds41::grammar::kAdvanceDeadEnd);
        gc.reset(); // throwing destroy must be contained and state detached!
        assert(!gc.active());

        ds41_grammar_hooks_t h_rc{};
        h_rc.user_ctx           = nullptr;
        h_rc.build_verify_masks = +throw_build;
        h_rc.advance_committed  = +bad_rc_adv;
        h_rc.destroy            = nullptr;
        assert(gc.install(&h_rc));
        assert(gc.advance_committed(&tok, 1u) == ds41::grammar::kAdvanceDeadEnd);
        h_rc.advance_committed  = +pos_rc_adv;
        assert(gc.install(&h_rc));
        assert(gc.advance_committed(&tok, 1u) == ds41::grammar::kAdvanceDeadEnd);
    }

    // P2-01: Direct restrictive-mask mock ABI probe (ONLY token 128799 allowed) MUST emit 128799!
    {
        struct OnlyThinkEndCtx {
            int seen_tok = -1;
            static int32_t c_build(void*, const int32_t*, size_t nd, uint32_t words, uint32_t* m, uint8_t* act) {
                std::memset(m, 0, (nd + 1u) * words * sizeof(uint32_t));
                std::memset(act, 0, nd + 1u);
                const uint32_t tid = 128799u;
                m[tid >> 5u] = 1u << (tid & 31u);
                act[0] = 1u;
                return 0;
            }
            static int32_t c_adv(void* ctx, const int32_t* toks, size_t n) {
                auto* self = static_cast<OnlyThinkEndCtx*>(ctx);
                if (n > 0) self->seen_tok = toks[0];
                return (n == 1 && toks[0] == 128799) ? 1 : -1;
            }
            static void c_dest(void* ctx) { delete static_cast<OnlyThinkEndCtx*>(ctx); }
        };
        auto* ctx = new OnlyThinkEndCtx();
        ds41_grammar_hooks_t h_only{ctx, &OnlyThinkEndCtx::c_build, &OnlyThinkEndCtx::c_adv, &OnlyThinkEndCtx::c_dest};
        p.request_id = 44ULL;
        p.max_tokens = 4;
        assert(ds41_engine_submit(eng, &p, prompt, 2) == DS41_OK);
        assert(ds41_engine_set_request_grammar(eng, 44ULL, &h_only) == DS41_OK);
        bool done_only = false;
        for (int step = 0; step < 4 && !done_only; ++step) {
            ds41_step_token_t out[4]{};
            size_t n = 0;
            assert(ds41_engine_step(eng, out, 4, &n) == DS41_OK);
            for (size_t i = 0; i < n; ++i) {
                if (out[i].request_id == 44ULL) {
                    assert(out[i].token_id == 128799);
                    assert(out[i].is_finished == 1u && out[i].finish_reason == 1u);
                    done_only = true;
                }
            }
        }
        assert(done_only);
    }

    // Abort-all destroys attached grammar ctx cleanly
    p.request_id = 43ULL;
    assert(ds41_engine_submit(eng, &p, prompt, 2) == DS41_OK);
    auto h_ab = ToyGrammarCtx::make_hooks(-1, &d_ctr);
    assert(ds41_engine_set_request_grammar(eng, 43ULL, &h_ab) == DS41_OK);
    assert(ds41_engine_abort_all(eng) == DS41_OK);
    assert(d_ctr.load() == 3);

    // P2-07: Long-prompt (>2048 tokens) marks request stepped on its first prefill chunk,
    // matching CUDA engine attachment lifecycle (rejects late attach/replace/clear).
    {
        std::vector<int32_t> long_prompt(2500, 12);
        p.request_id = 45ULL;
        p.max_tokens = 4;
        assert(ds41_engine_submit(eng, &p, long_prompt.data(), long_prompt.size()) == DS41_OK);
        ds41_step_token_t out[4]{};
        size_t n = 0;
        assert(ds41_engine_step(eng, out, 4, &n) == DS41_OK);
        assert(n == 0); // first 2048-token prefill chunk only, not yet decoding
        auto h_late = ToyGrammarCtx::make_hooks(-1, &d_ctr);
        assert(ds41_engine_set_request_grammar(eng, 45ULL, &h_late) == DS41_ERR_INVALID_ARG);
        // Caller still owns rejected hooks; destroy manually.
        h_late.destroy(h_late.user_ctx);
        assert(d_ctr.load() == 4);
        assert(ds41_engine_set_request_grammar(eng, 45ULL, nullptr) == DS41_ERR_INVALID_ARG);
        assert(ds41_engine_abort_all(eng) == DS41_OK);
    }

    ds41_engine_destroy(eng);
}

} // namespace

int main() {
    test_controller_raii_and_wire_packing();
    test_ced_forced_token_predicate_integration();
    test_tp4_sharded_masked_argmax_0ulp_parity_and_fault_guard();
    test_exact_equivalence_m1_vs_m6_tp4_with_rejection_and_think();
    test_mock_engine_c_api_grammar_lifecycle();
    std::printf("PASS: test_json_grammar_spec_host (all 5 suites)\n");
    return 0;
}
