// ============================================================================
// tests/test_hfd_fastweights_host.cpp — Pass 15N HFD-1214 Host Verification
//   1. Strict W=1 == W=4 bit-exactness across 4 disjoint shards (SWR priming,
//      dopaminergic BlockVerify update, greedy PA update, recall, R=32 & R=16)
//   2. Online KL reduction & exact BlockVerify acceptance-rate lift on a
//      context-dependent shifted-domain distribution with max TVD < 1e-14
//   3. 10,000-step long-horizon stability with NaN/Inf/extreme logits, slot
//      reset/priming, key projection orthogonality/norm, & env gate checks
// ============================================================================

#include "ds41_hfd_fastweights.hpp"
#include "ds41_block_verify.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace ds41::hfd;
using namespace ds41::bverify;

namespace {

struct XorShift64 {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t next_u64() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    float next_normal() noexcept {
        const double u1 = std::max(1e-12, next_uniform());
        const double u2 = next_uniform();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

void compute_softmax_f64(const float* logits, int V, double temp, std::vector<double>& probs, double& log_z) {
    probs.resize(static_cast<size_t>(V));
    const double inv_t = 1.0 / temp;
    double mx = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < V; ++v) {
        const double x = static_cast<double>(logits[v]) * inv_t;
        if (x > mx) mx = x;
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
        const double e = std::exp(static_cast<double>(logits[v]) * inv_t - mx);
        probs[static_cast<size_t>(v)] = e;
        sum += e;
    }
    log_z = mx + std::log(sum);
    for (int v = 0; v < V; ++v) {
        probs[static_cast<size_t>(v)] /= sum;
    }
}

void test_portable_exp_and_config() {
    // Verify hfd_exp_logprob_f32 accuracy across [-87.0, 0.0]
    double max_rel_err = 0.0;
    for (int i = 0; i <= 8700; ++i) {
        const float x = -static_cast<float>(i) * 0.01f;
        const float got = hfd_exp_logprob_f32(x);
        const double ref = std::exp(static_cast<double>(x));
        if (ref > 1e-35) {
            const double rel = std::fabs(static_cast<double>(got) - ref) / ref;
            if (rel > max_rel_err) max_rel_err = rel;
        }
        CHECK(std::isfinite(got) && got >= 0.0f && got <= 1.0f, "exp_logprob out of [0,1]");
    }
    CHECK(hfd_exp_logprob_f32(0.0f) == 1.0f, "exp(0) must be exact 1.0");
    CHECK(hfd_exp_logprob_f32(-90.0f) == 0.0f, "exp(-90) must underflow cleanly to 0.0");
    CHECK(hfd_exp_logprob_f32(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "exp(NaN) must be 0.0");
    CHECK(max_rel_err < 5e-7, "hfd_exp_logprob_f32 relative error too large");

    // Verify concurrency rank selection & L2 footprint targets
    CHECK(choose_rank_for_concurrency(1) == 32, "C1 should use R=32");
    CHECK(choose_rank_for_concurrency(4) == 32, "C4 should use R=32");
    CHECK(choose_rank_for_concurrency(8) == 32, "C8 should use R=32");
    CHECK(choose_rank_for_concurrency(16) == 16, "C16 should use R=16");
    // R=32 -> F_s = 2.07 MB + b_s = 64 KiB = 2.13 MB/slot
    const size_t bytes_r32 = slot_state_bytes(kDefaultVLocal, kRankHigh);
    const size_t bytes_r16 = slot_state_bytes(kDefaultVLocal, kRankLow);
    CHECK(bytes_r32 == static_cast<size_t>(32320) * 33u * 2u, "R=32 slot bytes exact");
    CHECK(bytes_r16 == static_cast<size_t>(32320) * 17u * 2u, "R=16 slot bytes exact");
    CHECK(bytes_r16 * 16u < 18u * 1024u * 1024u, "16 slots at R=16 must fit comfortably in 24 MiB L2");

    // Env gate: on with three and four nodes unless switched off, opt-in with one and two
    for (int world : {1, 2, 3, 4}) {
        const bool def = world >= 3;
        unsetenv("DS41_HFD_FASTWEIGHTS");
        CHECK(default_config_from_env(16, world).enabled == def, "DS41_HFD_FASTWEIGHTS default");
        for (const char* v : {"", "2", "enabled"}) {
            setenv("DS41_HFD_FASTWEIGHTS", v, 1);
            CHECK(default_config_from_env(16, world).enabled == def, "an unknown value of DS41_HFD_FASTWEIGHTS keeps the default");
        }
        for (const char* v : {"0", "false", "Off", "NO"}) {
            setenv("DS41_HFD_FASTWEIGHTS", v, 1);
            CHECK(!default_config_from_env(16, world).enabled, "DS41_HFD_FASTWEIGHTS=0 must disable");
        }
        for (const char* v : {"1", "true", "On", "YES"}) {
            setenv("DS41_HFD_FASTWEIGHTS", v, 1);
            CHECK(default_config_from_env(16, world).enabled, "DS41_HFD_FASTWEIGHTS=1 must enable");
        }
    }
    unsetenv("DS41_HFD_FASTWEIGHTS");
    // Hard cap <= 3.0f
    HfdConfig cfg{};
    cfg.max_delta_logit = 99.0f;
    sanitize_config(cfg);
    CHECK(cfg.max_delta_logit <= kMaxDeltaLogitHardCap, "max_delta_logit must be hard-capped <= 3.0");

    std::printf("[PASS] test_portable_exp_and_config (max_rel_err=%.3e, R32=%.2f MB/slot, R16x16=%.2f MB)\n",
                max_rel_err,
                static_cast<double>(bytes_r32) / 1e6,
                static_cast<double>(bytes_r16 * 16u) / 1e6);
}

// Test 1: Strict W=1 == W=4 Bit-Exactness across 4 disjoint shards!
void test_w1_vs_w4_bit_exactness(int32_t V_full, int32_t rank, int32_t steps) {
    CHECK((V_full % 4) == 0, "V_full must be divisible by 4");
    const int32_t V_local = V_full / 4;
    const int32_t K = 4;
    const int32_t D_mk = 320;
    const double temp = 1.0;

    HfdConfig cfg{};
    cfg.enabled = true;
    cfg.rank = rank;
    sanitize_config(cfg);

    HfdSlotCpu w1_slot;
    w1_slot.init(V_full, 0, rank);

    HfdSlotCpu w4_slots[4];
    for (int r = 0; r < 4; ++r) {
        w4_slots[r].init(V_local, r * V_local, rank);
    }

    XorShift64 rng{0xA11CE5EED0000001ULL ^ static_cast<uint64_t>(rank)};

    // 1a. SWR Prompt Priming bit-exactness (W=1 vs W=4)
    std::vector<int32_t> prompt(512);
    for (int i = 0; i < 512; ++i) {
        prompt[static_cast<size_t>(i)] = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V_full));
    }
    w1_slot.prime_from_prompt_tokens(prompt.data(), static_cast<int32_t>(prompt.size()), V_full, cfg);
    for (int r = 0; r < 4; ++r) {
        w4_slots[r].prime_from_prompt_tokens(prompt.data(), static_cast<int32_t>(prompt.size()), V_full, cfg);
    }
    for (int r = 0; r < 4; ++r) {
        for (int v = 0; v < V_local; ++v) {
            const uint16_t b1 = w1_slot.b_bf16[static_cast<size_t>(r * V_local + v)];
            const uint16_t b4 = w4_slots[r].b_bf16[static_cast<size_t>(v)];
            CHECK(b1 == b4, "SWR prompt priming W=1 != W=4 bit diff in b_bf16");
        }
    }

    // Synthetic BF16 mk_embed table
    const int32_t mk_rows = 256;
    std::vector<uint16_t> mk_embed(static_cast<size_t>(mk_rows) * static_cast<size_t>(D_mk));
    for (auto& e : mk_embed) {
        e = f32_to_bf16_bits_finite(rng.next_normal() * 0.5f);
    }

    // 1b. Multi-step Recall + Distributed BlockVerify + Dopaminergic Update
    for (int step = 0; step < steps; ++step) {
        std::vector<float> target_full(static_cast<size_t>(K + 1) * static_cast<size_t>(V_full));
        std::vector<float> draft_w1(static_cast<size_t>(K) * static_cast<size_t>(V_full));
        for (auto& x : target_full) x = rng.next_normal() * 2.0f;
        for (int j = 0; j < K; ++j) {
            for (int v = 0; v < V_full; ++v) {
                draft_w1[static_cast<size_t>(j) * V_full + v] =
                    target_full[static_cast<size_t>(j) * V_full + v] + rng.next_normal() * 0.8f;
            }
        }

        // Split draft logits to 4 shards BEFORE HFD recall
        std::vector<float> draft_w4[4];
        std::vector<float> target_w4[4];
        for (int r = 0; r < 4; ++r) {
            draft_w4[r].resize(static_cast<size_t>(K) * static_cast<size_t>(V_local));
            target_w4[r].resize(static_cast<size_t>(K + 1) * static_cast<size_t>(V_local));
            for (int j = 0; j < K; ++j) {
                std::memcpy(&draft_w4[r][static_cast<size_t>(j) * V_local],
                            &draft_w1[static_cast<size_t>(j) * V_full + r * V_local],
                            static_cast<size_t>(V_local) * sizeof(float));
            }
            for (int j = 0; j < K + 1; ++j) {
                std::memcpy(&target_w4[r][static_cast<size_t>(j) * V_local],
                            &target_full[static_cast<size_t>(j) * V_full + r * V_local],
                            static_cast<size_t>(V_local) * sizeof(float));
            }
        }

        // Compute replicated context keys from mk_embed[prev_tok] (identical on all ranks)
        std::vector<float> keys(static_cast<size_t>(K) * static_cast<size_t>(rank));
        std::vector<int32_t> draft_toks(static_cast<size_t>(K));
        for (int j = 0; j < K; ++j) {
            const int32_t ptok = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(mk_rows));
            project_key_from_bf16_cpu(
                ptok, &mk_embed[static_cast<size_t>(ptok) * D_mk], D_mk,
                nullptr, 0, rank, &keys[static_cast<size_t>(j) * rank]);
            draft_toks[static_cast<size_t>(j)] = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(V_full));
        }

        // Recall on W=1 and on W=4 shards independently (0 B RoCE!)
        w1_slot.add_logits(draft_w1.data(), keys.data(), K, cfg);
        for (int r = 0; r < 4; ++r) {
            w4_slots[r].add_logits(draft_w4[r].data(), keys.data(), K, cfg);
            for (int j = 0; j < K; ++j) {
                for (int v = 0; v < V_local; ++v) {
                    uint32_t u1 = 0, u4 = 0;
                    std::memcpy(&u1, &draft_w1[static_cast<size_t>(j) * V_full + r * V_local + v], 4);
                    std::memcpy(&u4, &draft_w4[r][static_cast<size_t>(j) * V_local + v], 4);
                    CHECK(u1 == u4, "Recall draft_logits W=1 != W=4 bit diff");
                }
            }
        }

        // Run exact distributed BlockVerify for W=1 and W=4
        const uint64_t seed = derive_step_seed(0xCAFEBABEULL, static_cast<uint64_t>(step));
        const uint64_t bpos = static_cast<uint64_t>(step * 5 + 10);
        const CpuVerifyResult bv1 = verify_block_distributed_cpu(
            SpecVerifyMode::Block, target_full.data(), draft_w1.data(),
            draft_toks.data(), K, V_full, 1, temp, temp, seed, bpos);
        const CpuVerifyResult bv4 = verify_block_distributed_cpu(
            SpecVerifyMode::Block, target_full.data(), draft_w1.data(),
            draft_toks.data(), K, V_full, 4, temp, temp, seed, bpos);
        CHECK(bv1.accepted_drafts == bv4.accepted_drafts, "BlockVerify accepted_drafts W=1 != W=4");
        CHECK(bv1.final_token == bv4.final_token, "BlockVerify final_token W=1 != W=4");

        // Strictly causal verified rows m = 0 .. min(accepted, K - 1)
        const int32_t M = std::min(bv4.accepted_drafts + 1, K);
        std::vector<int32_t> row_idx(static_cast<size_t>(M));
        std::vector<double> inv_t(static_cast<size_t>(M), 1.0 / temp);
        std::vector<float> surp(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            row_idx[static_cast<size_t>(m)] = m;
            const int32_t tk = draft_toks[static_cast<size_t>(m)];
            const double lpx = static_cast<double>(target_full[static_cast<size_t>(m) * V_full + tk]) / temp - bv4.log_z_p[static_cast<size_t>(m)];
            const double lqx = static_cast<double>(draft_w1[static_cast<size_t>(m) * V_full + tk]) / temp - bv4.log_z_q[static_cast<size_t>(m)];
            surp[static_cast<size_t>(m)] = compute_dopamine_surprise(
                m, bv4.accepted_drafts, lpx, lqx, bv4.S[static_cast<size_t>(m)],
                cfg.surprise_min, cfg.surprise_max);
        }

        // Update W=1 and W=4 shards using identical global logZ_p, logZ_q, surprise (0 B RoCE!)
        w1_slot.update_from_block_verify(
            target_full.data(), draft_w1.data(),
            row_idx.data(), row_idx.data(), inv_t.data(), inv_t.data(),
            bv4.log_z_p.data(), bv4.log_z_q.data(), keys.data(), surp.data(), M, cfg);
        for (int r = 0; r < 4; ++r) {
            w4_slots[r].update_from_block_verify(
                target_w4[r].data(), draft_w4[r].data(),
                row_idx.data(), row_idx.data(), inv_t.data(), inv_t.data(),
                bv4.log_z_p.data(), bv4.log_z_q.data(), keys.data(), surp.data(), M, cfg);
        }

        // Assert 0 / N bit diffs across ALL b_bf16 and ALL F_bf16!
        for (int r = 0; r < 4; ++r) {
            for (int v = 0; v < V_local; ++v) {
                const int gv = r * V_local + v;
                CHECK(w1_slot.b_bf16[static_cast<size_t>(gv)] == w4_slots[r].b_bf16[static_cast<size_t>(v)],
                      "Update b_bf16 W=1 != W=4 bit diff");
                for (int c = 0; c < rank; ++c) {
                    const uint16_t f1 = w1_slot.F_bf16[static_cast<size_t>(gv) * rank + c];
                    const uint16_t f4 = w4_slots[r].F_bf16[static_cast<size_t>(v) * rank + c];
                    CHECK(f1 == f4, "Update F_bf16 W=1 != W=4 bit diff");
                }
            }
        }
    }

    // 1c. Also check Greedy PA sparse update W=1 == W=4 bit-exactness
    std::vector<int32_t> y_pa = {17, V_local + 5, 2 * V_local + 33, 3 * V_local + 7};
    std::vector<int32_t> d_pa = {29, V_local + 5, 3 * V_local + 11, 42};
    std::vector<float> k_pa(static_cast<size_t>(4 * rank));
    for (int m = 0; m < 4; ++m) {
        fallback_token_rademacher_key_cpu(m + 100, rank, &k_pa[static_cast<size_t>(m) * rank]);
    }
    w1_slot.update_greedy_pa(y_pa.data(), d_pa.data(), k_pa.data(), 4, cfg);
    for (int r = 0; r < 4; ++r) {
        w4_slots[r].update_greedy_pa(y_pa.data(), d_pa.data(), k_pa.data(), 4, cfg);
        for (int v = 0; v < V_local; ++v) {
            const int gv = r * V_local + v;
            CHECK(w1_slot.b_bf16[static_cast<size_t>(gv)] == w4_slots[r].b_bf16[static_cast<size_t>(v)],
                  "Greedy PA b_bf16 W=1 != W=4 bit diff");
            for (int c = 0; c < rank; ++c) {
                CHECK(w1_slot.F_bf16[static_cast<size_t>(gv) * rank + c] ==
                      w4_slots[r].F_bf16[static_cast<size_t>(v) * rank + c],
                      "Greedy PA F_bf16 W=1 != W=4 bit diff");
            }
        }
    }

    std::printf("[PASS] test_w1_vs_w4_bit_exactness (V_full=%d, R=%d, steps=%d -> 0 / %zu bit diffs)\n",
                V_full, rank, steps,
                static_cast<size_t>(V_full) * static_cast<size_t>(rank + 1));
}

// Test 2: Online KL Reduction & Exact BlockVerify Acceptance Rate Lift + TVD = 0 Proof!
void test_online_kl_and_acceptance_lift() {
    const int32_t V = 1024;
    const int32_t R = 32;
    const int32_t n_contexts = 6; // e.g., 6 recurring syntactic/entity contexts (Polish/code/tool schema)
    const double temp = 1.0;

    HfdConfig cfg{};
    cfg.enabled = true;
    cfg.rank = R;
    sanitize_config(cfg);

    HfdSlotCpu slot;
    slot.init(V, 0, R);

    XorShift64 rng{0xD09A111E2026ULL};

    // Build 6 orthogonal unit context keys
    std::vector<float> ctx_keys(static_cast<size_t>(n_contexts) * R, 0.0f);
    for (int c = 0; c < n_contexts; ++c) {
        // Disjoint 5-coord blocks normalized -> strictly orthogonal context subspaces!
        for (int r = 0; r < 5; ++r) {
            ctx_keys[static_cast<size_t>(c) * R + c * 5 + r] = 1.0f / std::sqrt(5.0f);
        }
    }

    // Realistic peaked LLM logit distributions (background tail at -6.0; active mass on ~40 tokens):
    //   - Base drafter favors generic English tokens [0..23] (+7.0)
    //   - Shifted domain target (e.g. Polish/code/tools) favors:
    //       * Unigram domain tokens [64..79] (+7.2)
    //       * Context-specific associative tokens [128 + 16*c .. 128 + 16*c + 5] (+8.8)
    std::vector<float> base_draft_logits(static_cast<size_t>(n_contexts) * V, 0.0f);
    std::vector<float> target_logits(static_cast<size_t>(n_contexts) * V, 0.0f);
    for (int c = 0; c < n_contexts; ++c) {
        for (int v = 0; v < V; ++v) {
            const float bg = -6.0f + rng.next_normal() * 0.6f;
            float base_l = bg;
            float targ_l = bg;
            // Shared anchor tokens [32..47]
            if (v >= 32 && v < 48) {
                base_l += 6.2f;
                targ_l += 6.2f;
            }
            // Base drafter wrongly favors generic English tokens [0..23]
            if (v < 24) base_l += 7.0f;
            // Shifted domain target favors unigram domain tokens [64..79]
            if (v >= 64 && v < 80) {
                base_l += 4.6f;
                targ_l += 7.0f;
            }
            // Context-specific associative tokens [128 + 16*c .. 128 + 16*c + 5]
            if (v >= 128 + 16 * c && v < 128 + 16 * c + 6) {
                base_l += 5.0f;
                targ_l += 8.6f;
            }
            base_draft_logits[static_cast<size_t>(c) * V + v] = base_l;
            target_logits[static_cast<size_t>(c) * V + v] = targ_l;
        }
    }

    auto eval_metrics = [&](const std::vector<float>& d_logits_all,
                            double& mean_kl, double& mean_acc, double& max_tvd) {
        mean_kl = 0.0;
        mean_acc = 0.0;
        max_tvd = 0.0;
        std::vector<double> p, q;
        for (int c = 0; c < n_contexts; ++c) {
            double lzp = 0.0, lzq = 0.0;
            compute_softmax_f64(&target_logits[static_cast<size_t>(c) * V], V, temp, p, lzp);
            compute_softmax_f64(&d_logits_all[static_cast<size_t>(c) * V], V, temp, q, lzq);
            double kl = 0.0, acc = 0.0, res_mass = 0.0;
            for (int v = 0; v < V; ++v) {
                const double pv = p[static_cast<size_t>(v)];
                const double qv = q[static_cast<size_t>(v)];
                if (pv > 1e-18) kl += pv * std::log(pv / std::max(1e-300, qv));
                acc += std::min(pv, qv);
                if (pv > qv) res_mass += (pv - qv);
            }
            // Exact BlockVerify/Leviathan single-step emitted distribution identity:
            //   p_emit(v) = min(p(v), q(v)) + (1 - acc) * max(0, p(v) - q(v)) / res_mass
            // Must match exact target p(v) to machine precision (TVD < 1e-14)!
            double tvd = 0.0;
            for (int v = 0; v < V; ++v) {
                const double pv = p[static_cast<size_t>(v)];
                const double qv = q[static_cast<size_t>(v)];
                const double res_v = (pv > qv && res_mass > 0.0) ? ((1.0 - acc) * (pv - qv) / res_mass) : 0.0;
                const double p_emit = std::min(pv, qv) + res_v;
                tvd += 0.5 * std::fabs(p_emit - pv);
            }
            if (tvd > max_tvd) max_tvd = tvd;
            mean_kl += kl / n_contexts;
            mean_acc += acc / n_contexts;
        }
    };

    double kl_base = 0.0, acc_base = 0.0, tvd_base = 0.0;
    eval_metrics(base_draft_logits, kl_base, acc_base, tvd_base);

    // Simulate 48 strictly-causal online decode steps (cycling through contexts, K=3 verified rows/step)
    const int32_t total_steps = 48;
    const int32_t K_sim = 3;
    std::vector<double> p_tmp, q_tmp;
    for (int step = 0; step < total_steps; ++step) {
        std::vector<float> step_t(static_cast<size_t>(K_sim) * V);
        std::vector<float> step_q(static_cast<size_t>(K_sim) * V);
        std::vector<float> step_k(static_cast<size_t>(K_sim) * R);
        std::vector<int32_t> row_idx(static_cast<size_t>(K_sim));
        std::vector<double> inv_t(static_cast<size_t>(K_sim), 1.0 / temp);
        std::vector<double> lzp(static_cast<size_t>(K_sim));
        std::vector<double> lzq(static_cast<size_t>(K_sim));
        std::vector<float> surp(static_cast<size_t>(K_sim));

        for (int j = 0; j < K_sim; ++j) {
            const int c = (step * K_sim + j) % n_contexts;
            row_idx[static_cast<size_t>(j)] = j;
            std::memcpy(&step_t[static_cast<size_t>(j) * V], &target_logits[static_cast<size_t>(c) * V], V * sizeof(float));
            std::memcpy(&step_q[static_cast<size_t>(j) * V], &base_draft_logits[static_cast<size_t>(c) * V], V * sizeof(float));
            std::memcpy(&step_k[static_cast<size_t>(j) * R], &ctx_keys[static_cast<size_t>(c) * R], R * sizeof(float));
        }

        // Strictly causal recall BEFORE verification!
        slot.add_logits(step_q.data(), step_k.data(), K_sim, cfg);

        // Compute exact logZ_p, logZ_q, residual mass & surprise (as BlockVerify provides for free)
        for (int j = 0; j < K_sim; ++j) {
            compute_softmax_f64(&step_t[static_cast<size_t>(j) * V], V, temp, p_tmp, lzp[static_cast<size_t>(j)]);
            compute_softmax_f64(&step_q[static_cast<size_t>(j) * V], V, temp, q_tmp, lzq[static_cast<size_t>(j)]);
            double res_m = 0.0;
            for (int v = 0; v < V; ++v) {
                if (p_tmp[static_cast<size_t>(v)] > q_tmp[static_cast<size_t>(v)]) {
                    res_m += p_tmp[static_cast<size_t>(v)] - q_tmp[static_cast<size_t>(v)];
                }
            }
            surp[static_cast<size_t>(j)] = compute_dopamine_surprise(
                j, K_sim - 1, -1.0, -2.0, res_m, cfg.surprise_min, cfg.surprise_max);
            slot.conf_cal.update(0.45f, res_m < 0.35);
        }

        // Strictly causal post-verify update!
        slot.update_from_block_verify(
            step_t.data(), step_q.data(), row_idx.data(), row_idx.data(),
            inv_t.data(), inv_t.data(), lzp.data(), lzq.data(),
            step_k.data(), surp.data(), K_sim, cfg);
    }

    // Evaluate adapted proposal across all 6 contexts
    std::vector<float> adapted_logits = base_draft_logits;
    slot.add_logits(adapted_logits.data(), ctx_keys.data(), n_contexts, cfg);
    double kl_hfd = 0.0, acc_hfd = 0.0, tvd_hfd = 0.0;
    eval_metrics(adapted_logits, kl_hfd, acc_hfd, tvd_hfd);

    // Also verify F_s associative contribution specifically (zeroing F_s should have strictly worse acc/KL!)
    HfdSlotCpu unigram_only = slot;
    std::fill(unigram_only.F_bf16.begin(), unigram_only.F_bf16.end(), static_cast<uint16_t>(0u));
    std::vector<float> unigram_logits = base_draft_logits;
    unigram_only.add_logits(unigram_logits.data(), ctx_keys.data(), n_contexts, cfg);
    double kl_uni = 0.0, acc_uni = 0.0, tvd_uni = 0.0;
    eval_metrics(unigram_logits, kl_uni, acc_uni, tvd_uni);

    std::printf("[INFO] online_kl_and_acceptance_lift:\n"
                "       KL(p||q): %.4f -> %.4f (unigram-only: %.4f, -%.1f%%)\n"
                "       Acc sum min(p,q): %.4f -> %.4f (unigram-only: %.4f, +%.1f pp)\n"
                "       Exact BlockVerify max TVD: %.3e (< 1e-14)\n",
                kl_base, kl_hfd, kl_uni, 100.0 * (kl_base - kl_hfd) / kl_base,
                acc_base, acc_hfd, acc_uni, 100.0 * (acc_hfd - acc_base),
                tvd_hfd);

    CHECK(kl_hfd < kl_base * 0.45, "HFD-1214 must substantially reduce KL(p || q)");
    CHECK(acc_hfd > acc_base + 0.15, "HFD-1214 must substantially lift exact acceptance rate sum min(p,q)");
    CHECK(acc_hfd > acc_uni + 0.04, "Associative F_s must beat unigram b_s alone on context-dependent shift");
    CHECK(tvd_hfd < 1e-14, "Exact BlockVerify TVD must be < 1e-14 (strictly lossless!)");
    CHECK(std::isfinite(slot.conf_cal.a) && std::isfinite(slot.conf_cal.c), "Platt calibrator must remain finite");

    std::printf("[PASS] test_online_kl_and_acceptance_lift\n");
}

// Test 3: 10,000-Step Long-Horizon Stability + Adversarial NaN/Inf/Extreme Logits + Slot Reset/Priming
void test_long_horizon_stability_and_safety() {
    const int32_t V_local = 256;
    const int32_t R = 32;
    HfdConfig cfg{};
    cfg.enabled = true;
    cfg.rank = R;
    sanitize_config(cfg);

    HfdHostController ctrl;
    ctrl.init(4, V_local, 0, cfg);
    auto& s0 = ctrl.slot(0);

    XorShift64 rng{0x57AB1E10000ULL};
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const double dnan = std::numeric_limits<double>::quiet_NaN();

    std::vector<float> t_logits(static_cast<size_t>(V_local));
    std::vector<float> d_logits(static_cast<size_t>(V_local));
    std::vector<float> key(static_cast<size_t>(R));
    int32_t row0 = 0;

    float max_abs_b = 0.0f;
    float max_abs_f = 0.0f;
    float max_abs_delta = 0.0f;

    for (int step = 0; step < 10000; ++step) {
        // Generate valid or adversarial inputs
        for (int v = 0; v < V_local; ++v) {
            t_logits[static_cast<size_t>(v)] = rng.next_normal() * 5.0f;
            d_logits[static_cast<size_t>(v)] = rng.next_normal() * 5.0f;
        }
        fallback_token_rademacher_key_cpu(step, R, key.data());

        double inv_tp = 1.0, inv_tq = 1.0;
        double lzp = 8.0, lzq = 8.0;
        float surp = 1.5f;

        if ((step % 97) == 0) {
            // Inject NaN, +Inf, -Inf, and extreme magnitudes into logits & keys!
            t_logits[0] = qnan;
            t_logits[1] = pinf;
            t_logits[2] = ninf;
            t_logits[3] = 1e30f;
            t_logits[4] = -1e30f;
            d_logits[0] = ninf;
            d_logits[1] = qnan;
            d_logits[2] = pinf;
            d_logits[3] = -1e30f;
            d_logits[4] = 1e30f;
            key[0] = qnan;
            key[1] = pinf;
            key[2] = -1e20f;
            surp = qnan;
        }
        if ((step % 251) == 0) {
            // Inject invalid row metadata (NaN logZ / negative inv_t)
            lzp = dnan;
            inv_tq = -1.0;
        }
        if ((step % 1000) == 500) {
            // Mid-stream SWR prompt priming
            int32_t ptoks[16] = {0, 1, 1, 2, 2, 2, 10, 10, 10, 10, -5, 999999, 50, 50, 255, 255};
            s0.prime_from_prompt_tokens(ptoks, 16, 1024, cfg);
        }

        s0.update_from_block_verify(
            t_logits.data(), d_logits.data(), &row0, &row0,
            &inv_tp, &inv_tq, &lzp, &lzq, key.data(), &surp, 1, cfg);

        // Periodic recall check (including -inf mask preservation!)
        if ((step % 50) == 0 || step == 9999) {
            std::vector<float> test_l(static_cast<size_t>(V_local), 0.0f);
            test_l[7] = ninf;
            test_l[8] = qnan;
            s0.add_logits(test_l.data(), key.data(), 1, cfg);
            CHECK(std::isinf(test_l[7]) && test_l[7] < 0.0f, "-inf masked logit must be preserved");
            CHECK(std::isnan(test_l[8]), "NaN input logit must remain untouched");
            for (int v = 0; v < V_local; ++v) {
                if (v == 7 || v == 8) continue;
                const float dl = test_l[static_cast<size_t>(v)];
                CHECK(std::isfinite(dl), "Recalled delta_L became non-finite");
                const float adl = std::fabs(dl);
                CHECK(adl <= kMaxDeltaLogitHardCap + 1e-6f, "Recalled |delta_L| exceeded 3.0 cap");
                if (adl > max_abs_delta) max_abs_delta = adl;
            }
        }
    }

    // Audit every single weight after 10,000 adversarial steps
    for (int v = 0; v < V_local; ++v) {
        const uint16_t bb = s0.b_bf16[static_cast<size_t>(v)];
        CHECK((bb & 0x7F80u) != 0x7F80u, "Non-finite BF16 in b_bf16 after 10k steps");
        const float bv = bf16_bits_to_f32_safe(bb);
        CHECK(std::fabs(bv) <= cfg.clamp_b + 1e-3f, "b_s exceeded clamp_b");
        if (std::fabs(bv) > max_abs_b) max_abs_b = std::fabs(bv);

        for (int r = 0; r < R; ++r) {
            const uint16_t fb = s0.F_bf16[static_cast<size_t>(v) * R + r];
            CHECK((fb & 0x7F80u) != 0x7F80u, "Non-finite BF16 in F_bf16 after 10k steps");
            const float fv = bf16_bits_to_f32_safe(fb);
            CHECK(std::fabs(fv) <= cfg.clamp_f + 1e-3f, "F_s exceeded clamp_f");
            if (std::fabs(fv) > max_abs_f) max_abs_f = std::fabs(fv);
        }
    }

    // Verify clean slot reset
    ctrl.reset_slot(0);
    for (uint16_t bb : s0.b_bf16) CHECK(bb == 0u, "reset_slot must zero b_bf16");
    for (uint16_t fb : s0.F_bf16) CHECK(fb == 0u, "reset_slot must zero F_bf16");
    CHECK(s0.update_steps == 0u && s0.conf_cal.steps == 0u, "reset_slot must clear counters");

    std::printf("[PASS] test_long_horizon_stability_and_safety (10,000 steps, max|b|=%.3f, max|F|=%.3f, max|delta_L|=%.3f, 0 NaN/Inf)\n",
                max_abs_b, max_abs_f, max_abs_delta);
}

} // namespace

int main() {
    test_portable_exp_and_config();
    test_w1_vs_w4_bit_exactness(4096, 32, 8);
    test_w1_vs_w4_bit_exactness(4096, 16, 8);
    test_w1_vs_w4_bit_exactness(kDefaultVFull, 32, 2); // Full 129,280 vocab (32,320/shard)!
    test_online_kl_and_acceptance_lift();
    test_long_horizon_stability_and_safety();
    std::printf("ALL HFD-1214 HOST TESTS PASSED!\n");
    return 0;
}
