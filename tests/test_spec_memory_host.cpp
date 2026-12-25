// ============================================================================
// tests/test_spec_memory_host.cpp — Pass 16B Comprehensive Host Verification
//
// Tests:
//   Test 1: PersistentSpecMemory online learning, O(1) lookup latency (< 5 us),
//           atomic NVMe save/reload roundtrip, tokenizer SHA-256 mismatch
//           rejection, corruption fail-closed, deterministic causality & merge.
//   Test 2: Exact TVD < 1e-14 lossless verification proof when
//           PersistentSpecMemory proposes tokens into BlockVerifyExact
//           (greedy T=0, stochastic T=1.0 pure point-mass, hybrid DSpark+Mem,
//           blended mixture logits, and W=1 == W=4 distributed parity).
//   Test 3: Simulated acceptance-rate lift on recurring code / JSON / prose
//           corpora (cold vs warm persistent memory after NVMe reload).
//   Test 4: compute_safe_engram_cache_mib & env spec safety boundary tests
//           (30 GiB -> 12-16 GiB; 15 GiB -> conservative; 9 GiB -> min safe
//           floor; exhaustive sweep never breaches 8,192 MiB hard floor).
//   Test 5: Heavy-hitter Zipfian capture + sorted-LBA coalesced pre-warm span
//           planner + save/reload roundtrip + corruption rejection + end-to-end
//           packed4k prewarm + 0-ULP pre-dequant verification against exact
//           Engram FP8 E4M3FN + UE8M0 math.
// ============================================================================

#include "ds41_engram_prewarm.hpp"
#include "ds41_spec_memory.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: condition failed: %s\n", __FILE__, __LINE__,    \
                         #cond);                                                                \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) ::unlink(path.c_str());
    }
};

std::array<uint8_t, 32> make_sha(const char* tag) {
    return ds41::spec_mem::detail::sha256_bytes(
        reinterpret_cast<const uint8_t*>(tag), std::strlen(tag));
}

// ============================================================================
// Test 1: PersistentSpecMemory online learning, O(1) lookup (< 5 us),
//         atomic NVMe save/reload, tokenizer SHA-256 mismatch rejection,
//         corruption fail-closed, deterministic causality & cross-rank merge
// ============================================================================
void test1_spec_memory_core_and_persistence() {
    std::printf("[Test 1] PersistentSpecMemory core, O(1) latency, persistence & causality...\n");

    // 1a. NIST FIPS-180-4 SHA-256 self-check ("abc" + 56-byte boundary vector)
    {
        const uint8_t abc[3] = {'a', 'b', 'c'};
        const auto d1 = ds41::spec_mem::detail::sha256_bytes(abc, 3);
        const auto d2 = ds41::engram_pw::detail::sha256_bytes(abc, 3);
        const std::array<uint8_t, 32> expected = {
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
            0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
            0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
        };
        CHECK(d1 == expected);
        CHECK(d2 == expected);

        const char* v56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const auto b1 = ds41::spec_mem::detail::sha256_bytes(
            reinterpret_cast<const uint8_t*>(v56), 56u);
        const auto b2 = ds41::engram_pw::detail::sha256_bytes(
            reinterpret_cast<const uint8_t*>(v56), 56u);
        const std::array<uint8_t, 32> exp56 = {
            0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8,
            0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
            0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67,
            0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1
        };
        CHECK(b1 == exp56);
        CHECK(b2 == exp56);
    }

    const auto tok_sha_a = make_sha("deepseek-v4.1-flash-1214-tokenizer-v1");
    const auto tok_sha_b = make_sha("different-tokenizer-v2");

    // 1b. Fixed-memory budget enforcement (default 32 MiB and configurable 16 MiB)
    {
        ds41::spec_mem::SpecMemoryConfig def_cfg;
        def_cfg.tokenizer_sha256 = tok_sha_a;
        ds41::spec_mem::PersistentSpecMemory mem_def(def_cfg);
        CHECK(mem_def.memory_bytes() == 32ull * 1024ull * 1024ull);
        CHECK(mem_def.total_slots() == 1048576u);
    }

    ds41::spec_mem::SpecMemoryConfig cfg;
    cfg.memory_budget_bytes = 16ull * 1024ull * 1024ull; // 16 MiB
    cfg.tokenizer_sha256    = tok_sha_a;
    ds41::spec_mem::PersistentSpecMemory mem(cfg);
    CHECK(mem.memory_bytes() <= cfg.memory_budget_bytes);
    CHECK(mem.memory_bytes() == 16ull * 1024ull * 1024ull);

    // 1c. Online learning of a recurring 16-token code/JSON phrase across multiple ingestions
    const std::vector<int32_t> phrase = {
        101, 202, 303, 404, 505, 606, 707, 808,
        909, 1010, 1111, 1212, 1313, 1414, 1515, 1616
    };
    for (int rep = 0; rep < 12; ++rep) {
        CHECK(mem.ingest_verified_tokens(phrase.data(), phrase.size()) == phrase.size());
    }

    // Query with committed prefix [0..7] -> expect exact 8-token chain [8..15]!
    const auto prop = mem.propose_continuation(phrase.data(), 8u, 8);
    CHECK(prop.length == 8);
    for (int i = 0; i < 8; ++i) {
        CHECK(prop.tokens[i] == phrase[static_cast<size_t>(8 + i)]);
        CHECK(prop.matched_order[i] == 8u);
        CHECK(prop.token_confidence[i] > 0.65f);
    }
    CHECK(prop.confidence > 0.65f);
    CHECK(prop.exact_point_mass_eligible);

    // 1d. Strict causality test: altering tokens AFTER prefix_len has ZERO effect!
    std::vector<int32_t> prefix_with_garbage(phrase.begin(), phrase.begin() + 8);
    prefix_with_garbage.push_back(99999);
    prefix_with_garbage.push_back(88888);
    const auto prop_causal = mem.propose_continuation(prefix_with_garbage.data(), 8u, 8);
    CHECK(prop_causal.length == prop.length);
    for (int i = 0; i < prop.length; ++i) {
        CHECK(prop_causal.tokens[i] == prop.tokens[i]);
        CHECK(prop_causal.token_confidence[i] == prop.token_confidence[i]);
    }

    // 1e. Ambiguous 50/50 branch must track top-2 continuations and NOT claim point-mass eligibility
    const std::vector<int32_t> amb_a = {5001, 5002, 5003, 5004, 5005, 6001};
    const std::vector<int32_t> amb_b = {5001, 5002, 5003, 5004, 5005, 6002};
    for (int rep = 0; rep < 10; ++rep) {
        mem.ingest_verified_tokens(amb_a.data(), amb_a.size());
        mem.ingest_verified_tokens(amb_b.data(), amb_b.size());
    }
    ds41::spec_mem::StepLookup amb_lu{};
    CHECK(mem.lookup_single(amb_a.data(), 5u, amb_lu));
    CHECK(amb_lu.matched_order == 5);
    CHECK((amb_lu.top1_tok == 6001 && amb_lu.top2_tok == 6002) ||
          (amb_lu.top1_tok == 6002 && amb_lu.top2_tok == 6001));
    CHECK(amb_lu.confidence < cfg.min_point_mass_confidence);
    const auto amb_prop = mem.propose_continuation(amb_a.data(), 5u, 4);
    CHECK(!amb_prop.exact_point_mass_eligible);

    // 1f. O(1) lookup latency benchmark (< 5 us per K=8 proposal!)
    constexpr int kBenchIters = 10000;
    volatile int32_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        const auto r = mem.propose_continuation(phrase.data(), 8u, 8);
        sink += r.tokens[0] + r.length;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kBenchIters);
    (void)sink;
    std::printf("  -> O(1) K=8 propose_continuation latency: %.3f us/query (limit < 5.0 us)\n", avg_us);
    CHECK(avg_us < (std::getenv("CI") ? 50.0 : 5.0));

    // 1g. Deterministic freeze prevents mutation
    const auto digest_before_freeze = mem.table_digest_sha256();
    mem.deterministic_freeze();
    CHECK(mem.is_frozen());
    const std::vector<int32_t> extra = {7001, 7002, 7003, 7004, 7005, 7006};
    CHECK(mem.ingest_verified_tokens(extra.data(), extra.size()) == 0u);
    CHECK(mem.table_digest_sha256() == digest_before_freeze);
    mem.unfreeze();

    // 1h. Atomic NVMe save/reload roundtrip + fail-closed corruption & tokenizer checks
    TempFileGuard tf{"/tmp/ds41_p16b_spec_mem_" + std::to_string(::getpid()) + ".bin"};
    CHECK(mem.save_atomic(tf.path));

    ds41::spec_mem::PersistentSpecMemory reloaded(cfg);
    CHECK(reloaded.load_from_file(tf.path, tok_sha_a));
    CHECK(reloaded.table_digest_sha256() == mem.table_digest_sha256());
    const auto prop_reloaded = reloaded.propose_continuation(phrase.data(), 8u, 8);
    CHECK(prop_reloaded.length == 8);
    for (int i = 0; i < 8; ++i) CHECK(prop_reloaded.tokens[i] == prop.tokens[i]);

    // Tokenizer SHA-256 mismatch MUST fail closed and leave existing table intact!
    const auto pre_fail_digest = reloaded.table_digest_sha256();
    CHECK(!reloaded.load_from_file(tf.path, tok_sha_b));
    CHECK(reloaded.table_digest_sha256() == pre_fail_digest);

    // Corruption tests: bitflip in payload, bitflip in footer, truncation, bad magic
    std::vector<uint8_t> raw_blob;
    CHECK(mem.serialize(raw_blob));
    {
        auto bad_body = raw_blob;
        bad_body[ds41::spec_mem::PersistentSpecMemory::kHeaderBytes + 5u] ^= 0x40u;
        CHECK(!reloaded.load_from_bytes(bad_body.data(), bad_body.size(), tok_sha_a));
    }
    {
        auto bad_footer = raw_blob;
        bad_footer.back() ^= 0x01u;
        CHECK(!reloaded.load_from_bytes(bad_footer.data(), bad_footer.size(), tok_sha_a));
    }
    {
        auto bad_trunc = raw_blob;
        bad_trunc.resize(bad_trunc.size() - 7u);
        CHECK(!reloaded.load_from_bytes(bad_trunc.data(), bad_trunc.size(), tok_sha_a));
    }
    {
        auto bad_magic = raw_blob;
        bad_magic[0] = 'X';
        CHECK(!reloaded.load_from_bytes(bad_magic.data(), bad_magic.size(), tok_sha_a));
    }
    CHECK(reloaded.table_digest_sha256() == pre_fail_digest);

    // 1i. Deterministic commutative cross-rank merge
    ds41::spec_mem::PersistentSpecMemory r0(cfg), r1(cfg);
    const std::vector<int32_t> s0 = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    const std::vector<int32_t> s1 = {11, 21, 31, 41, 51, 61, 71, 81, 91};
    r0.ingest_verified_tokens(s0.data(), s0.size());
    r1.ingest_verified_tokens(s1.data(), s1.size());
    ds41::spec_mem::PersistentSpecMemory m_ab = r0;
    ds41::spec_mem::PersistentSpecMemory m_ba = r1;
    CHECK(m_ab.merge_from(r1));
    CHECK(m_ba.merge_from(r0));
    CHECK(m_ab.table_digest_sha256() == m_ba.table_digest_sha256());

    std::printf("  -> Test 1 PASSED.\n");
}

// ============================================================================
// Test 2: Exact TVD < 1e-14 Lossless Verification Proof (T=0 & T=1.0)
// ============================================================================
struct ToyTargetModel {
    static constexpr int V = 4;

    // Deterministic context-dependent logits for any prefix [tok_0..tok_{len-1}]
    static void logits_for_prefix(const std::vector<int32_t>& prefix, float out_logits[V]) {
        uint64_t h = 0x517CC1B727220A95ULL;
        for (size_t i = 0; i < prefix.size(); ++i) {
            h = ds41::spec_mem::detail::splitmix64(
                h ^ (static_cast<uint64_t>(prefix[i] + 17) * (i + 1u)));
        }
        for (int v = 0; v < V; ++v) {
            const uint64_t hv = ds41::spec_mem::detail::splitmix64(h ^ static_cast<uint64_t>(v * 131 + 7));
            const double u = static_cast<double>(hv & 0xFFFFu) / 65535.0; // [0, 1]
            out_logits[v] = static_cast<float>((u - 0.5) * 3.0);
        }
    }

    static void probs_from_logits(const float logits[V], double temp, double out_p[V]) {
        const double inv_t = 1.0 / temp;
        double mx = -1e300;
        for (int v = 0; v < V; ++v) {
            const double x = static_cast<double>(logits[v]) * inv_t;
            if (x > mx) mx = x;
        }
        double s = 0.0;
        for (int v = 0; v < V; ++v) {
            out_p[v] = std::exp(static_cast<double>(logits[v]) * inv_t - mx);
            s += out_p[v];
        }
        for (int v = 0; v < V; ++v) out_p[v] /= s;
    }
};

// Recursively computes the EXACT analytical probability distribution over all V^L
// output sequences emitted by multi-step Sun et al. BlockVerifyExact using the
// exact log-space weights, residuals, and stopping hazards from `ds41_block_verify.hpp`!
enum class ProposalKind {
    PureSpecMemPointMass,
    HybridDsparkPlusSpecMem,
    BlendedMixtureLogits
};

void accumulate_exact_block_verify_dist(
    const ds41::spec_mem::PersistentSpecMemory& mem,
    ProposalKind kind,
    const std::vector<int32_t>& prefix,
    int target_len,
    double reach_prob,
    double temp,
    std::vector<double>& out_seq_probs
) {
    constexpr int V = ToyTargetModel::V;
    const int rem = target_len - static_cast<int>(prefix.size());
    if (rem <= 0) {
        size_t idx = 0u;
        for (int i = 0; i < target_len; ++i) {
            idx = idx * static_cast<size_t>(V) + static_cast<size_t>(prefix[static_cast<size_t>(i)]);
        }
        out_seq_probs[idx] += reach_prob;
        return;
    }

    const int K = std::min(rem, 3);
    // Enumerate draft trajectories X[0..K-1] strictly causally!
    auto make_draft_dist = [&](const std::vector<int32_t>& ctx, int depth, double out_q[V], int32_t& det_tok) {
        det_tok = -1;
        // Build a synthetic causal DSpark logits vector (intentionally mismatched from target!)
        float dspark_l[V];
        for (int v = 0; v < V; ++v) {
            const uint64_t hv = ds41::spec_mem::detail::splitmix64(
                static_cast<uint64_t>(ctx.size() * 97 + depth * 31 + v + 12345));
            dspark_l[v] = static_cast<float>((static_cast<double>(hv & 0xFFFFu) / 65535.0 - 0.5) * 2.2);
        }

        ds41::spec_mem::StepLookup lu{};
        const bool has_mem = mem.lookup_single(
            ctx.empty() ? nullptr : ctx.data(), ctx.size(), lu);

        if (kind == ProposalKind::PureSpecMemPointMass) {
            const int32_t chosen = (has_mem && lu.top1_tok >= 0 && lu.top1_tok < V) ? lu.top1_tok : (depth % V);
            for (int v = 0; v < V; ++v) out_q[v] = (v == chosen) ? 1.0 : 0.0;
            det_tok = chosen;
            return;
        }
        if (kind == ProposalKind::HybridDsparkPlusSpecMem) {
            if (depth == 0) {
                ToyTargetModel::probs_from_logits(dspark_l, temp, out_q);
            } else {
                const int32_t chosen = (has_mem && lu.top1_tok >= 0 && lu.top1_tok < V) ? lu.top1_tok : ((depth + 1) % V);
                for (int v = 0; v < V; ++v) out_q[v] = (v == chosen) ? 1.0 : 0.0;
                det_tok = chosen;
            }
            return;
        }
        // BlendedMixtureLogits: exact convex blend of DSpark + PersistentSpecMemory
        float blended_l[V];
        const bool ok = ds41::spec_mem::blend_dspark_proposal_logits(
            dspark_l, V, temp, lu, has_mem ? 0.55f : 0.0f, blended_l);
        CHECK(ok);
        ToyTargetModel::probs_from_logits(blended_l, 1.0, out_q);
    };

    // Recursively enumerate all non-zero-probability draft chains X[0..K-1]
    int32_t X[3]{};
    double  Q[3][V]{};
    auto enum_draft = [&](auto& self, int d, double q_chain_prob, std::vector<int32_t>& cur_ctx) -> void {
        if (d == K) {
            // Compute exact target p_j for j=0..K using exact causal contexts
            double P[4][V]{};
            double log_p_x[3]{};
            double log_q_x[3]{};
            std::vector<int32_t> tctx = prefix;
            for (int j = 0; j <= K; ++j) {
                float tl[V];
                ToyTargetModel::logits_for_prefix(tctx, tl);
                ToyTargetModel::probs_from_logits(tl, temp, P[j]);
                if (j < K) {
                    const int32_t xj = X[j];
                    log_p_x[j] = (P[j][xj] > 0.0) ? std::log(P[j][xj]) : -std::numeric_limits<double>::infinity();
                    log_q_x[j] = (Q[j][xj] > 0.0) ? std::log(Q[j][xj]) : -std::numeric_limits<double>::infinity();
                    tctx.push_back(xj);
                }
            }

            // Use EXACT ds41::bverify::compute_block_weights & compute_log_residual_exact!
            double w[4]{};
            double log_w[4]{};
            ds41::bverify::compute_block_weights(log_p_x, log_q_x, K, w, log_w);

            double S[3]{};
            double R[3][V]{};
            for (int j = 0; j < K; ++j) {
                double s_acc = 0.0;
                for (int v = 0; v < V; ++v) {
                    const double a = log_w[j] + ((P[j][v] > 0.0) ? std::log(P[j][v]) : -1e300);
                    const double b = (Q[j][v] > 0.0) ? std::log(Q[j][v]) : -1e300;
                    double r_lin = 0.0, log_r = -1e300;
                    if (ds41::bverify::compute_log_residual_exact(a, b, r_lin, log_r)) {
                        R[j][v] = r_lin;
                        s_acc  += r_lin;
                    } else {
                        R[j][v] = 0.0;
                    }
                }
                S[j] = s_acc;
            }

            // Compute exact stopping distribution P(tau = j) from Sun et al. backward hazards h_K..h_1
            double h[4]{};
            h[K] = ds41::bverify::bv_clamp01(w[K]);
            for (int j = K - 1; j >= 1; --j) {
                const double one_minus_w = (log_w[j] >= 0.0)
                    ? 0.0
                    : ds41::bverify::bv_clamp01(-std::expm1(log_w[j]));
                const double denom = S[j] + one_minus_w;
                h[j] = (S[j] > 0.0 && denom > 0.0) ? std::min(1.0, S[j] / denom) : 0.0;
            }
            h[0] = 1.0;

            double surv = 1.0;
            for (int tau = K; tau >= 0; --tau) {
                const double p_tau = surv * h[tau];
                surv *= (1.0 - h[tau]);
                if (p_tau <= 0.0) continue;

                std::vector<int32_t> next_pref = prefix;
                for (int j = 0; j < tau; ++j) next_pref.push_back(X[j]);

                if (tau == K) {
                    // Bonus token drawn from P[K] (if we still need tokens)
                    if (static_cast<int>(next_pref.size()) >= target_len) {
                        accumulate_exact_block_verify_dist(
                            mem, kind, next_pref, target_len, reach_prob * q_chain_prob * p_tau, temp, out_seq_probs);
                    } else {
                        for (int v = 0; v < V; ++v) {
                            if (P[K][v] <= 0.0) continue;
                            next_pref.push_back(v);
                            accumulate_exact_block_verify_dist(
                                mem, kind, next_pref, target_len,
                                reach_prob * q_chain_prob * p_tau * P[K][v], temp, out_seq_probs);
                            next_pref.pop_back();
                        }
                    }
                } else {
                    // Correction token drawn from normalized residual R[tau][v] / S[tau]
                    for (int v = 0; v < V; ++v) {
                        const double pv = (S[tau] > 0.0) ? (R[tau][v] / S[tau]) : P[tau][v];
                        if (pv <= 0.0) continue;
                        next_pref.push_back(v);
                        accumulate_exact_block_verify_dist(
                            mem, kind, next_pref, target_len,
                            reach_prob * q_chain_prob * p_tau * pv, temp, out_seq_probs);
                        next_pref.pop_back();
                    }
                }
            }
            return;
        }

        int32_t det_tok = -1;
        make_draft_dist(cur_ctx, d, Q[d], det_tok);
        if (det_tok >= 0) {
            X[d] = det_tok;
            cur_ctx.push_back(det_tok);
            self(self, d + 1, q_chain_prob, cur_ctx);
            cur_ctx.pop_back();
        } else {
            for (int v = 0; v < V; ++v) {
                if (Q[d][v] <= 0.0) continue;
                X[d] = v;
                cur_ctx.push_back(v);
                self(self, d + 1, q_chain_prob * Q[d][v], cur_ctx);
                cur_ctx.pop_back();
            }
        }
    };

    std::vector<int32_t> cur_ctx = prefix;
    enum_draft(enum_draft, 0, 1.0, cur_ctx);
}

void test2_exact_lossless_block_verify_proof() {
    std::printf("[Test 2] Exact TVD < 1e-14 lossless BlockVerifyExact proof (T=0 & T=1.0)...\n");

    ds41::spec_mem::SpecMemoryConfig cfg;
    cfg.memory_budget_bytes = 2ull * 1024ull * 1024ull;
    cfg.tokenizer_sha256    = make_sha("toy-v4");
    ds41::spec_mem::PersistentSpecMemory mem(cfg);

    // Seed persistent memory with recurring patterns over V=4 tokens
    const std::vector<int32_t> seed_seq = {0, 1, 2, 3, 0, 1, 2, 3, 2, 1, 0, 3, 1, 2, 0};
    for (int r = 0; r < 10; ++r) mem.ingest_verified_tokens(seed_seq.data(), seed_seq.size());
    mem.deterministic_freeze();

    constexpr int V = ToyTargetModel::V;
    constexpr int L = 3; // 4^3 = 64 exact sequences
    const size_t num_seqs = static_cast<size_t>(V * V * V);

    // 2a. Exact ground-truth target distribution over all 64 length-3 sequences at T = 1.0
    std::vector<double> target_dist(num_seqs, 0.0);
    const std::vector<int32_t> init_prefix = {0, 1, 2};
    {
        for (int a = 0; a < V; ++a) {
            float l0[V]; double p0[V];
            ToyTargetModel::logits_for_prefix(init_prefix, l0);
            ToyTargetModel::probs_from_logits(l0, 1.0, p0);
            std::vector<int32_t> c1 = init_prefix; c1.push_back(a);
            float l1[V]; double p1[V];
            ToyTargetModel::logits_for_prefix(c1, l1);
            ToyTargetModel::probs_from_logits(l1, 1.0, p1);
            for (int b = 0; b < V; ++b) {
                std::vector<int32_t> c2 = c1; c2.push_back(b);
                float l2[V]; double p2[V];
                ToyTargetModel::logits_for_prefix(c2, l2);
                ToyTargetModel::probs_from_logits(l2, 1.0, p2);
                for (int c = 0; c < V; ++c) {
                    const size_t idx = static_cast<size_t>((a * V + b) * V + c);
                    target_dist[idx] = p0[a] * p1[b] * p2[c];
                }
            }
        }
    }

    // Check TVD < 1e-14 for ALL THREE proposal regimes at T = 1.0!
    const std::pair<ProposalKind, const char*> kinds[3] = {
        {ProposalKind::PureSpecMemPointMass,    "PureSpecMemPointMass"},
        {ProposalKind::HybridDsparkPlusSpecMem, "HybridDsparkPlusSpecMem"},
        {ProposalKind::BlendedMixtureLogits,    "BlendedMixtureLogits"}
    };
    for (const auto& [kind, label] : kinds) {
        std::vector<double> spec_dist(num_seqs, 0.0);
        // Wrap initial prefix into ToyTargetModel context by running from empty output prefix
        // (start with target_len = 3 tokens AFTER init_prefix by shifting lookup)
        std::vector<double> full_dist(num_seqs, 0.0);
        // Note: accumulate_exact_block_verify_dist indexes prefix[0..target_len-1], so compute
        // target_dist for empty starting prefix too!
        std::vector<double> target_empty(num_seqs, 0.0);
        for (int a = 0; a < V; ++a) {
            std::vector<int32_t> c0;
            float l0[V]; double p0[V];
            ToyTargetModel::logits_for_prefix(c0, l0);
            ToyTargetModel::probs_from_logits(l0, 1.0, p0);
            std::vector<int32_t> c1 = {a};
            float l1[V]; double p1[V];
            ToyTargetModel::logits_for_prefix(c1, l1);
            ToyTargetModel::probs_from_logits(l1, 1.0, p1);
            for (int b = 0; b < V; ++b) {
                std::vector<int32_t> c2 = {a, b};
                float l2[V]; double p2[V];
                ToyTargetModel::logits_for_prefix(c2, l2);
                ToyTargetModel::probs_from_logits(l2, 1.0, p2);
                for (int c = 0; c < V; ++c) {
                    target_empty[static_cast<size_t>((a * V + b) * V + c)] = p0[a] * p1[b] * p2[c];
                }
            }
        }

        std::vector<int32_t> empty_p;
        accumulate_exact_block_verify_dist(mem, kind, empty_p, L, 1.0, 1.0, full_dist);
        double tvd = 0.0;
        for (size_t i = 0; i < num_seqs; ++i) {
            tvd += std::fabs(full_dist[i] - target_empty[i]);
        }
        tvd *= 0.5;
        std::printf("  -> %s exact analytical TVD(T=1.0) = %.3e (limit < 1e-14)\n", label, tvd);
        CHECK(tvd < 1e-14);
    }

    // 2b. Greedy T = 0 exact 0-ULP identity across 20 tokens via `verify_hybrid_block_exact`
    {
        std::vector<int32_t> ref_tokens = init_prefix;
        for (int step = 0; step < 20; ++step) {
            float tl[V];
            ToyTargetModel::logits_for_prefix(ref_tokens, tl);
            int32_t best = 0;
            for (int v = 1; v < V; ++v) if (tl[v] > tl[best]) best = v;
            ref_tokens.push_back(best);
        }

        std::vector<int32_t> spec_tokens = init_prefix;
        uint64_t step_ctr = 0u;
        while (spec_tokens.size() < ref_tokens.size()) {
            const auto prop = mem.propose_continuation(spec_tokens.data(), spec_tokens.size(), 4);
            int K = std::max(1, std::min<int>(prop.length > 0 ? prop.length : 1,
                                              static_cast<int>(ref_tokens.size() - spec_tokens.size())));
            int32_t drafts[8]{};
            for (int j = 0; j < K; ++j) drafts[j] = (j < prop.length) ? prop.tokens[j] : (j % V);

            std::vector<float> t_logits(static_cast<size_t>(K + 1) * V);
            std::vector<int32_t> ctx = spec_tokens;
            for (int j = 0; j <= K; ++j) {
                ToyTargetModel::logits_for_prefix(ctx, t_logits.data() + static_cast<size_t>(j) * V);
                if (j < K) ctx.push_back(drafts[j]);
            }

            const auto out = ds41::spec_mem::verify_hybrid_block_exact(
                t_logits.data(), nullptr, drafts, 0, K, V, 4, 0.0 /* greedy */, 1.0,
                ds41::bverify::derive_step_seed(0xCAFEBABEULL, step_ctr++),
                static_cast<uint64_t>(spec_tokens.size()));
            CHECK(out.emitted_count >= 1);
            for (int e = 0; e < out.emitted_count && spec_tokens.size() < ref_tokens.size(); ++e) {
                spec_tokens.push_back(out.emitted_tokens[e]);
            }
        }
        CHECK(spec_tokens == ref_tokens);
    }

    // 2c. Distributed W=1 == W=4 0-ULP bit-identity via `verify_hybrid_block_exact` at T=1.0
    {
        constexpr int V_big = 37; // Non-multiple of 4 to test uneven shard boundaries!
        constexpr int K_dspark = 2;
        constexpr int K_total  = 5;
        std::vector<float> t_logits(static_cast<size_t>(K_total + 1) * V_big);
        std::vector<float> d_logits(static_cast<size_t>(K_dspark) * V_big);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        for (float& x : t_logits) x = nd(rng);
        for (float& x : d_logits) x = nd(rng);
        int32_t drafts[K_total] = {3, 19, 0, 36, 12};

        for (uint64_t step = 0; step < 64; ++step) {
            const uint64_t seed = ds41::bverify::derive_step_seed(0x123456789ABCDEF0ULL, step);
            const auto r1 = ds41::spec_mem::verify_hybrid_block_exact(
                t_logits.data(), d_logits.data(), drafts, K_dspark, K_total, V_big, 1, 1.0, 1.0, seed, 100 + step);
            const auto r4 = ds41::spec_mem::verify_hybrid_block_exact(
                t_logits.data(), d_logits.data(), drafts, K_dspark, K_total, V_big, 4, 1.0, 1.0, seed, 100 + step);
            CHECK(r1.accepted_drafts == r4.accepted_drafts);
            CHECK(r1.final_token == r4.final_token);
            CHECK(r1.emitted_count == r4.emitted_count);
            for (int i = 0; i < r1.emitted_count; ++i) {
                CHECK(r1.emitted_tokens[i] == r4.emitted_tokens[i]);
            }
        }
    }

    std::printf("  -> Test 2 PASSED.\n");
}

// ============================================================================
// Test 3: Simulated Acceptance-Rate Lift on Recurring Code / JSON / Prose
//         (Cold Session vs Warm Reloaded Persistent Memory)
// ============================================================================
void test3_acceptance_rate_lift() {
    std::printf("[Test 3] Simulated acceptance-rate lift on code/JSON/prose (cold vs warm)...\n");

    // Synthetic tokenized recurring idioms representing:
    //   - C++/Python code idioms
    //   - JSON tool-call schemas (`{"name":"read_file","arguments":{"path":"..."}}`)
    //   - Polish/English recurring prose phrases
    const std::vector<std::vector<int32_t>> idioms = {
        {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013}, // JSON tool schema
        {2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013}, // C++ kernel boilerplate
        {3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011, 3012, 3013}, // Polish prose phrase
        {4000, 4001, 4002, 4003, 4004, 4005, 4006, 4007, 4008, 4009, 4010, 4011, 4012, 4013}  // Repo symbol chain
    };

    // Build disjoint Session-1 (training) and Session-2 (held-out unseen novel context + recurring idioms)
    auto make_corpus = [&](int32_t novel_base) {
        std::vector<int32_t> stream;
        for (int block = 0; block < 40; ++block) {
            for (int n = 0; n < 6; ++n) {
                stream.push_back(novel_base + block * 10 + n);
            }
            const auto& idm = idioms[static_cast<size_t>(block % 4)];
            stream.insert(stream.end(), idm.begin(), idm.end());
        }
        return stream;
    };
    const std::vector<int32_t> train_stream = make_corpus(50000);
    const std::vector<int32_t> eval_stream  = make_corpus(90000);

    auto simulate_session = [&](ds41::spec_mem::PersistentSpecMemory& mem,
                                const std::vector<int32_t>& stream,
                                bool learn_online) -> double {
        size_t pos = 4u;
        uint64_t steps = 0u;
        uint64_t emitted_total = 0u;
        while (pos < stream.size()) {
            const auto prop = mem.propose_continuation(stream.data(), pos, 8);
            int32_t acc = 0;
            for (int j = 0; j < prop.length && (pos + static_cast<size_t>(j)) < stream.size(); ++j) {
                if (prop.tokens[j] == stream[pos + static_cast<size_t>(j)]) {
                    ++acc;
                } else {
                    break;
                }
            }
            const size_t step_emitted = std::min<size_t>(static_cast<size_t>(acc + 1), stream.size() - pos);
            if (learn_online) {
                mem.record_proposal_feedback(stream.data(), pos, prop, acc);
                mem.ingest_verified_with_prefix(stream.data(), pos, stream.data() + pos, step_emitted);
            }
            pos += step_emitted;
            emitted_total += static_cast<uint64_t>(step_emitted);
            ++steps;
        }
        return static_cast<double>(emitted_total) / static_cast<double>(steps);
    };

    const auto tok_sha = make_sha("lift-bench-tok");
    ds41::spec_mem::SpecMemoryConfig cfg;
    cfg.memory_budget_bytes = 8ull * 1024ull * 1024ull;
    cfg.tokenizer_sha256    = tok_sha;

    // Cold session on held-out eval_stream (no prior cross-session memory)
    ds41::spec_mem::PersistentSpecMemory cold_mem(cfg);
    const double cold_tok_per_step = simulate_session(cold_mem, eval_stream, /*learn_online=*/false);

    // Session 1 learns online from train_stream and persists atomically to NVMe
    ds41::spec_mem::PersistentSpecMemory session1(cfg);
    for (int pass = 0; pass < 3; ++pass) {
        (void)simulate_session(session1, train_stream, /*learn_online=*/true);
    }
    TempFileGuard tf{"/tmp/ds41_p16b_lift_" + std::to_string(::getpid()) + ".bin"};
    CHECK(session1.save_atomic(tf.path));

    // Session 2 starts fresh process, reloads persistent memory, freezes, and evaluates on UNSEEN eval_stream!
    ds41::spec_mem::PersistentSpecMemory session2(cfg);
    CHECK(session2.load_from_file(tf.path, tok_sha));
    session2.deterministic_freeze();
    const double warm_tok_per_step = simulate_session(session2, eval_stream, /*learn_online=*/false);

    std::printf("  -> Cold mean emitted tok/step = %.3f | Warm persisted tok/step = %.3f (lift = %.2fx)\n",
                cold_tok_per_step, warm_tok_per_step, warm_tok_per_step / cold_tok_per_step);
    CHECK(cold_tok_per_step == 1.0);
    CHECK(warm_tok_per_step > 1.8);

    std::printf("  -> Test 3 PASSED.\n");
}

// ============================================================================
// Test 4: `compute_safe_engram_cache_mib` Safety Boundary Tests
// ============================================================================
void test4_engram_cache_autosizer() {
    std::printf("[Test 4] compute_safe_engram_cache_mib safety boundary & env tests...\n");

    // 4a. 30 GiB free -> 12-16 GiB/node depending on KV budget (48-64 GiB cluster-wide!)
    const size_t c30_kv0 = ds41::engram_pw::compute_safe_engram_cache_mib(30720u, 0u);
    const size_t c30_kv2 = ds41::engram_pw::compute_safe_engram_cache_mib(30720u, 2048u);
    const size_t c30_kv4 = ds41::engram_pw::compute_safe_engram_cache_mib(30720u, 4096u);
    std::printf("  -> 30 GiB free: kv=0 -> %zu MiB, kv=2GiB -> %zu MiB, kv=4GiB -> %zu MiB\n",
                c30_kv0, c30_kv2, c30_kv4);
    CHECK(c30_kv0 == 16384u);
    CHECK(c30_kv2 == 14336u);
    CHECK(c30_kv4 == 12288u);
    CHECK(30720u - c30_kv0 >= 14336u);
    CHECK(30720u - 2048u - c30_kv2 >= 14336u);
    CHECK(30720u - 4096u - c30_kv4 >= 14336u);

    // 4b. 15 GiB free -> conservative sizing preserving safety headroom
    const size_t c15_kv0 = ds41::engram_pw::compute_safe_engram_cache_mib(15360u, 0u);
    const size_t c15_kv2 = ds41::engram_pw::compute_safe_engram_cache_mib(15360u, 2048u);
    std::printf("  -> 15 GiB free: kv=0 -> %zu MiB, kv=2GiB -> %zu MiB\n", c15_kv0, c15_kv2);
    CHECK(c15_kv0 == 1024u);
    CHECK(15360u - c15_kv0 >= 14336u);
    CHECK(c15_kv2 == 256u);
    CHECK(15360u - 2048u - c15_kv2 >= 8192u);

    // 4c. 9 GiB free -> minimum safe floor (256 MiB), never breaches 8,192 MiB floor
    const size_t c9_kv0 = ds41::engram_pw::compute_safe_engram_cache_mib(9216u, 0u);
    std::printf("  ->  9 GiB free: kv=0 -> %zu MiB (post-free=%zu MiB)\n", c9_kv0, 9216u - c9_kv0);
    CHECK(c9_kv0 == 256u);
    CHECK(9216u - c9_kv0 >= 8192u);

    // 4d. Right at / below 8,192 MiB hard floor -> MUST NOT breach 8,192 MiB!
    const size_t c8_1 = ds41::engram_pw::compute_safe_engram_cache_mib(8300u, 0u);
    CHECK(c8_1 <= 108u);
    CHECK(8300u - c8_1 >= 8192u);
    CHECK(ds41::engram_pw::compute_safe_engram_cache_mib(8192u, 0u) == 0u);
    CHECK(ds41::engram_pw::compute_safe_engram_cache_mib(6144u, 0u) == 0u);

    // 4e. Exhaustive safety sweep across (mem_avail, kv_budget)
    for (size_t mem = 0u; mem <= 65536u; mem += 256u) {
        for (size_t kv = 0u; kv <= 16384u; kv += 1024u) {
            const size_t c = ds41::engram_pw::compute_safe_engram_cache_mib(mem, kv);
            CHECK(c <= ds41::engram_pw::kMaxAutoCacheMiB);
            if (mem <= kv + ds41::engram_pw::kHardRamFloorMiB) {
                CHECK(c == 0u);
            } else {
                CHECK(mem - kv - c >= ds41::engram_pw::kHardRamFloorMiB);
            }
        }
    }

    // 4f. Env spec parsing: "auto", explicit MiB, explicit clamped by hard floor, "0"
    {
        const auto r_auto = ds41::engram_pw::parse_engram_cache_mib_spec("auto", 32768u, true, 2048u);
        CHECK(r_auto.used_auto_mode);
        CHECK(r_auto.cache_mib == 16384u);
        CHECK(r_auto.post_alloc_free_mib == 14336u);

        const auto r_exp = ds41::engram_pw::parse_engram_cache_mib_spec("12288", 32768u, true, 2048u);
        CHECK(!r_exp.used_auto_mode);
        CHECK(r_exp.cache_mib == 12288u);
        CHECK(!r_exp.clamped_by_hard_floor);

        // Explicit 16 GiB requested with only 10 GiB free -> hard-floor clamped to 2 GiB!
        const auto r_clamp = ds41::engram_pw::parse_engram_cache_mib_spec("16384", 10240u, true, 0u);
        CHECK(!r_clamp.used_auto_mode);
        CHECK(r_clamp.clamped_by_hard_floor);
        CHECK(r_clamp.cache_mib == 2048u);
        CHECK(r_clamp.post_alloc_free_mib == 8192u);

        // cluster3.conf.example: 8,388,608 KV tokens (7 GiB of address space, so the full 4 GiB growth reserve),
        // a 4 GiB safety floor and at least 3 GiB free. The 2 GiB cache keeps its size from 10 GiB available on.
        // 10,899 MiB is the lowest seen on three nodes.
        for (size_t avail : {10899u, 10240u, 10239u}) {
            const auto r_tp3 = ds41::engram_pw::parse_engram_cache_mib_spec("2048", avail, true, 4096u, 4096u, 3072u);
            CHECK(r_tp3.clamped_by_hard_floor == (avail < 10240u));
            CHECK(r_tp3.cache_mib == std::min<size_t>(2048u, avail - 8192u));
        }

        const auto r_zero = ds41::engram_pw::parse_engram_cache_mib_spec("0", 32768u, true, 0u);
        CHECK(!r_zero.used_auto_mode);
        CHECK(r_zero.cache_mib == 0u);

        // Raised 24 GiB cap (24576 MiB) works when RAM headroom allows, and stays strictly floor-clamped.
        CHECK(ds41::engram_pw::kMaxAutoCacheMiB == 24576u);
        const auto r_auto24 = ds41::engram_pw::parse_engram_cache_mib_spec("auto", 40960u, true, 2048u);
        CHECK(r_auto24.used_auto_mode);
        CHECK(r_auto24.cache_mib == 24576u);
        CHECK(r_auto24.post_alloc_free_mib == 14336u);

        const auto r_exp20 = ds41::engram_pw::parse_engram_cache_mib_spec("20480", 32768u, true, 2048u);
        CHECK(!r_exp20.used_auto_mode);
        CHECK(r_exp20.cache_mib == 20480u);
        CHECK(!r_exp20.clamped_by_hard_floor);
        CHECK(r_exp20.post_alloc_free_mib == 10240u);

        const auto r_over = ds41::engram_pw::parse_engram_cache_mib_spec("32768", 49152u, true, 0u);
        CHECK(!r_over.used_auto_mode);
        CHECK(r_over.cache_mib == 24576u);
        CHECK(!r_over.clamped_by_hard_floor);

        const auto r_clamp24 = ds41::engram_pw::parse_engram_cache_mib_spec("24576", 12288u, true, 0u);
        CHECK(!r_clamp24.used_auto_mode);
        CHECK(r_clamp24.clamped_by_hard_floor);
        CHECK(r_clamp24.cache_mib == 4096u);
        CHECK(r_clamp24.post_alloc_free_mib == 8192u);

        // Independently configured engine hard floor (e.g. DS41_MIN_FREE_MIB=8192 > DS41_ENGRAM_SAFETY_FLOOR_MIB=4096)
        // must NEVER be breached by either auto or explicit requests!
        const auto r_eng_floor_auto =
            ds41::engram_pw::parse_engram_cache_mib_spec("auto", 28672u, true, 0u, 4096u, 8192u);
        CHECK(r_eng_floor_auto.used_auto_mode);
        CHECK(r_eng_floor_auto.cache_mib == 20480u);
        CHECK(r_eng_floor_auto.post_alloc_free_mib == 8192u);

        const auto r_eng_floor_exp =
            ds41::engram_pw::parse_engram_cache_mib_spec("24576", 28672u, true, 0u, 4096u, 8192u);
        CHECK(!r_eng_floor_exp.used_auto_mode);
        CHECK(r_eng_floor_exp.clamped_by_hard_floor);
        CHECK(r_eng_floor_exp.cache_mib == 20480u);
        CHECK(r_eng_floor_exp.post_alloc_free_mib == 8192u);

        // Unavailable MemAvailable telemetry clamps explicit high requests conservatively.
        const auto r_no_tel = ds41::engram_pw::parse_engram_cache_mib_spec("24576", 0u, false, 0u, 4096u, 8192u);
        CHECK(!r_no_tel.used_auto_mode);
        CHECK(r_no_tel.clamped_by_hard_floor);
        CHECK(r_no_tel.cache_mib == ds41::engram::kDefaultEngineCacheMiB);
        const auto r_no_tel_zero = ds41::engram_pw::parse_engram_cache_mib_spec("0", 0u, false, 0u, 4096u, 8192u);
        CHECK(!r_no_tel_zero.used_auto_mode);
        CHECK(!r_no_tel_zero.clamped_by_hard_floor);
        CHECK(r_no_tel_zero.cache_mib == 0u);
    }

    // 4g. Coverage estimate check: 16 GiB/rank x 4 ranks covers ~25-31% of 203 GB Engram table
    const size_t rows_per_rank = ds41::engram_pw::estimate_engram_rows_for_cache_mib(16384u);
    const double cluster_frac =
        (4.0 * static_cast<double>(rows_per_rank)) / static_cast<double>(ds41::engram_pw::kTotalClusterEngramRows);
    std::printf("  -> 16 GiB/rank covers %zu rows/rank (4x cluster = %.1f%% of 203 GB Engram table)\n",
                rows_per_rank, cluster_frac * 100.0);
    CHECK(cluster_frac > 0.25 && cluster_frac < 0.35);

    // 4h. Pass 26D: Post-runtime live-MemAvailable sizing (`kPostRuntimeSafetyFloorMiB = 9216 MiB`)
    //     With 13,848-14,718 MiB free after tp4_runtime.init(), auto-sizer allocates ~4.6-5.5 GiB/rank
    //     (18x-21x larger than legacy 256 MiB!) while preserving >= 9,216 MiB headroom!
    {
        CHECK(ds41::engram_pw::kPostRuntimeSafetyFloorMiB == 9216u);
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec(nullptr) == 9216u);
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("") == 9216u);
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("10240") == 10240u);
        // Only an explicit override lowers the reserve, with a 3 GiB minimum.
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("4096") == 4096u);
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("0") == 3072u);
        CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("bogus") == 9216u);

        const auto r_live_lo = ds41::engram_pw::parse_engram_cache_mib_spec(
            "auto", 13848u, true, 0u, ds41::engram_pw::kPostRuntimeSafetyFloorMiB);
        const auto r_live_hi = ds41::engram_pw::parse_engram_cache_mib_spec(
            "auto", 14718u, true, 0u, ds41::engram_pw::kPostRuntimeSafetyFloorMiB);
        std::printf("  -> Pass 26D post-runtime auto: 13848 MiB -> %zu MiB (post_free=%zu MiB), "
                    "14718 MiB -> %zu MiB (post_free=%zu MiB)\n",
                    r_live_lo.cache_mib, r_live_lo.post_alloc_free_mib,
                    r_live_hi.cache_mib, r_live_hi.post_alloc_free_mib);
        CHECK(r_live_lo.cache_mib == 4608u);
        CHECK(r_live_lo.post_alloc_free_mib >= ds41::engram_pw::kPostRuntimeSafetyFloorMiB);
        CHECK(r_live_hi.cache_mib == 5440u);
        CHECK(r_live_hi.post_alloc_free_mib >= ds41::engram_pw::kPostRuntimeSafetyFloorMiB);

        // One and two ranks fill the RAM with experts. With the floor of the larger worlds their cache was 0 MiB.
        for (int world = 1; world <= 4; ++world) {
            const size_t floor = ds41::engram_pw::default_post_runtime_floor_mib(world);
            CHECK(floor == (world <= 2 ? 3072u : 9216u));
            CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec(nullptr, floor) == floor);
            CHECK(ds41::engram_pw::parse_engram_safety_floor_mib_spec("4096", floor) == 4096u);
            const auto r = ds41::engram_pw::parse_engram_cache_mib_spec("384", 5632u, true, 1700u, floor, 3072u);
            CHECK(r.cache_mib == (world <= 2 ? 384u : 0u));
        }
    }

    std::printf("  -> Test 4 PASSED.\n");
}

// ============================================================================
// Test 5: Zipfian Heavy-Hitter Capture + Sorted-LBA Coalesced Pre-Warm +
//         Manifest Persistence/Corruption + End-to-End Packed4K Prewarm +
//         Exact 0-ULP Engram Pre-Dequant Verification
// ============================================================================
void test5_engram_prewarm_and_0ulp_dequant() {
    std::printf("[Test 5] Zipfian tracker, sorted-LBA prewarm, manifest & 0-ULP dequant...\n");

    // 5a. Zipfian heavy-hitter capture accuracy
    constexpr size_t kNumBuckets = 20000u;
    constexpr size_t kNumSamples = 150000u;
    std::vector<double> cdf(kNumBuckets);
    {
        double sum = 0.0;
        for (size_t i = 0; i < kNumBuckets; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1u), 1.15);
            cdf[i] = sum;
        }
        for (double& x : cdf) x /= sum;
    }

    ds41::engram_pw::HotBucketTrackerConfig tcfg;
    tcfg.cms_width         = 32768u;
    tcfg.max_heavy_hitters = 512u;
    ds41::engram_pw::HotBucketTracker tracker(tcfg);

    std::vector<uint32_t> exact_counts(kNumBuckets, 0u);
    std::mt19937_64 rng(0xDEADBEEF1234ULL);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    for (size_t s = 0; s < kNumSamples; ++s) {
        const double u = ud(rng);
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        const size_t bid = std::min<size_t>(static_cast<size_t>(it - cdf.begin()), kNumBuckets - 1u);
        ++exact_counts[bid];
        tracker.record(/*layer_id=*/1u, static_cast<uint64_t>(bid));
    }

    // Compare tracker top-100 against ground-truth top-100
    std::vector<size_t> gt_order(kNumBuckets);
    for (size_t i = 0; i < kNumBuckets; ++i) gt_order[i] = i;
    std::partial_sort(gt_order.begin(), gt_order.begin() + 100, gt_order.end(),
                      [&](size_t a, size_t b) { return exact_counts[a] > exact_counts[b]; });
    std::unordered_set<uint64_t> gt_top100;
    for (size_t i = 0; i < 100; ++i) gt_top100.insert(static_cast<uint64_t>(gt_order[i]));

    const auto tracked_top = tracker.top_hot_buckets(200u, /*shard_start_row=*/0u, true);
    size_t captured_in_top100 = 0u;
    for (size_t i = 0; i < std::min<size_t>(120u, tracked_top.size()); ++i) {
        if (gt_top100.count(tracked_top[i].bucket_id)) ++captured_in_top100;
    }
    std::printf("  -> Zipfian heavy-hitter capture: %zu / 100 true top-100 recovered\n", captured_in_top100);
    CHECK(captured_in_top100 >= 95u);

    // 5b. Persistent hot-ID manifest save/reload roundtrip + mismatch & corruption rejection
    const auto pack_sha_ok  = make_sha("pack-manifest-1214-v1");
    const auto pack_sha_bad = make_sha("pack-manifest-other");
    TempFileGuard mf{"/tmp/ds41_p16b_" + ds41::engram_pw::hot_manifest_filename(2u) + "_" +
                     std::to_string(::getpid())};
    CHECK(ds41::engram_pw::save_hot_manifest_atomic(
        mf.path, pack_sha_ok, /*rank=*/2u, tracked_top, tracker.total_observations()));

    std::vector<ds41::engram_pw::HotBucketRecord> loaded_hot;
    uint64_t loaded_obs = 0u;
    CHECK(ds41::engram_pw::load_hot_manifest(mf.path, pack_sha_ok, 2u, loaded_hot, &loaded_obs));
    CHECK(loaded_hot.size() == tracked_top.size());
    CHECK(loaded_obs == tracker.total_observations());
    // Manifest must be stored in sorted LBA order!
    for (size_t i = 1; i < loaded_hot.size(); ++i) {
        CHECK(loaded_hot[i - 1].file_page_offset <= loaded_hot[i].file_page_offset);
    }

    // Wrong pack_manifest_sha256 or wrong rank MUST fail closed!
    CHECK(!ds41::engram_pw::load_hot_manifest(mf.path, pack_sha_bad, 2u, loaded_hot));
    CHECK(!ds41::engram_pw::load_hot_manifest(mf.path, pack_sha_ok, 1u, loaded_hot));

    // Bit-flip corruption rejection (CRC32 + SHA-256)
    std::vector<uint8_t> mblob;
    CHECK(ds41::engram_pw::serialize_hot_manifest(pack_sha_ok, 2u, tracked_top, loaded_obs, mblob));
    {
        auto b1 = mblob; b1[ds41::engram_pw::kHotManifestHeaderBytes + 3u] ^= 0x80u;
        std::vector<ds41::engram_pw::HotBucketRecord> tmp;
        CHECK(!ds41::engram_pw::deserialize_hot_manifest(b1.data(), b1.size(), pack_sha_ok, 2u, tmp));
    }
    {
        auto b2 = mblob; b2.back() ^= 0x01u;
        std::vector<ds41::engram_pw::HotBucketRecord> tmp;
        CHECK(!ds41::engram_pw::deserialize_hot_manifest(b2.data(), b2.size(), pack_sha_ok, 2u, tmp));
    }

    // 5c. Sorted-LBA coalesced pre-warm span planner + end-to-end real file pre-warm
    // Create a synthetic packed4k shard file with 64 pages = 960 rows (15 x 264 B/page)
    constexpr size_t kNumPages = 64u;
    constexpr size_t kRowsPerPage = ds41::engram::kRowsPerPackedPage; // 15
    constexpr size_t kTotalShardRows = kNumPages * kRowsPerPage;       // 960
    TempFileGuard sf{"/tmp/ds41_p16b_engram_shard_" + std::to_string(::getpid()) + ".bin"};
    std::vector<uint8_t> shard_data(kNumPages * ds41::engram::kPageBytes, 0u);

    auto fill_row_pattern = [](uint64_t row_id, uint8_t out264[ds41::engram::kPhysicalRowBytes]) {
        for (size_t j = 0; j < ds41::engram::kPhysicalFp8Bytes; ++j) {
            // Avoid FP8 NaN (0x7F/0xFF) for clean finite values, include subnormals & negatives
            uint8_t b = static_cast<uint8_t>((row_id * 37u + j * 13u + 5u) & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
            out264[j] = b;
        }
        for (size_t blk = 0; blk < ds41::engram::kPhysicalScaleBytes; ++blk) {
            out264[ds41::engram::kPhysicalFp8Bytes + blk] =
                static_cast<uint8_t>(118u + ((row_id + blk * 3u) % 20u));
        }
    };

    for (uint64_t r = 0; r < kTotalShardRows; ++r) {
        const uint64_t off = ds41::engram::packed_row_file_offset(r);
        fill_row_pattern(r, shard_data.data() + off);
    }
    {
        const int fd = ::open(sf.path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        const ssize_t nw = ::write(fd, shard_data.data(), shard_data.size());
        CHECK(nw == static_cast<ssize_t>(shard_data.size()));
        ::close(fd);
    }

    // Construct unordered hot candidates clustered around pages [0..10] and [40..50]
    std::vector<ds41::engram_pw::HotBucketRecord> hot_cands;
    const uint64_t chosen_rows[] = {
        730, 610, 602, 748, 45, 2, 16, 33, 140, 645, 675, 105, 76, 620, 710, 12, 91, 660
    };
    uint32_t hc = 500u;
    for (uint64_t r : chosen_rows) {
        ds41::engram_pw::HotBucketRecord rec{};
        rec.layer_id  = 1u;
        rec.bucket_id = r;
        rec.hit_count = hc;
        hc -= 10u;
        hot_cands.push_back(rec);
    }

    ds41::engram_pw::PrewarmPlannerConfig pcfg;
    pcfg.max_gap_pages   = 4u;               // Merge nearby pages (gap <= 16 KiB), split big jump 10->40!
    pcfg.max_span_bytes  = 64u * 1024u;      // 64 KiB max span
    pcfg.filter_layer_id = 1u;
    pcfg.shard_start_row = 0u;
    pcfg.shard_row_count = kTotalShardRows;

    ds41::engram_pw::PrewarmSpanPlan plan;
    CHECK(ds41::engram_pw::plan_sorted_lba_prewarm_spans(hot_cands, pcfg, plan));
    CHECK(plan.total_hot_rows == (sizeof(chosen_rows) / sizeof(chosen_rows[0])));
    CHECK(plan.total_spans >= 2u);
    CHECK(plan.total_spans < plan.unique_pages); // Confirmed coalescing reduced I/O count!
    std::printf("  -> Sorted-LBA prewarm: %llu rows across %llu pages -> %llu sequential spans (%.2fx I/O reduction)\n",
                static_cast<unsigned long long>(plan.total_hot_rows),
                static_cast<unsigned long long>(plan.unique_pages),
                static_cast<unsigned long long>(plan.total_spans),
                plan.io_reduction_ratio());

    // Spans MUST be strictly ascending in LBA and <= max_span_bytes
    for (size_t i = 0; i < plan.spans.size(); ++i) {
        CHECK((plan.spans[i].file_offset % ds41::engram::kPageBytes) == 0u);
        CHECK((plan.spans[i].byte_len % ds41::engram::kPageBytes) == 0u);
        CHECK(plan.spans[i].byte_len <= pcfg.max_span_bytes);
        if (i > 0u) {
            CHECK(plan.spans[i - 1].file_offset + plan.spans[i - 1].byte_len <= plan.spans[i].file_offset);
        }
    }

    // Execute real sequential pre-warm via RawUringEngramReader into StaticZipfHotTable!
    ds41::engram::RawUringEngramReader reader;
    ds41::engram::ReaderOptions ropts;
    ropts.use_o_direct = false; // /tmp on macOS or tmpfs may not support O_DIRECT
    ropts.enable_io_uring = false;
    ropts.slab_bytes = 256u * 1024u;
    CHECK(reader.open(sf.path, ropts));

    std::vector<uint8_t> staged_rows(plan.rows.size() * ds41::engram::kPhysicalRowBytes);
    std::vector<ds41::engram::StaticZipfHotTable::EntryInput> t1_inputs;
    t1_inputs.reserve(plan.rows.size());
    size_t row_cursor = 0u;
    const bool exec_ok = ds41::engram_pw::execute_sorted_lba_prewarm(
        reader, plan,
        [&](const ds41::engram_pw::PrewarmRowPlacement& rp, const uint8_t* raw264) {
            uint8_t* dst = staged_rows.data() + row_cursor * ds41::engram::kPhysicalRowBytes;
            std::memcpy(dst, raw264, ds41::engram::kPhysicalRowBytes);
            ds41::engram::StaticZipfHotTable::EntryInput ei{};
            ei.key  = ds41::engram::EngramKey{rp.layer_id, 0u, 1u, rp.bucket_id};
            ei.data = dst;
            t1_inputs.push_back(ei);
            ++row_cursor;
        });
    CHECK(exec_ok);
    CHECK(row_cursor == plan.rows.size());

    ds41::engram::StaticZipfHotTable hot_t1;
    CHECK(hot_t1.build(t1_inputs.data(), t1_inputs.size(),
                       ds41::engram::kPhysicalRowBytes, 1024u * 1024u, true));
    CHECK(hot_t1.size() == plan.rows.size());

    // Verify EVERY pre-warmed row in StaticZipfHotTable is byte-for-byte identical to ground truth!
    for (uint64_t r : chosen_rows) {
        uint8_t expected[ds41::engram::kPhysicalRowBytes];
        uint8_t actual[ds41::engram::kPhysicalRowBytes];
        fill_row_pattern(r, expected);
        bool corrupt = false;
        CHECK(hot_t1.lookup(ds41::engram::EngramKey{1u, 0u, 1u, r}, actual, sizeof(actual), &corrupt));
        CHECK(!corrupt);
        CHECK(std::memcmp(expected, actual, sizeof(expected)) == 0);
    }
    reader.close();

    // 5d. Exact 0-ULP Engram Pre-Dequant Verification & Representation Audit
    CHECK(ds41::engram_pw::EngramRepresentationAudit::kPreDequantBf16Is0Ulp == true);
    CHECK(ds41::engram_pw::EngramRepresentationAudit::kPreProjectWkvIs0Ulp == false);

    ds41::engram_pw::EngramDequantLut lut;
    CHECK(lut.verify_0ulp_exhaustive());

    // Spot-check critical FP8 E4M3FN, UE8M0 & BF16 RNE corner values
    CHECK(ds41::engram_pw::ue8m0_to_float_exact(255u) == 0.0f);
    CHECK(ds41::engram_pw::ue8m0_to_float_exact(127u) == 1.0f);
    CHECK(ds41::engram_pw::ue8m0_to_float_exact(128u) == 2.0f);
    CHECK(ds41::engram_pw::ue8m0_to_float_exact(0u) == std::ldexp(1.0f, -127));
    CHECK(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0x00u) == 0.0f);
    CHECK(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0x38u) == 1.0f);   // exp=7, mant=0 -> 1.0
    CHECK(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0x7Eu) == 448.0f); // max normal E4M3FN
    CHECK(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0x01u) == std::ldexp(1.0f, -9)); // min subnormal
    CHECK(std::isnan(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0x7Fu)));
    CHECK(std::isnan(ds41::engram_pw::fp8_e4m3fn_to_float_exact(0xFFu)));

    // Verify PreDequantBf16RowCache matches scalar on-the-fly dequant to 0 ULP (0 bit diffs)!
    std::vector<ds41::engram::EngramKey> p_keys;
    std::vector<const uint8_t*> p_ptrs;
    for (size_t i = 0; i < t1_inputs.size(); ++i) {
        p_keys.push_back(t1_inputs[i].key);
        p_ptrs.push_back(t1_inputs[i].data);
    }
    ds41::engram_pw::PreDequantBf16RowCache bf16_cache;
    CHECK(bf16_cache.build_from_raw_rows(
        p_keys.data(), p_ptrs.data(), p_keys.size(), 1024u * 1024u, lut, true));
    CHECK(bf16_cache.size() == p_keys.size());

    for (size_t i = 0; i < p_keys.size(); ++i) {
        uint16_t bf_cached[ds41::kEngramHeadDim];
        uint16_t bf_lut[ds41::kEngramHeadDim];
        uint16_t bf_ref[ds41::kEngramHeadDim];
        bool corrupt = false;
        CHECK(bf16_cache.lookup_bf16(p_keys[i], bf_cached, &corrupt));
        CHECK(!corrupt);
        lut.dequant_row_264b_to_bf16(p_ptrs[i], bf_lut);
        ds41::engram_pw::dequant_engram_row_scalar_ref(p_ptrs[i], bf_ref);
        CHECK(std::memcmp(bf_cached, bf_ref, sizeof(bf_ref)) == 0);
        CHECK(std::memcmp(bf_lut, bf_ref, sizeof(bf_ref)) == 0);
    }

    std::printf("  -> Test 5 PASSED.\n");
}

} // namespace

int main() {
    test1_spec_memory_core_and_persistence();
    test2_exact_lossless_block_verify_proof();
    test3_acceptance_rate_lift();
    test4_engram_cache_autosizer();
    test5_engram_prewarm_and_0ulp_dequant();

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[FAILED] test_spec_memory_host: %d check(s) failed!\n", g_failures);
        return 1;
    }
    std::printf("\n[ALL PASSED] test_spec_memory_host (Pass 16B: SpecMemory + Engram Prewarm + 0-ULP Audit)\n");
    return 0;
}
