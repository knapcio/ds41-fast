// ============================================================================
// tests/test_p16e_indexer_host.cpp — Pass 16E Host Verification Suite
//   1. Exact Higham Split NoPE/RoPE MXFP4 Sub-Page Certificate Soundness
//      (clustered, RoPE-rotated, signed negative+positive iw, exact ties,
//       extreme scales, NaN/Inf fail-closed, unfinalized open page!)
//   2. 3-State Env & Regime Gating for DS41_PREFILL_CSA2_PRUNE and
//      DS41_STRIDED_ENC_INDEXER (auto vs forced ON vs forced OFF)
//   3. Exact Row-Permutation Bijection for Fused Ring-Direct Q-A2A,
//      TopK-A2A, and 1-Call Packed TopK+TopK_n AllGather + Unperm!
//   4. DS41_PREFILL_INDEXER_Q8: page certificates kept across prefill chunks
//      (append, partial tail, rewind, reset, shared pages) equal a full rebuild,
//      also when small chunks, or the short last rank of an uneven chunk, fall
//      back to the Q4 path on the same workspace.
// ============================================================================

#include "ds41_config.h"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

// Quantize-dequantize a 128-dim vector into exact MXFP4 (4 blocks of 32 E2M1 x UE8M0)
void quant_dequant_mxf4_128(const float* in, float* out) {
    using namespace ds41::csa2_prune::host_ref;
    for (int blk = 0; blk < 4; ++blk) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(in[blk * 32 + j]));
        const uint8_t sc_u8 = ue8m0_from_amax_fp4(amax);
        const float inv_sc  = ue8m0_to_inv_float(sc_u8);
        const float sc      = ue8m0_to_float(sc_u8);
        for (int j = 0; j < 32; ++j) {
            const uint8_t nib = encode_fp4_e2m1_nibble(in[blk * 32 + j] * inv_sc);
            out[blk * 32 + j] = decode_fp4_e2m1_nibble(nib) * sc;
        }
    }
}

float exact_mxf4_relu_score(const float* q_32x128, const float* iw_32, const float* k_128) {
    float s = 0.0f;
    for (int h = 0; h < ds41::kIndexHeads; ++h) {
        const float* qh = q_32x128 + static_cast<size_t>(h) * 128u;
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) dot = std::fma(qh[d], k_128[d], dot);
        s += std::fmax(dot, 0.0f) * iw_32[h];
    }
    return s;
}

void test_higham_mxf4_soundness_and_pruning() {
    using namespace ds41::csa2_prune::host_ref;
    std::mt19937 rng(16052026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Clustered semantic NoPE + RoPE keys across 256 pages (16,384 compressed keys)
    constexpr int P = 256;
    constexpr int N = P * 64;
    constexpr int TOPK = ds41::kIndexTopK;
    std::vector<float> keys(static_cast<size_t>(N) * 128u);
    std::vector<HostPageCert> certs(P);

    for (int p = 0; p < P; ++p) {
        const bool hot = (p == 5 || p == 42 || p == 100 || p == 137 || p == 199 ||
                          p == 200 || p == 211 || p == 230 || p == 240 || p == 250);
        std::array<float, 128> topic{};
        for (int d = 0; d < 64; ++d) {
            topic[static_cast<size_t>(d)] = hot ? 1.8f : (nd(rng) * 0.45f);
        }
        for (int d = 64; d < 128; ++d) {
            topic[static_cast<size_t>(d)] = nd(rng) * 0.20f;
        }
        for (int j = 0; j < 64; ++j) {
            const int pos = p * 64 + j;
            std::array<float, 128> raw{};
            for (int d = 0; d < 64; ++d) {
                raw[static_cast<size_t>(d)] = topic[static_cast<size_t>(d)] + nd(rng) * 0.08f;
            }
            // Apply realistic YaRN RoPE to tail 64 dims
            for (int pair = 0; pair < 32; ++pair) {
                const double theta = std::pow(160000.0, -static_cast<double>(pair) / 32.0);
                const double ang = static_cast<double>(pos) * theta;
                const float cs = static_cast<float>(std::cos(ang));
                const float sn = static_cast<float>(std::sin(ang));
                const float x0 = topic[static_cast<size_t>(64 + 2 * pair)] + nd(rng) * 0.04f;
                const float x1 = topic[static_cast<size_t>(64 + 2 * pair + 1)] + nd(rng) * 0.04f;
                raw[static_cast<size_t>(64 + 2 * pair)]     = x0 * cs - x1 * sn;
                raw[static_cast<size_t>(64 + 2 * pair + 1)] = x0 * sn + x1 * cs;
            }
            quant_dequant_mxf4_128(raw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
        }
        // Mark last page unfinalized to verify it is NEVER pruned!
        certs[static_cast<size_t>(p)] = build_page_cert_host(
            keys.data() + static_cast<size_t>(p) * 64u * 128u, /*finalized=*/(p != P - 1));
    }
    CHECK(!certs[P - 1].finalized && !std::isfinite(certs[P - 1].r_lo_up),
          "Unfinalized page must have non-finite radius");

    // 2. Test 16 diverse queries (including mixed signed positive+negative iw!)
    int total_pruned = 0;
    int total_pages  = 0;
    for (int qi = 0; qi < 16; ++qi) {
        std::vector<float> q(static_cast<size_t>(ds41::kIndexHeads) * 128u);
        std::array<float, ds41::kIndexHeads> iw{};
        for (int h = 0; h < ds41::kIndexHeads; ++h) {
            std::array<float, 128> qraw{};
            for (int d = 0; d < 64; ++d) qraw[static_cast<size_t>(d)] = 0.6f + nd(rng) * 0.2f;
            for (int d = 64; d < 128; ++d) qraw[static_cast<size_t>(d)] = nd(rng) * 0.15f;
            quant_dequant_mxf4_128(qraw.data(), q.data() + static_cast<size_t>(h) * 128u);
            // Mix positive, negative, and zero head weights!
            if (h % 7 == 0)      iw[static_cast<size_t>(h)] = -0.02f * static_cast<float>((h % 3) + 1);
            else if (h % 11 == 0) iw[static_cast<size_t>(h)] = 0.0f;
            else                 iw[static_cast<size_t>(h)] = 0.03f * (1.0f + 0.1f * static_cast<float>(qi));
        }

        // Verify UB >= exact score for EVERY key in EVERY page!
        std::vector<std::pair<float, int32_t>> full_scores;
        full_scores.reserve(N);
        std::vector<float> ubs(P);
        for (int p = 0; p < P; ++p) {
            const float ub = page_ub_host(q.data(), iw.data(), certs[static_cast<size_t>(p)]);
            ubs[static_cast<size_t>(p)] = ub;
            if (p == P - 1) CHECK(!std::isfinite(ub), "Unfinalized page UB must be +INF");
            for (int j = 0; j < 64; ++j) {
                const int pos = p * 64 + j;
                const float sc = exact_mxf4_relu_score(
                    q.data(), iw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
                CHECK(ub >= sc, "SOUNDNESS VIOLATION qi=%d p=%d j=%d ub=%.9g < sc=%.9g",
                      qi, p, j, static_cast<double>(ub), static_cast<double>(sc));
                full_scores.push_back({sc, pos});
            }
        }

        auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::sort(full_scores.begin(), full_scores.end(), cmp);
        const float kth = full_scores[TOPK - 1].first;

        // Exact pruned selection using strict `ub < kth`
        std::vector<std::pair<float, int32_t>> pruned_scores;
        int pruned_here = 0;
        for (int p = 0; p < P; ++p) {
            if (std::isfinite(ubs[static_cast<size_t>(p)]) && ubs[static_cast<size_t>(p)] < kth) {
                ++pruned_here;
                continue;
            }
            for (int j = 0; j < 64; ++j) {
                const int pos = p * 64 + j;
                const float sc = exact_mxf4_relu_score(
                    q.data(), iw.data(), keys.data() + static_cast<size_t>(pos) * 128u);
                pruned_scores.push_back({sc, pos});
            }
        }
        std::sort(pruned_scores.begin(), pruned_scores.end(), cmp);
        CHECK(static_cast<int>(pruned_scores.size()) >= TOPK, "Too few surviving keys");
        for (int k = 0; k < TOPK; ++k) {
            CHECK(pruned_scores[static_cast<size_t>(k)].second == full_scores[static_cast<size_t>(k)].second,
                  "Top-512 index mismatch at qi=%d k=%d", qi, k);
            CHECK(pruned_scores[static_cast<size_t>(k)].first == full_scores[static_cast<size_t>(k)].first,
                  "Top-512 score mismatch at qi=%d k=%d", qi, k);
        }
        total_pruned += pruned_here;
        total_pages  += (P - 1);
    }
    const double prune_pct = 100.0 * static_cast<double>(total_pruned) / static_cast<double>(total_pages);
    CHECK(prune_pct > 70.0, "Expected >70%% prune ratio on clustered RoPE keys, got %.2f%%", prune_pct);

    // 3. Adversarial edge cases: exact ties, NaN/Inf fail-closed, extreme scales
    std::vector<float> identical_page(64u * 128u, 1.5f);
    auto tie_cert = build_page_cert_host(identical_page.data(), true);
    std::vector<float> q_ones(static_cast<size_t>(ds41::kIndexHeads) * 128u, 1.0f);
    std::array<float, ds41::kIndexHeads> iw_ones{};
    iw_ones.fill(0.25f);
    const float sc_tie = exact_mxf4_relu_score(q_ones.data(), iw_ones.data(), identical_page.data());
    const float ub_tie = page_ub_host(q_ones.data(), iw_ones.data(), tie_cert);
    CHECK(ub_tie >= sc_tie, "Tie page UB violation: ub=%.9g < sc=%.9g",
          static_cast<double>(ub_tie), static_cast<double>(sc_tie));

    // NaN in keys -> fail-closed (+INF)
    std::vector<float> nan_page = identical_page;
    nan_page[17] = std::numeric_limits<float>::quiet_NaN();
    auto nan_cert = build_page_cert_host(nan_page.data(), true);
    CHECK(!nan_cert.finalized && !std::isfinite(page_ub_host(q_ones.data(), iw_ones.data(), nan_cert)),
          "NaN page must fail closed to +INF");

    // NaN scale (UE8M0 = 255) in any of the 4 blocks -> fail-closed (+INF). With negative head weights such a key
    // scores 0, the best score possible, while a certificate that reads the block as zeros allows less than that.
    {
        std::array<float, ds41::kIndexHeads> iw_neg{};
        iw_neg.fill(-0.25f);
        for (int blk = 0; blk < 4; ++blk) {
            std::vector<float> page = identical_page, as_zeros = identical_page;
            for (int d = blk * 32; d < blk * 32 + 32; ++d) {
                page[9u * 128u + static_cast<size_t>(d)]     = decode_fp4_e2m1_nibble(3u) * ue8m0_to_float(255u);
                as_zeros[9u * 128u + static_cast<size_t>(d)] = 0.0f;
            }
            const float score = exact_mxf4_relu_score(q_ones.data(), iw_neg.data(), page.data() + 9u * 128u);
            CHECK(score == 0.0f, "block %d: a NaN key must score 0, got %.9g", blk, static_cast<double>(score));
            const auto cert = build_page_cert_host(page.data(), true);
            CHECK(!cert.finalized && !std::isfinite(cert.r_lo_up) && !std::isfinite(cert.r_hi_up) &&
                      !std::isfinite(page_ub_host(q_ones.data(), iw_neg.data(), cert)),
                  "block %d: a page with a NaN scale must fail closed to +INF", blk);
            const float ub = page_ub_host(q_ones.data(), iw_neg.data(), build_page_cert_host(as_zeros.data(), true));
            CHECK(ub < score, "block %d: control bound %.9g is not below the score", blk, static_cast<double>(ub));
        }
    }

    // NaN in iw -> fail-closed (+INF)
    auto iw_nan = iw_ones;
    iw_nan[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!std::isfinite(page_ub_host(q_ones.data(), iw_nan.data(), tie_cert)),
          "NaN iw must fail closed to +INF");

    std::printf("  [PASS] Higham split NoPE/RoPE MXFP4 cert soundness: 0/512 diffs, %.1f%% pruned (ties+NaN+unfinalized verified)\n",
                prune_pct);
}

void test_regime_gating_logic() {
    using namespace ds41::csa2_prune;
    // CSA2 prefill pruner gating (GB10 silicon-proven strict net-win default: ctx>=16K && c_len>=16K)
    CHECK(!should_use_prefill_csa2_prune(0, 65536, 32768, 512, 4096), "mode=0 must disable");
    CHECK( should_use_prefill_csa2_prune(1, 8192,  4096,  64,  4096), "mode=1 must enable >=8K");
    CHECK(!should_use_prefill_csa2_prune(-1, 8192, 4096,  64,  4096), "auto must disable L2 8K (0.89x)");
    CHECK(!should_use_prefill_csa2_prune(-1, 16384, 8192, 128, 4096), "auto must disable L2 16K (0.97x)");
    CHECK( should_use_prefill_csa2_prune(-1, 16384, 16384, 256, 4096), "auto must enable L20 16K (1.10x)");
    CHECK( should_use_prefill_csa2_prune(-1, 32768, 16384, 256, 4096), "auto must enable L2 32K (1.25x)");
    CHECK( should_use_prefill_csa2_prune(-1, 131072, 65536, 1024, 4096), "auto must enable 128K ctx (2.74x..7.93x)");
    CHECK(!should_use_prefill_csa2_prune(-1, 131072, 65536, 1024, 512), "must fail closed if > ws_max_pages");

    // Ring-Direct strided encoder indexer gating
    CHECK(!should_use_strided_enc_indexer(0, true, false, false, 16384, 16384), "mode=0 must disable");
    CHECK( should_use_strided_enc_indexer(1, false, true, true, 8192, 4096), "mode=1 forces ON >=4K");
    CHECK(!should_use_strided_enc_indexer(-1, false, false, false, 16384, 16384), "auto requires Direct-MR Ring A2A");
    CHECK(!should_use_strided_enc_indexer(-1, true, true, true, 8192, 4096), "auto must NOT regress PF_16K CQSP Ping-Pong");
    CHECK(!should_use_strided_enc_indexer(-1, true, true, true, 8192, 8192), "auto must NOT stall CQSP Ping-Pong at mb.m=8192");
    CHECK( should_use_strided_enc_indexer(-1, true, true, true, 16384, 8192), "auto enables CQSP Ping-Pong at mb.m=16384, c_len>=8K");
    CHECK( should_use_strided_enc_indexer(-1, true, true, false, 8192, 8192), "auto enables L20/non-CQSP Ping-Pong at c_len>=8K");
    CHECK( should_use_strided_enc_indexer(-1, true, false, false, 8192, 8192), "auto enables L20 SingleBatch at c_len>=8K");
    std::printf("  [PASS] 3-state env & silicon-regime gating verified\n");
}

void test_fused_ring_a2a_and_packed_ag_bijection() {
    static_assert(DS41_RING_HAS_FUSED_IDX_A2A == 1, "DS41_RING_HAS_FUSED_IDX_A2A must be 1");
    constexpr int W = 4;
    for (int M : {64, 1024, 8192}) {
        const int m_sp = M / W;
        const int q_rows = m_sp / W;

        // 1. Simulate Fused Direct-MR Q-A2A: rank s owns contiguous [s*m_sp + j] -> rank r owns strided [4*li + r]
        std::array<std::vector<int>, W> tx_q, rx_q;
        for (int s = 0; s < W; ++s) {
            tx_q[static_cast<size_t>(s)].resize(static_cast<size_t>(m_sp));
            for (int dst = 0; dst < W; ++dst) {
                for (int k = 0; k < q_rows; ++k) {
                    const int j = (k << 2) + dst;
                    const int global_row = s * m_sp + j;
                    tx_q[static_cast<size_t>(s)][static_cast<size_t>(dst * q_rows + k)] = global_row;
                }
            }
        }
        // All-to-all exchange + unpack: li = src * q_rows + k
        for (int r = 0; r < W; ++r) {
            rx_q[static_cast<size_t>(r)].resize(static_cast<size_t>(m_sp));
            for (int src = 0; src < W; ++src) {
                for (int k = 0; k < q_rows; ++k) {
                    const int li = src * q_rows + k;
                    const int val = tx_q[static_cast<size_t>(src)][static_cast<size_t>(r * q_rows + k)];
                    CHECK(val == 4 * li + r, "Q-A2A bijection mismatch M=%d r=%d li=%d got=%d exp=%d",
                          M, r, li, val, 4 * li + r);
                    rx_q[static_cast<size_t>(r)][static_cast<size_t>(li)] = val;
                }
            }
        }

        // 2. Simulate Fused Reverse TopK-A2A (CQSP-64 local_only): rank r sends quarter dst (li = dst*q_rows + k) -> rank dst writes j = 4*k + src
        for (int dst = 0; dst < W; ++dst) {
            for (int src = 0; src < W; ++src) {
                for (int k = 0; k < q_rows; ++k) {
                    const int li = dst * q_rows + k;
                    const int val = rx_q[static_cast<size_t>(src)][static_cast<size_t>(li)];
                    const int j = (k << 2) + src;
                    const int expected_global = dst * m_sp + j;
                    CHECK(val == expected_global, "TopK-A2A bijection mismatch M=%d dst=%d j=%d got=%d exp=%d",
                          M, dst, j, val, expected_global);
                }
            }
        }

        // 3. Simulate Fused 1-Call Packed AllGather + Unperm: ag_all[r * m_sp + li] -> out[row] via r = row&3, li = row>>2
        std::vector<int> ag_all(static_cast<size_t>(M));
        for (int r = 0; r < W; ++r) {
            for (int li = 0; li < m_sp; ++li) {
                ag_all[static_cast<size_t>(r * m_sp + li)] = rx_q[static_cast<size_t>(r)][static_cast<size_t>(li)];
            }
        }
        for (int row = 0; row < M; ++row) {
            const int got = ag_all[static_cast<size_t>((row & 3) * m_sp + (row >> 2))];
            CHECK(got == row, "Packed AG unperm mismatch M=%d row=%d got=%d", M, row, got);
        }
    }
    std::printf("  [PASS] Fused Ring-Direct Q-A2A, TopK-A2A & 1-call Packed AG bijection verified (M=64, 1024, 8192)\n");
}

void test_cert_tracker_rules() {
    using ds41::csa2_prune::CertBuildRange;
    using ds41::csa2_prune::CertTracker;
    auto is = [](CertBuildRange r, int first, int end) { return r.first_page == first && r.end_page == end; };
    CertTracker t;

    // Nothing is known at first: build from page 0 to the end of the super-page.
    CHECK(is(t.plan(0, 0, 8192), 0, 128), "a fresh tracker must build everything");
    CHECK(t.valid_pages(0, 0) == 0, "plan() must not change the state");
    t.commit(0, 0, 8192);
    // The next chunk of 8,192 keys: only its own pages.
    t.note_write(0, 0, 8192);
    CHECK(is(t.plan(0, 0, 16384), 128, 256), "an append must build the new pages only");
    t.commit(0, 0, 16384);
    // Same length again: nothing to do.
    CHECK(t.plan(0, 0, 16384).pages() == 0, "an unchanged slot needs no build");

    // A partial tail page is not kept, and is built again once it is full.
    t.commit(0, 0, 16384 + 100);
    CHECK(t.valid_pages(0, 0) == 257, "only full pages are valid");
    CHECK(is(t.plan(0, 0, 16384 + 128), 257, 320), "the former tail page must be rebuilt");
    // A shorter query: the page that is now partial needs its +INF radius again.
    CHECK(is(t.plan(0, 0, 1000), 15, 64), "a shorter context must rebuild its tail");
    t.commit(0, 0, 1000);
    CHECK(is(t.plan(0, 0, 16384), 15, 256), "pages past a shorter call are not trusted");
    CHECK(is(t.plan(0, 0, 0), 0, 0), "no keys, no pages");

    // Writes lower the mark to the page of the first written key, never raise it.
    t.commit(0, 0, 8192);
    t.note_write(0, 0, 9000);
    CHECK(t.valid_pages(0, 0) == 128, "a write past the mark changes nothing");
    t.note_write(0, 0, 4100);
    CHECK(t.valid_pages(0, 0) == 64, "a write into page 64 keeps pages 0..63");
    t.note_write(0, 0, -5);
    CHECK(t.valid_pages(0, 0) == 0, "a negative entry drops everything");

    // Rewind counts positions: every source divides by its own ratio.
    for (int src = 0; src < ds41::kNumKvSources; ++src) t.commit(0, src, 8192);
    t.rewind_slot(0, 6401);
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        CHECK(t.valid_pages(0, src) == 6401 / ds41::kKvCompressRatios[src] / 64, "rewind of source %d", src);
    }
    // Sources and slots are independent.
    t.commit(3, 1, 640);
    CHECK(t.valid_pages(3, 1) == 10 && t.valid_pages(0, 1) == 0, "a workspace holds one slot");
    CHECK(t.plan(0, 1, 640).first_page == 0, "another slot's certificates must not be used");
    t.note_write(0, 1, 0);
    t.rewind_slot(0, 0);
    t.invalidate_slot(0);
    CHECK(t.valid_pages(3, 1) == 10, "events of slot 0 must not touch slot 3");
    CHECK(t.valid_pages(0, 0) == 0 && t.valid_pages(0, 2) == 0, "invalidate_slot must drop every source");
    t.reset();
    CHECK(t.valid_pages(3, 1) == 0, "reset must drop everything");
    // Out-of-range arguments never validate anything.
    t.commit(-1, 0, 640);
    t.commit(0, -1, 640);
    t.commit(0, ds41::kNumKvSources, 640);
    t.note_write(0, ds41::kNumKvSources, 0);
    CHECK(t.valid_pages(-1, 0) == 0 && t.valid_pages(0, 0) == 0, "invalid arguments must be ignored");

    CHECK(ds41::csa2_prune::parse_prefill_indexer_q8(nullptr) && !ds41::csa2_prune::parse_prefill_indexer_q8("0") &&
          ds41::csa2_prune::parse_prefill_indexer_q8("") && ds41::csa2_prune::parse_prefill_indexer_q8("1"),
          "DS41_PREFILL_INDEXER_Q8 must be on unless it is 0");
    std::printf("  [PASS] certificate tracker: append, partial tail, shrink, rewind, slot change, invalidate, reset\n");
}

// A page's certificate is modelled as the exact list of its 64 keys, so any certificate that is kept
// although a key changed, or that belongs to another slot or source, is caught.
using PageKeys = std::array<uint32_t, 64>; // all zero: no certificate (+INF)

struct SlotKeys {
    int len = 0; // positions
    std::array<std::vector<uint32_t>, ds41::kNumKvSources> keys;

    explicit SlotKeys(int max_len = 0) {
        for (auto& k : keys) k.assign(static_cast<size_t>(max_len), 0u);
    }
    PageKeys cert(int src, int pg, int entries) const {
        PageKeys c{};
        if ((pg + 1) * 64 <= entries) {
            std::copy_n(keys[static_cast<size_t>(src)].begin() + pg * 64, 64, c.begin());
        }
        return c;
    }
};

// The certificate workspace of DS41_PREFILL_INDEXER_Q8=1. The bookkeeping is begin_cert_launch(), as in the
// runtime; only the certificates are a model.
struct SharedCertWorkspace {
    int  pages; // per source
    bool v0130 = false; // hide the Q4 launches from the tracker, as v0.13.0 did
    std::vector<PageKeys> ws;
    ds41::csa2_prune::CertTracker tracker;

    explicit SharedCertWorkspace(int pages_per_source)
        : pages(pages_per_source), ws(static_cast<size_t>(ds41::kNumKvSources * pages_per_source), PageKeys{}) {}

    // The new keys of a chunk, as reported by the KV write of each source.
    void append(SlotKeys& s, int slot, int rows, uint32_t& version) {
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            const int ratio = ds41::kKvCompressRatios[src];
            const int e0 = s.len / ratio, e1 = (s.len + rows) / ratio;
            tracker.note_write(slot, src, e0);
            for (int e = e0; e < e1; ++e) s.keys[static_cast<size_t>(src)][static_cast<size_t>(e)] = ++version;
        }
        s.len += rows;
    }

    struct Call {
        ds41::csa2_prune::CertBuildRange built;
        int stale = 0; // pages the pruned kernel would judge by a wrong certificate
    };
    Call run(bool q8, const SlotKeys& s, int slot, int src, int entries) {
        ds41::csa2_prune::CertTracker not_told;
        const ds41::csa2_prune::CertLaunch l = ds41::csa2_prune::begin_cert_launch(
            (v0130 && !q8) ? not_told : tracker, q8, slot, src, entries, pages);
        CHECK(l.build.first_page >= 0 && l.build.pages() >= 0 && l.build.end_page % 64 == 0 &&
              l.build.end_page <= pages, "bad range");
        CHECK(l.first_page == (q8 ? src * pages : 0), "source %d uses page %d", src, l.first_page);
        CHECK(q8 || l.build.first_page == 0, "a Q4 launch must certify its whole context");
        Call c;
        c.built = l.build;
        PageKeys* area = ws.data() + l.first_page;
        for (int pg = l.build.first_page; pg < l.build.end_page; ++pg) area[pg] = s.cert(src, pg, entries);
        for (int pg = 0; pg < l.build.end_page; ++pg) c.stale += (area[pg] != s.cert(src, pg, entries)) ? 1 : 0;
        return c;
    }
};

// Random slot histories, with Q8 and Q4 launches on one workspace.
void test_cert_tracker_random_histories() {
    using namespace ds41::csa2_prune;
    constexpr int kSlots = 3, kPages = 192, kMaxLen = kPages * 64; // positions; ratio 1 uses all pages
    std::vector<SlotKeys> slots(kSlots, SlotKeys(kMaxLen));
    SharedCertWorkspace w(kPages);
    CertTracker& t = w.tracker;
    std::mt19937 rng(20261222);
    auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<uint32_t>(n)); };
    uint32_t version = 0;
    long built = 0, full = 0;
    int calls = 0, q4_calls = 0;
    int sl = 0;
    for (int step = 0; step < 20000; ++step) {
        // A prompt usually gets several chunks in a row. Every switch costs a full build.
        if (pick(8) == 0) sl = pick(kSlots);
        SlotKeys& s = slots[static_cast<size_t>(sl)];
        const int op = pick(20);
        if (op < 14) { // append a chunk, then run the indexer on some of the sources
            const int n = std::min(kMaxLen - s.len, 1 + pick(op < 9 ? 1500 : 40));
            if (n <= 0) continue;
            w.append(s, sl, n, version);
            const bool q4 = pick(12) == 0; // too few rows for the Q8 kernels
            for (int src = 0; src < ds41::kNumKvSources; ++src) {
                if (pick(4) == 0) continue;
                // Sometimes the first micro-batch of a chunk asks for fewer keys.
                const int entries = (s.len - (pick(3) == 0 ? pick(n) : 0)) / ds41::kKvCompressRatios[src];
                const SharedCertWorkspace::Call c = w.run(!q4, s, sl, src, entries);
                CHECK(c.stale == 0, "%d stale certificates: step=%d slot=%d src=%d entries=%d", c.stale, step, sl, src, entries);
                if (q4) {
                    ++q4_calls;
                    continue;
                }
                built += c.built.pages();
                full += c.built.end_page;
                ++calls;
            }
        } else if (op < 17) { // rejected draft tokens, cancelled turn, checkpoint restore
            s.len = (op == 14) ? std::max(0, s.len - pick(16)) : pick(s.len + 1);
            t.rewind_slot(sl, s.len);
        } else if (op == 17) {
            s.len = 0;
            t.invalidate_slot(sl);
        } else if (op == 18) { // pages shared with, or copied from, another slot
            const SlotKeys& from = slots[static_cast<size_t>((sl + 1) % kSlots)];
            s.keys = from.keys;
            s.len = from.len;
            t.invalidate_slot(sl);
        } else if (pick(20) == 0) {
            t.reset();
        }
    }
    CHECK(calls > 10000 && q4_calls > 1000 && built < full, "calls=%d q4_calls=%d built=%ld full=%ld", calls, q4_calls,
          built, full);
    std::printf("  [PASS] 20000 random slot events, %d Q8 and %d Q4 calls on one workspace: no stale certificate, "
                "%.1f%% of the pages built\n",
                calls, q4_calls, 100.0 * static_cast<double>(built) / static_cast<double>(full));
}

constexpr int kTp = 4;

// Rows of `rank` in a chunk split into contiguous parts, as M_sp in 25_attention.cuh.
int rank_rows(int rows, int rank) {
    const int stride = (rows + kTp - 1) / kTp;
    return std::max(0, std::min(stride, rows - rank * stride));
}

// The kernel follows the rows of the rank. Around the limit the last rank can take Q4 alone.
void test_q8_choice_per_rank() {
    using ds41::csa2_prune::prefill_indexer_takes_q8;
    static_assert(ds41::csa2_prune::kPrefillIndexerQ8MinM == 384, "update the table below and docs/tuning.md");
    struct Split { int rows, first_ranks, last_rank; };
    const Split splits[] = {{1532, 383, 383}, {1533, 384, 381}, {1535, 384, 383}, {1536, 384, 384},
                            {1537, 385, 382}, {1538, 385, 383}, {1539, 385, 384}, {1540, 385, 385}};
    for (const Split& sp : splits) {
        for (int rank = 0; rank < kTp; ++rank) {
            const int m = rank_rows(sp.rows, rank), want = (rank < kTp - 1) ? sp.first_ranks : sp.last_rank;
            CHECK(m == want, "%d rows: rank %d gets %d, expected %d", sp.rows, rank, m, want);
            CHECK(prefill_indexer_takes_q8(true, m, 0, 0) == (want >= 384), "%d rows, rank %d", sp.rows, rank);
        }
    }
    CHECK(!prefill_indexer_takes_q8(false, 4096, 0, 0), "DS41_PREFILL_INDEXER_Q8=0 must keep Q4");
    CHECK(!prefill_indexer_takes_q8(true, 4096, -1, 0) && !prefill_indexer_takes_q8(true, 4096, 0, -1),
          "rows of several slots, or a layer without a KV source, must keep Q4");
    std::printf("  [PASS] Q8 or Q4 is chosen per rank: 1533-1535, 1537 and 1538 rows send only the last rank to Q4\n");
}

// Q8 -> Q4 -> Q8. On a rank with fewer rows than the Q8 kernels take, layers 2, 8 and 14 run the Q4 kernels,
// and the last of them leaves its certificates in the area of source 0. The next large chunk must rebuild
// every source on that rank, and only there.
void test_q4_fallback_drops_kept_certs() {
    constexpr int kSources = 3; // layers 2, 8 and 14
    constexpr int kMaxLen = 65536, kPages = kMaxLen / 2 / 64;
    struct Chunk { int slot, rows; };
    struct Scenario {
        const char* tag;
        std::vector<Chunk> chunks; // the last one is checked
        int cached;                // positions slot 1 starts with (a restored conversation)
        int q4_ranks;              // bit r: rank r takes Q4 at least once
        int v0130_stale;           // on those ranks: wrong certificates of source 0 in the last chunk of v0.13.0
    };
    const Scenario scenarios[] = {
        {"same slot", {{0, 16384}, {0, 16384}, {0, 16384}, {0, 1000}, {0, 8192}}, 0, 15, 384},
        {"second slot in between", {{0, 16384}, {0, 16384}, {1, 1200}, {0, 16384}}, 40000, 15, 256},
        {"two Q4 chunks of both slots", {{0, 16384}, {0, 16384}, {1, 700}, {0, 1532}, {0, 1536}}, 40000, 15, 256},
        {"uneven chunk of 1537 rows", {{0, 16384}, {0, 16384}, {0, 1537}, {0, 8192}}, 0, 8, 256},
        {"uneven chunk of 1533 rows", {{0, 16384}, {0, 16384}, {1, 1533}, {0, 8192}}, 40000, 8, 256},
        {"uneven chunk of 1539 rows", {{0, 16384}, {0, 16384}, {0, 1539}, {0, 8192}}, 0, 0, 0},
    };
    for (const Scenario& sc : scenarios) {
        for (int run = 0; run < 2 * kTp; ++run) {
            const int rank = run % kTp;
            const bool fixed = run < kTp, falls_back = ((sc.q4_ranks >> rank) & 1) != 0;
            std::vector<SlotKeys> slots(2, SlotKeys(kMaxLen));
            SharedCertWorkspace w(kPages); // every rank has its own
            w.v0130 = !fixed;
            uint32_t version = 0;
            if (sc.cached > 0) w.append(slots[1], 1, sc.cached, version);
            std::array<int, kSources> stale{};
            int kept_slot = -1; // whose certificates are in the workspace
            bool took_q4 = false;
            for (const Chunk& ch : sc.chunks) {
                SlotKeys& s = slots[static_cast<size_t>(ch.slot)];
                const int before = s.len / 2;
                w.append(s, ch.slot, ch.rows, version);
                const int entries = s.len / 2;
                if (!ds41::csa2_prune::should_use_prefill_csa2_prune(-1, s.len, entries, (entries + 4095) / 4096 * 64, kPages)) {
                    continue; // short contexts are scanned in full, without certificates
                }
                const bool q8 = ds41::csa2_prune::prefill_indexer_takes_q8(true, rank_rows(ch.rows, rank), ch.slot, 0);
                for (int src = 0; src < kSources; ++src) {
                    CHECK(ds41::kKvCompressRatios[src] == 2, "source %d", src);
                    const SharedCertWorkspace::Call c = w.run(q8, s, ch.slot, src, entries);
                    if (q8) stale[static_cast<size_t>(src)] = c.stale;
                    if (!fixed) continue;
                    CHECK(c.stale == 0, "%s, rank %d: %d stale certificates in source %d at key %d", sc.tag, rank, c.stale,
                          src, entries);
                    CHECK(c.built.first_page == ((q8 && kept_slot == ch.slot) ? before / 64 : 0),
                          "%s, rank %d: source %d was built from page %d", sc.tag, rank, src, c.built.first_page);
                    if (q8) continue;
                    for (int slot = 0; slot < 2; ++slot)
                        for (int k = 0; k < ds41::kNumKvSources; ++k)
                            CHECK(w.tracker.valid_pages(slot, k) == 0, "%s, rank %d: slot %d source %d is still trusted",
                                  sc.tag, rank, slot, k);
                }
                kept_slot = q8 ? ch.slot : -1;
                took_q4 = took_q4 || !q8;
            }
            CHECK(took_q4 == falls_back, "%s: rank %d %s Q4", sc.tag, rank, took_q4 ? "took" : "did not take");
            if (!fixed) {
                CHECK(stale[0] == (falls_back ? sc.v0130_stale : 0) && stale[1] == 0 && stale[2] == 0,
                      "%s, rank %d: the control found %d/%d/%d stale certificates", sc.tag, rank, stale[0], stale[1], stale[2]);
                continue;
            }
            // The rebuild is complete: another large chunk builds its own pages only.
            SlotKeys& s = slots[0];
            const int before = s.len / 2;
            w.append(s, 0, 2048, version);
            for (int src = 0; src < kSources; ++src) {
                const SharedCertWorkspace::Call c = w.run(true, s, 0, src, s.len / 2);
                CHECK(c.stale == 0 && c.built.first_page == before / 64, "%s, rank %d: the chunk after the rebuild", sc.tag, rank);
            }
        }
        std::printf("  [PASS] Q8 and Q4 launches, %s: no stale certificate on any rank (v0.13.0: %d)\n", sc.tag, sc.v0130_stale);
    }
}

// The tests share the runtime's bookkeeping only as long as the runtime has no launch of its own: every
// pruned launch and certificate build must go through launch_prefill_indexer_mxf4_pruned_tracked().
void test_runtime_uses_the_tracked_launcher() {
    namespace fs = std::filesystem;
    const fs::path src = fs::path(__FILE__).parent_path() / ".." / "src";
    const std::string tracked = "launch_prefill_indexer_mxf4_pruned_tracked(";
    int files = 0, launches = 0;
    for (const fs::directory_entry& f : fs::recursive_directory_iterator(src)) {
        if (!f.is_regular_file()) continue;
        std::ifstream in(f.path());
        const std::string name = f.path().filename().string();
        CHECK(in.good(), "cannot read %s", name.c_str());
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (const char* direct : {"launch_prefill_indexer_mxf4_csa2_pruned", "launch_build_page_certs", "begin_cert_launch"}) {
            CHECK(text.find(direct) == std::string::npos, "%s calls %s directly", name.c_str(), direct);
        }
        for (size_t at = text.find(tracked); at != std::string::npos; at = text.find(tracked, at + 1)) {
            const std::string call = text.substr(at, text.find(';', at) - at);
            CHECK(call.find("kv_pool_.csa2_certs()") != std::string::npos, "%s does not pass the pool's tracker", name.c_str());
            ++launches;
        }
        ++files;
    }
    CHECK(files > 10 && launches == 1, "%d tracked launches in %d files, expected 1", launches, files);
    std::printf("  [PASS] the runtime launches the pruned indexer only through the tested bookkeeping\n");
}

// Real certificates: chunked growth with partial tails against a full rebuild, bit for bit.
void test_incremental_certs_match_full_rebuild() {
    using namespace ds41::csa2_prune;
    using host_ref::HostPageCert;
    constexpr int kPages = 256;
    std::mt19937 rng(424242);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> keys(static_cast<size_t>(kPages) * 64u * 128u);
    auto write = [&](int e0, int e1) {
        for (int e = e0; e < e1; ++e) {
            std::array<float, 128> raw{};
            for (float& v : raw) v = nd(rng);
            quant_dequant_mxf4_128(raw.data(), keys.data() + static_cast<size_t>(e) * 128u);
        }
    };
    auto cert = [&](int pg, int entries) {
        return host_ref::build_page_cert_host(keys.data() + static_cast<size_t>(pg) * 64u * 128u, (pg + 1) * 64 <= entries);
    };
    auto same = [](const HostPageCert& a, const HostPageCert& b) {
        return a.finalized == b.finalized && std::memcmp(&a.r_lo_up, &b.r_lo_up, sizeof(float)) == 0 &&
               std::memcmp(&a.r_hi_up, &b.r_hi_up, sizeof(float)) == 0 &&
               std::memcmp(a.c_dec.data(), b.c_dec.data(), sizeof(a.c_dec)) == 0;
    };
    std::vector<HostPageCert> kept(kPages);
    CertTracker t;
    int entries = 0, built = 0, full = 0;
    auto chunk = [&](int n) {
        t.note_write(0, 0, entries);
        write(entries, entries + n);
        entries += n;
        const CertBuildRange r = t.plan(0, 0, entries);
        for (int pg = r.first_page; pg < r.end_page; ++pg) kept[static_cast<size_t>(pg)] = cert(pg, entries);
        t.commit(0, 0, entries);
        built += r.pages();
        full += r.end_page;
        for (int pg = 0; pg < r.end_page; ++pg) {
            CHECK(same(kept[static_cast<size_t>(pg)], cert(pg, entries)), "page %d differs at %d keys", pg, entries);
        }
    };
    for (int n : {4096, 4096, 1000, 1, 63, 2936, 64, 2000}) chunk(n);
    t.rewind_slot(0, 2 * 5000); // ratio 2: 5,000 keys are left, page 78 is cut
    entries = 5000;
    chunk(3000);
    // Control: without the write notice the same check would see a stale page.
    write(0, 64);
    CHECK(t.plan(0, 0, entries).first_page > 0 && !same(kept[0], cert(0, entries)), "the comparison has no teeth");
    t.invalidate_slot(0);
    CHECK(t.plan(0, 0, entries).first_page == 0, "invalidate must rebuild page 0");
    CHECK(built < full, "nothing was kept");
    std::printf("  [PASS] incremental certificates equal a full rebuild bit for bit (%d pages built instead of %d)\n",
                built, full);
}

} // namespace

int main() {
    std::printf("=== Pass 16E Host Verification Suite ===\n");
    test_higham_mxf4_soundness_and_pruning();
    test_regime_gating_logic();
    test_fused_ring_a2a_and_packed_ag_bijection();
    test_cert_tracker_rules();
    test_cert_tracker_random_histories();
    test_q8_choice_per_rank();
    test_q4_fallback_drops_kept_certs();
    test_runtime_uses_the_tracked_launcher();
    test_incremental_certs_match_full_rebuild();
    std::printf("ALL PASS 16E HOST TESTS PASSED!\n");
    return 0;
}
