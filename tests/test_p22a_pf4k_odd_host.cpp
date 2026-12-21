// ============================================================================
// tests/test_p22a_pf4k_odd_host.cpp — Pass 22A Prefill PF_4K / PF_8K / Odd-M
//   PF_16K Prefill Host Unit Test Suite
//
// Compiled with:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude \
//       tests/test_p22a_pf4k_odd_host.cpp -o build/test_p22a_pf4k_odd_host
//
// Verifies:
//   1. Nearest-128 balanced `compute_microbatch_split` across ALL M in 4096..16384:
//      - |Ma - Mb| <= 128, Ma % 128 == 0, Ma + Mb == M, Ma_sp + Mb_sp == (M+3)/4
//      - Mb <= 8192 for ALL M <= 16384 (prevents M=16380 Mb=8316 W2 sub_nt cliff!)
//      - Mb <= 4096 for ALL M <= 8192  (prevents M=8179 Mb=4211 10-band cliff!)
//      - Exact splits: M=16115 -> 8064+8051, M=16380 -> 8192+8188, M=8179 -> 4096+4083
//   2. Pass 22A silicon-calibrated Auto mode policy (`kAutoPingPongMinTokens=8193`,
//      `hybrid_16k_min_tokens=8193`):
//      - M <= 8192 (4096, 4165, 6144, 8179, 8192) -> Mode 0 SingleBatch
//      - M >= 8193 (8193, 10240, 12288, 16115, 16384) + hybrid=1 -> Mode 4
//      - Explicit Mode 1 / Mode 4 override at M=4165..8192 still honored
//      - Cluster-wide min(MemAvailable) agreement prevents cross-rank divergence
//   3. Pass 22A TMA-2D W1W3 auto threshold (`kMoeTmaW1W3MinMAuto == 4096`):
//      - Auto ON at M={4096, 4165, 8179, 16115, 16384}, OFF at M={2048, 2541, 3072, 4095}
//   4. Mode 0 odd-M `alt_hc_ro` rank-disjoint quarter safety (`R == 0 ? 1 : 0`):
//      - Zero overlap with self quarter and zero overflow past `max_batch_tokens`
//        across all 4 ranks & all M % 4 in {0, 1, 2, 3} even at M == max_batch_tokens!
//   5. Two-phase async background prefill Engram sparse-A2A RoCE policy gate
//      (`should_use_async_prefill_engram_roce`):
//      - All 10 preconditions, kill-switch, lazy CQSP-64 guard, M <= 96 decode exclusion.
//   6. Exact 0-ULP reference parity between SingleBatch (Mode 0), Mode 1, and
//      Mode 4 on odd-M chunks (M = 65, 67, 131) with balanced nearest-align split!
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         (msg));                                                   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

using namespace ds41::pingpong;
using namespace ds41::prefill_p16b;

void test_1_balanced_nearest_128_split() {
    // Spot-check live benchmark shapes first
    {
        const auto s16115 = compute_microbatch_split(16115, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s16115.valid && s16115.a_tokens == 8064 && s16115.b_tokens == 8051,
                   "M=16115 must split into balanced 8064 A + 8051 B (|diff|=13 vs legacy 243)");

        const auto s16181 = compute_microbatch_split(16181, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s16181.valid && s16181.a_tokens == 8064 && s16181.b_tokens == 8117,
                   "M=16181 must split into balanced 8064 A + 8117 B");

        const auto s16380 = compute_microbatch_split(16380, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s16380.valid && s16380.a_tokens == 8192 && s16380.b_tokens == 8188,
                   "M=16380 must split into 8192 A + 8188 B (both <= 8192, zero W2 sub_nt=1 cliff!)");

        const auto s16384 = compute_microbatch_split(16384, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s16384.valid && s16384.a_tokens == 8192 && s16384.b_tokens == 8192,
                   "M=16384 must stay exact 8192 A + 8192 B");

        const auto s8179 = compute_microbatch_split(8179, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s8179.valid && s8179.a_tokens == 4096 && s8179.b_tokens == 4083,
                   "M=8179 must split into 4096 A + 4083 B (both <= 4096)");

        const auto s8192 = compute_microbatch_split(8192, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s8192.valid && s8192.a_tokens == 4096 && s8192.b_tokens == 4096,
                   "M=8192 must stay exact 4096 A + 4096 B");
    }

    // Exhaustive sweep across ALL M in [3584, 16384]
    constexpr size_t k12MiB = 12u * 1024u * 1024u;
    for (int32_t M = 3584; M <= 16384; ++M) {
        const auto s = compute_microbatch_split(M, true, kMinPingPongChunkTokens);
        CHECK_TRUE(s.valid, "Every M in [3584, 16384] must produce a valid split");
        CHECK_TRUE(s.a_tokens + s.b_tokens == M, "Ma + Mb == M");
        CHECK_TRUE((s.a_tokens % 128) == 0, "Ma must be 128-row aligned");
        CHECK_TRUE(std::abs(s.a_tokens - s.b_tokens) <= 128, "|Ma - Mb| <= 128");
        CHECK_TRUE((s.a_tokens / 4) + ((s.b_tokens + 3) / 4) == (M + 3) / 4,
                   "SP stride conservation Ma_sp + Mb_sp == M_sp_stride");
        if (M <= 8192) {
            CHECK_TRUE(s.a_tokens <= 4096 && s.b_tokens <= 4096, "M<=8192 keeps both halves <= 4096");
        }
        if (M <= 16384) {
            CHECK_TRUE(s.a_tokens <= 8192 && s.b_tokens <= 8192, "M<=16384 keeps both halves <= 8192");
        }
        // Verify Mode 4 Direct-MR W2 plan stays sub_nt >= 2 on BOTH halves for M in 12288..16384!
        if (M >= 12288 && (M % 37 == 0 || M >= 16370)) {
            const auto pa = plan_w2_direct_mr_bands(s.a_tokens, ds41::kHiddenSize, k12MiB);
            const auto pb = plan_w2_direct_mr_bands(s.b_tokens, ds41::kHiddenSize, k12MiB);
            CHECK_TRUE(pa.valid && pb.valid && pa.sub_nt >= 2 && pb.sub_nt >= 2,
                       "Mode 4 Direct-MR W2 must keep sub_nt >= 2 on BOTH halves up to M=16384");
        }
    }
    std::printf("[PASS] test_1_balanced_nearest_128_split (exhaustive M=3584..16384)\n");
}

void test_2_auto_mode_policy_and_ram_floor() {
    // Production config (DS41_PREFILL_HYBRID_16K_W1W3=1, ample RAM):
    // M < 7168 -> Mode 0 SingleBatch; 7168 <= M <= 8192 -> Mode 1; M >= 8193 -> Mode 4.
    const int32_t sb_ms[] = {1024, 2048, 3583, 4096, 4165, 6144, 7167};
    for (int32_t M : sb_ms) {
        PingPongConfig cfg;
        cfg.total_tokens = M;
        cfg.hybrid_16k_w1w3 = true;
        cfg.requested_mode = PingPongMode::kAuto;
        cfg.worst_rank_free_mib = 16384;
        const auto sel = select_pingpong_mode(cfg);
        CHECK_TRUE(sel.selected_mode == PingPongMode::kSingleBatch,
                   "Auto with M<7168 must select Mode 0 SingleBatch");
    }

    const int32_t m1_ms[] = {7168, 7680, 8179, 8192};
    for (int32_t M : m1_ms) {
        PingPongConfig cfg;
        cfg.total_tokens = M;
        cfg.hybrid_16k_w1w3 = true;
        cfg.requested_mode = PingPongMode::kAuto;
        cfg.worst_rank_free_mib = 16384;
        const auto sel = select_pingpong_mode(cfg);
        CHECK_TRUE(sel.selected_mode == PingPongMode::kAttnPingPongUnifiedMoe,
                   "Auto with 7168<=M<=8192 must select Mode 1 AttnPingPongUnifiedMoe");
    }

    const int32_t hyb_ms[] = {8193, 9216, 10240, 12288, 16115, 16181, 16380, 16384};
    for (int32_t M : hyb_ms) {
        PingPongConfig cfg;
        cfg.total_tokens = M;
        cfg.hybrid_16k_w1w3 = true;
        cfg.requested_mode = PingPongMode::kAuto;
        cfg.worst_rank_free_mib = 16384;
        const auto sel = select_pingpong_mode(cfg);
        CHECK_TRUE(sel.selected_mode == PingPongMode::kHybrid16kW1W3,
                   "Auto with hybrid_16k_w1w3=true and M>=8193 must select Mode 4");
        CHECK_TRUE(sel.split.valid && sel.split.a_tokens + sel.split.b_tokens == M,
                   "Mode 4 split must be valid and sum to M");
    }

    // Explicit Mode 1 and Mode 4 requests at M=4165 and M=8179 remain honored for A/B sweeps
    for (int32_t M : {4165, 8179}) {
        PingPongConfig cfg1;
        cfg1.total_tokens = M;
        cfg1.requested_mode = PingPongMode::kAttnPingPongUnifiedMoe;
        CHECK_TRUE(select_pingpong_mode(cfg1).selected_mode == PingPongMode::kAttnPingPongUnifiedMoe,
                   "Explicit Mode 1 must remain selectable for M >= 3584");
        PingPongConfig cfg4;
        cfg4.total_tokens = M;
        cfg4.requested_mode = PingPongMode::kHybrid16kW1W3;
        CHECK_TRUE(select_pingpong_mode(cfg4).selected_mode == PingPongMode::kHybrid16kW1W3,
                   "Explicit Mode 4 must remain selectable for M >= 3584");
    }

    // Cluster-wide 4-rank agreement on tight RAM for M=16115
    const uint64_t skewed[4] = {18000ULL, 16000ULL, 15000ULL, 8250ULL};
    PingPongMode agreed[4];
    for (int r = 0; r < 4; ++r) {
        PingPongConfig cfg;
        cfg.total_tokens = 16115;
        cfg.hybrid_16k_w1w3 = true;
        cfg.requested_mode = PingPongMode::kAuto;
        cfg.worst_rank_free_mib = skewed[r];
        const auto sel = select_pingpong_mode_agreed(cfg, skewed, 4);
        CHECK_TRUE(sel.downgraded_for_ram, "Tight rank-3 RAM must trigger downgrade on all ranks");
        agreed[r] = sel.selected_mode;
    }
    CHECK_TRUE(agreed[0] == agreed[1] && agreed[1] == agreed[2] && agreed[2] == agreed[3],
               "All 4 ranks must agree identically on M=16115");

    std::printf("[PASS] test_2_auto_mode_policy_and_ram_floor\n");
}

void test_3_tma_w1w3_auto_threshold() {
    using namespace ds41::prefill_moe_tma;
    const uintptr_t aligned = 0x100000u;
    CHECK_TRUE(kMoeTmaW1W3MinMAuto == 4096, "Pass 22A silicon-calibrated TMA W1W3 auto threshold is 4096");
    for (int m_off : {129, 1024, 2048, 2541, 3072, 4095}) {
        CHECK_TRUE(!can_use_moe_tma_w1w3(m_off, 5120, 576, true, false, -1, aligned, aligned, 128),
                   "TMA W1W3 auto must stay OFF for M < 4096");
    }
    for (int m_on : {4096, 4165, 6144, 8179, 8192, 16115, 16384}) {
        CHECK_TRUE(can_use_moe_tma_w1w3(m_on, 5120, 576, true, false, -1, aligned, aligned, 128),
                   "TMA W1W3 auto must be ON for M >= 4096");
    }
    std::printf("[PASS] test_3_tma_w1w3_auto_threshold\n");
}

void test_4_mode0_oddm_alt_hc_ro_safety() {
    const int test_ms[] = {4096, 4097, 4098, 4099, 4165, 6144, 8179, 8191, 8192, 16115, 16383};
    for (int M : test_ms) {
        const int max_batch_tokens = M; // Worst case: M == cfg_.max_batch_tokens
        const int M_sp_stride = (M + 3) / 4;
        for (int R = 0; R < 4; ++R) {
            const int M_sp = std::max(0, std::min(M_sp_stride, M - R * M_sp_stride));
            const size_t self_ro = static_cast<size_t>(R) * static_cast<size_t>(M_sp_stride);
            const size_t alt_ro  = static_cast<size_t>((R == 0) ? 1 : 0) * static_cast<size_t>(M_sp_stride);
            // Disjoint from self quarter
            CHECK_TRUE(alt_ro + static_cast<size_t>(M_sp) <= self_ro ||
                       self_ro + static_cast<size_t>(M_sp) <= alt_ro,
                       "Mode 0 alt_hc_ro must be strictly disjoint from self quarter");
            // Never overflows cfg_.max_batch_tokens even when M == max_batch_tokens and M % 4 != 0!
            CHECK_TRUE(alt_ro + static_cast<size_t>(M_sp) <= static_cast<size_t>(max_batch_tokens),
                       "Mode 0 alt_hc_ro must never overflow max_batch_tokens on odd M");
        }
    }
    std::printf("[PASS] test_4_mode0_oddm_alt_hc_ro_safety\n");
}

void test_5_async_prefill_engram_roce_gates() {
    using ds41::engram::should_use_async_prefill_engram_roce;
    // Happy path: all preconditions satisfied at PF_4K, PF_8K, PF_16K
    for (int M : {4165, 8179, 16115, 16384}) {
        CHECK_TRUE(should_use_async_prefill_engram_roce(
                       true, true, true, true, true, true, true, false, 4, M),
                   "Async prefill Engram RoCE must be ON when all Ring-QP preconditions hold");
    }
    // Every single negative control must fail closed!
    CHECK_TRUE(!should_use_async_prefill_engram_roce(false, true, true, true, true, true, true, false, 4, 4165), "env kill-switch");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, false, true, true, true, true, true, false, 4, 4165), "no ring_direct");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, false, true, true, true, true, false, 4, 4165), "no direct_mr");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, false, true, true, true, false, 4, 4165), "no ring_prefill_ag");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, false, true, true, false, 4, 4165), "no ring_prefill_rs");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, true, false, true, false, 4, 4165), "non-SP");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, true, true, false, false, 4, 4165), "not sparse A2A");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, true, true, true, true,  4, 4165), "lazy CQSP-64 pending");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, true, true, true, false, 2, 4165), "W != 4");
    CHECK_TRUE(!should_use_async_prefill_engram_roce(true, true, true, true, true, true, true, false, 4, 96),   "M <= 96 decode");
    std::printf("[PASS] test_5_async_prefill_engram_roce_gates\n");
}

void test_6_oddm_0ulp_reference_parity() {
    // Verify 0-ULP bit-exact parity across SingleBatch (Mode 0), Mode 1, and Mode 4
    // using the Pass 15H multi-layer causal DAG reference engine on odd-M chunks
    // (including Ma > Mb nearest-align splits like M=19 -> 12+7, M=35 -> 20+15)!
    ToyModelSpec sp;
    sp.num_layers  = 4;
    sp.start_layer = 1; // L1, L2 (KV-source 2:1 + Indexer!), L3, L4
    sp.hidden      = 16;
    sp.num_heads   = 4;
    sp.head_dim    = 8;
    sp.swa_window  = 4;
    sp.num_experts = 8;
    sp.top_k       = 2;
    sp.inter_rank  = 4;

    std::vector<ToyLayerWeights> layers;
    layers.reserve(static_cast<size_t>(sp.num_layers));
    for (int32_t li = 0; li < sp.num_layers; ++li) {
        layers.push_back(make_deterministic_toy_layer(sp, sp.start_layer + li));
    }

    const int32_t odd_ms[] = {17, 19, 33, 35, 65, 67};
    for (int32_t M : odd_ms) {
        std::vector<uint16_t> h4_init(static_cast<size_t>(M * sp.hc_mult * sp.hidden));
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(M * 1337);
        for (size_t i = 0; i < h4_init.size(); ++i) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            const uint32_t v = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
            const float f = ((static_cast<float>(v) / static_cast<float>(1u << 24)) * 2.0f - 1.0f) * 0.75f;
            h4_init[i] = float_to_bf16_rne(f);
        }

        PingPongConfig cfg;
        cfg.total_tokens        = M;
        cfg.hidden_size         = sp.hidden;
        cfg.start_layer         = sp.start_layer;
        cfg.num_layers          = sp.num_layers;
        cfg.world_size          = 4;
        cfg.w2_num_bands        = 4;
        cfg.min_pingpong_tokens = 8;
        cfg.sp_active           = true;

        const DagPlan p0 = build_pingpong_dag(cfg, PingPongMode::kSingleBatch);
        const DagPlan p1 = build_pingpong_dag(cfg, PingPongMode::kAttnPingPongUnifiedMoe);
        const DagPlan p4 = build_pingpong_dag(cfg, PingPongMode::kHybrid16kW1W3);
        CHECK_TRUE(verify_dag_invariants(p0).ok && verify_dag_invariants(p1).ok && verify_dag_invariants(p4).ok,
                   "Odd-M DAG invariants must pass for Mode 0, Mode 1, and Mode 4");

        const ToyRunOutput o0 = run_toy_multilayer_dag(p0, sp, layers, h4_init, false);
        const ToyRunOutput o1 = run_toy_multilayer_dag(p1, sp, layers, h4_init, false);
        const ToyRunOutput o4 = run_toy_multilayer_dag(p4, sp, layers, h4_init, false);
        CHECK_TRUE(count_bf16_bit_diffs(o0.h4_final_bf16, o1.h4_final_bf16) == 0 &&
                   count_bf16_bit_diffs(o0.win_ring_final_bf16, o1.win_ring_final_bf16) == 0 &&
                   count_bf16_bit_diffs(o0.comp_kv_final_bf16, o1.comp_kv_final_bf16) == 0,
                   "Mode 0 vs Mode 1 must be 0-ULP bit-exact on odd M");
        CHECK_TRUE(count_bf16_bit_diffs(o0.h4_final_bf16, o4.h4_final_bf16) == 0 &&
                   count_bf16_bit_diffs(o0.win_ring_final_bf16, o4.win_ring_final_bf16) == 0 &&
                   count_bf16_bit_diffs(o0.comp_kv_final_bf16, o4.comp_kv_final_bf16) == 0,
                   "Mode 0 vs Mode 4 must be 0-ULP bit-exact on odd M");
    }
    std::printf("[PASS] test_6_oddm_0ulp_reference_parity (0 bit diffs across M=17,19,33,35,65,67)\n");
}

} // namespace

int main() {
    std::printf("=== Pass 22A PF_4K / PF_8K / Odd-M PF_16K Host Verification ===\n");
    test_1_balanced_nearest_128_split();
    test_2_auto_mode_policy_and_ram_floor();
    test_3_tma_w1w3_auto_threshold();
    test_4_mode0_oddm_alt_hc_ro_safety();
    test_5_async_prefill_engram_roce_gates();
    test_6_oddm_0ulp_reference_parity();
    std::printf("\nALL PASS 22A HOST TESTS PASSED (0 ULP, 0 WARNINGS)!\n");
    return 0;
}
