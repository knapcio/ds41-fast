// ============================================================================
// tests/test_p21a_mode4_w2_agb_host.cpp — Pass 21A Mode-4 (H16=1) W2-Bands,
//   Hoisted Shared-W2 + Hybrid In-Band B, & Asymmetric WAIT_moe_ag_B Overlap
//   Host Unit Test Suite (compiles clean under -Wall -Wextra -Werror)
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ds41::pingpong;
using namespace ds41::prefill_p16b;

static void test_h16_asymmetric_split() {
    constexpr size_t k12MiB = ds41::comm::kRingSlotRxBytes; // 12 MiB

    // 1. Standard M=16384 Mode 4 asymmetric split
    {
        const auto s = compute_h16_asymmetric_split(16384, true, kMinPingPongChunkTokens, 0, k12MiB);
        assert(s.valid);
        assert(s.a_tokens == 9216);
        assert(s.b_tokens == 7168);
        assert(s.a_tokens + s.b_tokens == 16384);
        assert((s.a_tokens % 128) == 0);
        assert((s.b_tokens % 128) == 0);
        assert(s.even_aligned && s.sp4_aligned && s.tile128_ok);

        const int ma_sp = s.a_tokens / 4; // 2336
        const int mb_sp = s.b_tokens / 4; // 1760
        assert((ma_sp & 1) == 0);
        assert((mb_sp & 1) == 0);
        // Single-chunk 1-round RDMA AllGather bound (<= 12 MiB!)
        assert(static_cast<size_t>(ma_sp) * static_cast<size_t>(kSpMoeAgRowBytes) <= k12MiB);
        assert(static_cast<size_t>(mb_sp) * static_cast<size_t>(kSpMoeAgRowBytes) <= k12MiB);
        // CQSP-64 scratch & skip_h4b disjoint quarter invariants
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(ma_sp, ma_sp, 16384, 4));
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(mb_sp, mb_sp, 16384, 4));
        assert(2 * ma_sp <= s.a_tokens && 2 * mb_sp <= s.b_tokens);
    }

    // 2. Odd & non-power-of-2 M >= 12288 (16213, 16385, 16387, 12288, 12289)
    for (int32_t M : {12288, 12289, 14000, 16213, 16385, 16387}) {
        const auto s = compute_h16_asymmetric_split(M, true, kMinPingPongChunkTokens, 0, k12MiB);
        assert(s.valid);
        assert(s.a_tokens + s.b_tokens == M);
        assert((s.a_tokens % 128) == 0);
        assert(s.a_tokens >= M / 2);
        assert(s.b_tokens >= 1024);
        const int ma_sp = s.a_tokens / 4;
        const int mb_sp = (s.b_tokens + 3) / 4;
        assert((ma_sp & 1) == 0);
        if ((M % 8) == 0) assert((mb_sp & 1) == 0);
        assert(3 * mb_sp <= s.b_tokens); // Odd-M padding strictly inside Rank 3!
        assert(static_cast<size_t>(ma_sp) * static_cast<size_t>(kSpMoeAgRowBytes) <= k12MiB);
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(ma_sp, ma_sp, M, 4));
        assert(ds41::prefill_cqsp64::cqsp64_scratch_fits(mb_sp, mb_sp, M, 4));
    }

    // 3. Explicit Ma clamping (respects 12 MiB RDMA cap above and symmetric half below)
    {
        const auto s_hi = compute_h16_asymmetric_split(16384, true, kMinPingPongChunkTokens, 12000, k12MiB);
        assert(s_hi.valid && s_hi.a_tokens == 9344 && s_hi.b_tokens == 7040);

        const auto s_mid = compute_h16_asymmetric_split(16384, true, kMinPingPongChunkTokens, 9216, k12MiB);
        assert(s_mid.valid && s_mid.a_tokens == 9216 && s_mid.b_tokens == 7168);

        const auto s_lo = compute_h16_asymmetric_split(16384, true, kMinPingPongChunkTokens, 4096, k12MiB);
        assert(s_lo.valid && s_lo.a_tokens == 8192 && s_lo.b_tokens == 8192);
    }

    // 4. Below 12288 or !sp_active falls back cleanly to symmetric split
    {
        const auto s8k = compute_h16_asymmetric_split(8192, true);
        assert(s8k.valid && s8k.a_tokens == 4096 && s8k.b_tokens == 4096);
        const auto snosp = compute_h16_asymmetric_split(16384, false);
        assert(snosp.valid && snosp.a_tokens == 8192 && snosp.b_tokens == 8192);
    }
    std::printf("[PASS] test_h16_asymmetric_split\n");
}

static void test_h16_w2_band_plans_and_bijection() {
    constexpr int H = ds41::kHiddenSize; // 5120
    constexpr size_t k12MiB = ds41::comm::kRingSlotRxBytes;

    // 1. Unified 16K Mode 4 Direct-MR plan (default 20x256, 4 MiB/peer, 5% tail!)
    {
        const auto pu = plan_h16_unified_w2_bands(16384, H, k12MiB, 9344, 7040, 0);
        assert(pu.valid);
        assert(pu.num_bands == 20);
        assert(pu.tiles_per_band == 1);
        assert(pu.band_cols == 256);
        assert(pu.sub_nt == 1);
        assert(pu.q_rows == 4096);
        assert(pu.q_bytes == 4u * 1024u * 1024u);
        assert(pu.q_bytes <= k12MiB);
        assert(pu.split_m_a == 9344);
        assert(pu.split_ma_sp == 2336);
        assert(pu.split_mb_sp == 1760);
        assert(pu.pad_rank_mask == 0u);
        // Fits inside d_moe_out_band_ [16384, 1024] & <= 16 MiB L2!
        assert(static_cast<size_t>(16384) * static_cast<size_t>(pu.sub_nt) * 256u * sizeof(float) == 16u * 1024u * 1024u);
    }

    // 2. Unified 16K explicit band override (10x512 = 8 MiB/peer <= 12 MiB)
    {
        const auto pu10 = plan_h16_unified_w2_bands(16384, H, k12MiB, 9344, 7040, 10);
        assert(pu10.valid);
        assert(pu10.num_bands == 10);
        assert(pu10.band_cols == 512);
        assert(pu10.sub_nt == 1);
        assert(pu10.q_bytes == 8u * 1024u * 1024u);
        assert(pu10.q_bytes <= k12MiB);
    }

    // 3. Unified odd-M (M=16213, Ma=9344, Mb=6869 -> Mb_sp=1718, 3 pad rows in Rank 3)
    {
        const auto podd = plan_h16_unified_w2_bands(16213, H, k12MiB, 9344, 6869, 0);
        assert(podd.valid);
        assert(podd.num_bands == 20);
        assert(podd.q_rows == 2336 + 1718);
        assert(podd.pad_rank_mask == (1u << 3u));
        assert(podd.pad_zero_rows == 3);
        assert(podd.pad_zero_start_elem + podd.pad_zero_count == podd.q_elems);
        assert(podd.q_bytes <= k12MiB);
    }

    // 4. Split Mode-4 Half-A (Ma=9344) keeps L2-hot sub_nt=2 (18.25 MiB <= 24 MiB L2)
    //    AND all band counts {4, 5, 10, 20} fit inside 12 MiB!
    {
        const auto pa_auto = plan_w2_direct_mr_bands(9344, H, k12MiB, 0, 0, 0);
        assert(pa_auto.valid);
        assert(pa_auto.num_bands == 10);
        assert(pa_auto.sub_nt == 2); // Critical: Ma=9344 stays sub_nt=2, NOT downgraded to sub_nt=1!
        for (int nb : {4, 5, 10, 20}) {
            const auto pa = plan_w2_direct_mr_bands(9344, H, k12MiB, 0, 0, nb);
            assert(pa.valid && pa.num_bands == nb && pa.q_bytes <= k12MiB);
            const auto pb = plan_w2_direct_mr_bands(7040, H, k12MiB, 0, 0, nb);
            assert(pb.valid && pb.num_bands == nb && pb.q_bytes <= k12MiB);
        }
    }

    // 5. Bijection verification across all 4 ranks for asymmetric Unified Split-AB (Ma=9344, Mb=6869)
    {
        const int Ma = 9344, Mb = 6869, M = Ma + Mb;
        const auto plan = plan_h16_unified_w2_bands(M, H, k12MiB, Ma, Mb, 0);
        assert(plan.valid);
        for (int self_rank = 0; self_rank < 4; ++self_rank) {
            std::vector<int> local_seen(static_cast<size_t>(plan.q_rows), 0);
            std::vector<int> tx_seen(static_cast<size_t>(3 * plan.q_rows), 0);
            for (int tok = 0; tok < M; ++tok) {
                const auto d = w2_direct_mr_map_token(
                    tok, self_rank, plan.q_rows, plan.band_cols, 0,
                    plan.split_m_a, plan.split_ma_sp, plan.split_mb_sp);
                assert(d.owner_rank >= 0 && d.owner_rank < 4);
                assert(d.local_row >= 0 && d.local_row < plan.q_rows);
                if (d.owner_rank == self_rank) {
                    assert(d.peer_k == -1);
                    local_seen[static_cast<size_t>(d.local_row)]++;
                } else {
                    assert(ds41::comm::ring_peer_rank(self_rank, d.peer_k) == d.owner_rank);
                    tx_seen[static_cast<size_t>(d.peer_k * plan.q_rows + d.local_row)]++;
                }
            }
            for (int r = 0; r < 4; ++r) {
                for (int lr = 0; lr < plan.q_rows; ++lr) {
                    int want = 1;
                    if (lr >= plan.split_ma_sp) {
                        const int tb = r * plan.split_mb_sp + (lr - plan.split_ma_sp);
                        want = (tb < Mb) ? 1 : 0;
                    }
                    if (r == self_rank) {
                        assert(local_seen[static_cast<size_t>(lr)] == want);
                    } else {
                        const int pk = ds41::comm::ring_peer_index(self_rank, r);
                        assert(tx_seen[static_cast<size_t>(pk * plan.q_rows + lr)] == want);
                    }
                }
            }
        }
    }
    std::printf("[PASS] test_h16_w2_band_plans_and_bijection\n");
}

static void test_env_gates_and_policy_resolution() {
    unsetenv("DS41_H16_W2_BANDS");
    unsetenv("DS41_H16_UNIFIED_W2");
    unsetenv("DS41_H16_HOIST_SHARED_W2_A");
    unsetenv("DS41_H16_ASYM_SPLIT");
    unsetenv("DS41_H16_MA_TOKENS");

    assert(env_h16_w2_bands() == 0);
    assert(env_h16_unified_w2() == false);
    assert(env_h16_hoist_shared_w2_a() == false); // since v0.13.0
    assert(resolve_h16_preferred_bands(0, 0, true) == 20);
    assert(resolve_h16_preferred_bands(0, 0, false) == 0);
    assert(resolve_h16_preferred_bands(4, 10, true) == 4);
    assert(resolve_h16_preferred_bands(0, 5, true) == 5);

    setenv("DS41_H16_W2_BANDS", "10", 1);
    setenv("DS41_H16_UNIFIED_W2", "1", 1);
    setenv("DS41_H16_HOIST_SHARED_W2_A", "1", 1);
    setenv("DS41_H16_ASYM_SPLIT", "0", 1);
    setenv("DS41_H16_MA_TOKENS", "9216", 1);

    assert(env_h16_w2_bands() == 10);
    assert(env_h16_unified_w2() == true);
    assert(env_h16_hoist_shared_w2_a() == true);
    setenv("DS41_H16_HOIST_SHARED_W2_A", "0", 1);
    assert(env_h16_hoist_shared_w2_a() == false);
    setenv("DS41_H16_HOIST_SHARED_W2_A", "", 1);
    assert(env_h16_hoist_shared_w2_a() == false);
    const auto cfg = PingPongConfig::from_env();
    assert(cfg.h16_asym_split == false);
    assert(cfg.h16_ma_tokens == 9216);

    unsetenv("DS41_H16_W2_BANDS");
    unsetenv("DS41_H16_UNIFIED_W2");
    unsetenv("DS41_H16_HOIST_SHARED_W2_A");
    unsetenv("DS41_H16_ASYM_SPLIT");
    unsetenv("DS41_H16_MA_TOKENS");
    std::printf("[PASS] test_env_gates_and_policy_resolution\n");
}

static void test_mode4_selection_and_dag_invariants() {
    for (int32_t M : {12288, 16213, 16384}) {
        PingPongConfig cfg{};
        cfg.total_tokens = M;
        cfg.num_layers = 20;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.worst_rank_free_mib = 14000;
        cfg.requested_mode = PingPongMode::kHybrid16kW1W3;
        cfg.hybrid_16k_w1w3 = true;
        cfg.h16_asym_split = true;

        const auto sel = select_pingpong_mode(cfg);
        assert(sel.selected_mode == PingPongMode::kHybrid16kW1W3);
        assert(sel.split.valid);
        assert(sel.budget.ram_floor_ok);
        if (M == 16384) {
            assert(sel.split.a_tokens == 9216);
            assert(sel.split.b_tokens == 7168);
            assert(sel.budget.mb_tokens == 9216);
        }

        const auto dag = build_pingpong_dag(cfg);
        assert(dag.mode == PingPongMode::kHybrid16kW1W3);
        assert(dag.split.a_tokens == sel.split.a_tokens);
        assert(dag.split.b_tokens == sel.split.b_tokens);
        const auto vr = verify_dag_invariants(dag);
        assert(vr.ok);
    }

    // Disabling h16_asym_split reverts cleanly to 8192 + 8192
    {
        PingPongConfig cfg{};
        cfg.total_tokens = 16384;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.worst_rank_free_mib = 14000;
        cfg.requested_mode = PingPongMode::kHybrid16kW1W3;
        cfg.h16_asym_split = false;
        const auto sel = select_pingpong_mode(cfg);
        assert(sel.selected_mode == PingPongMode::kHybrid16kW1W3);
        assert(sel.split.a_tokens == 8192 && sel.split.b_tokens == 8192);
    }
    std::printf("[PASS] test_mode4_selection_and_dag_invariants\n");
}

int main() {
    test_h16_asymmetric_split();
    test_h16_w2_band_plans_and_bijection();
    test_env_gates_and_policy_resolution();
    test_mode4_selection_and_dag_invariants();
    std::printf("ALL Pass 21A Mode-4 W2-Bands + SharedW2 + WAIT_moe_ag_B host tests PASSED!\n");
    return 0;
}
