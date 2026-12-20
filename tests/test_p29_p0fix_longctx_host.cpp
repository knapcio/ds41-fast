#include "ds41_decode_moe_lpt.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_corpus_suffix.hpp"
#include "ds41_gumbel_top8_switch.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace lpt = ds41::decode_moe_lpt;
using ds41::top16_bayes::RenewalRate;
using ds41::gumbel_top8::C1BayesRenewalTreeController;

template<bool M32>
static void check_metadata() {
    using Meta = lpt::detail::LptMetaSmemT<M32>;
    static_assert(lpt::detail::kLptThreeCtaBytes<M32> <= 32768);
    static_assert(offsetof(Meta, sm_task) != offsetof(Meta, sm_dmr_status));
    Meta meta{};
    meta.sm_task = 159;
    meta.sm_task_ei = 8;
    meta.sm_task_kind = 2;
    for (int status : {1, 2}) {
        meta.sm_dmr_status = status;
        assert(meta.sm_task == 159 && meta.sm_task_ei == 8 && meta.sm_task_kind == 2);
    }
}

static void check_lpt() {
    // DS41_LPT_UNSAFE_DEVFLAG=0 unconditionally in production.
    static_assert(lpt::kLptSharedDoneFlag == nullptr);
    check_metadata<false>();
    check_metadata<true>();
    for (int mode : {0, 1, 4, 5}) assert(lpt::lpt_fused_grid(32, 5120, 48, mode) == 144);

    // M=32 audit case. Only the first 96 CTAs run. Static distribution
    // strands tiles of expert 0, even after draining the old dynamic queue.
    const int32_t offsets[] = {0, 1, 2, 3, 35, 67, 99, 130, 161, 192};
    std::vector<int32_t> order;
    int buckets[5]{};
    lpt::build_lpt_order_host(offsets, 9, order, buckets);
    assert((order == std::vector<int32_t>{3, 4, 5, 6, 7, 8, 0, 1, 2}));
    constexpr int tiles = 576 / 32;
    constexpr int tasks = 9 * tiles;
    for (int resident : {1, 16, 96, 144}) {
        int done[9]{};
        int next = 0;
        while (next < tasks) {
            for (int cta = 0; cta < resident && next < tasks; ++cta) {
                const int task = next++; // linearized atomicAdd, including first claim
                ++done[order[task / tiles]];
            }
        }
        for (int n : done) assert(n == tiles);
    }
    int old_done = 0;
    for (int t = 0; t < tasks; ++t) {
        if ((t < 96 || t >= 138) && order[t / tiles] == 0) ++old_done;
    }
    assert(old_done < tiles);
    std::printf("LPT shared bytes %zu / %zu\n", lpt::detail::kLptThreeCtaBytes<false>,
                lpt::detail::kLptThreeCtaBytes<true>);
}

static void check_ring_and_bands() {
    using namespace ds41::comm;
    using ds41::prefill_p16b::plan_w2_direct_mr_bands;
    float buf{};
    GpuRingDirectTxSlot tx{};
    tx.ok = 1;
    tx.tx_base = &buf;
    constexpr uint64_t initial = UINT64_MAX - 1;
    tx.target_seq = 0;
    tx.slot_idx = ring_slot_index(0, initial);
    assert(ring_tx_reservation_matches(tx, 0, tx.slot_idx));
    assert(!ring_tx_reservation_matches(tx, 1, ring_slot_index(1, initial)));
    assert(!ring_tx_reservation_matches(tx, kGpuDirectRingSlots, ring_slot_index(kGpuDirectRingSlots, initial)));
    assert(!ring_tx_reservation_matches(tx, 0, (tx.slot_idx + 1) % kGpuDirectRingSlots));
    tx.ok = 0;
    assert(!ring_tx_reservation_matches(tx, 0, tx.slot_idx));

    constexpr size_t cap = std::min(kRingSlotRxBytes, kRingSlotTxBytes / 3);
    constexpr size_t MiB = 1024 * 1024;
    for (int m : {4096, 4097, 4155, 4608, 4609, 8142, 16107}) {
        const int half = ((m + 128) / 256) * 128;
        for (int a : {0, half}) {
            const auto p = plan_w2_direct_mr_bands(m, 5120, cap, a, a ? m - a : 0);
            assert(p.valid && p.num_bands == (m <= 4608 ? 5 : 10));
            assert(p.sub_nt == (m <= 4608 ? 4 : m <= 9728 ? 2 : 1));
            assert(p.band_cols * p.num_bands == 5120 && p.sub_nt * 256 <= 1024);
            assert(p.q_rows == (m + 3) / 4 && p.q_bytes == p.q_elems * sizeof(float));
            assert(p.q_bytes <= kRingSlotRxBytes && 3 * p.q_bytes <= kRingSlotTxBytes);
            assert(p.pad_zero_start_elem + p.pad_zero_count == p.q_elems);
            if (m == 4155) assert(p.pad_zero_rows == 1 && p.pad_rank_mask == 8);
            if (m == 4608) {
                assert(p.q_bytes == 9 * MiB / 2);
                assert(m * p.sub_nt * 256 * sizeof(float) == 18 * MiB);
            }
        }
    }
    const auto capped = plan_w2_direct_mr_bands(4608, 5120, 4 * MiB);
    assert(capped.valid && capped.num_bands == 10 && capped.sub_nt == 2);
}

static void check_costs() {
    using ds41::StaticSpecCostTable;
    const StaticSpecCostTable cost{};
    assert(cost.floor_us(-1) == 29000 && cost.floor_us(8192) == 29000);
    assert(cost.floor_us(8193) == 29002 && cost.floor_us(12288) == 36500);
    assert(cost.floor_us(16384) == 44000 && cost.floor_us(32768) == 58000);
    assert(cost.floor_us(65536) == 80000 && cost.floor_us(131072) == 122000);
    assert(cost.floor_us(INT32_MAX) == 122000);
    for (int i = 0; i <= 131072; ++i) {
        assert(cost.floor_us(i) <= cost.floor_us(i + 1));
        if (i <= 8192) assert(cost.floor_us(i) == 29000);
    }
    setenv("DS41_C1_TREE_FLOOR_MS", "31.125", 1);
    setenv("DS41_C1_TREE_KV_FLOOR_16K_MS", "45.125", 1);
    setenv("DS41_C1_TREE_KV_FLOOR_32K_MS", "62", 1);
    setenv("DS41_C1_TREE_KV_FLOOR_64K_MS", "83.5", 1);
    setenv("DS41_C1_TREE_KV_FLOOR_128K_MS", "130", 1);
    const auto configured = StaticSpecCostTable::from_env();
    ds41::RequestSpecState state{};
    state.reset({}, false, {}, {}, {}, configured);
    assert(state.static_cost.floor_us(0) == 31125 && state.static_cost.floor_us(16384) == 45125);
    assert(state.static_cost.floor_us(32768) == 62000 && state.static_cost.floor_us(65536) == 83500);
    assert(state.static_cost.floor_us(131072) == 130000);
    assert(cost.tree_cost_digest(true, 1.2) != configured.tree_cost_digest(true, 1.2));
    assert(cost.tree_cost_digest(true, 1.2) != cost.tree_cost_digest(false, 1.2));
    state.reset();
    assert(state.static_cost.floor_us(65536) == 80000);
}

static void check_plans() {
    using namespace ds41::gumbel_top8;
    unsetenv("DS41_C1_TREE_RATIO_PLAN");
    assert(env_c1_tree_ratio_plan(false) && env_c1_tree_ratio_plan(true));
    setenv("DS41_C1_TREE_RATIO_PLAN", "0", 1);
    assert(!env_c1_tree_ratio_plan(false) && env_c1_tree_ratio_plan(true));
    const auto tie = RenewalRate::from(2.0f, 40000);
    assert(!tie.beats(RenewalRate::from(1.0f, 20000)));
    assert(tie.beats(RenewalRate::from(1.0f, 20001)));
    const RenewalRate big{1LL << 27, 1LL << 40};
    assert(big.beats({(1LL << 27) - 1, 1LL << 40}));

    const ds41::StaticSpecCostTable cost{};
    const auto short_ctx = cost.renewal_cost_us(1024, 1.2);
    const auto long_ctx = cost.renewal_cost_us(65536, 1.2);
    const double p[] = {.6, .6, .6, .6, .6};
    C1BayesRenewalTreeController ctrl{};
    auto linear = [&](const auto& prices) {
        return ctrl.plan_ytree(5, p, nullptr, nullptr, -1, 0, nullptr, nullptr, 0, 8, 1, 1.2f, 1.2f, &prices);
    };
    const auto k1 = linear(short_ctx).K;
    const auto k64 = linear(long_ctx).K;
    assert(k1 == 4 && k64 == 5);
    std::printf("C1 K at 1K / 64K = %d / %d\n", k1, k64);

    const double sib[] = {.21, .08, .02, 0, 0};
    const double pc[] = {.95, .95};
    const int32_t prim[] = {1, 2, 3, 4, 5}, alt[] = {6, 7, 8, 9, 10};
    auto plan = [&]() {
        const auto base = ctrl.plan(5, p, sib, nullptr, nullptr, 2, 8, 1, -1, &long_ctx);
        const auto rate = RenewalRate::from(base.expected_emit, long_ctx.step_us(base.K, base.F));
        const auto t = ds41::ytree_p28a::check_ytree_cont_trigger(
            5, p, sib, prim, alt, ctrl.lambda_ema(), 1.2f, 8, {}, nullptr, rate, long_ctx.continuation_us);
        assert(t.should_run && t.num_cont == 2 && t.fork_depth == 0);
        return ctrl.plan_ytree(5, p, sib, nullptr, t.fork_depth, t.num_cont, pc,
                               nullptr, 2, 8, 1, -1, 1.2f, &long_ctx);
    };
    const auto solo = plan();
    assert(solo.fork_len[0] == 3 && solo.total_m <= 8);
    assert(solo.expected_ms == static_cast<float>(long_ctx.step_us(solo.K, solo.F, 2)) / 1000.0f);
    const float prior = ctrl.lambda_ema();
    for (int i = 0; i < 128; ++i) ctrl.observe_step(7, 12.0, 7, 1);
    assert(ctrl.lambda_ema() != prior);
    const auto after = plan();
    assert(solo.K == after.K && solo.F == after.F && solo.expected_emit == after.expected_emit);
    assert(solo.expected_ms == after.expected_ms && solo.total_m == after.total_m);
    for (int j = 0; j < 2; ++j) {
        assert(solo.fork_depth[j] == after.fork_depth[j] && solo.fork_rank[j] == after.fork_rank[j]);
        assert(solo.fork_len[j] == after.fork_len[j]);
    }
    assert(linear(short_ctx).K == k1 && linear(long_ctx).K == k64);

    ds41::corpus_suffix::TailExtensionProposal tail{};
    tail.length = 2;
    tail.p_cal[0] = tail.p_cal[1] = 1.0f;
    double extended[7]{};
    const int k = ds41::corpus_suffix::ReadOnlyCorpusSuffixTree::augment_renewal_tree_arrays(
        5, p, nullptr, nullptr, tail, extended, nullptr, nullptr);
    const auto with_tail = ctrl.plan_ytree(k, extended, nullptr, nullptr, -1, 0, nullptr,
                                           nullptr, 0, 8, 1, 1.2f, 1.2f, &long_ctx);
    assert(k == 7 && with_tail.K == 7 && with_tail.total_m == 8);
}

int main() {
    check_lpt();
    check_ring_and_bands();
    check_costs();
    check_plans();
    std::puts("Pass 29 host checks passed");
}
