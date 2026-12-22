// ============================================================================
// tests/test_p16f_lpt_moe_host.cpp — Pass 16F Host Unit Tests
//   Verifies host-safe compilation (-Wall -Wextra -Werror), 4-bucket LPT sort
//   bijection & canonical ordering, env gate bounds, and state buffer layout.
// ============================================================================

#include "ds41_decode_moe_lpt.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

int main() {
    using namespace ds41::decode_moe_lpt;

    // 1. Env gate & M range checks:
    //    - Auto mode (default = 2): ON for M = 4..32 (C1/C2/C4/C8), OFF for M < 4 or M >= 33
    //    - Explicit ForceOn (1): ON across M = 4..96
    //    - Explicit Off (0): OFF everywhere
    assert(kLptMaxExperts == 384);
    assert(kLptNumBuckets == 4);
    assert(kLptMinM == 4);
    assert(kLptAutoMaxM == 32);
    assert(kLptMaxM == 96);
    assert(kLptStateU32Count == 16 + 2 * 384);

    assert(parse_decode_moe_lpt_mode(nullptr) == LptGateMode::Auto);
    assert(parse_decode_moe_lpt_mode("") == LptGateMode::Auto);
    assert(parse_decode_moe_lpt_mode("2") == LptGateMode::Auto);
    assert(parse_decode_moe_lpt_mode("auto") == LptGateMode::Auto);
    assert(parse_decode_moe_lpt_mode("AUTO") == LptGateMode::Auto);
    assert(parse_decode_moe_lpt_mode("0") == LptGateMode::Off);
    assert(parse_decode_moe_lpt_mode("off") == LptGateMode::Off);
    assert(parse_decode_moe_lpt_mode("false") == LptGateMode::Off);
    assert(parse_decode_moe_lpt_mode("no") == LptGateMode::Off);
    assert(parse_decode_moe_lpt_mode("1") == LptGateMode::ForceOn);
    assert(parse_decode_moe_lpt_mode("on") == LptGateMode::ForceOn);
    assert(parse_decode_moe_lpt_mode("true") == LptGateMode::ForceOn);

    // Default env (unset -> Auto): ON for M = 4..32, OFF for M <= 3 and M >= 33
    assert(decode_moe_lpt_env_mode() == LptGateMode::Auto);
    assert(decode_moe_lpt_env_default());
    for (int m = 0; m <= 100; ++m) {
        const bool expected_auto = (m >= 4 && m <= 32);
        assert(decode_moe_lpt_enabled(m) == expected_auto);
        assert(decode_moe_lpt_enabled(m, 2) == expected_auto);
        assert(decode_moe_lpt_enabled(m, 0) == false);
        assert(decode_moe_lpt_enabled(m, 1) == (m >= 4 && m <= 96));
    }

    // 1b. Pass 27B LPT-1K fused mode env parser & silicon-verified auto-dispatch
    assert(kLptFusedModeMax == 5);
    assert(parse_decode_moe_lpt_fused_mode(nullptr) == -1);
    assert(parse_decode_moe_lpt_fused_mode("") == -1);
    assert(parse_decode_moe_lpt_fused_mode("auto") == -1);
    assert(parse_decode_moe_lpt_fused_mode("-1") == -1);
    assert(parse_decode_moe_lpt_fused_mode("6") == -1);
    assert(parse_decode_moe_lpt_fused_mode("10") == -1);
    for (int m = 0; m <= kLptFusedModeMax; ++m) {
        char buf[2] = {static_cast<char>('0' + m), '\0'};
        assert(parse_decode_moe_lpt_fused_mode(buf) == m);
    }
    assert(decode_moe_lpt_fused_mode_env_default() == -1);
    for (int M = 1; M <= 96; ++M) {
        const int exp_std      = (M <= 12) ? 0 : ((M <= 48) ? 4 : 3);
        const int exp_wh2w_off = (M <= 12) ? 0 : ((M <= 32) ? 5 : ((M <= 48) ? 4 : 3));
        const int exp_wh2w_def = (M <= 12) ? 0 : ((M <= 64) ? 5 : 3);
        assert(select_decode_moe_lpt_fused_mode(M) == exp_std);
        assert(select_decode_moe_lpt_fused_mode(M, -1, false) == exp_std);
        assert(select_decode_moe_lpt_fused_mode(M, -1, true)  == exp_wh2w_def);
        assert(select_decode_moe_lpt_fused_mode(M, -1, true, 0u) == exp_wh2w_off);
        for (int ov = 0; ov <= kLptFusedModeMax; ++ov) {
            assert(select_decode_moe_lpt_fused_mode(M, ov, false) == ov);
            assert(select_decode_moe_lpt_fused_mode(M, ov, true)  == ov);
        }
    }

    // Width 768 (three ranks) maps every mode onto 0 or 1. The other widths keep what is above.
    for (int M = 1; M <= 96; ++M) {
        for (int ov = -1; ov <= kLptFusedModeMax; ++ov) {
            for (bool two : {false, true}) {
                for (int width : {512, 576})
                    assert(select_decode_moe_lpt_width_mode(M, width, ov, two) == select_decode_moe_lpt_fused_mode(M, ov, two));
                const int want = ov < 0 ? (M <= 64 ? 0 : 1) : (ov == 1 || ov == 3 || ov == 4) ? 1 : 0;
                assert(select_decode_moe_lpt_width_mode(M, 768, ov, two) == want);
            }
        }
    }
    // Shared memory of one CTA: three fit into the 96 KiB of an SM only with the 16-row W2 tile.
    static_assert(detail::kLptThreeCtaBytes<false, 768> == 28176);
    static_assert(detail::kLptThreeCtaBytes<true, 768> == 40864);
    static_assert(detail::LptComputeUnionT<false, false, 768>::W2_STRIDE == 48);
    static_assert(std::is_same_v<detail::LptComputeUnionT<false, false>, detail::LptComputeUnionT<false, false, detail::kLay<512>>>);
    static_assert(std::is_same_v<detail::LptMetaSmemT<true>, detail::LptMetaSmemT<true, detail::kLay<576>>>);

    // 2. Bucket classification boundaries
    assert(lpt_bucket_for_count(1) == 3);
    assert(lpt_bucket_for_count(2) == 2);
    assert(lpt_bucket_for_count(3) == 2);
    assert(lpt_bucket_for_count(4) == 1);
    assert(lpt_bucket_for_count(7) == 1);
    assert(lpt_bucket_for_count(8) == 0);
    assert(lpt_bucket_for_count(41) == 0);

    // 3. Exhaustive 4-bucket LPT bijection & canonical ascending-ei tie-break across n_act=0..384
    std::mt19937 rng(160001u);
    for (int n_act : {0, 1, 2, 6, 22, 48, 128, 255, 256, 383, 384}) {
        std::vector<int32_t> offs(static_cast<size_t>(n_act + 1), 0);
        for (int ei = 0; ei < n_act; ++ei) {
            const uint32_t r = rng() % 100u;
            int m = (r < 10u) ? (8 + static_cast<int>(rng() % 25u))
                  : (r < 25u) ? (4 + static_cast<int>(rng() % 4u))
                  : (r < 55u) ? (2 + static_cast<int>(rng() % 2u))
                              : 1;
            offs[static_cast<size_t>(ei + 1)] = offs[static_cast<size_t>(ei)] + m;
        }
        std::vector<int32_t> order;
        int bo[5] = {};
        build_lpt_order_host(offs.data(), n_act, order, bo);

        assert(bo[0] == 0);
        assert(bo[4] == n_act);
        assert(static_cast<int>(order.size()) == n_act);

        std::vector<int> seen(static_cast<size_t>(n_act), 0);
        for (int b = 0; b < 4; ++b) {
            assert(bo[b] <= bo[b + 1]);
            int prev_ei = -1;
            for (int i = bo[b]; i < bo[b + 1]; ++i) {
                const int ei = order[static_cast<size_t>(i)];
                assert(ei >= 0 && ei < n_act);
                assert(ei > prev_ei); // strictly ascending canonical ei within bucket!
                prev_ei = ei;
                ++seen[static_cast<size_t>(ei)];
                const int m = offs[static_cast<size_t>(ei + 1)] - offs[static_cast<size_t>(ei)];
                assert(lpt_bucket_for_count(m) == b);
            }
        }
        for (int ei = 0; ei < n_act; ++ei) {
            assert(seen[static_cast<size_t>(ei)] == 1);
        }
    }

    std::printf("[PASS] test_p16f_lpt_moe_host (env gates, 4-bucket LPT bijection & canonical ei tie-break across n_act=0..384)\n");
    return 0;
}
