#include "ds41_decode_graph.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_request_spec_state.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace lpt = ds41::decode_moe_lpt;
namespace rt = ds41::runtime;

static void check_schedule() {
    static_assert(lpt::kLptSharedDoneFlag == nullptr);
    static_assert(lpt::detail::kLptThreeCtaBytes<false> <= 32768);
    static_assert(lpt::detail::kLptThreeCtaBytes<true> <= 32768);
    static_assert(lpt::detail::LptComputeUnionT<false, true>::W2_STRIDE == 36);
    for (int mode = 0; mode <= 5; ++mode) {
        const int expected = (mode == 2 || mode == 3) ? 96 : 144;
        assert(lpt::lpt_fused_grid(32, 5120, 48, mode) == expected);
    }
    for (const char* setting : {static_cast<const char*>(nullptr), "", "0", "1", "off", "on"}) {
        const bool split = lpt::parse_env_default_on(setting);
        assert(split == (!setting || (std::strcmp(setting, "0") && std::strcmp(setting, "off"))));
        for (bool success : {false, true}) {
            std::string order;
            const bool ok = lpt::schedule_lpt_shared(split,
                [&] { order += "W1W3 "; }, [&] { order += "wait"; return success; },
                [&] { order += " W2"; }, [&] { order += " fused"; });
            assert(ok == success);
            assert(order == (split ? (success ? "W1W3 wait W2" : "W1W3 wait")
                                   : (success ? "wait fused" : "wait")));
        }
    }
    assert(lpt::lpt_split_shared_overlap_enabled() ==
           lpt::parse_env_default_on(std::getenv("DS41_LPT_SPLIT_SHARED_OVERLAP")));
}

static void check_combine() {
    static_assert(ds41::kTopK == 6);
    // Cancellation makes both a shared-last fold and a reordered fold observable.
    constexpr float shared = 0x1p25f;
    const float routed[] = {-shared, 1.f, 3.f, -2.f, 0.5f, 0.25f};
    const float reference = (((((shared + routed[0]) + routed[1]) + routed[2]) +
                              routed[3]) + routed[4]) + routed[5];
    assert(reference == 2.75f);
    std::array<int, 6> arrivals{0, 1, 2, 3, 4, 5};
    do {
        float pairs[6]{};
        for (int slot : arrivals) pairs[slot] = routed[slot];
        float acc = shared;
        for (float v : pairs) acc += v;
        assert(std::memcmp(&acc, &reference, sizeof(float)) == 0);
    } while (std::next_permutation(arrivals.begin(), arrivals.end()));
    float late = 0;
    for (float v : routed) late += v;
    assert(late + shared != reference);
}

static void check_waves() {
    assert(!ds41::wormhole::lpt_wormhole_asym_from_str(nullptr));
    assert(!ds41::wormhole::lpt_wormhole_asym_from_str("0"));
    assert(ds41::wormhole::lpt_wormhole_asym_from_str("1"));
    assert(lpt::lpt_wormhole_asym_env_default() == ds41::wormhole::lpt_wormhole_asym_env());
    assert(lpt::lpt_wormhole_w0_cols(7) ==
           (ds41::wormhole::lpt_wormhole_asym_from_str(std::getenv("DS41_LPT_WORMHOLE_ASYM")) ? 4096 : 0));
    for (int m = 4; m <= 48; ++m) {
        assert(lpt::lpt_wormhole_w0_cols(m, false, true) == (m >= 6 && m <= 8 ? 4096 : 0));
        assert(lpt::lpt_wormhole_w0_cols(m, true, false) == (m >= 9 && m <= 32 ? 2560 : 0));
    }
    for (int w0 : {0, 40, 64}) {
        for (int n : {6, 9, 48, 192, 288}) {
            std::vector<int> next(80);
            for (int i = 0; i < n * 80; ++i) {
                const auto t = lpt::lpt_w2_task(i, n, 80, w0);
                assert(t.nt >= 0 && t.nt < 80);
                assert(t.wave == (w0 && i >= n * w0));
                assert(t.wave == (w0 && t.nt >= w0));
                assert(t.wave_tiles == (!w0 ? 80 : t.wave ? 80 - w0 : w0));
                assert(t.expert_index == next[t.nt]++);
            }
            for (int count : next) assert(count == n);
        }
    }
}

static rt::DecodeGraphKey key_for(const std::vector<int32_t>& ids) {
    rt::DecodeGraphKey key{};
    key.M = static_cast<int>(ids.size());
    const bool same = std::all_of(ids.begin(), ids.end(), [&](int32_t id) { return id == ids[0]; });
    key.mixed_slots = rt::decode_slot_layout(key.M, same, /*longctx=*/true, /*grouped=*/false, /*skip=*/0).mixed_slots;
    return key;
}

static void check_runs(const std::vector<int>& lengths) {
    std::vector<int32_t> ids;
    int slot = 0;
    for (int n : lengths) {
        ids.insert(ids.end(), n, slot);
        slot = (slot + 1) % 7; // also exercise non-adjacent reuse
    }
    const int M = static_cast<int>(ids.size());
    std::vector<int> actual;
    rt::compute_lctx_slot_runs(ids.data(), M, [&](int first, int rows) {
        assert(first == 0 || ids[first - 1] != ids[first]);
        actual.push_back(rows);
    });
    assert(actual == lengths);
    for (int capacity : {16, 32}) {
        int next = 0;
        rt::for_each_lctx_launch(ids.data(), M, capacity, [&](int first, int count, int qg) {
            assert(first == next && count > 0 && count <= capacity);
            assert(qg == 1 || qg == 2 || qg == 4 || qg == 6 || qg == 8);
            if (count > 1) assert(qg > 1);
            if (count == 1) {
                assert(first == 0 || ids[first - 1] != ids[first]);
                assert(first + 1 == M || ids[first + 1] != ids[first]);
            }
            for (int i = first; i < first + count; ++i) assert(ids[i] == ids[first]);
            next += count;
        });
        assert(next == M);
    }
    const auto key = key_for(ids);
    for (auto& id : ids) id += 91;
    assert(key == key_for(ids));
}

static void check_graph_keys() {
    using namespace ds41::runtime;
    static_assert(pick_lctx_decode_target_qgrp(2) == 2);
    static_assert(pick_lctx_decode_target_qgrp(3) == 4);
    static_assert(pick_lctx_decode_target_qgrp(5) == 6);
    static_assert(pick_lctx_decode_target_qgrp(6) == 6);
    for (int M = 1; M <= 12; ++M) {
        std::unordered_set<DecodeGraphKey, DecodeGraphKeyHash> keys;
        for (int mask = 0; mask < (1 << (M - 1)); ++mask) {
            std::vector<int32_t> ids(M);
            for (int i = 1; i < M; ++i) ids[i] = ids[i - 1] + ((mask >> (i - 1)) & 1);
            keys.insert(key_for(ids));
        }
        // One slot or several, never where the runs end.
        assert(keys.size() == (M == 1 ? 1u : 2u));
    }
    std::vector<int32_t> ids(96);
    const auto flat = key_for(ids);
    for (int first : {1, 5, 63, 64, 65, 95}) {
        std::fill(ids.begin(), ids.end(), 0);
        std::fill(ids.begin() + first, ids.end(), 1);
        const auto ragged = key_for(ids);
        assert(!(flat == ragged));
        assert(DecodeGraphKeyHash{}(flat) != DecodeGraphKeyHash{}(ragged));
        for (auto segment : {kDecodeGraphSegmentFull, kDecodeGraphSegmentA,
                             kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
            const auto a = make_decode_graph_segment_key(flat, segment, 3);
            const auto b = make_decode_graph_segment_key(ragged, segment, 3);
            assert((a == b) == (segment == kDecodeGraphSegmentA));
        }
    }
}

int main() {
    check_schedule();
    check_combine();
    check_waves();
    check_runs({});
    check_runs({6});
    check_runs({5, 1});
    check_runs({5, 2});
    check_runs({5, 3});
    check_runs({4, 4});
    check_runs({4, 4, 3, 1});
    for (int M = 20; M <= 44; ++M) {
        for (int slots : {8, 16}) {
            std::vector<int> runs(slots, M / slots);
            for (int i = 0; i < M % slots; ++i) ++runs[i];
            check_runs(runs);
        }
    }
    check_runs({17, 33, 46});
    check_graph_keys();
    unsetenv("DS41_C1_TREE_MIN_K");
    assert(ds41::gumbel_top8::env_c1_tree_min_k() == 1);
    const ds41::StaticSpecCostTable cost{};
    for (int pos : {12288, 16384, 65536, 131072}) {
        const auto prices = cost.renewal_cost_us(pos, 0.9);
        assert(prices.step_us(4, 1, 2) == cost.floor_us(pos) + 5 * 1750 + 1200 + 2 * 900);
    }
    std::printf("Pass 30A OK (compact %zu B, M32 %zu B, split=%d, asym=%d)\n",
                lpt::detail::kLptThreeCtaBytes<false>, lpt::detail::kLptThreeCtaBytes<true>,
                lpt::lpt_split_shared_overlap_enabled(), lpt::lpt_wormhole_asym_env_default());
}
