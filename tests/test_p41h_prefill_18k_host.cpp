#include "ds41_prefill_compact_queues.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_ced_w2_tiled.cuh"

#include "ds41_prefill_csr_scan_ab.cuh"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace ds41;
namespace w = prefill_w1w3_p24d;
namespace pp = pingpong;

static void dispatch() {
    using Mode = pp::PingPongMode;
    assert(p41h::sized_max_m(nullptr) == 4608 && p41h::sized_max_m("") == 4608);
    assert(p41h::sized_max_m("4112") == 4112);
    for (auto raw : {"0", "-1", "x", "4608x", "9999999999999999999999"})
        assert(p41h::sized_max_m(raw) == 0);

    const int maximum = p41h::sized_max_m(std::getenv("DS41_W1W3_P24D_SIZED_MAX_M"));
    pp::PingPongConfig cfg;
    cfg.hybrid_16k_w1w3 = true;
    for (int m : {128, 3584, 4095, 4096, 4111, 4112, 4113, 4608, 4609, 8166,
                  8192, 8193, 11999, 12000, 16383, 16384}) {
        cfg.total_tokens = m;
        const auto sel = pp::select_pingpong_mode(cfg);
        const bool m1 = sel.selected_mode == Mode::kAttnPingPongUnifiedMoe;
        const bool hybrid = sel.selected_mode == Mode::kHybrid16kW1W3;
        const int cap = p37b::queue_capacity(w::compute_max_work_items(m, 576), 3);
        const bool want = p41h::encoder_sized(m, m1, -1, p41h::kSizedMaxM);
        assert(want == (m1 && m >= 4096 && m <= 4608));
        assert(p41h::request_encoder_sized(m, m1) ==
               p37b::enabled("DS41_W1W3_P24D_SIZED", m1 && m >= 4096 && m <= maximum));
        assert(!p41h::encoder_sized(m, false, -1, 16384));
        assert(!p41h::encoder_sized(m, m1, 0, 16384));
        assert(p41h::encoder_sized(m, m1, 1, 0));
        assert(p41h::encoder_sized(m, true, -1, 4112) == (m >= 4096 && m <= 4112));
        assert(!p41h::encoder_sized(m, m1, -1, 0));
        assert(w::use_sized_queues(m, 576, cap, false, want) == want);
        assert(!w::use_sized_queues(m, 576, cap - 1, false, want));
        assert(!w::use_sized_queues(m, 576, cap, true, want));
        assert(!w::can_use_w1w3_p24d(m, kHiddenSize, 576, false, false, -1, 16, 32, true, cap));
        assert(!w::can_use_w1w3_p24d(m, kHiddenSize, 576, true, true, -1, 16, 32, true, cap));
        assert(p41h::split_scan(m, hybrid, true, false) == hybrid);
        assert(!p41h::split_scan(m, hybrid, true, true));
        assert(!p41h::split_scan(m, hybrid, false, false));
        if (m == 4112) {
            assert(sel.selected_mode == Mode::kSingleBatch);
            pp::PingPongConfig cfg_m1 = cfg;
            cfg_m1.requested_mode = Mode::kAttnPingPongUnifiedMoe;
            const auto sel_m1 = pp::select_pingpong_mode(cfg_m1);
            assert(sel_m1.selected_mode == Mode::kAttnPingPongUnifiedMoe);
            assert(p41h::encoder_sized(m, true, -1, p41h::kSizedMaxM));
            const int a = sel_m1.split.a_tokens, b = sel_m1.split.b_tokens;
            assert(a == 2048 && b == 2064);
            auto plan = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, 12u << 20, a, b);
            assert(plan.valid && plan.num_bands == 5 && plan.sub_nt == 4 && plan.q_rows == 1028);
        } else if (m == 16384) {
            const int a = sel.split.a_tokens, b = sel.split.b_tokens;
            assert(a == 9216 && b == 7168 && !want && w::should_use_ws_variant(m, -1));
            for (int rows : {a, b}) {
                auto plan = prefill_p16b::plan_w2_direct_mr_bands(rows, kHiddenSize, 12u << 20);
                assert(plan.valid && plan.sub_nt == 2 && plan.num_bands == 10);
            }
        }
    }
    assert(!p41h::split_scan(16385, true, true, false));
}

static void queue_bounds() {
    constexpr int n = w::compute_n_tiles_192(576);
    static_assert(p41h::sized_main_blocks(4112, n, w::compute_max_work_items(4112, 576)) == 1137);
    // Enumerate all row counts, including every tail boundary and one
    // expert receiving a route from every token. Summing this inequality
    // across experts proves the bound for arbitrary skew.
    for (int rows = 1; rows <= 16384; ++rows) {
        const int tail = p37b::tail_tile(rows, -1);
        const int full = (rows - 1) / 96;
        const int main = full + (tail == 96);
        assert(main * 65 <= rows);
        assert(full * 96 + tail >= rows && full * 96 + tail - rows < 32);
        assert(main + (tail < 96) == w::work_count_96(rows, 1, false));
    }
    for (int m : {4096, 4112, 4608, 8192, 16384}) {
        const int limit = w::compute_max_work_items(m, 576);
        for (int active = kTopK; active <= kNumRoutedExperts; ++active) {
            int main = 0, smaller = 0;
            for (int e = 0; e < active; ++e) {
                const int rows = m * kTopK / active + (e < m * kTopK % active);
                const int tail = p37b::tail_tile(rows, -1);
                main += n * ((rows - 1) / 96 + (tail == 96));
                smaller += n * (tail < 96);
            }
            assert(main <= p41h::sized_main_blocks(m, n, limit));
            assert(smaller < p37b::tail_stride(n));
            assert(main + smaller <= limit);
        }
    }
}

// Width 576 (world_size 4) has three N panels per M tile, 768 (world_size 3) has four and 2304 (world_size 1) has
// twelve. A queue with three panels at 768 would leave columns 576..767 of every activation unwritten.
template <int I>
static void p43a_queues() {
    constexpr int NT = I / 192, PER = 48 / NT;
    static_assert(NT == w::compute_n_tiles_192(I) && NT * PER == 48);
    assert(!w::use_p43a(3583, 5120, I, false, 1, -1));
    assert(!w::use_p43a(w::kP43aMaxM + 1, 5120, I, false, 1, -1));
    assert(!w::use_p43a(4096, 4096, I, false, 1, -1));
    // One expert of PER tiles and PER singletons must share two waves evenly.
    w::P24dWorkItem waves[96]{};
    const int hot = w::p43a_count(PER * 96), one = w::p43a_count(65);
    w::emit_p43a<I>(0, PER * 96, 0, hot + PER * one, 96, waves);
    for (int j = 0; j < PER; ++j)
        w::emit_p43a<I>(j + 1, 65, hot + j * one, hot + PER * one, 96, waves);
    for (int j = 0; j < 96; ++j) assert((waves[j].ei == 0) == (j % 48 < 24));
    for (int m : {3584, 4095, 4096, 4117, 4608, 4609, 8192, 8212, 11999, 12000, 16383, 16384, 24577, 32768}) {
        assert(w::use_p43a(m, 5120, I, false, 1, -1));
        assert(w::use_p43a(m, 5120, 1152, false, 1, -1));
        for (int other : {512, 672}) assert(!w::use_p43a(m, 5120, other, false, 1, -1));
        assert(!w::use_p43a(m, 5120, I, false, 1, 32));
        assert(!w::use_p43a(m, 5120, I, true, 1, -1));
        assert(!w::use_p43a(m, 5120, I, false, 3, -1));
        const int cap = w::compute_max_work_items(m, I);
        for (int active = kTopK; active <= kNumRoutedExperts; ++active) {
            for (bool sized : {false, true}) {
                // Vary the mix from entirely multi-tile to entirely single-tile.
                // Give up to three quarters of the routes to six experts.
                const int skew = (active % 4) * (m / 4);
                const int rest = (m - skew) * kTopK;
                int rows[kNumRoutedExperts]{}, base[kNumRoutedExperts + 1]{}, total = 0;
                for (int e = 0; e < kNumRoutedExperts; ++e) {
                    if (e < active) rows[e] = rest / active + (e < rest % active) + (e < kTopK ? skew : 0);
                    if (sized && rows[e] <= 64) rows[e] = 0;
                    base[e+1] = base[e] + NT * ((rows[e] + 95) / 96);
                    total += w::p43a_count(rows[e]);
                }
                const int count = w::p43a_blocks<I>(total);
                assert(count == base[kNumRoutedExperts]);
                assert(count <= (sized ? w::p43a_sized_blocks(m, NT, cap) : cap));
                std::vector<w::P24dWorkItem> items(cap + 1, {-1, 0, 0});
                int begin = 0;
                for (int e = 0; e < kNumRoutedExperts; ++e) {
                    w::emit_p43a<I>(e, rows[e], begin, total, cap, items.data());
                    begin += w::p43a_count(rows[e]);
                }
                for (int j = count; j <= cap; ++j) assert(items[j].m_off == -1);
                std::vector<int> seen(count);
                for (int j = 0; j < count; ++j) {
                    const auto it = items[j];
                    assert(it.ei < active && it.nt < NT && it.m_off >= 0);
                    assert(it.m_off % 96 == 0 && it.m_off < rows[it.ei]);
                    const int slot = base[it.ei] + NT * (it.m_off / 96) + it.nt;
                    assert(!seen[slot]);
                    seen[slot] = 1;
                }
            }
        }
    }
}

static void split_prefixes() {
    // Check every prefix, including empty experts and heavily skewed halves.
    std::mt19937 rng(41);
    for (int active : {6, 12, 127, 191, 384}) {
        int a[kNumRoutedExperts]{}, b[kNumRoutedExperts]{};
        for (int j = 0; j < 9344 * kTopK; ++j) ++a[rng() % active];
        for (int j = 0; j < 7040 * kTopK; ++j) ++b[kNumRoutedExperts - 1 - rng() % active];
        SplitM128 prefix{0};
        int na = 0, nb = 0;
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            prefix.packed += SplitM128::counts(a[e], b[e]).packed;
            na += (a[e] + 127) / 128;
            nb += (b[e] + 127) / 128;
            assert(prefix.a() == na && prefix.b() == nb);
            assert(na <= 1152 && nb <= 1152);
        }
    }
}

static void ced() {
    int queries = 0, windows = 0, eligible = 0;
    for (int l = kNumEncoderLayers; l < kNumLayers; ++l) {
        const int m = 1 + (kNumLayers - 1 - l) * (kSwaWindow - 1);
        queries += m;
        windows += m + kSwaWindow - 1;
        eligible += ced_w2_p24b::should_use_ced_w2_direct_mr_p24b(m, kHiddenSize, 576, 1024, 16384);
        assert(!p41h::encoder_sized(m, false, -1, 4608));
    }
    assert(queries == 24150 && windows == 26690 && eligible == 15);
}

int main() {
    dispatch();
    queue_bounds();
    p43a_queues<576>();
    p43a_queues<768>();
    p43a_queues<2304>();
    split_prefixes();
    ced();
    std::puts("PASS P41H short Mode 1, split Mode 4, compact queues and CED horizon");
}
