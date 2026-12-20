#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_cdfp16_plan.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace ds41;

static void check_dispatch() {
    namespace w = prefill_w1w3_p24d;
    namespace pp = pingpong;
    using Mode = pp::PingPongMode;
    constexpr int cap = 4096 * 6;
    const bool encoder = p37b::enabled("DS41_W1W3_P24D_SIZED", false);
    const bool ced = p37b::enabled("DS41_CED_W1W3_P24D_SIZED", true);
    assert(p37b::sized_w1w3() == encoder);
    assert(p37b::ced_sized_w1w3() == ced);

    pp::PingPongConfig cfg;
    cfg.hybrid_16k_w1w3 = true;
    for (int m : {2048, 2560, 2561, 3583, 3584, 4095, 4096, 4112, 7167, 7168, 8192, 8193, 8212, 16384}) {
        cfg.total_tokens = m;
        const auto sel = pp::select_pingpong_mode(cfg);
        assert(sel.selected_mode == (m < 7168 ? Mode::kSingleBatch :
            m <= 8192 ? Mode::kAttnPingPongUnifiedMoe : Mode::kHybrid16kW1W3));
        if (m == 7168) assert(sel.split.a_tokens == 3584 && sel.split.b_tokens == 3584);
        if (m == 8212) assert(sel.split.a_tokens == 4096 && sel.split.b_tokens == 4116);
        assert(w::can_use_w1w3_p24d(m, kHiddenSize, 576, true, false, -1,
                                     0x1000, 0x2000, true, cap) == (m >= 4096));
        assert(w::should_use_ws_variant(m, -1) == (m >= 12000));
        assert(w::use_sized_queues(m, 576, cap, false, p37b::sized_w1w3()) == encoder);
    }
    cfg.hybrid_16k_w1w3 = false;
    cfg.total_tokens = 8212;
    assert(pp::select_pingpong_mode(cfg).selected_mode == Mode::kAttnPingPongUnifiedMoe);

    // The hybrid CED call uses the trimmed query count and explicit P24D
    // eligibility below the encoder's automatic 4096-row threshold.
    for (int m : {1, 128, 509, 576, 577, 636, 1398, 2048, 2414, 2560, 2561, 4112, 8212}) {
        assert(ced_w2_p24b::should_use_ced_w2_direct_mr_p24b(m, kHiddenSize, 576, 1024, 16384)
               == (m >= 577 && m <= 2560));
        assert(w::can_use_w1w3_p24d(m, kHiddenSize, 576, true, false, 1,
                                     0x1000, 0x2000, true, cap) == (m > 128));
        assert(w::use_sized_queues(m, 576, cap, false, p37b::ced_sized_w1w3()) == (ced && m > 128));
    }
}

static void check_ced_grids() {
    namespace w = prefill_w1w3_p24d;
    constexpr int n = w::compute_n_tiles_192(576);
    constexpr int tails = p37b::tail_stride(n) - 1;
    static_assert(p37b::ced_grid_blocks(1398, n, 32, 32, tails) == 1152);
    static_assert(p37b::ced_grid_blocks(1398, n, 64, 32, tails) == 762);
    static_assert(p37b::ced_grid_blocks(1398, n, 96, 32, w::compute_max_work_items(1398, 576)) == 387);
    for (int m : {129, 577, 636, 1398, 2048, 2414, 2560}) {
        for (int cutoff : {-1, 0, 1, 15, 16, 17, 24, 31, 32, 999}) {
            // Concentrate all routes on kTopK experts, then spread them
            // across progressively more experts up to the entire pool.
            for (int active = kTopK; active <= kNumRoutedExperts; ++active) {
                int blocks[4] = {};
                for (int e = 0; e < active; ++e) {
                    const int rows = m * kTopK / active + (e < m * kTopK % active);
                    blocks[3] += (rows - 1) / 96 * n;
                    blocks[p37b::tail_tile(rows, cutoff) / 32] += n;
                }
                for (int i = 1; i <= 3; ++i) {
                    const int limit = i == 3 ? w::compute_max_work_items(m, 576) : tails;
                    const int grid = p37b::ced_grid_blocks(m, n, i * 32, cutoff, limit);
                    assert(blocks[i] <= grid && grid <= limit);
                    if (cutoff < 0) assert(grid == limit);
                }
            }
        }
    }
}

static void check_queues() {
    namespace w = prefill_w1w3_p24d;
    static_assert(p37b::tail_tile(17, 32) == 32 && p37b::tail_tile(32, 32) == 32);
    static_assert(p37b::tail_tile(33, 32) == 64 && p37b::tail_tile(64, 32) == 64);
    static_assert(p37b::tail_tile(65, 32) == 96 && p37b::tail_tile(96, 32) == 96);
    static_assert(p37b::tail_tile(97, 32) == 32 && p37b::tail_tile(16, 32) == 0);
    static_assert(p37b::tail_tile(16, -1) == 32 && p37b::tail_tile(17, 16) == 64);
    for (int m : {1, 16, 96, 128})
        assert(!w::use_sized_queues(m, 576, 4096 * 6, false, true));
    for (int cutoff : {-1, 0, 7, 16, 24, 32, 999}) {
        for (int rows = 0; rows <= 16384; ++rows) {
            const int shape = p37b::tail_tile(rows, cutoff);
            if (shape == 0) {
                assert(rows <= 16 && rows <= p37b::p13_rows(cutoff));
                continue;
            }
            const int full = (rows - 1) / 96;
            assert(full * 96 < rows && rows <= full * 96 + shape);
            assert(w::work_count_96(rows, 3, false) == (full + 1) * 3);
            // Each paired CED task fetches one N64 weight panel.
            const int tasks = (rows + 63) / 64;
            assert((2 * tasks - (rows % 64 > 0 && rows % 64 <= 32)) == (rows + 31) / 32);
        }
    }
    for (int m : {129, 255, 577, 2414, 3583, 3584, 4095, 4096, 4608, 4609,
                  8192, 8193, 12287, 12288, 16383, 16384}) {
        const int cap = p37b::queue_capacity(w::compute_max_work_items(m, 576), 3);
        assert(cap <= 4096 * 6);
        assert(w::use_sized_queues(m, 576, cap, false, true));
        assert(!w::use_sized_queues(m, 576, cap - 1, false, true));
        assert(!w::use_sized_queues(m, 576, cap, true, true));
        assert(!w::use_sized_queues(m, 576, cap, false, false));
        assert(cap - 2 * p37b::tail_stride(3) >= w::compute_max_work_items(m, 576));
    }
}

static void check_swa() {
    static_assert(p37b::swa_span(2336, 2336).count == 2463);
    for (int rows : {129, 257, 1760, 2336, 4095, 7040, 9344}) {
        const int step = (rows + 3) / 4;
        for (int first = 0; first < rows; first += step) {
            const int n = std::min(step, rows - first);
            const auto span = p37b::swa_span(first, n);
            assert(span.count <= n + 127 && span.first >= 0);
            assert(span.first + span.count == first + n);
            for (int q = first; q < first + n; ++q)
                assert(std::max(0, q - 127) >= span.first && q < span.first + span.count);
        }
    }
}

static void check_wire() {
    namespace c = prefill_p16l;
    constexpr size_t cap = 12u << 20;
    for (int m : {12288, 12289, 16381, 16382, 16383, 16384}) {
        const int a = m >= 16381 ? 9344 : 6144;
        const auto plan = c::plan_w2_direct_mr_cdfp16(
            m, kHiddenSize, cap, c::workspace_q_elems(cap), a, m - a);
        assert(plan.valid && plan.cdfp16_bands + 2 == plan.num_bands);
        assert(plan.band_cols % 256 == 0 && plan.r1_codes_bytes == plan.q_elems * 2);
        for (int self = 0; self < 4; ++self) {
            std::vector<bool> used(4 * plan.q_rows);
            for (int tok = 0; tok < m; ++tok) {
                const auto dst = prefill_p16b::w2_direct_mr_map_token(tok, self, plan.q_rows,
                    plan.band_cols, plan.band_cols - 256, a, plan.split_ma_sp, plan.split_mb_sp);
                const size_t row = (dst.peer_k + 1) * plan.q_rows + dst.local_row;
                assert(row < used.size() && !used[row]);
                used[row] = true;
                assert(dst.elem_off % 256 == 0 && dst.elem_off + 256 <= plan.q_elems);
                assert(c::kP16lHeaderBytes + plan.r1_codes_bytes + dst.elem_off / 32 + 8 <= plan.max_slice_bytes);
            }
        }
    }
    for (uint32_t bits : {0u, 0x80000000u, 1u, 0xff800000u, 0x7fc01234u, 0x3f123456u, 0x7f7fffffu}) {
        const auto code = cdfp16::encode_elem(bits, 254);
        uint16_t r, x;
        cdfp16::encode_tagged_res16(bits, code, r, x);
        assert(cdfp16::reconstruct_exact_u32_tagged(code, 254, r, x) == bits);
    }
}

int main() {
    check_dispatch();
    check_ced_grids();
    check_queues();
    check_swa();
    check_wire();
    std::puts("PASS P37B expert tails, CED pairs, SWA coverage and CDFP16 wire");
}
