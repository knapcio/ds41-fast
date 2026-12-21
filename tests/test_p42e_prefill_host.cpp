#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace cq = ds41::prefill_cqsp64;
namespace w = ds41::prefill_w1w3_p24d;
using Plan = cq::Cqsp64QtiledPlan;

static void check_attention() {
    // Strict default-ON parser: unset/empty/"1" -> true; "0" or malformed -> false.
    assert(cq::parse_cqsp64_all_chunks_env(nullptr) == true);
    assert(cq::parse_cqsp64_all_chunks_env("") == true);
    assert(cq::parse_cqsp64_all_chunks_env("1") == true);
    assert(cq::parse_cqsp64_all_chunks_env("0") == false);
    assert(cq::parse_cqsp64_all_chunks_env("2") == false);
    assert(cq::parse_cqsp64_all_chunks_env("true") == false);
    assert(cq::fold_cqsp64_all_chunks_startup_digest(0x1234ULL, false) !=
           cq::fold_cqsp64_all_chunks_startup_digest(0x1234ULL, true));
    setenv("DS41_PREFILL_CQSP64_ALL_CHUNKS", "1", 1);
    setenv("DS41_CQSP64_SWA_BF16_REUSE", "1", 1);
    assert(cq::env_cqsp64_all_chunks() && cq::env_cqsp64_swa_bf16_reuse());
    for (int m : {256, 257, 512, 1760, 2048}) {
        for (int chunk = 0; chunk < 16; ++chunk) {
            for (int half : {0, 8192}) {
                const int p0 = chunk * 16384 + half;
                const auto legacy = cq::select_cqsp64_qtiled_plan(1, m, true, true, true, p0, false, true);
                assert(legacy == (p0 == 0 && m >= 2048 ? Plan::HalfRegQQ4Csa2 : Plan::Baseline));
                assert(cq::select_cqsp64_qtiled_plan(1, m, true, true, true, p0, false, true,
                                                     cq::env_cqsp64_all_chunks()) == Plan::HalfRegQQ4Csa2);
            }
        }
        // Compare each key with the explicit win_prev table, including a
        // short first window, a wrapped prefix and later rank-local spans.
        for (int p0 : {0, 5, 127, 129, 8192, 114691}) {
            for (int first : {0, m, 3 * m}) {
                const auto span = ds41::p37b::swa_span(first, m);
                for (int q = first; q < first + m; ++q) {
                    const int pos = p0 + q;
                    const cq::InlineWindow win(pos);
                    int abs = std::max(0, pos - 127);
                    for (int tile = 0; tile < win.count; tile += 32) {
                        for (int j = 0; j < std::min(32, win.count - tile); ++j, ++abs) {
                            const int row = win.batch_row(tile + j, p0);
                            assert(abs <= pos && row == abs - p0);
                            if (abs < p0) assert(win.ring_row(tile + j) == abs % 128);
                            else assert(row >= span.first && row < span.first + span.count);
                        }
                    }
                    assert(abs == pos + 1);
                }
            }
        }
    }
    const auto select = [](int mode, int m, bool phys, bool mx, int p0, bool prev, bool fp8) {
        return cq::select_cqsp64_qtiled_plan(mode, m, true, phys, mx, p0, prev, fp8, true);
    };
    assert(select(0, 512, true, true, 1, false, true) == Plan::Baseline);
    assert(select(1, 255, true, true, 1, false, true) == Plan::Baseline);
    assert(select(1, 512, false, true, 1, false, true) == Plan::Baseline);
    assert(select(1, 512, true, false, 1, false, true) == Plan::Baseline);
    assert(select(1, 512, true, true, -1, false, true) == Plan::Baseline);
    assert(select(1, 512, true, true, 1, true, true) == Plan::Baseline);
    assert(select(1, 512, true, true, 1, false, false) == Plan::Baseline);
    assert(cq::select_cqsp64_qtiled_plan(1, 512, false, false, true, 1, false, true, true)
           == Plan::HalfRegQP48Swa);
}

static void check_groups(const std::vector<int>& rows, bool sized) {
    constexpr int nt = 3;
    const int experts = int(rows.size());
    std::vector<int> offs(experts + 1);
    for (int e = 0; e < experts; ++e) {
        const int tail = rows[e] % 96;
        const int main = sized && tail <= 64 ? rows[e] - tail : rows[e];
        offs[e + 1] = offs[e] + main;
    }
    for (int group : {1, 3}) {
        const int m = (std::accumulate(rows.begin(), rows.end(), 0) + ds41::kTopK - 1) / ds41::kTopK;
        const int cap = w::compute_max_work_items(m, 576, experts, group);
        std::vector<w::P24dWorkItem> items(cap + 1);
        items[cap].m_off = -99;
        const int count = w::build_work_96(offs.data(), experts, nt, cap, false, items.data(), group);
        assert(items[cap].m_off == -99);
        int i = 0;
        for (int e = 0; e < experts; ++e) {
            const int main = offs[e + 1] - offs[e];
            const int stride = 96 * group;
            assert(w::work_count_96(main, nt, false, group) == nt * ((main + stride - 1) / stride));
            for (int n = 0; n < nt; ++n) {
                int next = 0;
                for (int start = 0; start < main; start += stride) {
                    assert(i < count);
                    const auto item = items[i++];
                    assert(item.ei == e && item.nt == n);
                    if (group == 1) assert(item.m_off == start);
                    int tiles = 0;
                    // The kernels always see the full count, including any queued tail.
                    for (w::P24dMTiles t(item, rows[e]); t.m_off < rows[e]; t.advance()) {
                        assert(t.first == start && t.m_off == next && next < main);
                        assert(t.has_next() == (next + 96 < std::min(main, start + stride)));
                        next += std::min(96, rows[e] - next);
                        ++tiles;
                    }
                    assert(tiles >= 1 && tiles <= group && next - start <= 288);
                }
                assert(next == main);
            }
        }
        assert(i == count);
    }
}

int main() {
    check_attention();
    unsetenv("DS41_W1W3_P24D_GRP");
    assert(w::env_w1w3_p24d_grp() == 1);
    for (const char* v : {"", "0", "1", "2", "3x", "4", "-1"}) {
        setenv("DS41_W1W3_P24D_GRP", v, 1);
        assert(w::env_w1w3_p24d_grp() == 1);
    }
    setenv("DS41_P24D_MTILE_REUSE", "1", 1);
    assert(w::env_p24d_mtile_reuse());
    setenv("DS41_W1W3_P24D_GRP", "3", 1);
    assert(w::env_w1w3_p24d_grp() == 3 && !w::env_p24d_mtile_reuse());
    std::vector<int> skew(ds41::kNumRoutedExperts);
    for (int e = 0; e < int(skew.size()); ++e) skew[e] = 16384 / (e + 1);
    for (bool sized : {false, true}) {
        check_groups({0, 1, 32, 64, 65, 95, 96, 97, 160, 191, 192, 193, 287, 288, 289, 576, 577}, sized);
        check_groups(skew, sized);
    }
    std::puts("P42E CQSP64 inline windows and bounded P24D work coverage passed");
}
