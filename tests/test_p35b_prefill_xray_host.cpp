#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_staging.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_dual_mb_plan.hpp"

#include <array>
#include <cassert>
#include <limits>
#include <random>
#include <cstdio>
#include <cstring>

namespace dual = ds41::prefill_dual_mb;
namespace p16 = ds41::prefill_p16b;
namespace p24d = ds41::prefill_w1w3_p24d;
namespace pp = ds41::pingpong;
namespace ring = ds41::comm;

constexpr size_t cap = std::min(ring::kRingSlotRxBytes, ring::kRingSlotTxBytes / 3);

static void paired() {
    const auto split = pp::compute_h16_asymmetric_split(16384, true, 3584, 16384, cap);
    assert(split.valid && split.a_tokens == 9344 && split.b_tokens == 7040);
    assert(size_t((split.a_tokens + 128) / 4) * pp::kSpMoeAgRowBytes > cap);
    const auto p = dual::plan_p24a(9344, 7040, cap);
    const auto old = dual::plan_p24a(9344, 7040, cap, 5);
    assert(old.valid && !old.independent_sweeps() && old.a.band_cols == 1024);
    assert(p.valid && p.bands == 10 && p.a.band_cols == 512 && p.b.band_cols == 512);
    assert(p.a_cols == 256 && old.a_cols == p.a_cols && p.grids_per_pair() == 2);
    assert(p.a.q_bytes == 2336 * 512 * 4 && p.b.q_bytes == 1760 * 512 * 4);
    assert(p.agreement(9344, 7040) != old.agreement(9344, 7040));
    assert(!dual::plan_p24a(9344, 7040, p.a.q_bytes / 2 - 1).valid);
    assert(dual::plan_p24a(9344, 7040, p.a.q_bytes - 1).bands == 20);
    for (int m = 8193; m <= 16384; ++m) {
        const auto s = pp::compute_h16_asymmetric_split(m);
        const auto plan = dual::plan_p24a(s.a_tokens, s.b_tokens, cap);
        assert(plan.valid && plan.bands == 10 && plan.transfers() == 20);
        assert(plan.independent_sweeps() == (m > 9728));
        int next = 0;
        for (int bd = 0; bd < plan.bands; ++bd) {
            for (int j = 0; j < plan.grids_per_pair(); ++j) {
                const int ctr = bd * plan.grids_per_pair() + j;
                assert(ctr < 32 && bd * plan.a.band_cols + j * plan.a_cols == next);
                next += plan.a_cols;
            }
        }
        assert(next == 5120);
        assert(plan.b.pad_zero_rows == (4 - (m % 4)) % 4);
    }
    // A9 and A8 still have live RX buffers when B0 is reserved; with N slots,
    // seq + 1 is disjoint from the prior N - 1 bands and wraps cleanly at N.
    for (uint64_t seq = 11 + ring::kGpuDirectRingSlots; seq < 200; ++seq) {
        const auto next = ring::ring_slot_index(seq + 1, 7);
        for (uint64_t d = 0; d + 1u < ring::kGpuDirectRingSlots; ++d) {
            assert(next != ring::ring_slot_index(seq - d, 7));
        }
        assert(next == ring::ring_slot_index(seq + 1u - ring::kGpuDirectRingSlots, 7));
    }
}

static void short_prompts() {
    for (int m = 3584; m <= 8192; ++m) {
        const auto s = pp::compute_microbatch_split(m);
        const int ma = s.a_tokens, mb = s.b_tokens;
        const auto plan = p16::plan_mode1_direct(ma, mb, cap, 0, false, true, false, true, true, true, true);
        const auto& w = plan.wire;
        assert(s.valid && w.valid && std::strcmp(plan.reason, "fp32") == 0);
        assert(w.q_rows == (m + 3) / 4 && w.pad_zero_rows == w.q_rows * 4 - m);
        assert(w.num_bands == (m <= 4608 ? 5 : 10) && w.sub_nt == w.tiles_per_band);
        if (m == 4112) {
            assert(ma == 2048 && mb == 2064 && w.split_ma_sp == 512 && w.split_mb_sp == 516);
            assert(w.q_rows == 1028 && w.q_bytes == 4210688 && !w.pad_zero_count);
            assert(w.q_bytes > ring::kGpuDirectRingPairwiseMinBytes);
            assert(w.num_bands * 3 * w.q_bytes == 63160320);
            // B needs a fifth M128 tile for four real rows at each rank.
            assert((w.split_ma_sp + 127) / 128 == 4 && (w.split_mb_sp + 127) / 128 == 5);
            for (int self = 0; self < 4; ++self) {
                for (int t = 0; t < m; ++t) {
                    const bool b = t >= ma;
                    const int stride = b ? 516 : 512, r = b ? t - ma : t;
                    const auto d = p16::w2_direct_mr_map_token(t, self, w.q_rows, w.band_cols,
                                                               768, ma, 512, 516);
                    assert(d.peer_k == (self ^ (r / stride)) - 1);
                    assert(d.elem_off == size_t((b ? 512 : 0) + r % stride) * 1024 + 768);
                }
            }
        }
        if (m == 4111) {
            assert(ma == 2048 && mb == 2063 && w.q_rows == 1028 && w.pad_zero_rows == 1);
            assert(w.pad_rank_mask == 8 && w.pad_zero_start_elem == 1027 * 1024);
        }
        // Staged mode uses one contiguous destination and independent
        // A/B reductions over the real prefix plus the zero-padded tail.
        for (int t : {0, ma - 1, ma, m - 1}) {
            const auto d = p16::w2_direct_mr_map_token(t, 0, m, w.band_cols, w.band_cols - 1);
            assert(d.peer_k == -1 && d.elem_off == size_t(t + 1) * w.band_cols - 1);
        }
    }
    auto plan = [](size_t bytes, bool ring_on, bool hooks, bool codec = false) {
        return p16::plan_mode1_direct(2048, 2063, bytes, 0, codec, true, false, true, ring_on, hooks, true);
    };
    assert(plan(2u << 20, true, true).wire.num_bands == 20);
    assert(!plan(1u << 20, true, true).wire.valid);
    assert(!plan(cap, false, true).wire.valid && !plan(cap, true, false).wire.valid);
    assert(!plan(cap, true, true, true).wire.valid);
    assert(!std::strcmp(plan(cap, false, false).reason, "ring-off"));
    assert(!std::strcmp(plan(cap, true, false).reason, "missing-hooks"));
}

static void overlap() {
    for (int rank = 0; rank < 4; ++rank) {
        assert(pp::local_b_rows(7040, rank, false).count == 0);
        assert(pp::local_b_rows(4096, rank, true).count == 0);
        assert(pp::local_b_rows(7041, rank, true).count == 0);
        for (int mb = 7037; mb <= 7040; ++mb) {
            const auto b = pp::local_b_rows(mb, rank, true);
            assert(b.first == rank * 1760 && b.count == std::min(1760, mb - b.first));
            for (int t = 0; t < mb; ++t)
                assert((t >= b.first && t < b.first + b.count) == (t / 1760 == rank));
        }
    }
    // Joint P24D tiling must consume A and B in the same 96-row tile
    // when an expert straddles the boundary. No second padded tail.
    for (int a : {0, 1, 95, 96, 97, 146, 9344}) for (int b : {0, 1, 94, 110, 7040}) {
        const int count = p24d::work_count_96(a + b, 3, false);
        assert(count <= p24d::work_count_96(a, 3, false) + p24d::work_count_96(b, 3, false));
        std::vector<p24d::P24dWorkItem> items(count);
        p24d::emit_work_96(9, a + b, 3, false, 0, count, items.data());
        int rows[3]{};
        for (const auto& item : items) {
            assert(item.ei == 9 && item.nt < 3 && item.m_off == rows[item.nt]);
            rows[item.nt] += std::min(96, a + b - item.m_off);
        }
        for (int n : rows) assert(n == a + b);
    }
}

static void w2_staging() {
    // Every float2 from a 16-lane store transaction must occupy distinct
    // banks. Check the actual warp layout and the float4 consumer inverse.
    for (int first = 0; first < 64; first += 4) {
        for (int col = 0; col < 256; col += 8) {
            uint32_t banks = 0;
            for (int lane = 0; lane < 16; ++lane) {
                const int row = first + lane / 4, c = col + (lane % 4) * 2;
                const int v = p39e::out_vec(row, c / 4);
                assert(v >= 0 && v < 64 && p39e::out_vec(row, v) == c / 4);
                banks |= 3u << ((v * 4 + c % 4) % 32);
            }
            assert(banks == 0xffffffffu);
        }
    }
    for (int n = 1; n <= 20; ++n)
        for (int w = 0; w < 4096 * n; ++w)
            assert(p39e::tile_row(w, n) == w / n);

    // A three-slot ring can first stall on an intra-half credit at band 3.
    // The first two B reservations can also encounter the deferred A drain.
    for (int n : {5, 10, 20}) {
        for (int bd = 0; bd < n; ++bd) {
            assert(!p39e::stage_before_credit(false, bd, true, true, false));
            assert(!p39e::stage_before_credit(true, bd, true, false, false));
            assert(!p39e::stage_before_credit(true, bd, true, true, true));
            const bool recycle = bd >= int(ring::kGpuDirectRingSlots);
            assert(p39e::stage_before_credit(true, bd, false, true, false) == recycle);
            assert(p39e::stage_before_credit(true, bd, true, true, false) == (bd < 2 || recycle));
        }
    }

    using A = p39e::Addend;
    for (bool in_band : {false, true}) for (bool ext : {false, true})
        for (int limit : {0, 2048, 9344}) for (int tok : {0, 2047, 2048, 9343, 9344})
            for (unsigned slot = 0; slot < 6; ++slot) {
                A expected = A::band;
                if (slot == 0) {
                    if (ext && (!in_band || (limit > 0 && tok < limit))) expected = A::external;
                    else if (!in_band) expected = A::none;
                }
                assert(p39e::addend<false>(slot, in_band, ext, limit, tok) == expected);
                assert(p39e::addend<true>(slot, in_band, ext, limit, tok) == A::band);
            }
}

static unsigned bits(float f) {
    unsigned u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static void packed_router() {
    constexpr int n = ds41::kNumRoutedExperts, k = ds41::kTopK;
    std::mt19937 rng(39);
    for (int trial = 0; trial < 1024; ++trial) {
        std::array<float, n> raw{}, score{};
        std::array<unsigned, n> keys{};
        for (int e = 0; e < n; ++e) {
            raw[e] = float(rng() % 10000) / 128.0f;
            score[e] = raw[e] + float(int(rng() % 200) - 100);
            if (trial % 7 == 0) raw[e] *= e % 2 ? 1e-12f : 1e12f;
            if (trial == 0) score[e] = e % 2 ? -0.0f : 0.0f;
            if (trial == 1) score[e] = e < 4 ? -1e30f : -std::numeric_limits<float>::infinity();
            if (trial == 2) score[e] = e % 32 ? 0.0f : 1.0f; // Six wins from one lane.
            if (trial == 3) score[e] = e % 11 ? std::numeric_limits<float>::quiet_NaN() :
                                                 std::numeric_limits<float>::infinity();
            if (trial > 3 && trial % 2) {
                const unsigned u = rng();
                std::memcpy(&score[e], &u, sizeof(u));
            }
            keys[e] = p39e::router_key(score[e], bits(score[e]));
        }

        // Reference selection uses only floating comparisons. The candidate
        // does 32 independent scans followed by integer max and min.
        std::array<bool, n> used{};
        std::array<int, k> ref{}, winners{};
        std::array<float, k> values{};
        double denom = 1e-20, ref_denom = 1e-20;
        for (int j = 0; j < k; ++j) {
            int id = p39e::missing_expert;
            float best = -1e30f;
            for (int e = 0; e < n; ++e) {
                if (!used[e] && (score[e] > best || (score[e] == best && e < id))) {
                    best = score[e];
                    id = e;
                }
            }
            ref[j] = id;
            if (id < n) {
                used[id] = true;
                ref_denom += raw[id];
            }
            std::array<float, 32> lane_raw{};
            std::array<unsigned, 32> peaks{};
            std::array<int, 32> ids;
            ids.fill(p39e::missing_expert);
            for (int e = 0; e < n; ++e) {
                const int lane = e % 32;
                if (keys[e] > peaks[lane]) {
                    peaks[lane] = keys[e];
                    ids[lane] = e;
                    lane_raw[lane] = raw[e];
                }
            }
            const unsigned peak = *std::max_element(peaks.begin(), peaks.end());
            int winner = p39e::missing_expert;
            for (int l = 0; l < 32; ++l)
                if (peaks[l] == peak) winner = std::min(winner, ids[l]);
            assert(winner == ref[j]);
            winners[j] = winner;
            values[j] = lane_raw[winner & 31];
            denom += values[j];
            if (winner < n) keys[winner] = 0;
        }
        std::sort(ref.begin(), ref.end());
        unsigned slots = 0;
        for (int j = 0; j < k; ++j) {
            int slot = 0;
            for (int i = 0; i < k; ++i)
                slot += p39e::precedes(winners[j], j, winners[i], i);
            assert(slot < k && ref[slot] == winners[j]);
            slots |= 1u << slot;
            const float expected = ref[slot] < n ? raw[ref[slot]] : 0.0f;
            assert(bits(float(values[j] / denom * ds41::kRoutedScalingFactor)) ==
                   bits(float(expected / ref_denom * ds41::kRoutedScalingFactor)));
        }
        assert(slots == (1u << k) - 1);
    }
}

int main() {
    paired();
    short_prompts();
    overlap();
    w2_staging();
    packed_router();
    std::puts("PASS P35B dual sweeps, short Direct-MR and staged layouts, local B, P24D, P39E W2 staging and router");
}
