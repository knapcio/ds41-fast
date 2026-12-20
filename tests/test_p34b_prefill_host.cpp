#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_dual_mb_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_ced_w2_tiled.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace dual = ds41::prefill_dual_mb;
namespace p16 = ds41::prefill_p16b;
namespace p24d = ds41::prefill_w1w3_p24d;
namespace ring = ds41::comm;
constexpr size_t cap = std::min(ring::kRingSlotRxBytes, ring::kRingSlotTxBytes / 3);

// Replay the actual enqueue helper with separate descriptor and physical
// slot ownership. The initial sequence need not be aligned to descriptor 0.
static void schedule(const dual::Plan& p) {
    uint64_t seq = 19;
    constexpr uint32_t kSlots = ring::kGpuDirectRingSlots;
    uint64_t desc[kSlots]{}, rx[kSlots]{};
    for (int layer = 0; layer < 80; ++layer) {
        const auto start = seq;
        int produced = 0, reduced = 0;
        auto reserve = [&](int i, int offset) {
            assert(seq + offset == start + i + 1);
            assert(!desc[static_cast<uint32_t>(i) % kSlots] && !rx[ring::ring_slot_index(seq + offset, 7)]);
            desc[static_cast<uint32_t>(i) % kSlots] = seq + offset;
            return true;
        };
        auto produce = [&](int i) {
            assert(i == produced && !p.is_b(i));
            assert(desc[static_cast<uint32_t>(i) % kSlots] == seq + 1 &&
                   desc[static_cast<uint32_t>(i + 1) % kSlots] == seq + 2);
            produced += 2;
            return true;
        };
        auto signal = [&](int i) {
            assert(i < produced && desc[static_cast<uint32_t>(i) % kSlots] == seq + 1);
            desc[static_cast<uint32_t>(i) % kSlots] = 0;
            ++seq;
            auto& slot = rx[ring::ring_slot_index(seq, 7)];
            assert(!slot);
            slot = seq;
            return true;
        };
        auto reduce = [&](int i, int lag) {
            assert(i == reduced && seq - lag == start + i + 1);
            auto& slot = rx[ring::ring_slot_index(seq - lag, 7)];
            assert(slot == seq - lag);
            slot = 0;
            ++reduced;
            return true;
        };
        assert(dual::run_p24a(p, reserve, produce, signal, reduce));
        assert(reduced == p.transfers() && produced == reduced);
        seq += 7;
    }
    for (int fail = 0; fail < 7 * p.bands; ++fail) {
        int n = 0;
        auto op = [&](int, int = 0) { return n++ != fail; };
        assert(!dual::run_p24a(p, op, op, op, op) && n == fail + 1);
    }
}

static void layout(int ma, int mb, int bands) {
    const auto p = dual::plan_p24a(ma, mb, cap, bands);
    assert(p.valid && p.separate && p.native_p24a && p.bands == bands);
    assert(p.a_cols <= 1024 && p.a_cols >= 256 && p.a.band_cols % p.a_cols == 0);
    assert(p.local_elems <= size_t(ma + mb) * 5120);
    assert(p.agreement(ma, mb) != dual::plan(ma, mb, cap, true, bands).agreement(ma, mb));
    std::vector<bool> used(p.local_elems / 256);
    for (int i = 0; i < p.transfers(); ++i) {
        const auto& w = p.wire(i);
        assert(w.q_bytes <= cap && w.band_cols * bands == 5120);
        const size_t base = p.local_offset(i);
        if (p.is_b(i)) assert(base > p.local_offset(i - 1));
        for (size_t j = base / 256; j < (base + w.q_elems) / 256; ++j) {
            assert(!used.at(j));
            used[j] = true;
        }
    }
    assert(std::find(used.begin(), used.end(), false) == used.end());
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < ma + mb; ++t) {
            const bool b = t >= ma;
            const auto& w = p.wire(b);
            const int tok = t - (b ? ma : 0);
            const auto d = p16::w2_direct_mr_map_token(tok, r, w.q_rows, w.band_cols, w.band_cols - 1);
            assert(d.peer_k == (r ^ (tok / w.q_rows)) - 1);
            assert(d.elem_off == size_t(tok % w.q_rows + 1) * w.band_cols - 1);
            assert(d.elem_off < w.q_elems);
            if (d.owner_rank == 3) assert(d.local_row < w.pad_zero_start_row);
        }
    }
    schedule(p);
}

// Compare disjoint expert intervals (including clipped work buffers) to
// the previous serial builder. Include inactive experts and long hot tails.
static void work_tables() {
    std::array<int32_t, 385> offs{};
    for (int e = 0; e < 384; ++e)
        offs[e + 1] = offs[e] + (e == 0 ? 9344 : e % 5 == 0 ? 0 : (e * 17) % 257);
    for (bool reuse : {false, true}) for (int limit : {1, 119, 4096}) {
        std::vector<p24d::P24dWorkItem> ref(limit), got(limit);
        int expected = p24d::build_work_96(offs.data(), 384, 3, limit, reuse, ref.data());
        int begin = 0;
        for (int e = 0; e < 384; ++e) {
            const int rows = offs[e + 1] - offs[e];
            p24d::emit_work_96(e, rows, 3, reuse, begin, limit, got.data());
            begin += p24d::work_count_96(rows, 3, reuse);
        }
        assert(expected == std::min(limit, begin));
        assert(!std::memcmp(ref.data(), got.data(), limit * sizeof(ref[0])));
    }
}

int main() {
    unsetenv("DS41_W2_P24A_DUAL_MB");
    assert(!dual::p24a_enabled());
    setenv("DS41_W2_P24A_DUAL_MB", "1", 1);
    assert(dual::p24a_enabled());
    assert(!dual::plan_p24a(9344, 7041, cap).valid);
    assert(!dual::plan_p24a(9344, 7040, 1024).valid);
    const auto p = dual::plan_p24a(9344, 7040, cap, 5);
    assert(p.bands == 5 && p.a_cols == 256 && p.a.q_rows == 2336 && p.b.q_rows == 1760);
    const auto pin = ds41::prefill_p24a::plan_p24a_l2_pin(
        size_t(16384) * p.a_cols * sizeof(float), 18u << 20, 32u << 20, 13);
    assert(pin.active && pin.win_bytes == (16u << 20) && pin.pin_bytes == (13u << 20));
    assert(dual::plan_p24a(9344, 7040, 5u << 20).bands == 10);
    assert(dual::plan_p24a(9344, 7040, 4u << 20).bands == 20);
    for (int bands : {5, 10, 20}) {
        layout(131, 73, bands);
        layout(9344, 7040, bands);
        layout(9339, 7041, bands);
    }
    for (int m : {4162, 8129, 8192}) {
        const int ma = m <= 4608 ? 2048 : 4096;
        const auto w = p16::plan_w2_direct_mr_bands(m, 5120, cap, ma, m - ma);
        assert(w.valid && w.num_bands == (m <= 4608 ? 5 : 10) && w.sub_nt == w.tiles_per_band);
        for (int tok = 0; tok < m; ++tok) {
            const bool b = tok >= ma;
            const int t = b ? tok - ma : tok, q = b ? w.split_mb_sp : w.split_ma_sp;
            for (int rank = 0; rank < 4; ++rank) {
                const auto d = p16::w2_direct_mr_map_token(tok, rank, w.q_rows, w.band_cols, 0,
                                                          ma, w.split_ma_sp, w.split_mb_sp);
                assert(d.peer_k == ((t / q) ^ rank) - 1);
                assert(d.local_row == t % q + (b ? w.split_ma_sp : 0));
            }
        }
        assert(p24d::can_use_w1w3_p24d(m, 5120, 576, true, false, -1, 16, 32, true, 4096 * 6));
        assert(!p24d::should_use_ws_variant(m, -1));
        assert(!ds41::prefill_moe_tma::can_use_moe_tma_w2(m, 5120, 576, 128, true, -1, 16));
    }
    assert(ds41::ced_w2_p24b::should_use_ced_w2_direct_mr_p24b(1041, 5120, 576, 1024, 16384));
    work_tables();
    std::puts("PASS P34B paired credits, Direct-MR layout, work tables and Mode-1 gates");
}
