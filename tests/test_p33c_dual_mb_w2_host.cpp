#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_dual_mb_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace dual = ds41::prefill_dual_mb;
namespace ring = ds41::comm;
using ds41::prefill_p16b::w2_direct_mr_map_token;
constexpr size_t cap = std::min(ring::kRingSlotTxBytes / 3, ring::kRingSlotRxBytes);

// Replay the actual enqueue order. Include event reuse, offsets from a
// nonzero sequence, descriptor wrap, and four full 64K prefill chunks.
static void schedule(const dual::Plan& p) {
    assert(p.valid);
    uint64_t seq = 17;
    constexpr uint32_t kSlots = ring::kGpuDirectRingSlots;
    uint64_t desc[kSlots]{}, rx[kSlots]{};
    for (int layer = 0; layer < 4 * 20; ++layer) {
        uint64_t credit[2]{}, ready[2]{};
        int sent = 0, reduced = 0;
        size_t local = 0;
        auto reserve = [&](int i) {
            assert(i == sent && !credit[i % 2] && !desc[static_cast<uint32_t>(i) % kSlots]);
            assert(!rx[ring::ring_slot_index(seq + 1, 0)]);
            desc[static_cast<uint32_t>(i) % kSlots] = credit[i % 2] = seq + 1;
            return true;
        };
        auto produce = [&](int i) {
            assert(credit[i % 2] == seq + 1 && !ready[i % 2]);
            assert(reduced == i && desc[static_cast<uint32_t>(i) % kSlots] == seq + 1);
            assert(p.local_offset(i) + p.wire(i).q_elems <= p.local_elems);
            ready[i % 2] = credit[i % 2];
            credit[i % 2] = 0;
            return true;
        };
        auto signal = [&](int i) {
            ++seq;
            assert(ready[i % 2] == seq && desc[static_cast<uint32_t>(i) % kSlots] == seq);
            if (p.separate) assert(i == 2 * p.band(i) + int(p.is_b(i)));
            ready[i % 2] = desc[static_cast<uint32_t>(i) % kSlots] = 0;
            rx[ring::ring_slot_index(seq, 0)] = seq;
            ++sent;
            return true;
        };
        auto reduce = [&](int i) {
            assert(sent == i + 1 && reduced == i);
            auto& current = rx[ring::ring_slot_index(seq, 0)];
            assert(current == seq);
            current = 0;
            local += p.wire(i).q_elems;
            ++reduced;
            return true;
        };
        assert(dual::run(p, reserve, produce, signal, reduce));
        assert(reduced == p.transfers() && local == p.local_elems);
        seq += 7; // intervening attention and AG traffic
    }
    for (int fail = 0; fail < 4 * p.transfers(); ++fail) {
        int calls = 0;
        auto op = [&](int) { return calls++ != fail; };
        assert(!dual::run(p, op, op, op, op) && calls == fail + 1);
    }
}

static void geometry(int ma, int mb, const dual::Plan& p) {
    assert(p.valid && p.a_cols >= 128 && p.a_cols % 128 == 0);
    assert(size_t(ma) * 6 * p.a_cols <= size_t(ma + mb) * 1024);
    assert(p.local_elems + size_t(mb) * 6 * p.a.band_cols <= size_t(ma + mb) * 5120);
    std::vector<bool> used(p.local_elems / 256);
    for (int i = 0; i < p.transfers(); ++i) {
        const auto& w = p.wire(i);
        assert(w.q_bytes <= cap && w.band_cols * p.bands == 5120);
        for (size_t j = p.local_offset(i); j < p.local_offset(i) + w.q_elems; j += 256) {
            assert(!used.at(j / 256));
            used[j / 256] = true;
        }
        if (p.band(i)) continue;
        for (int rank = 0; rank < 4; ++rank) {
            std::vector<int> seen(4 * w.q_rows);
            const int count = p.separate ? (p.is_b(i) ? mb : ma) : ma + mb;
            for (int t = 0; t < count; ++t) {
                auto d = w2_direct_mr_map_token(t, rank, w.q_rows, w.band_cols, w.band_cols - 1,
                                                w.split_m_a, w.split_ma_sp, w.split_mb_sp);
                assert(d.peer_k == (rank ^ d.owner_rank) - 1 && d.elem_off < w.q_elems);
                assert(!seen.at(d.owner_rank * w.q_rows + d.local_row)++);
            }
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < w.q_rows; ++j)
                    assert(seen[r * w.q_rows + j] == int(r != 3 || j < w.pad_zero_start_row));
        }
    }
    assert(std::find(used.begin(), used.end(), false) == used.end());
}

// Scalar model of the CSR partition and FP32 epilogue. Exercise every
// output column, including a non-associative slot sequence. The CUDA test
// compares real block-scaled MMA results to the independent P24A kernel.
static void parity(int ma, int mb) {
    struct Row { int token, slot; };
    std::array<std::vector<Row>, 384> csr;
    std::array<int, 384> mid{};
    auto expert = [](int t, int s, bool b) {
        return s * 64 + (s == 0 ? 0 : (t % 32 + (b ? 32 : 0)));
    };
    for (int t = 0; t < ma + mb; ++t) {
        if (t == ma) for (int e = 0; e < 384; ++e) mid[e] = int(csr[e].size());
        for (int s = 0; s < 6; ++s) csr[expert(t, s, t >= ma)].push_back({t, s});
    }
    auto partial = [](int e, int t, int col) {
        if (e < 64) return 16777216.0f;
        if (e < 128) return 1.0f;
        if (e < 192) return -16777216.0f;
        return float((e * 17 + t + col) % 97 - 48) / 32.0f;
    };
    const auto p = dual::plan(ma, mb, cap, true);
    assert(p.bands == 5);
    const int width = p.a.band_cols;
    std::vector<float> a(ma * 6 * p.a_cols), b(mb * 6 * width);
    auto check = [&](const std::vector<float>& data, int first, int m, int col, int n) {
        for (int t = 0; t < m; ++t) for (int c = 0; c < n; ++c) {
            const float shared = float(t % 13);
            float ref = shared;
            const float sum = dual::ordered_sum(&data[t * 6 * n + c], n, &shared,
                                                [](float x, float y) { return x + y; });
            for (int s = 0; s < 6; ++s) {
                ref += partial(expert(first + t, s, first != 0), first + t, col + c);
            }
            assert(std::memcmp(&ref, &sum, sizeof(sum)) == 0);
        }
    };
    for (int col = 0; col < 5120; col += width) {
        for (int off = 0; off < width; off += p.a_cols) {
            const int n = std::min(width - off, p.a_cols);
            for (int e = 383; e >= 0; --e) {
                for (int j = 0; j < int(csr[e].size()); ++j) {
                    auto [t, s] = csr[e][j];
                    const bool second = j >= mid[e];
                    const int idx = (t - (second ? ma : 0)) * 6 + s;
                    for (int c = 0; c < n; ++c) {
                        (second ? b.at(idx * width + off + c) : a.at(idx * n + c)) =
                            partial(e, t, col + off + c);
                    }
                }
            }
            check(a, 0, ma, col + off, n);
        }
        check(b, ma, mb, col, width);
    }
}

int main() {
    const float neg[6] = {-0.f, -0.f, -0.f, -0.f, -0.f, -0.f};
    const float zero = dual::ordered_sum<float>(neg, 1, nullptr, [](float x, float y) { return x + y; });
    assert(std::memcmp(&zero, neg, sizeof(float)) == 0);
    unsetenv("DS41_W2_DUAL_MB_REUSE");
    assert(!dual::enabled());
    setenv("DS41_W2_DUAL_MB_REUSE", "1", 1);
    assert(dual::enabled());
    assert(!dual::plan(9344, 7040, 1024, true).valid);
    assert(!dual::plan(9344, 7041, cap, true).valid);
    assert(!dual::plan(9339, 7041, cap, false).valid);
    auto dual16 = dual::plan(9344, 7040, cap, true);
    auto unified16 = dual::plan(9344, 7040, cap, false);
    assert(dual16.bands == 5 && dual16.transfers() == 10);
    assert(unified16.bands == 20 && unified16.a.q_bytes == 4194304);
    assert(dual16.agreement(9344, 7040) != unified16.agreement(9344, 7040));
    assert(dual::plan(9344, 7040, 4u << 20, true).bands == 20);
    for (int n : {5, 10, 20}) {
        for (int mb : {7040, 7039, 7038, 7037, 6869, 6781}) {
            for (bool split : {false, true}) {
                auto p = dual::plan(9344, mb, cap, split, n);
                geometry(9344, mb, p);
                schedule(p);
            }
        }
    }
    geometry(9339, 7041, dual::plan(9339, 7041, cap, true));
    parity(131, 73);
    parity(257, 129);
    std::puts("Pass 33C host: CSR, ordered FP32, scratch, padding and ring schedule passed");
}
