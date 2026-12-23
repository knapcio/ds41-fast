// Split prefill with three ranks (ping-pong, paired 32K, Direct-MR W2, boundary-only SWA gather): geometry on
// the host. The four-rank cases are in the tests of each header.

#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, in ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE
#endif

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefill_swa_boundary.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

namespace tp   = ds41::tp;
namespace pp   = ds41::pingpong;
namespace p16b = ds41::prefill_p16b;
namespace p32k = ds41::paired_32k;
namespace swa  = ds41::prefill_swa_boundary;
namespace ring = ds41::comm;

constexpr int    W        = 3;
constexpr size_t kSlotCap = 12u << 20; // one peer's part of a ring slot

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

void check_plan(const p16b::W2DirectMrBandPlan& p, int m);

pp::PingPongConfig config(int tokens, pp::PingPongMode mode = pp::PingPongMode::kAuto) {
    pp::PingPongConfig c{};
    c.total_tokens        = tokens;
    c.world_size          = W;
    c.requested_mode      = mode;
    c.worst_rank_free_mib = 1u << 20;
    return c;
}

void test_split() {
    const auto s16 = pp::select_pingpong_mode(config(16384));
    CHECK(s16.selected_mode == pp::PingPongMode::kHybrid16kW1W3);
    CHECK(s16.split.a_tokens == 9216 && s16.split.b_tokens == 7168);
    CHECK(tp::sp_stride(9216, W) == 3072 && tp::sp_stride(7168, W) == 2390);
    CHECK(tp::sp_rows(7168, 2, W).size() == 2388);
    const auto s8 = pp::compute_microbatch_split(8192, true, 1024, W);
    CHECK(s8.valid && s8.a_tokens == 4224 && s8.b_tokens == 3968);

    // The expert width of three ranks has no W2 kernel for Mode 2.
    for (auto mode : {pp::PingPongMode::kAuto, pp::PingPongMode::kFullPingPong, pp::PingPongMode::kAttnPingPongUnifiedMoe,
                      pp::PingPongMode::kHybrid16kW1W3}) {
        for (int m = 2048; m <= 16384; m += 331) {
            const auto sel = pp::select_pingpong_mode(config(m, mode));
            CHECK(sel.selected_mode != pp::PingPongMode::kFullPingPong);
        }
    }

    int hybrid = 0;
    for (int m = 8193; m <= 16384; ++m) {
        const auto sel = pp::select_pingpong_mode(config(m));
        if (sel.selected_mode != pp::PingPongMode::kHybrid16kW1W3) continue;
        ++hybrid;
        const int ma = sel.split.a_tokens, mb = sel.split.b_tokens;
        CHECK(ma + mb == m && ma >= mb - 384 && mb >= 1024);
        CHECK(ma % 384 == 0);                                      // whole 128-row tiles on every rank
        CHECK(tp::sp_stride(ma, W) * W == ma);                     // no padding in A
        CHECK(tp::sp_rows(mb, 2, W).size() > 0);
        CHECK(size_t(tp::sp_stride(ma, W)) * pp::kSpMoeAgRowBytes <= 2u * kSlotCap);
        CHECK(ds41::prefill_slice::pp_encoder_cuts_supported(true, /*mhc64=*/false, true, true, ma, mb, W));
    }
    CHECK(hybrid == 8192);
    CHECK(ds41::prefill_slice::parking_fits(16384, 16384, W));
    std::printf("[PASS] split: 16384 = 9216 + 7168, every chunk of 8193..16384 splits\n");
}

// 7168..8192 rows: Mode 1 like with four ranks, and everything the runtime asks before it takes the P24D and P24A
// kernels of width 768 holds. Mode 1 without a ring plan has no W2 kernel at this width.
void test_mode1() {
    namespace p24d = ds41::prefill_w1w3_p24d;
    constexpr int kInter = ds41::moe_w2::kTp3InterPerRank, kWorkCap = 4096 * (kInter / 96);
    for (int m : {4096, 5000, 7167}) CHECK(pp::select_pingpong_mode(config(m)).selected_mode == pp::PingPongMode::kSingleBatch);
    for (int m = pp::kAutoPingPongMinTokens; m <= 8192; ++m) {
        const auto sel = pp::select_pingpong_mode(config(m));
        CHECK(sel.selected_mode == pp::PingPongMode::kAttnPingPongUnifiedMoe && sel.split.valid);
        const int ma = sel.split.a_tokens, mb = sel.split.b_tokens;
        CHECK(ma + mb == m && ma % 384 == 0 && mb >= 1024 && tp::sp_stride(ma, W) * W == ma);
        CHECK(ds41::prefill_slice::pp_encoder_cuts_supported(true, /*mhc64=*/false, true, true, ma, mb, W));
        CHECK(p24d::can_use_w1w3_p24d(m, ds41::kHiddenSize, kInter, true, false, -1, 16, 16, true, kWorkCap));
        CHECK(p24d::use_p43a(m, ds41::kHiddenSize, kInter, false, 1, -1));
        // The gathered rows of the first two ranks are all real, so W1/W3 may read them in place.
        CHECK((W - 1) * tp::sp_stride(mb, W) <= mb);
        CHECK(ds41::prefill_p21b::should_use_zero_unpack(true, true, false, true, true, ma, mb, ds41::kHiddenSize, 16, 32, true, true));
        const auto plan = [&](int world, bool ring) {
            return p16b::plan_mode1_direct(ma, mb, kSlotCap, 0, false, true, false, true, ring, true, true, world);
        };
        const auto p = plan(W, true).wire;
        CHECK(p.valid && p.num_bands == 10 && p.split_m_a == ma && p.split_ma_sp == tp::sp_stride(ma, W) && p.split_mb_sp == tp::sp_stride(mb, W));
        CHECK(p.q_rows == tp::sp_stride(m, W) && !plan(W, false).wire.valid);
        if (m % 97 == 0 || m == 7168 || m == 8192) check_plan(p, m);
        const size_t row = size_t(std::max(8192, tp::max_heads(W) * ds41::kHeadDim));
        CHECK(size_t(tp::sp_stride(ma, W)) * 32768u <= size_t(ma) * row); // CQSP-64 output of A ends before B
    }
    const auto s8 = pp::select_pingpong_mode(config(8192)).split;
    CHECK(s8.a_tokens == 4224 && s8.b_tokens == 3968);
    std::printf("[PASS] Mode 1: every chunk of 7168..8192 splits, 8192 = 4224 + 3968\n");
}

// Four ranks: the selection of every row count, against the rule written down here. Three ranks must not move it.
void test_four_ranks_unchanged() {
    for (int m = 1024; m <= 16384; ++m) {
        auto c = config(m);
        c.world_size = 4;
        const auto want = m < pp::kAutoPingPongMinTokens ? pp::PingPongMode::kSingleBatch
                        : m <= 8192 ? pp::PingPongMode::kAttnPingPongUnifiedMoe : pp::PingPongMode::kHybrid16kW1W3;
        CHECK(pp::select_pingpong_mode(c).selected_mode == want);
        c.requested_mode = pp::PingPongMode::kFullPingPong;
        CHECK(pp::select_pingpong_mode(c).selected_mode == (pp::compute_microbatch_split(m, true, c.min_pingpong_tokens, 4).valid
                  ? pp::PingPongMode::kFullPingPong : pp::PingPongMode::kSingleBatch));
    }
    std::printf("[PASS] mode selection of four ranks\n");
}

// CQSP-64 writes 64 heads * 512 bytes for each row the rank owns. That is 8192 bytes per row of A with four ranks
// and 10923 with three, so B must not start at Ma * 8192.
void test_activation_halves_do_not_overlap() {
    const size_t row = size_t(std::max(8192, tp::max_heads(W) * ds41::kHeadDim));
    CHECK(row == 12288u);
    for (int m = 8193; m <= 16384; ++m) {
        const auto s = pp::compute_h16_asymmetric_split(m, true, 1024, 0, pp::kSlotBytesPerRound, W);
        CHECK(s.valid);
        const size_t written_a = size_t(tp::sp_stride(s.a_tokens, W)) * 32768u;
        const size_t written_b = size_t(tp::sp_stride(s.b_tokens, W)) * 32768u;
        CHECK(written_a <= size_t(s.a_tokens) * row);
        CHECK(size_t(s.a_tokens) * row + written_b <= size_t(16384) * row);
        CHECK(ds41::prefill_cqsp64::cqsp64_scratch_fits(int(tp::sp_stride(s.a_tokens, W)), int(tp::sp_stride(s.a_tokens, W)),
                                                s.a_tokens, W));
    }
    CHECK(size_t(tp::sp_stride(9216, W)) * 32768u - size_t(9216) * 8192u == 25165824u); // what the old offset overwrote
    std::printf("[PASS] CQSP-64 output of A ends before B starts\n");
}

// Every token lands in one row of one rank, in the TX part of that rank's peer index, and the rows that no token
// fills are the ones the reservation zeroes.
void check_plan(const p16b::W2DirectMrBandPlan& p, int m) {
    CHECK(p.valid && p.q_bytes <= kSlotCap && p.num_bands * p.band_cols == ds41::kHiddenSize);
    for (int self = 0; self < W; ++self) {
        std::vector<uint8_t> hit(size_t(W) * p.q_rows, 0);
        for (int t = 0; t < m; ++t) {
            const auto d = p16b::w2_direct_mr_map_token(t, self, p.q_rows, p.band_cols, 7, p.split_m_a, p.split_ma_sp,
                                                        p.split_mb_sp, -1, W);
            CHECK(d.owner_rank >= 0 && d.owner_rank < W && d.local_row >= 0 && d.local_row < p.q_rows);
            CHECK(d.elem_off == size_t(d.local_row) * p.band_cols + 7u);
            CHECK((d.owner_rank == self) == (d.peer_k < 0));
            if (d.peer_k >= 0) CHECK(ring::ring_peer_rank(self, d.peer_k, W) == d.owner_rank && d.peer_k < W - 1);
            uint8_t& h = hit[size_t(d.owner_rank) * p.q_rows + d.local_row];
            CHECK(h == 0);
            h = 1;
        }
        for (int r = 0; r < W; ++r) {
            for (int row = 0; row < p.q_rows; ++row) {
                const bool pad = ((p.pad_rank_mask >> r) & 1u) != 0u && row >= p.pad_zero_start_row &&
                                 row < p.pad_zero_start_row + p.pad_zero_rows;
                CHECK(hit[size_t(r) * p.q_rows + row] == (pad ? 0 : 1));
            }
        }
    }
}

void test_w2_plan() {
    for (int m = 24; m <= 16384; m = m < 200 ? m + 1 : m + 409) {
        const auto p = p16b::plan_w2_direct_mr_bands(m, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, W);
        check_plan(p, m);
        CHECK(p.q_rows == tp::sp_stride(m, W) && (p.pad_rank_mask & ~4u) == 0u);
    }
    for (int m = 8193; m <= 16384; m += 911) {
        const auto s = pp::compute_h16_asymmetric_split(m, true, 1024, 0, pp::kSlotBytesPerRound, W);
        check_plan(p16b::plan_w2_direct_mr_bands(s.a_tokens, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, W), s.a_tokens);
        check_plan(p16b::plan_w2_direct_mr_bands(s.b_tokens, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, W), s.b_tokens);
        check_plan(p16b::plan_w2_direct_mr_bands(m, ds41::kHiddenSize, kSlotCap, s.a_tokens, s.b_tokens, 20, -1, W), m);
    }
    // Cyclic rows (tests/test_tp3_cyclic3_ced_host.cpp) do not mix with a split, and an odd A half is four-rank only.
    CHECK(!p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kSlotCap, 4224, 3968, 0, 0, W).valid);
    CHECK(!p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kSlotCap, 4096, 4096, 0, -1, W).valid);
    CHECK(p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kSlotCap, 4224, 3968, 0, -1, W).valid);
    CHECK(p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, 2).valid ==
          tp::sp_capable(2));
    CHECK(!p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, 1).valid);
    CHECK(p16b::w2_direct_mr_world_ok(4) && p16b::w2_direct_mr_world_ok(3) == p16b::kP24aMapsThreeRanks);
    std::printf("[PASS] W2 ring plan: one owner per token, padding only on the last rank\n");
}

// One W2 band end to end: every rank writes its addend of each token through the map, the ring moves TX part k to
// RX buffer j of its peer, and every rank sums in rank order.
void test_w2_band_exchange() {
    const int m = 7168, cols = 4;
    auto p = p16b::plan_w2_direct_mr_bands(m, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, W);
    const size_t part = size_t(p.q_rows) * cols;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> val(-4.0f, 4.0f);
    std::vector<std::vector<float>> add(W, std::vector<float>(size_t(m) * cols));
    for (auto& a : add) for (auto& v : a) v = val(rng);
    for (int r = 0; r < W; ++r) add[r][5] = -0.0f; // the sum has to stay -0

    std::vector<std::vector<float>> own(W, std::vector<float>(part, 0.0f)), tx(W, std::vector<float>(part * 2, 0.0f));
    std::vector<std::vector<float>> rx(W * 2, std::vector<float>(part));
    for (int self = 0; self < W; ++self) {
        for (int t = 0; t < m; ++t) {
            for (int c = 0; c < cols; ++c) {
                const auto d = p16b::w2_direct_mr_map_token(t, self, p.q_rows, cols, c, 0, 0, 0, -1, W);
                const float v = add[self][size_t(t) * cols + c];
                if (d.peer_k < 0) own[self][d.elem_off] = v;
                else tx[self][size_t(d.peer_k) * part + d.elem_off] = v;
            }
        }
    }
    for (int self = 0; self < W; ++self) {
        for (int k = 0; k < W - 1; ++k) {
            const int peer = ring::ring_peer_rank(self, k, W);
            const int j    = ring::ring_peer_index(peer, self, W);
            std::copy_n(tx[self].begin() + long(size_t(k) * part), part, rx[size_t(peer) * 2 + j].begin());
        }
    }
    for (int self = 0; self < W; ++self) {
        const float* in[W];
        in[self] = own[self].data();
        for (int k = 0; k < W - 1; ++k) in[ring::ring_peer_rank(self, k, W)] = rx[size_t(self) * 2 + k].data();
        const auto rows = tp::sp_rows(m, self, W);
        for (int64_t i = 0; i < rows.size() * cols; ++i) {
            const size_t g = size_t(rows.first) * cols + size_t(i);
            const float want = (add[0][g] + add[1][g]) + add[2][g];
            const float got  = (in[0][i] + in[1][i]) + in[2][i];
            CHECK(std::memcmp(&want, &got, 4) == 0);
        }
    }
    std::printf("[PASS] W2 band exchange: rows in place, summed as (r0 + r1) + r2\n");
}

// Three ranks compute their own third of B early. An expert row has 24 scale bytes at width 768 and 18 at 576.
void test_local_b() {
    static_assert(ds41::moe_w2::kTp3InterPerRank / 32 == 24 && 576 / 32 == 18);
    const auto split = [](int m) { return pp::select_pingpong_mode(config(m)).split; };
    CHECK(split(9600).b_tokens == 4608 && tp::sp_stride(4608, W) == 1536);
    CHECK(split(16384).b_tokens == 7168 && tp::sp_stride(7168, W) == 2390 && (2390 & 7) != 0);
    int with = 0;
    for (int m = 8193; m <= 16384; ++m) {
        const auto s = split(m);
        const int mb = s.b_tokens, q = int(tp::sp_stride(mb, W));
        int next = 0;
        for (int r = 0; r < W; ++r) {
            CHECK(pp::local_b_rows(mb, r, false, W).count == 0);
            const auto b = pp::local_b_rows(mb, r, true, W);
            CHECK(b.count > 1024 && b.first == next && b.count == int(tp::sp_rows(mb, r, W).size())); // the rows this rank sends
            next += b.count;
            // The prefix, the local part and the rest start on 16-byte boundaries of the FP8 and the scale output.
            for (const int row : {s.a_tokens, s.a_tokens + b.first, s.a_tokens + b.first + (r < W - 1 ? b.count : 0)})
                CHECK((size_t(row) * 24u) % 16u == 0u && (size_t(row) * 768u) % 16u == 0u);
        }
        CHECK(next == mb && q % 2 == 0);
        ++with;
    }
    CHECK(with == 8192);
    CHECK(pp::local_b_rows(3072, 0, true, W).count == 0 && pp::local_b_rows(3078, 0, true, W).count == 1026); // over 1,024 each
    // Four ranks keep the old rule for every size: a stride that divides by 8.
    for (int mb = 1; mb <= 16384; ++mb) {
        const int q = (mb + 3) / 4;
        const bool want = (q & 7) == 0 && mb - 3 * q > 1024;
        for (int r = 0; r < 4; ++r) {
            const auto b = pp::local_b_rows(mb, r, true, 4);
            CHECK(want ? b.first == r * q && b.count == (r == 3 ? mb - 3 * q : q) : b.count == 0);
            const auto d = pp::local_b_rows(mb, r, true);
            CHECK(d.first == b.first && d.count == b.count);
        }
    }
    for (const bool p24a : {false, true}) for (const bool p39e : {false, true}) {
        CHECK(pp::local_b_default(4, p24a, p39e) == (p24a || p39e));
        CHECK(pp::local_b_default(W, p24a, p39e));
    }
    std::printf("[PASS] local part of B: strides 1536 (9600 rows) and 2390 (16384 rows), four ranks as before\n");
}

// DS41_TP3_AG_CHUNK_KB: the rounds of a prefill all-gather cover every byte once, fit a ring slot and are nearly equal.
void test_ag_rounds() {
    constexpr size_t kMiB = 1u << 20, kSlot = 12u * kMiB;
    CHECK(ring::tp3_ag_chunk_bytes(W, nullptr) == 4u * kMiB && ring::tp3_ag_chunk_bytes(W, "") == 4u * kMiB);
    CHECK(ring::tp3_ag_chunk_bytes(W, "0") == 0u && ring::tp3_ag_chunk_bytes(W, "3072") == 3u * kMiB);
    CHECK(ring::tp3_ag_chunk_bytes(W, "1") == 256u * 1024u && ring::tp3_ag_chunk_bytes(W, "99999999999999999999999") == kSlot);
    CHECK(ring::tp3_ag_chunk_bytes(W, "abc") == 4u * kMiB && ring::tp3_ag_chunk_bytes(W, "-1") == 4u * kMiB);
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "4096", "512"}) CHECK(ring::tp3_ag_chunk_bytes(4, v) == 0u);

    const auto rounds = [](size_t part, size_t slot, size_t chunk) {
        const size_t c = ring::ring_ag_round_bytes(part, slot, chunk);
        CHECK(c > 0u && c <= slot);
        return std::pair<size_t, size_t>{(part + c - 1u) / c, part - (part - 1u) / c * c}; // number, bytes of the last
    };
    // B of 16,384 rows: 12 MiB and a rest of 266 KB, which a cut at exactly 4 MiB would keep.
    const size_t b16 = size_t(tp::sp_stride(7168, W)) * pp::kSpMoeAgRowBytes;
    CHECK(b16 == 12848640u && b16 - kSlot == 265728u && b16 % (4u * kMiB) == 265728u);
    CHECK((rounds(b16, kSlot, 0u) == std::pair<size_t, size_t>{2u, 265728u}));
    CHECK(rounds(b16, kSlot, 4u * kMiB).first == 4u && rounds(b16, kSlot, 4u * kMiB).second > 3u * kMiB);
    CHECK(rounds(size_t(3072) * pp::kSpMoeAgRowBytes, kSlot, 4u * kMiB).first == 4u); // A, 15.75 MiB
    for (size_t part = 16u; part <= 32u * kMiB; part += 16u * 977u) {
        CHECK(ring::ring_ag_round_bytes(part, kSlot, 0u) == kSlot); // off, and four ranks: one slot per round
        for (const size_t chunk : {256u * size_t(1024), 3u * kMiB, 4u * kMiB, 12u * kMiB}) {
            for (const size_t slot : {size_t(65536), 8u * kMiB, kSlot}) {
                const size_t c = ring::ring_ag_round_bytes(part, slot, chunk), cap = std::min(slot, chunk);
                const auto [n, last] = rounds(part, slot, chunk);
                if (part <= cap) { CHECK(c == slot && n == 1u && last == part); continue; }
                CHECK(c <= cap && c % 4096u == 0u && n == (part + cap - 1u) / cap && last > 0u && last <= c);
                CHECK(c - last < n * 4096u); // no short last round
            }
        }
    }
    std::printf("[PASS] all-gather rounds: 16K sends B in 4 rounds of about 3.1 MiB, 0 and four ranks as before\n");
}

// Chunks of 385 to 1024 rows, such as four prompts of a C=4 round: a ring plan for the tiled MoE kernels, and room for
// the 64-head attention of encoder and decoder layers.
void test_short_chunks() {
    namespace p24d = ds41::prefill_w1w3_p24d;
    constexpr int kInter = ds41::moe_w2::kTp3InterPerRank, kWorkCap = 4096 * (kInter / 96);
    const auto p13c_max = [](int world, const char* v) {
        if (v) setenv("DS41_PREFILL_MOE_P13C_MAX_M", v, 1); else unsetenv("DS41_PREFILL_MOE_P13C_MAX_M");
        return ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(world);
    };
    for (const char* v : {static_cast<const char*>(nullptr), ""}) CHECK(p13c_max(W, v) == 384 && p13c_max(4, v) == 768);
    for (const int world : {3, 4}) CHECK(p13c_max(world, "768") == 768 && p13c_max(world, "0") == 0 && p13c_max(world, "-5") == 0);
    const int max3 = p13c_max(W, nullptr);
    for (int m = 256; m <= 1024; ++m) {
        const auto p = p16b::plan_w2_direct_mr_bands(m, ds41::kHiddenSize, kSlotCap, 0, 0, 0, -1, W);
        check_plan(p, m);
        CHECK(ds41::moe_w2::tiled_pass(kInter, ds41::kHiddenSize, m, max3, p.valid, true) == (m > 384));
        CHECK(p24d::use_sized_queues(m, kInter, kWorkCap, false, true) && p24d::compute_max_work_items(m, kInter) <= kWorkCap);
        CHECK(tp::sp_rows(m, W - 1, W).size() > 0);
    }
    for (int m = 256; m <= 16384; ++m) {
        const int q = int(tp::sp_stride(m, W));
        CHECK(ds41::prefill_cqsp64::cqsp64_scratch_fits(q, q, 16384 + 4, W));
    }
    std::printf("[PASS] short chunks: ring plan and tiled MoE from 385 rows, CQSP-64 scratch from 256\n");
}

void test_swa_boundary() {
    constexpr int kWin = swa::kBoundaryRows;
    int plans = 0;
    for (int m : {9216, 7168, 7167, 7165, 4224, 3968, 1031, 774, 517}) {
        const auto p = swa::plan_microbatch(true, true, true, W, m, size_t(1) << 30);
        CHECK(p.valid && p.m_pad == W * p.m_sp_stride && p.m_sp_stride == tp::sp_stride(m, W));
        ++plans;
        for (int r = 0; r < W; ++r) {
            std::vector<uint8_t> have(size_t(p.m_pad), 0);
            for (int i = 0; i < p.rank_valid[r]; ++i) have[size_t(p.rank_row0[r] + i)] = 1;
            // Tail rows of rank r - 1, then of the last rank: the two copies of the scatter kernel.
            if (r > 0) {
                CHECK(p.rank_tail0[r - 1] == p.rank_row0[r] - kWin);
                for (int i = 0; i < kWin; ++i) have[size_t(p.rank_row0[r] - kWin + i)] = 1;
            }
            if (r < W - 1) {
                CHECK(p.rank_tail0[W - 1] == m - kWin);
                for (int i = 0; i < kWin; ++i) have[size_t(m - kWin + i)] = 1;
            }
            for (int row = 0; row < p.m_pad; ++row) CHECK((have[size_t(row)] != 0) == swa::is_row_required_for_rank(r, row, m, p.m_sp_stride, W));
            // Every query of the rank finds its 128-row window.
            for (int q = p.rank_row0[r]; q < p.rank_row0[r] + p.rank_valid[r]; ++q)
                for (int k = std::max(0, q - kWin + 1); k <= q; ++k) CHECK(have[size_t(k)] != 0);
        }
    }
    CHECK(!swa::plan_microbatch(true, true, true, W, 380, size_t(1) << 30).valid); // a rank with fewer than 128 rows
    CHECK(!swa::plan_microbatch(true, true, true, W, 7168, 7170u * swa::kKvRowBytes).valid);
    CHECK(swa::boundary_all_bytes(W) == 3u * 128u * 528u);
    std::printf("[PASS] boundary-only SWA gather: %d plans\n", plans);
}

void test_paired_32k() {
    const auto s = p32k::compute_scratch_bytes(16384, 768, 768, W);
    CHECK(s.within_hard_cap() && s.total_mib() <= p32k::kMaxExtraScratchBudgetMiB);
    std::printf("       extra scratch: %llu MiB of %llu\n", (unsigned long long)s.total_mib(),
                (unsigned long long)p32k::kMaxExtraScratchBudgetMiB);

    p32k::Paired32kPlanInput in{};
    in.feature_enabled = in.cluster_agreed_ready = true;
    in.world_size = W;
    in.prompt_len = 32768;
    in.first_chunk_planned = 16384;
    CHECK(p32k::plan_paired_32k(in).eligible);
    in.world_size = 2;
    CHECK(p32k::plan_paired_32k(in).eligible == tp::tp_feature_policy(2).split_prefill);
    in.world_size = 1;
    CHECK(!p32k::plan_paired_32k(in).eligible);

    const auto rows = [](int m) { return pp::compute_h16_asymmetric_split(m, true, 1024, 0, pp::kSlotBytesPerRound, W).a_tokens; };
    for (int m2 = 8193; m2 <= 16384; m2 += 1023) {
        const p32k::Paired32kEngramSplit e{16384, rows(16384), m2, rows(m2), W};
        CHECK(e.valid());
        const int stride = e.ma1_sp() + e.mb1_sp_stride() + e.ma2_sp() + e.mb2_sp_stride();
        std::vector<uint8_t> hit(size_t(W) * stride, 0);
        for (int t = 0; t < e.total_tokens(); ++t) {
            uint32_t q = 9, l = 0;
            e.map_tok(uint32_t(t), q, l);
            CHECK(q < uint32_t(W) && int(l) < e.sp_rows_for_rank(int(q)));
            uint8_t& h = hit[size_t(q) * stride + l];
            CHECK(h == 0);
            h = 1;
        }
        // The four slices of a rank name the same rows as map_tok.
        const int starts[4] = {0, e.ma1, e.m1, e.m1 + e.ma2};
        const int lens[4]   = {e.ma1, e.mb1(), e.ma2, e.mb2()};
        for (int r = 0; r < W; ++r) {
            for (int h = 0; h < 4; ++h) {
                const auto f = e.fetch_slice(starts[h], lens[h], r);
                CHECK(f.eff_sp_row_off + f.eff_sp_rows <= starts[h] + lens[h]);
                for (int i : {0, f.eff_sp_rows - 1}) {
                    uint32_t q = 9, l = 0;
                    e.map_tok(uint32_t(f.eff_sp_row_off + i), q, l);
                    CHECK(int(q) == r && l == f.sparse_buf_row_base + size_t(i));
                }
            }
        }
        const auto lay = p32k::plan_disjoint_local_q_layout(e.ma1, e.mb1(), e.ma2, e.mb2(), 16384, W);
        CHECK(lay.valid && int(lay.total_rows) == stride);
    }
    CHECK(!p32k::Paired32kEngramSplit({16384, 9344, 16384, 9216, W}).valid()); // 9344 is not a multiple of 6

    const auto hdr = [](int ma) {
        return p32k::validate_lookahead_hdr(0, 16384, 16384, 1u, ma, 0u, 16, 16384, 1 << 20, true, 4u, 0, 0, 16384, 0u, W);
    };
    CHECK(hdr(9216) && !hdr(9344));
    std::printf("[PASS] paired 32K\n");
}

} // namespace

int main() {
    test_split();
    test_mode1();
    test_four_ranks_unchanged();
    test_activation_halves_do_not_overlap();
    test_w2_plan();
    test_w2_band_exchange();
    test_local_b();
    test_ag_rounds();
    test_short_chunks();
    test_swa_boundary();
    test_paired_32k();
    std::printf("test_tp3_split_prefill_host: all checks passed\n");
    return 0;
}
