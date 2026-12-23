// Host tests for DS41_TP3_MOE_2WAVE_AR (ds41_tp3_moe_2wave.hpp, GpuDirectRingProxy::run_mesh3_2wave).
//
// Three real proxies run over an in-process triangle. The producers here do what the W1/W3 and W2 kernels do:
// submit first, write the payload wave by wave, ring once per wave. Every result is compared with
// RN(RN(r0 + r1) + r2) computed from the inputs, never with another rank.

#include "ds41_decode_moe_lpt.cuh"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_tp3_moe_2wave.hpp"
#include "ds41_wormhole_roce.hpp"
#include "ring3_fabric.hpp"

#include <algorithm>
#include <array>
#include <limits>

using namespace ds41::comm;
using namespace ring3_test;
namespace w2 = ds41::tp3_moe_2wave;
namespace lpt = ds41::decode_moe_lpt;

namespace {

constexpr uint32_t kFlags = kRingFlagRsbalDualRail | kRingFlagInlineHint; // as Tp4CommHooks::direct_mr_ring_flags
constexpr uint64_t kWrap  = std::numeric_limits<uint64_t>::max() - 4ull;  // the 5th op wraps the sequence
constexpr size_t   kH     = static_cast<size_t>(w2::kHidden);

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Operands whose sum depends on the order, or on how zeros and denormals are treated.
struct Triple { float r[3]; };
const std::vector<Triple>& hard_triples() {
    static const std::vector<Triple> all = [] {
        const float tiny = from_bits(1u), sub = from_bits(0x007FFFFFu), norm = from_bits(0x00800000u);
        const float ulp = std::ldexp(1.0f, -24), big = 1.0e30f, max = std::numeric_limits<float>::max();
        const Triple base[] = {
            {{-0.0f, -0.0f, -0.0f}}, {{-0.0f, -0.0f, 0.0f}},  {{0.0f, -0.0f, -0.0f}},
            {{1.0f, -1.0f, -0.0f}},  {{big, -big, tiny}},      {{big, 1.0f, -big}},     {{1.0f, ulp, ulp}},
            {{1.0f, ulp, -1.0f}},    {{1.0f, -ulp, -ulp}},     {{tiny, tiny, tiny}},    {{sub, tiny, -norm}},
            {{norm, -tiny, -sub}},   {{norm, -sub, tiny}},     {{sub, sub, sub}},       {{-tiny, tiny, -0.0f}},
            {{max, -max, max}},      {{16777216.0f, 1.0f, 1.0f}}, {{16777216.0f, 1.0f, -16777216.0f}},
            {{3.0f, 1.0e-7f, -3.0f}}, {{1.0f + 2 * ulp, ulp, ulp}},
        };
        std::vector<Triple> v;
        for (const Triple& t : base) {
            int p[3] = {0, 1, 2};
            do v.push_back({{t.r[p[0]], t.r[p[1]], t.r[p[2]]}}); while (std::next_permutation(p, p + 3));
        }
        return v;
    }();
    return all;
}

// Half hard cases, half random values over 25 exponents. A pure function of (seed, rank, column).
float operand(uint64_t seed, int rank, size_t i) {
    const uint64_t x = mix(seed, 7, i);
    if (x & 1u) return hard_triples()[(x >> 8) % hard_triples().size()].r[rank];
    return value(seed, rank, i);
}
float canonical(const float r[3]) {
    volatile float s = r[0] + r[1]; // rounded once here
    s = s + r[2];
    return s;
}
float want(uint64_t seed, size_t i) {
    const float r[3] = {operand(seed, 0, i), operand(seed, 1, i), operand(seed, 2, i)};
    return canonical(r);
}

void fill_wave(uint8_t* tx, uint64_t seed, int rank, int M, int w) {
    float* out = reinterpret_cast<float*>(tx);
    const int c0 = w == 0 ? 0 : w2::kW0Cols, c1 = w == 0 ? w2::kW0Cols : w2::kHidden;
    for (int m = 0; m < M; ++m)
        for (int c = c0; c < c1; ++c) out[w2::index(M, m, c)] = operand(seed, rank, size_t(m) * kH + size_t(c));
}

size_t wrong_values(const GpuDirectRingSlot& slot, int rank, int M, uint64_t seed) {
    std::vector<float> out(size_t(M) * kH);
    w2::host_reduce(slot, rank, reinterpret_cast<const float*>(slot.tx_buf), M, out.data());
    size_t bad = 0;
    for (size_t i = 0; i < out.size(); ++i) bad += bits(out[i]) != bits(want(seed, i));
    return bad;
}

bool reached(const uint64_t& flag, uint64_t seq) { return ring_seq_reached(ring_host_load_acquire(&flag), seq); }
void nap(int us) { if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us)); }
template <typename F>
bool eventually(F&& f, int ms = 2000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!f()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

// Slots as large as 64 rows need: 1.25 MiB.
constexpr size_t kSlot = size_t(w2::kMaxM) * kH * sizeof(float);

// The op as the GPU runs it. `order`: 0 wave 0 first, 1 wave 1 first, 2 both rung together at the end.
Held two_wave_op(Cluster3& c, int r, int M, uint64_t seed, int order, int gap_us) {
    GpuDirectRingControl* ctrl = c.ctrl(r);
    uint64_t seq = 0;
    GpuDirectRingSlot* slot = w2::host_begin(ctrl, M, kFlags, &seq);
    CHECK(slot != nullptr, "begin rank %d fault %u", r, ctrl->fault);
    const int first = order == 1 ? 1 : 0;
    fill_wave(slot->tx_buf, seed, r, M, first);
    if (order != 2) w2::host_ring_wave(*slot, first, seq);
    nap(gap_us);
    fill_wave(slot->tx_buf, seed, r, M, 1 - first);
    if (order == 2) w2::host_ring_wave(*slot, first, seq);
    w2::host_ring_wave(*slot, 1 - first, seq);
    CHECK(ring_host_wait_slot(ctrl, seq), "wait rank %d M %d fault %u", r, M, ctrl->fault);
    return Held(ctrl, seq);
}

void test_switch() {
    CHECK(!w2::parse(nullptr) && !w2::parse("") && !w2::parse("0") && !w2::parse("on") && !w2::parse("11") && w2::parse("1"), "parser");
    CHECK(w2::recognised(nullptr) && w2::recognised("") && w2::recognised("0") && w2::recognised("1") && !w2::recognised("yes") &&
              !w2::recognised("2"), "recognised");
    for (int world : {1, 2, 4, 8}) CHECK(!w2::applies(world), "world %d", world);
    CHECK(w2::applies(3), "world 3");
    ::unsetenv(w2::kEnv);
    CHECK(!w2::enabled(3) && !w2::enabled(4), "off by default");
    ::setenv(w2::kEnv, "1", 1);
    CHECK(w2::enabled(3) && !w2::enabled(4), "three ranks only");
    ::unsetenv(w2::kEnv);
    CHECK(!w2::rows_ok(16) && w2::rows_ok(17) && w2::rows_ok(64) && !w2::rows_ok(65), "row window");
    // Every row count of the window has the lock-free tiles, the only ones with this sink.
    for (int M = w2::kMinM; M <= w2::kMaxM; ++M) CHECK(ds41::moe_w2::lpt_mode_768(M, 4, false) == 0, "LPT mode at %d rows", M);
    // Off adds nothing to the startup digest.
    CHECK(w2::startup_tag(false) == 0u && w2::startup_tag(true) != 0u, "startup tag");
    // The op exists for three ranks only and completes by peer flag there.
    const auto op = GpuDirectRingOp::MESH3_2WAVE_F32_1HOP;
    CHECK(static_cast<uint32_t>(op) == 15u && ring_op_needs_three_ranks(op) && !ring_op_needs_four_ranks(op) && ring_op_root(op) == -1, "op");
    CHECK(ring3_op_uses_direct_peer_flags(op, 64 * kH, kSlot), "peer flags");
    GpuDirectRingControl four{};
    four.direct_mr_enabled = 1u;
    four.world_size = 4u;
    GpuDirectRingSlot s{};
    s.op = op;
    s.elem_count = 17 * kH;
    s.rx_capacity_bytes = kSlot;
    CHECK(!ring_slot_uses_direct_peer_flags(&four, &s) && ring_host_payload_bytes(s, 0, 3) == 17 * kH * 4, "four ranks have no such op");
    std::printf("[PASS] test_switch\n");
}

void test_layout() {
    for (int M : {1, 2, 17, 22, 25, 26, 33, 63, 64}) {
        std::vector<uint8_t> seen(size_t(M) * kH);
        const w2::Wave a = w2::wave(size_t(M), 0), b = w2::wave(size_t(M), 1);
        CHECK(a.off == 0 && b.off == a.bytes && a.bytes + b.bytes == w2::total_bytes(size_t(M)) && a.bytes == 3 * b.bytes, "waves of %d rows", M);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < w2::kHidden; ++c) {
                const size_t i = w2::index(M, m, c);
                CHECK(i < seen.size() && !seen[i], "M %d row %d column %d", M, m, c);
                seen[i] = 1;
                // The fused epilogue reads this order (wormhole_wave_major_f32_off, the one of the four-wave op).
                CHECK(i == ds41::wormhole::wormhole_tx_index_low_m(M, m, c), "epilogue order");
                CHECK((i * 4 < a.bytes) == (c < w2::kW0Cols), "wave of column %d", c);
                if (c % 4 == 0) CHECK(i % 4 == 0 && w2::index(M, m, c + 3) == i + 3, "float4 at column %d", c);
            }
        }
        // ds41_tp3_moe_2wave.cuh walks the operands in memory order and computes the output position.
        for (int i = 0; i < M * w2::kHidden / 4; ++i) {
            const int row = i / 320, band = row / M;
            const int dst = (row - band * M) * 1280 + band * 320 + (i - row * 320);
            CHECK(w2::index(M, dst / 1280, dst % 1280 * 4) == size_t(i) * 4, "reduce kernel, M %d i %d", M, i);
        }
    }
    std::printf("[PASS] test_layout\n");
}

// The task order and the arrival counts of the W2 kernels, on threads: every (row, 64 columns) takes six
// arrivals, the sixth writes the sum and counts it for its wave, the last count of a wave rings.
void test_w2_tiles_ring_each_wave_once() {
    constexpr int kTiles = w2::kHidden / 64, kTile0 = w2::kW0Cols / 64, kArrivals = ds41::kTopK;
    for (int M : {17, 22, 40, 64}) {
        // Experts with the rows they serve, six per row as the router gives.
        const int n_act = std::min(M * kArrivals, 90);
        std::vector<std::vector<int>> rows_of(static_cast<size_t>(n_act));
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kArrivals; ++k) rows_of[(mix(uint64_t(M), 0, size_t(m)) + uint64_t(k) * 7u) % uint64_t(n_act)].push_back(m);
        std::vector<std::atomic<int>> arrive(size_t(M) * kTiles), written(size_t(M) * kTiles);
        std::array<std::atomic<uint32_t>, 2> done{};
        std::array<std::atomic<int>, 2> rung{};
        std::atomic<int> next{0}, early{0};
        const auto worker = [&] {
            for (;;) {
                const int task = next++;
                if (task >= n_act * kTiles) return;
                const lpt::LptW2Task t = lpt::lpt_w2_task(task, n_act, kTiles, kTile0);
                CHECK((t.nt < kTile0) == (t.wave == 0) && (task < n_act * kTile0) == (t.wave == 0), "wave 0 is not first");
                CHECK(t.wave_tiles == (t.wave == 0 ? kTile0 : kTiles - kTile0), "tiles of wave %d", t.wave);
                for (int m : rows_of[size_t(t.expert_index)]) {
                    const size_t at = size_t(m) * kTiles + size_t(t.nt);
                    if (arrive[at]++ + 1 != kArrivals) continue;
                    ++written[at];
                    if (done[size_t(t.wave)]++ + 1u != uint32_t(M * t.wave_tiles)) continue;
                    ++rung[size_t(t.wave)];
                    for (int r = 0; r < M; ++r) // everything the proxy is about to send is there
                        for (int nt = t.wave == 0 ? 0 : kTile0; nt < (t.wave == 0 ? kTile0 : kTiles); ++nt)
                            early += written[size_t(r) * kTiles + size_t(nt)] != 1;
                }
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < 6; ++i) pool.emplace_back(worker);
        for (auto& t : pool) t.join();
        CHECK(rung[0] == 1 && rung[1] == 1 && early == 0, "M %d: rung %d %d, %d tiles missing", M, rung[0].load(), rung[1].load(), early.load());
    }
    std::printf("[PASS] test_w2_tiles_ring_each_wave_once\n");
}

// The sum itself, on every hard triple. The other orders have to differ somewhere, or this proves nothing.
void test_canonical_sum() {
    const auto& t = hard_triples();
    const int M = 1;
    std::vector<float> op[3], out(kH);
    for (int r = 0; r < 3; ++r) {
        op[r].assign(kH, 0.0f);
        for (int c = 0; c < w2::kHidden; ++c) op[r][w2::index(M, 0, c)] = t[size_t(c) % t.size()].r[r];
    }
    size_t other[3]{}, plus_zero = 0;
    for (int self = 0; self < 3; ++self) {
        GpuDirectRingSlot slot{};
        for (int k = 0; k < 2; ++k) slot.rx_buf[k] = reinterpret_cast<uint8_t*>(op[ring_peer_rank(self, k, 3)].data());
        w2::host_reduce(slot, self, op[self].data(), M, out.data());
        for (size_t c = 0; c < kH; ++c) {
            const float* r = t[c % t.size()].r;
            const float ref = canonical(r);
            CHECK(bits(out[c]) == bits(ref) || (std::isnan(out[c]) && std::isnan(ref)), "rank %d triple %zu: %08x, not %08x", self, c % t.size(), bits(out[c]), bits(ref));
            if (self != 0 || c >= t.size()) continue;
            const float p[3][3] = {{r[0], r[2], r[1]}, {r[1], r[2], r[0]}, {r[2], r[0], r[1]}};
            other[0] += bits(canonical(p[0])) != bits(ref);
            other[1] += bits(canonical(p[1])) != bits(ref);
            volatile float inner = r[1] + r[2];
            other[2] += bits(r[0] + inner) != bits(ref);
            volatile float z = ref;
            plus_zero += bits(z + 0.0f) != bits(ref); // what a fourth operand of +0 would do
        }
    }
    CHECK(other[0] > 5 && other[1] > 5 && other[2] > 5 && plus_zero > 0, "the triples do not tell the orders apart");
    // Signed zeros and denormals by hand.
    const float nz[3] = {-0.0f, -0.0f, -0.0f}, den[3] = {from_bits(3u), from_bits(0x80000001u), from_bits(0x80000001u)};
    CHECK(bits(canonical(nz)) == 0x80000000u && bits(canonical(den)) == 1u, "signed zero or denormal");
    std::printf("[PASS] test_canonical_sum (%zu triples; other orders change %zu, %zu and %zu of them)\n", t.size(), other[0], other[1], other[2]);
}

// All rows of the window that matter for a rail or path choice, every order of the two waves on every rank, across
// the wrap of the sequence. The one-hop and the two-round all-reduce of the same operands give the same bits.
void test_all_rows_and_orders() {
    for (uint64_t start : {uint64_t{0}, kWrap}) {
        Cluster3 c(true, kSlot, kSlot, kSlot, start);
        uint64_t seed = 100;
        for (int M : {1, 17, 18, 22, 25, 26, 32, 33, 48, 63, 64}) {
            for (int turn = 0; turn < 3; ++turn, ++seed) {
                on_ranks([&](int r) {
                    const Held h = two_wave_op(c, r, M, seed, (turn + r) % 3, int(mix(seed, r, 0) % 200));
                    const size_t bad = wrong_values(h.slot, r, M, seed);
                    CHECK(bad == 0, "rank %d M %d: %zu wrong values", r, M, bad);
                });
            }
            on_ranks([&](int r) {
                GpuDirectRingControl* ctrl = c.ctrl(r);
                const size_t n = size_t(M) * kH;
                std::vector<float> two(n), one(n);
                std::vector<uint16_t> rs(n);
                {
                    const Held h = two_wave_op(c, r, M, seed, r % 2, 0);
                    w2::host_reduce(h.slot, r, reinterpret_cast<const float*>(h.slot.tx_buf), M, two.data());
                }
                for (GpuDirectRingOp op : {GpuDirectRingOp::ALLREDUCE_F32_1HOP, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND}) {
                    CHECK(ring_host_wait_send_credit(ctrl, ctrl->gpu_seq_counter + 1), "credit");
                    float* tx = reinterpret_cast<float*>(c.next_slot(r).tx_buf);
                    for (size_t i = 0; i < n; ++i) tx[i] = operand(seed, r, i);
                    uint64_t seq = 0;
                    CHECK(ring_host_try_submit_slot(ctrl, op, n, 4, kFlags, &seq) && ring_host_wait_slot(ctrl, seq), "one-wave op");
                    const Held h(ctrl, seq);
                    if (op == GpuDirectRingOp::ALLREDUCE_F32_1HOP) ring_host_reduce4_f32(h.slot, r, one.data(), nullptr, n);
                    else ring_host_unpack_bf16ag(h.slot, r, nullptr, rs.data(), n);
                }
                for (size_t i = 0; i < n; ++i) {
                    CHECK(bits(two[i]) == bits(one[i]), "rank %d M %d value %zu differs from the one-hop all-reduce", r, M, i);
                    CHECK(float_to_bf16_rn(two[i]) == rs[i], "rank %d M %d value %zu differs from the two-round all-reduce", r, M, i);
                }
            });
            ++seed;
        }
        for (int r = 0; r < 3; ++r) {
            CHECK(c.ctrl(r)->fault == 0u && c.proxy[r].stats().fault_count == 0u, "fault on rank %d", r);
            CHECK(c.proxy[r].stats().wormhole_waves_dispatched == 2u * 4u * 11u, "waves of rank %d", r);
        }
        CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write outside a granted slot");
    }
    std::printf("[PASS] test_all_rows_and_orders (17 to 64 rows, both starts)\n");
}

// The point of the switch: wave 0 is complete at both peers while the sender still computes wave 1.
void test_wave0_travels_while_wave1_computes() {
    const int M = 22;
    Cluster3 c(true, kSlot, kSlot, kSlot);
    std::array<GpuDirectRingSlot*, 3> slot{};
    uint64_t seq = 0;
    for (int r = 0; r < 3; ++r) {
        slot[size_t(r)] = w2::host_begin(c.ctrl(r), M, kFlags, &seq);
        std::memset(slot[size_t(r)]->rx_buf[0], 0xAB, w2::total_bytes(size_t(M)));
        std::memset(slot[size_t(r)]->rx_buf[1], 0xAB, w2::total_bytes(size_t(M)));
    }
    nap(5000);
    CHECK(c.direct_fabric.payload_bytes == 0u, "sent before a wave was rung");
    for (int r = 0; r < 3; ++r) {
        fill_wave(slot[size_t(r)]->tx_buf, 1, r, M, 0);
        w2::host_ring_wave(*slot[size_t(r)], 0, seq);
    }
    const auto landed = [&](int r, bool all) {
        for (int k = 0; k < 2; ++k) {
            const RingPeerRxFlag* f = all ? slot[size_t(r)]->peer_rx_flag[k] : slot[size_t(r)]->peer_wave_rx_flag[k][0];
            if (!reached(f[0].seq, seq) || !reached(f[1].seq, seq)) return false; // 1.25 MB / 64 * 22: two rails
        }
        return true;
    };
    for (int r = 0; r < 3; ++r) {
        CHECK(eventually([&] { return landed(r, false); }), "wave 0 did not reach rank %d", r);
        for (int k = 0; k < 2; ++k) {
            const auto* rx = reinterpret_cast<const float*>(slot[size_t(r)]->rx_buf[k]);
            const int from = ring_peer_rank(r, k, 3);
            for (int m = 0; m < M; ++m) {
                for (int col = 0; col < w2::kHidden; ++col) {
                    const uint32_t got = bits(rx[w2::index(M, m, col)]);
                    CHECK(got == (col < w2::kW0Cols ? bits(operand(1, from, size_t(m) * kH + size_t(col))) : 0xABABABABu), "rank %d from %d row %d column %d", r, from, m, col);
                }
            }
        }
    }
    nap(5000);
    for (int r = 0; r < 3; ++r) CHECK(!landed(r, true) && !reached(slot[size_t(r)]->peer_rx_flag[0][0].seq, seq), "the GPU of rank %d would go on without wave 1", r);
    CHECK(c.direct_fabric.payload_bytes == 6u * w2::wave(size_t(M), 0).bytes, "volume of wave 0");
    for (int r = 0; r < 3; ++r) {
        fill_wave(slot[size_t(r)]->tx_buf, 1, r, M, 1);
        w2::host_ring_wave(*slot[size_t(r)], 1, seq);
    }
    for (int r = 0; r < 3; ++r) CHECK(ring_host_wait_slot(c.ctrl(r), seq) && wrong_values(*slot[size_t(r)], r, M, 1) == 0, "rank %d", r);
    CHECK(c.direct_fabric.payload_bytes == 6u * w2::total_bytes(size_t(M)), "volume");
    std::printf("[PASS] test_wave0_travels_while_wave1_computes\n");
}

// Wave 1 rung first stays on the sender until wave 0 is there. Its flag would release the peers' GPUs.
void test_wave1_waits_for_wave0() {
    const int M = 17;
    Cluster3 c(true, kSlot, kSlot, kSlot);
    std::array<GpuDirectRingSlot*, 3> slot{};
    uint64_t seq = 0;
    for (int r = 0; r < 3; ++r) {
        slot[size_t(r)] = w2::host_begin(c.ctrl(r), M, kFlags, &seq);
        fill_wave(slot[size_t(r)]->tx_buf, 5, r, M, 1);
        w2::host_ring_wave(*slot[size_t(r)], 1, seq);
    }
    for (int r = 0; r < 3; ++r) CHECK(eventually([&] { return c.proxy[r].stats().wormhole_ooo_waves == 1u; }), "rank %d did not see wave 1", r);
    nap(5000);
    CHECK(c.direct_fabric.payload_bytes == 0u, "wave 1 went ahead");
    for (int r = 0; r < 3; ++r) {
        CHECK(c.direct_fabric.posts[size_t(r)] == 2, "rank %d posted more than its two grants", r);
        for (int k = 0; k < 2; ++k) CHECK(!reached(slot[size_t(r)]->peer_rx_flag[k][0].seq, seq), "rank %d got wave 1 alone", r);
    }
    for (int r = 0; r < 3; ++r) {
        fill_wave(slot[size_t(r)]->tx_buf, 5, r, M, 0);
        w2::host_ring_wave(*slot[size_t(r)], 0, seq);
    }
    for (int r = 0; r < 3; ++r) {
        CHECK(ring_host_wait_slot(c.ctrl(r), seq) && wrong_values(*slot[size_t(r)], r, M, 5) == 0, "rank %d", r);
        CHECK(c.proxy[r].stats().wormhole_ooo_waves == 1u, "counted more than once");
    }
    std::printf("[PASS] test_wave1_waits_for_wave0\n");
}

// Rank 2 enters late. The other two finish with each other, and nothing lands in the slot it still reads.
void test_late_rank_holds_up_nobody() {
    const int M = 26;
    Cluster3 c(true, kSlot, kSlot, kSlot);
    for (uint64_t s = 1; s <= 3; ++s) on_ranks([&](int r) { // fill the three slots; rank 2 does not release the first
        uint64_t seq = 0;
        GpuDirectRingSlot* slot = w2::host_begin(c.ctrl(r), M, kFlags, &seq);
        for (int w = 0; w < 2; ++w) { fill_wave(slot->tx_buf, s, r, M, w); w2::host_ring_wave(*slot, w, seq); }
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "rank %d", r);
        if (r != 2 || s != 1) ring_host_release_slot(c.ctrl(r), seq);
    });
    std::array<GpuDirectRingSlot*, 3> slot{};
    uint64_t seq = 0;
    for (int r = 0; r < 2; ++r) {
        slot[size_t(r)] = w2::host_begin(c.ctrl(r), M, kFlags, &seq);
        for (int w = 0; w < 2; ++w) { fill_wave(slot[size_t(r)]->tx_buf, 4, r, M, w); w2::host_ring_wave(*slot[size_t(r)], w, seq); }
    }
    for (int r = 0; r < 2; ++r) {
        const int k = ring_peer_index(r, 1 - r, 3);
        CHECK(eventually([&] { return reached(slot[size_t(r)]->peer_rx_flag[k][0].seq, seq) && reached(slot[size_t(r)]->peer_rx_flag[k][1].seq, seq); }),
              "rank %d waits for rank 2 to hear from rank %d", r, 1 - r);
    }
    nap(5000);
    const GpuDirectRingSlot& held = c.ctrl(2)->slots[0];
    CHECK(wrong_values(held, 2, M, 1) == 0 && !reached(held.peer_wave_rx_flag[0][0][0].seq, seq) && !reached(held.peer_wave_rx_flag[1][0][0].seq, seq),
          "a wave landed in a slot that rank 2 still reads");
    ring_host_release_slot(c.ctrl(2), 1);
    slot[2] = w2::host_begin(c.ctrl(2), M, kFlags, &seq);
    for (int w = 0; w < 2; ++w) { fill_wave(slot[2]->tx_buf, 4, 2, M, w); w2::host_ring_wave(*slot[2], w, seq); }
    for (int r = 0; r < 3; ++r) CHECK(ring_host_wait_slot(c.ctrl(r), seq) && wrong_values(*slot[size_t(r)], r, M, 4) == 0, "rank %d", r);
    CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write over an unread payload");
    std::printf("[PASS] test_late_rank_holds_up_nobody\n");
}

// Decode layers as the GPU runs them: QKV gather, attention all-reduce, two-wave MoE all-reduce. Each op is
// submitted once the one before has been read, only the wait for op s + 1 releases op s, the queue pairs deliver
// in random order, completions arrive late, and the sequence wraps.
void test_layers_on_a_jittery_wire() {
    constexpr int kLayers = 40;
    for (int delay_us : {0, 400}) {
        Cluster3 c(true, kSlot, kSlot, kSlot, kWrap - 30);
        c.direct_fabric.cqe_delay_us = delay_us;
        c.direct_fabric.start_async(uint64_t(delay_us) + 3);
        on_ranks([&](int r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            const auto wait = [&](uint64_t seq) {
                ring_host_release_slot(ctrl, seq - 1);
                CHECK(ring_host_wait_slot(ctrl, seq), "rank %d fault %u", r, ctrl->fault);
            };
            for (int layer = 0; layer < kLayers; ++layer) {
                const int M = w2::kMinM + int(mix(9, 0, size_t(layer)) % 24);
                const uint64_t seed = 1000 + uint64_t(layer);
                for (GpuDirectRingOp op : {GpuDirectRingOp::ALLGATHER_BF16_1HOP, GpuDirectRingOp::ALLREDUCE_F32_1HOP}) {
                    const bool ag = op == GpuDirectRingOp::ALLGATHER_BF16_1HOP;
                    const size_t n = ag ? size_t(M) * 448 : size_t(M) * kH;
                    CHECK(ring_host_wait_send_credit(ctrl, ctrl->gpu_seq_counter + 1), "credit rank %d fault %u", r, ctrl->fault);
                    GpuDirectRingSlot& s = c.next_slot(r);
                    for (size_t i = 0; i < n; ++i) {
                        if (ag) reinterpret_cast<uint16_t*>(s.tx_buf)[i] = uint16_t(mix(seed, r, i));
                        else reinterpret_cast<float*>(s.tx_buf)[i] = operand(seed + 77, r, i);
                    }
                    uint64_t seq = 0;
                    CHECK(ring_host_try_submit_slot(ctrl, op, n, ag ? 2 : 4, kFlags, &seq), "submit");
                    wait(seq);
                    size_t bad = 0;
                    if (ag) {
                        for (int k = 0; k < 2; ++k)
                            for (size_t i = 0; i < n; ++i) bad += reinterpret_cast<const uint16_t*>(s.rx_buf[k])[i] != uint16_t(mix(seed, ring_peer_rank(r, k, 3), i));
                    } else {
                        std::vector<float> out(n);
                        ring_host_reduce4_f32(s, r, out.data(), nullptr, n);
                        for (size_t i = 0; i < n; ++i) bad += bits(out[i]) != bits(want(seed + 77, i));
                    }
                    CHECK(bad == 0, "rank %d layer %d: %zu wrong values", r, layer, bad);
                }
                uint64_t seq = 0;
                GpuDirectRingSlot* s = w2::host_begin(ctrl, M, kFlags, &seq);
                CHECK(s != nullptr, "begin rank %d fault %u", r, ctrl->fault);
                const int first = int(mix(seed, r, 5) % 8 == 0); // now and then wave 1 is complete first
                for (int w : {first, 1 - first}) {
                    fill_wave(s->tx_buf, seed, r, M, w);
                    w2::host_ring_wave(*s, w, seq);
                    nap(int(mix(seed, r, size_t(w)) % 120));
                }
                wait(seq);
                const size_t bad = wrong_values(*s, r, M, seed);
                CHECK(bad == 0, "rank %d layer %d M %d: %zu wrong values", r, layer, M, bad);
            }
        });
        CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write over an unread payload");
        for (int r = 0; r < 3; ++r) CHECK(c.ctrl(r)->fault == 0u && c.proxy[r].wait_direct_sends_drained(2000u), "rank %d", r);
    }
    std::printf("[PASS] test_layers_on_a_jittery_wire (2 x %d layers of three ops)\n", kLayers);
}

// Descriptors that W1/W3 cannot have written. Nothing may reach the wire.
void test_bad_descriptors() {
    struct Bad { const char* what; uint32_t meta; uint64_t elems; uint32_t dtype; uint32_t status; };
    const uint32_t good = ring_wormhole_2wave_pack_meta(17, 3840);
    const Bad bad[] = {
        {"no rows", ring_wormhole_2wave_pack_meta(0, 3840), 0, 4, kRingStatusInvalidBounds},
        {"no meta", 0u, 17 * kH, 4, kRingStatusInvalidBounds},
        {"2560 columns first", ring_wormhole_2wave_pack_meta(17, 2560), 17 * kH, 4, kRingStatusInvalidBounds},
        {"another row count", good, 18 * kH, 4, kRingStatusInvalidBounds},
        {"half a row", good, 17 * kH - 1, 4, kRingStatusInvalidBounds},
        {"BF16", good, 17 * kH, 2, kRingStatusInvalidBounds},
        {"no type", good, 17 * kH, 0, kRingStatusInvalidBounds},
        {"too large", ring_wormhole_2wave_pack_meta(65, 3840), 65 * kH, 4, kRingStatusInvalidBounds},
        {"size overflow", ring_wormhole_2wave_pack_meta(65535, 3840), 65535 * kH, 4, kRingStatusInvalidBounds},
    };
    for (const Bad& b : bad) {
        Cluster3 c(true, kSlot, kSlot, 65536);
        GpuDirectRingSlot& s = c.next_slot(1);
        s.reserved0 = b.meta;
        for (int w = 0; w < 2; ++w) w2::host_ring_wave(s, w, 1);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(1), GpuDirectRingOp::MESH3_2WAVE_F32_1HOP, b.elems, b.dtype, kFlags, &seq), "submit");
        CHECK(!ring_host_wait_slot(c.ctrl(1), seq), "%s was accepted", b.what);
        CHECK((ring_host_load_acquire_u32(&c.ctrl(1)->fault) & b.status) == b.status && c.direct_fabric.posts[1] == 0, "%s: fault %u", b.what, c.ctrl(1)->fault);
    }
    { // The two-sided path has no waves: refused, not run some other way.
        Cluster3 c(false, kSlot, kSlot, 65536);
        uint64_t seq = 0;
        CHECK(w2::host_begin(c.ctrl(0), 17, kFlags, &seq) != nullptr && !ring_host_wait_slot(c.ctrl(0), seq), "ran without Direct-MR");
        CHECK((ring_host_load_acquire_u32(&c.ctrl(0)->fault) & kRingStatusInvalidOp) != 0u, "fault without Direct-MR");
    }
    { // Four ranks refuse the op.
        InProcessDirect4Fabric fabric{1u << 16};
        GpuDirectRingAllocator slab;
        GpuDirectRingSlabConfig sc{};
        sc.world_size = 4;
        sc.slot_tx_bytes = sc.slot_rx_bytes = kSlot;
        sc.slot_aux_bytes = 65536;
        CHECK(slab.allocate_ring_slab(sc), "slab");
        InProcessDirect4Transport wire(fabric, 0);
        GpuDirectRingProxyConfig pc{};
        pc.world_size = 4;
        GpuDirectRingProxy proxy;
        CHECK(proxy.start(slab.control_host(), &wire, pc), "proxy");
        uint64_t seq = 0;
        CHECK(w2::host_begin(slab.control_host(), 17, kFlags, &seq) != nullptr && !ring_host_wait_slot(slab.control_host(), seq), "four ranks ran it");
        CHECK((ring_host_load_acquire_u32(&slab.control_host()->fault) & kRingStatusInvalidOp) != 0u, "fault with four ranks");
        fabric.abort_all();
        proxy.stop();
    }
    std::printf("[PASS] test_bad_descriptors\n");
}

// Whatever breaks, a rank either gets the right sum or an error. It never goes on with half a payload.
void test_faults() {
    const int M = 17;
    const auto run = [&](Cluster3& c, const std::function<bool(int)>& may_fail, const char* what, int nr) {
        std::array<bool, 3> ok{};
        on_ranks([&](int r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            uint64_t seq = 0;
            GpuDirectRingSlot* s = w2::host_begin(ctrl, M, kFlags, &seq);
            if (s == nullptr) return;
            for (int w = 0; w < 2; ++w) { fill_wave(s->tx_buf, 3, r, M, w); w2::host_ring_wave(*s, w, seq); nap(200); }
            ok[size_t(r)] = ring_host_wait_slot(ctrl, seq, 150u);
            if (ok[size_t(r)]) CHECK(wrong_values(*s, r, M, 3) == 0, "%s %d: rank %d goes on with wrong values", what, nr, r);
            else CHECK(ring_host_load_acquire_u32(&ctrl->fault) != 0u, "%s %d: rank %d failed without a fault", what, nr, r);
        });
        for (int r = 0; r < 3; ++r) CHECK(ok[size_t(r)] || may_fail(r), "%s %d: rank %d failed", what, nr, r);
        return ok;
    };
    // Each post of rank 1 fails in turn: two grants, then two waves of two rails to two peers.
    for (int at = 0; at < 10; ++at) {
        Cluster3 c(true, kSlot, kSlot, 65536);
        c.direct_fabric.fail_at = at;
        c.direct_fabric.fail_rank = 1;
        run(c, [](int) { return true; }, "failed post", at);
        CHECK(eventually([&] { return ring_host_load_acquire_u32(&c.ctrl(1)->fault) != 0u; }), "post %d failed silently", at);
        CHECK(!reached(c.ctrl(1)->slots[0].send_done_seq, 1), "post %d failed, send buffer released", at);
        uint64_t seq = 0;
        CHECK(w2::host_begin(c.ctrl(1), M, kFlags, &seq) == nullptr, "a faulted ring takes another op");
    }
    { // The tenth post is the last one.
        Cluster3 c(true, kSlot, kSlot, 65536);
        c.direct_fabric.fail_at = 10;
        c.direct_fabric.fail_rank = 1;
        run(c, [](int) { return false; }, "no failed post", 10);
        CHECK(eventually([&] { return c.direct_fabric.posts[1] == 10; }), "posts per op: %d", c.direct_fabric.posts[1].load());
    }
    { // A completion with an error.
        Cluster3 c(true, kSlot, kSlot, 65536);
        c.direct_fabric.cq_error_rank = 2;
        run(c, [](int) { return true; }, "bad completion", 0);
        CHECK(eventually([&] { return ring_host_load_acquire_u32(&c.ctrl(2)->fault) != 0u; }), "bad completion ignored");
    }
    // One write from rank 0 to rank 1 is lost: each wave and rail. Only rank 1 notices, by its timeout. A lost half
    // of wave 0 is not seen from the flag of wave 1; a reliable queue pair cannot lose it and then go on, so the
    // queue pair stops there.
    for (int lost = 0; lost < 4; ++lost) {
        Cluster3 c(true, kSlot, kSlot, 65536);
        const int wave = lost / 2;
        const uint32_t rail = uint32_t(lost % 2);
        const size_t base = size_t(c.ctrl(0)->slots[0].tx_buf - reinterpret_cast<const uint8_t*>(c.ctrl(0)));
        std::atomic<bool> dead{false};
        c.direct_fabric.lose = [&, wave, rail, base](const DirectFabric::Write& w) {
            if (w.src != 0 || w.dst != 1 || w.rail != rail || w.n == 0) return false;
            if ((w.loff - base >= w2::wave(size_t(M), 1).off) == (wave == 1)) dead = true;
            return dead.load();
        };
        const auto ok = run(c, [](int r) { return r == 1; }, "lost write", lost);
        CHECK(!ok[1], "rank 1 did not miss write %d", lost);
        CHECK(!reached(c.ctrl(0)->slots[0].send_done_seq, 1), "a write without a completion released the send buffer");
    }
    std::printf("[PASS] test_faults\n");
}

// The proxy sits in the op while W2 computes. A fault raised by the GPU or a shutdown gets it out at once.
void test_leaves_an_unfinished_op() {
    for (const bool gpu_fault : {true, false}) {
        Cluster3 c(true, kSlot, kSlot, 65536);
        uint64_t seq = 0;
        for (int r = 0; r < 3; ++r) {
            GpuDirectRingSlot* s = w2::host_begin(c.ctrl(r), 17, kFlags, &seq);
            fill_wave(s->tx_buf, 1, r, 17, 0);
            w2::host_ring_wave(*s, 0, seq); // wave 1 never comes
        }
        nap(2000);
        const auto t0 = std::chrono::steady_clock::now();
        if (gpu_fault) {
            for (int r = 0; r < 3; ++r) ring_host_or_release_u32(&c.ctrl(r)->fault, kRingStatusTimeout);
            for (int r = 0; r < 3; ++r) CHECK(eventually([&] { return c.proxy[r].stats().ops_completed == 1u; }, 500), "rank %d is stuck", r);
        } else {
            for (auto& p : c.proxy) p.stop();
        }
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2), "leaving took too long");
        for (int r = 0; r < 3; ++r) CHECK(!reached(c.ctrl(r)->slots[0].peer_rx_flag[0][0].seq, seq) && !reached(c.ctrl(r)->slots[0].send_done_seq, seq), "rank %d finished", r);
    }
    std::printf("[PASS] test_leaves_an_unfinished_op\n");
}

} // namespace

int main() {
    test_switch();
    test_layout();
    test_w2_tiles_ring_each_wave_once();
    test_canonical_sum();
    test_all_rows_and_orders();
    test_wave0_travels_while_wave1_computes();
    test_wave1_waits_for_wave0();
    test_late_rank_holds_up_nobody();
    test_layers_on_a_jittery_wire();
    test_bad_descriptors();
    test_faults();
    test_leaves_an_unfinished_op();
    std::printf("[ALL PASS] test_tp3_moe_2wave_host\n");
    return 0;
}
