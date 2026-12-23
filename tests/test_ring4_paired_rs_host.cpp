// DS41_RING4_PAIRED_RS: the prefill FP32 reduce-scatter of a switchless ring of four without the opposite rank.
//
// Four real proxies run over a mock Direct-MR fabric that delivers every queue pair in order, but late
// and in random order across queue pairs, and reads the payload at delivery time as a NIC does. The GPU
// side is played by the host mirrors in ds41_ring4_paired_rs.hpp. Checked are
//   - the bits, against RN(RN(r0 + r1) + RN(r2 + r3)) and the unpaired schedule, for all 24^4
//     combinations of special values and for random cancelling operands, at every rank;
//   - that those vectors tell the canonical tree from other trees and from an early BF16 rounding;
//   - the wire: nothing for rank ^ 2, three quarters per rank, the part, segment and flag of each post;
//   - the two launch orders of the prefill, 40 bands each, with rank skew and other ops around them, and
//     that the pair sums cannot move into the wait;
//   - faults: every post failing once, a fault, a stop and a missing pair sum while the proxy waits.

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_ring4_paired_rs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::comm;
using Clock = std::chrono::steady_clock;

namespace {

#define CHECK(cond)                                                                                      \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            std::fprintf(stderr, "FAIL test_ring4_paired_rs_host:%d: %s\n", __LINE__, #cond);            \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

constexpr GpuDirectRingOp kRs = GpuDirectRingOp::PREFILL_RS_F32_TO_BF16;
constexpr size_t kGate = 32768; // pairwise_min_bytes of the test rings

void sleep_us(int us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
// Host compilers may swap the operands of `+`, which decides the payload of a NaN but nothing else.
// __fadd_rn has a single NaN.
bool same_f32(float a, float b) { return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b); }
bool bf16_nan(uint16_t v) { return (v & 0x7f80u) == 0x7f80u && (v & 0x7fu) != 0u; }
bool same_bf16(uint16_t a, uint16_t b) { return a == b || (bf16_nan(a) && bf16_nan(b)); }

float canonical(float r0, float r1, float r2, float r3) {
    const float p01 = r0 + r1;
    const float p23 = r2 + r3;
    return p01 + p23;
}

// ------------------------------------------------------------------------------------------------
// Mock fabric
// ------------------------------------------------------------------------------------------------
struct Post {
    int      peer;
    uint32_t rail;
    size_t   local, remote, bytes, flag;
    uint64_t value, wr_id;
};

struct Fabric {
    std::array<GpuDirectRingControl*, 4> ctrl{};
    std::mutex mtx;
    std::deque<Post> qp[4][4][2];               // in flight, [from][to][rail]
    std::vector<uint64_t> cq[4][4][2];
    std::vector<Post> log[4];
    int fail_at[4]{-1, -1, -1, -1};             // this post of the rank fails
    int max_delay_us = 0;
    std::atomic<bool> quit{false};
    std::thread nic;

    void start() {
        nic = std::thread([this] {
            std::mt19937 rng(7);
            while (!quit.load(std::memory_order_acquire)) {
                Post p{};
                int from = -1;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    int busy[32], n = 0;
                    for (int i = 0; i < 32; ++i) {
                        if (!qp[i >> 3][(i >> 1) & 3][i & 1].empty()) busy[n++] = i;
                    }
                    if (n > 0) {
                        const int i = busy[rng() % static_cast<unsigned>(n)];
                        from = i >> 3;
                        p = qp[from][(i >> 1) & 3][i & 1].front(); // popped after delivery, so the order holds
                    }
                }
                if (from < 0) {
                    std::this_thread::yield();
                    continue;
                }
                if (max_delay_us > 0 && rng() % 4u == 0u) sleep_us(static_cast<int>(rng() % static_cast<unsigned>(max_delay_us)));
                const auto* src = reinterpret_cast<const uint8_t*>(ctrl[static_cast<size_t>(from)]);
                auto* dst = reinterpret_cast<uint8_t*>(ctrl[static_cast<size_t>(p.peer)]);
                if (p.bytes) std::memcpy(dst + p.remote, src + p.local, p.bytes);
                ring_host_store_release(reinterpret_cast<uint64_t*>(dst + p.flag), p.value);
                std::lock_guard<std::mutex> lk(mtx);
                qp[from][p.peer][p.rail].pop_front();
                cq[from][p.peer][p.rail].push_back(p.wr_id);
            }
        });
    }
    ~Fabric() {
        quit.store(true, std::memory_order_release);
        if (nic.joinable()) nic.join();
    }
};

class Transport final : public IRingTransport {
public:
    Transport(Fabric& f, int rank, bool ring4, bool direct) : f_(f), rank_(rank), ring4_(ring4), direct_(direct) {}
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return size_t(1) << 30; }
    bool supports_direct_mr() const noexcept override { return direct_; }
    bool is_ring4() const noexcept override { return ring4_; }
    bool exchange_round(const RingPeerTransfer*, size_t) override { return false; }
    bool post_direct_write_with_flag(int peer, uint32_t rail, size_t lo, size_t ro, size_t n, size_t fo, uint64_t v,
                                     uint64_t id) override {
        std::lock_guard<std::mutex> lk(f_.mtx);
        auto& log = f_.log[rank_];
        if (f_.fail_at[rank_] == static_cast<int>(log.size())) return false;
        const Post p{peer, rail, lo, ro, n, fo, v, id};
        log.push_back(p);
        f_.qp[rank_][peer][rail].push_back(p);
        return true;
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int max) override {
        std::lock_guard<std::mutex> lk(f_.mtx);
        auto& q = f_.cq[rank_][peer][rail];
        const int n = std::min<int>(max, static_cast<int>(q.size()));
        std::copy_n(q.begin(), n, out);
        q.erase(q.begin(), q.begin() + n);
        return n;
    }

private:
    Fabric& f_;
    int rank_;
    bool ring4_, direct_;
};

struct Options {
    size_t   q_cap       = 16384;  // largest quarter in elements
    bool     ring4       = true;
    bool     direct      = true;
    bool     rsbal       = true;
    size_t   rsbal_min   = 8192;
    int      delay_us    = 0;
    uint64_t initial_seq = 0;
};

struct Cluster {
    std::array<std::unique_ptr<GpuDirectRingAllocator>, 4> slab;
    std::array<std::unique_ptr<Transport>, 4> transport;
    std::unique_ptr<Fabric> fabric = std::make_unique<Fabric>();
    std::array<std::unique_ptr<GpuDirectRingProxy>, 4> proxy; // destroyed first

    explicit Cluster(const Options& o) {
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.world_size = 4;
            c.slot_tx_bytes = 3 * o.q_cap * sizeof(float);
            c.slot_rx_bytes = o.q_cap * sizeof(float);
            c.slot_aux_bytes = 65536;
            c.initial_seq = o.initial_seq;
            slab[size_t(r)] = std::make_unique<GpuDirectRingAllocator>();
            CHECK(slab[size_t(r)]->allocate_ring_slab(c));
            fabric->ctrl[size_t(r)] = slab[size_t(r)]->control_host();
        }
        fabric->max_delay_us = o.delay_us;
        fabric->start();
        for (int r = 0; r < 4; ++r) {
            transport[size_t(r)] = std::make_unique<Transport>(*fabric, r, o.ring4, o.direct);
            GpuDirectRingProxyConfig c{};
            c.rank = r;
            c.world_size = 4;
            c.initial_seq = o.initial_seq;
            c.enable_direct_mr = o.direct;
            c.pairwise_min_bytes = kGate;
            c.rsbal_enabled = o.rsbal;
            c.rsbal_min_bytes = o.rsbal_min;
            c.idle_spin_ns = 50000000ull;
            proxy[size_t(r)] = std::make_unique<GpuDirectRingProxy>();
            CHECK(proxy[size_t(r)]->start(ctrl(r), transport[size_t(r)].get(), c));
            CHECK(proxy[size_t(r)]->direct_mr_active() == o.direct);
        }
    }
    GpuDirectRingControl* ctrl(int r) const { return fabric->ctrl[size_t(r)]; }
    GpuDirectRingSlot& slot(int r, uint64_t seq) const {
        return ctrl(r)->slots[ring_slot_index(seq, ctrl(r)->initial_seq)];
    }
    std::vector<Post> take_log(int r) {
        std::lock_guard<std::mutex> lk(fabric->mtx);
        return std::move(fabric->log[r]);
    }
    void fault_all(uint32_t st) {
        for (int r = 0; r < 4; ++r) ring_host_or_release_u32(&ctrl(r)->fault, st);
    }
};

template <typename F>
void on_ranks(F&& f) {
    std::thread t[4];
    for (int r = 0; r < 4; ++r) t[r] = std::thread([&f, r] { f(r); });
    for (auto& x : t) x.join();
}

size_t posts_to(const std::vector<Post>& log, int peer) {
    return static_cast<size_t>(std::count_if(log.begin(), log.end(), [&](const Post& p) { return p.peer == peer; }));
}

// ------------------------------------------------------------------------------------------------
// The GPU of one rank. x(d) is this rank's operand for the quarter of rank d.
// ------------------------------------------------------------------------------------------------
using Quarters = std::array<std::vector<float>, 4>;
using Inputs   = std::array<Quarters, 4>; // [rank][quarter]

void stage(Cluster& c, int r, uint64_t seq, const Quarters& x) {
    for (int k = 0; k < 3; ++k) {
        const auto& q = x[size_t(r ^ (k + 1))];
        std::memcpy(c.slot(r, seq).tx_buf + size_t(k) * q.size() * sizeof(float), q.data(), q.size() * sizeof(float));
    }
}
uint64_t next_seq(Cluster& c, int r) { return c.ctrl(r)->gpu_seq_counter + 1; }

uint64_t signal(Cluster& c, int r, size_t q, bool paired, uint32_t flags = kRingFlagDefault) {
    uint64_t seq = 0;
    CHECK(ring_host_try_submit_slot(c.ctrl(r), kRs, q, 4, flags | (paired ? kRingFlagRing4Paired : 0u), &seq));
    return seq;
}

struct Output {
    std::vector<uint16_t> bf16;
    std::vector<float>    f32; // paired only
};

void reduce(Cluster& c, int r, uint64_t seq, const std::vector<float>& own, bool paired, Output& out) {
    out.bf16.resize(own.size());
    if (paired) {
        out.f32.resize(own.size());
        ring4_host_paired_reduce(c.slot(r, seq), r, own.data(), out.bf16.data(), out.f32.data(), own.size());
    } else {
        ring_host_reduce_rs_f32_to_bf16(c.slot(r, seq), r, own.data(), out.bf16.data(), own.size());
    }
}

// One op, start to end.
uint64_t run_op(Cluster& c, int r, const Quarters& x, bool paired, Output& out, uint32_t flags = kRingFlagDefault) {
    const size_t q = x[0].size();
    CHECK(ring_host_wait_send_credit(c.ctrl(r), next_seq(c, r)));
    stage(c, r, next_seq(c, r), x);
    const uint64_t seq = signal(c, r, q, paired, flags);
    if (paired) CHECK(ring4_host_paired_forward(c.ctrl(r), seq));
    CHECK(ring_host_wait_slot(c.ctrl(r), seq));
    reduce(c, r, seq, x[size_t(r)], paired, out);
    return seq;
}

void check_output(const Inputs& x, int d, const Output& out) {
    for (size_t i = 0; i < out.bf16.size(); ++i) {
        const float want = canonical(x[0][size_t(d)][i], x[1][size_t(d)][i], x[2][size_t(d)][i], x[3][size_t(d)][i]);
        CHECK(same_bf16(out.bf16[i], float_to_bf16_rn(want)));
        if (!out.f32.empty()) CHECK(same_f32(out.f32[i], want));
    }
}

void wait_drained(Cluster& c) {
    for (auto& p : c.proxy) CHECK(p->wait_direct_sends_drained());
}

// ------------------------------------------------------------------------------------------------
// Operands
// ------------------------------------------------------------------------------------------------
std::vector<float> special_values() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float sub = std::numeric_limits<float>::denorm_min();
    const float max_sub = std::nextafterf(FLT_MIN, 0.0f);
    return {0.0f, -0.0f, sub, -sub, max_sub, -FLT_MIN, 1.0f, -1.0f,
            std::nextafterf(1.0f, 2.0f), -std::nextafterf(1.0f, 0.0f),
            0x1p-8f, 0x1.000002p-8f, -0x1p-24f, 0x1p-25f,   // around a BF16 and an FP32 tie at 1
            0x1p24f, -0x1p24f, 1e30f, -1e30f, 3.0f, FLT_MAX, -FLT_MAX, inf, -inf, nan};
}

// All n^4 combinations. Every quarter sees all of them, in a different order.
Inputs exhaustive_inputs(const std::vector<float>& v) {
    const size_t n = v.size(), total = n * n * n * n;
    const size_t div[4] = {1, n, n * n, n * n * n};
    Inputs x;
    for (int r = 0; r < 4; ++r) {
        for (int d = 0; d < 4; ++d) {
            auto& q = x[size_t(r)][size_t(d)];
            q.resize(total);
            for (size_t i = 0; i < total; ++i) q[i] = v[(i / div[(r + d) & 3]) % n];
        }
    }
    return x;
}

// Operands that cancel inside a pair, across the pairs or not at all, with exponents from subnormal to huge.
Inputs cancelling_inputs(size_t q, uint32_t seed) {
    std::mt19937 rng(seed);
    const auto value = [&](int lo, int hi) {
        const float m = 1.0f + static_cast<float>(rng() & 0x7fffffu) * 0x1p-23f;
        const int e = lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1));
        return std::ldexp((rng() & 1u) ? m : -m, e);
    };
    const auto near = [&](float f) { // -f, up to four units in the last place away
        for (uint32_t s = rng() % 5u; s > 0u; --s) f = std::nextafterf(f, (rng() & 1u) ? HUGE_VALF : -HUGE_VALF);
        return -f;
    };
    Inputs x;
    for (auto& rank : x) for (auto& quarter : rank) quarter.resize(q);
    for (int d = 0; d < 4; ++d) {
        for (size_t i = 0; i < q; ++i) {
            float a = value(-20, 20), b = value(-20, 20), e = value(-20, 20), f = value(-20, 20);
            switch (rng() % 7u) {
                case 0: b = near(a); break;
                case 1: f = near(e); break;
                case 2: b = near(a); f = near(e); break;
                case 3: e = near(a); f = near(b); break;
                case 4: b = value(-149, 127); e = value(-149, 127); break;
                case 5: a = value(-149, -120); b = near(a); e = value(-149, -120); break;
                default: break;
            }
            const float r[4] = {a, b, e, f};
            for (int s = 0; s < 4; ++s) x[size_t(s)][size_t(d)][i] = r[s];
        }
    }
    return x;
}

// The inputs of one band, small numbers of mixed size.
Inputs band_inputs(size_t q, int band) { return cancelling_inputs(q, 1000u + static_cast<uint32_t>(band)); }

// ------------------------------------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------------------------------------
void test_switch_and_shapes() {
    CHECK(kRing4PairedRsDefault);
    for (const char* on : {static_cast<const char*>(nullptr), "", "1", "true", "on", "yes"}) {
        CHECK(ring4_paired_rs_requested(on));
    }
    for (const char* off : {"0", "false", "off", "no", "2", "junk"}) {
        CHECK(!ring4_paired_rs_requested(off));
    }

    for (uint64_t h : {0ull, 1ull, 0x5034525250525331ull, ~0ull, 0x123456789abcdef0ull}) {
        CHECK(ring4_paired_rs_fold_startup_agreement(h, false) == h);
        CHECK(ring4_paired_rs_fold_startup_agreement(h, true) != h);
    }

    // Strictly above the gate, as the paced schedule, and never below 64 KiB.
    constexpr size_t kGateDefault = kGpuDirectRingPairwiseMinBytes;
    CHECK(!ring4_paired_rs_eligible(kGateDefault / 4, kGateDefault));
    CHECK(ring4_paired_rs_eligible(kGateDefault / 4 + 1, kGateDefault));
    CHECK(!ring4_paired_rs_eligible(kRing4PairedMinBytes / 4 - 1, 0));
    CHECK(ring4_paired_rs_eligible(kRing4PairedMinBytes / 4, 0));
    CHECK(!ring4_paired_rs_eligible(0, 0));
    CHECK(!ring4_paired_rs_eligible(uint64_t(1) << 62, 0)); // the byte count would wrap to 0
    CHECK(!ring4_paired_rs_eligible((uint64_t(1) << 62) + 100000, 0));

    for (uint64_t q : {16384ull, 16385ull, 16447ull, 131073ull, 331776ull, 3145728ull}) {
        const auto a = ring4_paired_segment(q, 0), b = ring4_paired_segment(q, 1);
        CHECK(a.off == 0 && a.len > 0 && a.len % 32 == 0 && b.off == a.len && b.len > 0 && a.len + b.len == q);
        CHECK(b.len - a.len < 128);
    }
    // The flag has a bit of its own.
    CHECK((kRingFlagRing4Paired & (kRingFlagDefault | kRingFlagForceDualRail | kRingFlagOutputBf16 | kRingLocalPdlConsumer)) == 0u);
}

// The formulas alone, at every destination: who adds what in which order.
void test_tree() {
    const auto v = special_values();
    CHECK(v.size() == 24);
    size_t other_tree = 0, left_fold = 0, early_bf16 = 0, sign_of_zero = 0;
    for (float r0 : v) for (float r1 : v) for (float r2 : v) for (float r3 : v) {
        const float r[4] = {r0, r1, r2, r3};
        const float want = canonical(r0, r1, r2, r3);
        for (int d = 0; d < 4; ++d) {
            const float own = ring4_pair_sum(d, r[d], r[d ^ 1]);
            const int t = d ^ 3; // sends the other pair, which it formed with rank d ^ 2
            const float got = ring4_final_sum(d, own, ring4_pair_sum(t, r[t], r[t ^ 1]));
            CHECK(same_f32(got, want));
            CHECK(same_bf16(float_to_bf16_rn(got), float_to_bf16_rn(want)));
        }
        const auto as_bf16 = [](float f) { return bf16_to_float(float_to_bf16_rn(f)); };
        const uint16_t w = float_to_bf16_rn(want);
        other_tree += !same_bf16(w, float_to_bf16_rn((r0 + r3) + (r1 + r2)));
        left_fold  += !same_bf16(w, float_to_bf16_rn(((r0 + r1) + r2) + r3));
        early_bf16 += !same_bf16(w, float_to_bf16_rn(as_bf16(r0 + r1) + as_bf16(r2 + r3)));
        sign_of_zero += want == 0.0f && std::signbit(want);
    }
    // The vectors would catch each of these mistakes.
    CHECK(other_tree > 1000 && left_fold > 1000 && early_bf16 > 1000 && sign_of_zero > 0);
    std::printf("  tree: 24^4 vectors, differ from pairs across %zu, left fold %zu, early BF16 %zu; -0 results %zu\n",
                other_tree, left_fold, early_bf16, sign_of_zero);
}

// The same vectors and random ones through the ring, against the canonical sum and the unpaired schedule.
void test_bits_through_ring() {
    Options o;
    const Inputs special = exhaustive_inputs(special_values());
    o.q_cap = special[0][0].size();
    CHECK(o.q_cap == 331776);
    for (bool rsbal : {true, false}) {
        o.rsbal = rsbal;
        Cluster c(o);
        const Inputs random = cancelling_inputs(200003, 11); // odd, so segments and rails are uneven
        for (const Inputs* x : {&special, &random}) {
            std::array<Output, 4> paired, plain;
            on_ranks([&](int r) {
                run_op(c, r, (*x)[size_t(r)], true, paired[size_t(r)]);
                run_op(c, r, (*x)[size_t(r)], false, plain[size_t(r)]);
            });
            for (int r = 0; r < 4; ++r) {
                check_output(*x, r, paired[size_t(r)]);
                check_output(*x, r, plain[size_t(r)]);
                for (size_t i = 0; i < paired[size_t(r)].bf16.size(); ++i) {
                    CHECK(same_bf16(paired[size_t(r)].bf16[i], plain[size_t(r)].bf16[i]));
                }
            }
        }
        wait_drained(c);
    }
}

// What each rank posts.
void test_wire() {
    const size_t sizes[] = {16384, 16385, 40000, 65537};
    Options o;
    o.q_cap = 65537;
    Cluster c(o);
    for (size_t q : sizes) {
        for (uint32_t flags : {uint32_t(kRingFlagDefault), uint32_t(kRingFlagNone), uint32_t(kRingFlagForceDualRail)}) {
            const Inputs x = band_inputs(q, static_cast<int>(q % 97));
            const size_t nb = q * sizeof(float);
            const bool dual = flags != kRingFlagNone;
            std::array<Output, 4> out;
            uint64_t seq = 0;
            on_ranks([&](int r) {
                const uint64_t s = run_op(c, r, x[size_t(r)], true, out[size_t(r)], flags);
                if (r == 0) seq = s;
            });
            wait_drained(c);
            for (int r = 0; r < 4; ++r) {
                check_output(x, r, out[size_t(r)]);
                const auto log = c.take_log(r);
                CHECK(posts_to(log, r ^ 2) == 0);
                CHECK(posts_to(log, r) == 0);
                CHECK(c.slot(r, seq).last_wire_rounds == 2u);
                CHECK(c.slot(r, seq).status == kRingStatusOk);
                CHECK(c.slot(r, seq).send_done_seq == seq);

                // Two tokens, then parts 1, 1, 0 to the partner and 2, 2 to the cross neighbour.
                const auto* base = reinterpret_cast<const uint8_t*>(c.ctrl(r));
                const auto* sl = &c.slot(r, seq);
                const auto off = [&](const void* p) { return size_t(static_cast<const uint8_t*>(p) - base); };
                CHECK(log.size() == 2u + 5u * (dual ? 2u : 1u));
                CHECK(log[0].peer == (r ^ 1) && log[0].bytes == 0 && log[0].flag == off(&sl->phase_ready_flag[0]));
                CHECK(log[1].peer == (r ^ 3) && log[1].bytes == 0 && log[1].flag == off(&sl->phase_ready_flag[2]));
                const auto s0 = ring4_paired_segment(q, 0), s1 = ring4_paired_segment(q, 1);
                const struct { int peer, k; Ring4PairedSegment s; const RingPeerRxFlag* flag; } want[5] = {
                    {r ^ 1, 1, s0, sl->peer_wave_rx_flag[1][0]}, {r ^ 1, 1, s1, sl->peer_rx_flag[1]},
                    {r ^ 1, 0, {0, q}, sl->peer_rx_flag[0]},
                    {r ^ 3, 2, s0, sl->peer_wave_rx_flag[2][0]}, {r ^ 3, 2, s1, sl->peer_rx_flag[2]}};
                size_t at = 2, total = 0;
                for (const auto& w : want) {
                    const size_t n = w.s.len * 4, half = dual ? n / 2 : n;
                    for (uint32_t rail = 0; rail < (dual ? 2u : 1u); ++rail) {
                        const Post& p = log[at++];
                        const size_t skip = w.s.off * 4 + (rail ? half : 0);
                        CHECK(p.peer == w.peer && p.rail == rail && p.value == seq);
                        CHECK(p.bytes == (rail ? n - half : half));
                        CHECK(p.local == off(sl->tx_buf) + size_t(w.k) * nb + skip);
                        CHECK(p.remote == off(sl->rx_buf[w.k]) + skip);
                        CHECK(p.flag == off(&w.flag[rail]));
                        total += p.bytes;
                    }
                }
                CHECK(total == 3 * nb);
            }
        }
    }

    // The counter is alive: the unpaired schedule of the same op does address rank ^ 2.
    const Inputs x = band_inputs(16384, 5);
    std::array<Output, 4> out;
    on_ranks([&](int r) { run_op(c, r, x[size_t(r)], false, out[size_t(r)]); });
    wait_drained(c);
    for (int r = 0; r < 4; ++r) {
        CHECK(posts_to(c.take_log(r), r ^ 2) > 0);
        check_output(x, r, out[size_t(r)]);
    }
}

// Paired ops between everything else the prefill sends, with ranks that arrive late, across the 64-bit wrap.
void test_mixed_ops_and_skew() {
    Options o;
    o.delay_us = 60;
    o.initial_seq = ~0ull - 20;
    Cluster c(o);
    constexpr int kOps = 60;
    constexpr size_t kQ = 16384, kSmall = 1000;
    std::vector<Inputs> x;
    for (int i = 0; i < kOps; ++i) x.push_back(band_inputs(i % 6 == 3 ? kSmall : kQ, i));
    on_ranks([&](int r) {
        std::mt19937 rng(static_cast<unsigned>(r) * 77u + 1u);
        for (int i = 0; i < kOps; ++i) {
            if (rng() % 3u == 0u) sleep_us(static_cast<int>(rng() % 400u));
            const Quarters& mine = x[size_t(i)][size_t(r)];
            GpuDirectRingControl* ctrl = c.ctrl(r);
            Output out;
            switch (i % 6) {
                case 0: case 1: case 4: { // paired, twice back to back
                    run_op(c, r, mine, true, out);
                    check_output(x[size_t(i)], r, out);
                    break;
                }
                case 2: { // paced all-gather, which has its own ring schedule
                    CHECK(ring_host_wait_send_credit(ctrl, next_seq(c, r)));
                    const size_t bytes = kQ * 4;
                    std::memcpy(c.slot(r, next_seq(c, r)).tx_buf, mine[0].data(), bytes);
                    uint64_t seq = 0;
                    CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, bytes, 1, kRingFlagDefault, &seq));
                    CHECK(ring_host_wait_slot(ctrl, seq));
                    std::vector<uint8_t> all(4 * bytes);
                    ring_host_unpack_allgather_bytes(c.slot(r, seq), r, all.data(), bytes, bytes);
                    for (int s = 0; s < 4; ++s) {
                        CHECK(std::memcmp(all.data() + size_t(s) * bytes, x[size_t(i)][size_t(s)][0].data(), bytes) == 0);
                    }
                    break;
                }
                case 3: { // below the gate: one round, no barrier
                    run_op(c, r, mine, false, out);
                    check_output(x[size_t(i)], r, out);
                    break;
                }
                default: { // unpaired and paced
                    run_op(c, r, mine, false, out);
                    check_output(x[size_t(i)], r, out);
                }
            }
        }
    });
    wait_drained(c);
    for (int r = 0; r < 4; ++r) CHECK(c.ctrl(r)->fault == 0u);
}

constexpr int kBands = 40;
constexpr size_t kBandQ = 16384;

std::vector<Inputs> all_bands() {
    std::vector<Inputs> x;
    for (int b = 0; b < kBands; ++b) x.push_back(band_inputs(kBandQ, b));
    return x;
}

// DS41_W2_DECOUPLED_TX=2: the compute stream signals band b once the reduce of band b - 3 is done, and the
// reduce stream starts with the pair sums. The small op after the last band is the next layer.
void test_decoupled_bands(int delay_us, bool paired) {
    Options o;
    o.delay_us = delay_us;
    o.initial_seq = ~0ull - 15;
    Cluster c(o);
    const auto x = all_bands();
    on_ranks([&](int r) {
        std::atomic<int> signaled{0}, reduced{0}; // bands, counted from 1
        uint64_t band_seq[3]{};
        const auto reach = [&](std::atomic<int>& a, int n) {
            const auto end = Clock::now() + std::chrono::seconds(20);
            while (a.load(std::memory_order_acquire) < n) {
                CHECK(Clock::now() < end && c.ctrl(r)->fault == 0u);
                std::this_thread::yield();
            }
        };
        std::thread reduce_stream([&] {
            std::mt19937 rng(static_cast<unsigned>(r) + 100u);
            for (int b = 0; b < kBands; ++b) {
                reach(signaled, b + 1);
                if (delay_us && rng() % 4u == 0u) sleep_us(static_cast<int>(rng() % 300u));
                const uint64_t seq = band_seq[b % 3];
                if (paired) CHECK(ring4_host_paired_forward(c.ctrl(r), seq));
                CHECK(ring_host_wait_slot(c.ctrl(r), seq));
                Output out;
                reduce(c, r, seq, x[size_t(b)][size_t(r)][size_t(r)], paired, out);
                check_output(x[size_t(b)], r, out);
                reduced.store(b + 1, std::memory_order_release);
            }
        });
        std::mt19937 rng(static_cast<unsigned>(r) + 200u);
        for (int b = 0; b < kBands; ++b) {
            if (delay_us && rng() % 4u == 0u) sleep_us(static_cast<int>(rng() % 300u));
            CHECK(ring_host_wait_send_credit(c.ctrl(r), next_seq(c, r)));
            stage(c, r, next_seq(c, r), x[size_t(b)][size_t(r)]);
            reach(reduced, b == kBands - 1 ? b - 1 : b - 2); // the late fence, one band more at the tail
            band_seq[b % 3] = signal(c, r, kBandQ, paired);
            signaled.store(b + 1, std::memory_order_release);
        }
        // No barrier in this op: it relies on the last band having retired the slot it writes to.
        CHECK(ring_host_wait_send_credit(c.ctrl(r), next_seq(c, r)));
        float* tx = reinterpret_cast<float*>(c.slot(r, next_seq(c, r)).tx_buf);
        for (int i = 0; i < 256; ++i) tx[i] = static_cast<float>((r + 1) * i);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::ALLREDUCE_F32_1HOP, 256, 4, kRingFlagDefault, &seq));
        CHECK(ring_host_wait_slot(c.ctrl(r), seq));
        float sum[256];
        ring_host_reduce4_f32(c.slot(r, seq), r, sum, nullptr, 256);
        for (int i = 0; i < 256; ++i) CHECK(sum[i] == static_cast<float>(10 * i));
        reduce_stream.join();
    });
    wait_drained(c);
    if (paired) {
        for (int r = 0; r < 4; ++r) CHECK(posts_to(c.take_log(r), r ^ 2) == 1u); // the AllReduce
    }
}

// One stream: signal b, reserve the slot of b + 2, reduce b - 1. The pair sums belong to the signal. In the
// wait of b - 1 they would come after a reservation that needs the stage 2 sends of b - 1.
bool coupled_bands(Cluster& c, int r, const std::vector<Inputs>& x, bool pair_sums_in_wait, uint32_t credit_ms) {
    GpuDirectRingControl* ctrl = c.ctrl(r);
    const uint64_t first = next_seq(c, r);
    const auto reserve = [&](int b) {
        if (b >= kBands) return true;
        if (!ring_host_wait_send_credit(ctrl, first + uint64_t(b), credit_ms)) return false;
        stage(c, r, first + uint64_t(b), x[size_t(b)][size_t(r)]);
        return true;
    };
    const auto wait_reduce = [&](int b) {
        const uint64_t seq = first + uint64_t(b);
        if (pair_sums_in_wait && !ring4_host_paired_forward(ctrl, seq, credit_ms)) return false;
        if (!ring_host_wait_slot(ctrl, seq)) return false;
        Output out;
        reduce(c, r, seq, x[size_t(b)][size_t(r)][size_t(r)], true, out);
        check_output(x[size_t(b)], r, out);
        return true;
    };
    std::mt19937 rng(static_cast<unsigned>(r) + 300u);
    if (!reserve(0) || !reserve(1)) return false;
    for (int b = 0; b < kBands; ++b) {
        if (rng() % 4u == 0u) sleep_us(static_cast<int>(rng() % 200u));
        uint64_t seq = 0;
        if (!ring_host_try_submit_slot(ctrl, kRs, kBandQ, 4, kRingFlagDefault | kRingFlagRing4Paired, &seq)) return false;
        CHECK(seq == first + uint64_t(b));
        if (!pair_sums_in_wait && !ring4_host_paired_forward(ctrl, seq)) return false;
        if (!reserve(b + 2)) return false;
        if (b > 0 && !wait_reduce(b - 1)) return false;
    }
    return wait_reduce(kBands - 1);
}

void test_coupled_bands() {
    const auto x = all_bands();
    for (int delay_us : {0, 80}) {
        Options o;
        o.delay_us = delay_us;
        Cluster c(o);
        on_ranks([&](int r) { CHECK(coupled_bands(c, r, x, false, 5000u)); });
        wait_drained(c);
        for (int r = 0; r < 4; ++r) CHECK(posts_to(c.take_log(r), r ^ 2) == 0);
    }
    Cluster c(Options{});
    on_ranks([&](int r) { CHECK(!coupled_bands(c, r, x, true, 200u)); });
    for (int r = 0; r < 4; ++r) CHECK(c.ctrl(r)->fault & kRingStatusTimeout);
}

// Nobody gets past stage 1 without all four ranks, although no rank talks to its opposite.
void test_withheld_rank() {
    for (int late = 0; late < 4; ++late) {
        Cluster c(Options{});
        const Inputs x = band_inputs(kBandQ, late);
        std::array<Output, 4> out;
        std::atomic<int> finished{0};
        on_ranks([&](int r) {
            if (r == late) {
                sleep_us(30000);
                CHECK(finished.load() == 0);
                for (int s = 0; s < 4; ++s) {
                    CHECK(c.proxy[size_t(s)]->stats().last_completed_seq == 0u);
                    CHECK(c.slot(s, 1).send_done_seq == 0u);
                }
            }
            run_op(c, r, x[size_t(r)], true, out[size_t(r)]);
            finished.fetch_add(1);
        });
        for (int r = 0; r < 4; ++r) check_output(x, r, out[size_t(r)]);
    }
}

// Descriptors the paired path must refuse, before anything is posted.
void test_rejected() {
    struct Case { bool ring4, direct; GpuDirectRingOp op; uint64_t n; uint32_t dtype, status; };
    const Case cases[] = {
        {false, true, kRs, 16384, 4, kRingStatusInvalidOp},   // behind a switch
        {true, false, kRs, 16384, 4, kRingStatusInvalidOp},   // no Direct-MR
        {true, true, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 16384, 4, kRingStatusInvalidOp},
        {true, true, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 65536, 1, kRingStatusInvalidOp},
        {true, true, kRs, 16383, 4, kRingStatusInvalidBounds}, // below 64 KiB
        {true, true, kRs, 16385, 4, kRingStatusInvalidBounds}, // larger than the slot
        {true, true, kRs, 0, 4, kRingStatusInvalidBounds},
    };
    for (const Case& k : cases) {
        Options o;
        o.ring4 = k.ring4;
        o.direct = k.direct;
        Cluster c(o);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(1), k.op, k.n, k.dtype, kRingFlagDefault | kRingFlagRing4Paired, &seq));
        while (c.proxy[1]->stats().last_completed_seq != seq) std::this_thread::yield();
        CHECK(c.slot(1, seq).status == k.status && c.ctrl(1)->fault == k.status);
        CHECK(c.slot(1, seq).send_done_seq != seq);
        CHECK(c.take_log(1).empty());
    }
}

// Post `at` of rank `bad` fails. The other ranks learn of it from outside, as from the control channel.
void test_failed_posts() {
    const Inputs x = band_inputs(kBandQ, 3);
    for (int bad : {0, 1, 2, 3}) {
        for (int at = 0; at < 12; ++at) { // 2 tokens, 3 posts of stage 1 and 2 of stage 2 on two rails
            Cluster c(Options{});
            c.fabric->fail_at[bad] = at;
            std::atomic<int> signaled{0};
            on_ranks([&](int r) {
                stage(c, r, 1, x[size_t(r)]);
                const uint64_t seq = signal(c, r, kBandQ, true);
                signaled.fetch_add(1);
                while (signaled.load() < 4) std::this_thread::yield(); // a faulted rank could not signal any more
                if (r == bad) {
                    const bool ok = ring4_host_paired_forward(c.ctrl(r), seq);
                    // Once the partner has our token, its operands can still arrive and the pair sums are formed.
                    CHECK(!ok || at >= 1);
                    while (c.proxy[size_t(r)]->stats().last_completed_seq != seq) std::this_thread::yield();
                    CHECK(c.slot(r, seq).status == kRingStatusTransportFailed);
                    CHECK(c.ctrl(r)->fault != 0u);
                    CHECK(c.slot(r, seq).send_done_seq != seq); // a write may still read tx_buf
                    CHECK(!ring_host_wait_slot(c.ctrl(r), seq));
                    c.fault_all(kRingStatusTransportFailed);
                    uint64_t next = 0;
                    CHECK(!ring_host_try_submit_slot(c.ctrl(r), kRs, kBandQ, 4, kRingFlagDefault | kRingFlagRing4Paired, &next));
                } else {
                    (void)ring4_host_paired_forward(c.ctrl(r), seq);
                    const auto end = Clock::now() + std::chrono::seconds(3);
                    while (c.proxy[size_t(r)]->stats().last_completed_seq != seq) {
                        CHECK(Clock::now() < end);
                        std::this_thread::yield();
                    }
                }
            });
            CHECK(c.take_log(bad).size() == size_t(at));
        }
    }
}

// The proxy waits for the pair sums when a fault, a stop or nothing comes.
void test_missing_pair_sums() {
    enum How { kFault, kStop, kSilence };
    const Inputs x = band_inputs(kBandQ, 4);
    for (How how : {kFault, kStop, kSilence}) {
        Cluster c(Options{});
        on_ranks([&](int r) {
            stage(c, r, 1, x[size_t(r)]);
            (void)signal(c, r, kBandQ, true);
        });
        for (int r = 0; r < 4; ++r) { // stage 1 lands everywhere
            while (!ring_seq_reached(ring_host_load_acquire(&c.slot(r, 1).peer_rx_flag[0][1].seq), 1)) std::this_thread::yield();
        }
        sleep_us(2000);
        for (int r = 0; r < 4; ++r) CHECK(c.proxy[size_t(r)]->stats().last_completed_seq == 0u);
        const auto start = Clock::now();
        if (how == kFault) c.fault_all(kRingStatusShutdown);
        if (how == kStop) for (auto& p : c.proxy) p->stop();
        for (int r = 0; r < 4; ++r) {
            while (c.proxy[size_t(r)]->stats().last_completed_seq != 1u) {
                CHECK(Clock::now() - start < std::chrono::seconds(20));
                std::this_thread::yield();
            }
            CHECK(c.slot(r, 1).status == kRingStatusTransportFailed);
            CHECK(c.slot(r, 1).send_done_seq == 0u);
            CHECK(posts_to(c.take_log(r), r ^ 3) == 1u); // the token; no pair sum left the rank
            if (how == kSilence) CHECK(c.ctrl(r)->fault & kRingStatusTimeout);
        }
        if (how != kSilence) CHECK(Clock::now() - start < std::chrono::seconds(3));
    }
}

} // namespace

int main() {
    setenv("DS41_RING_RSAG_THREADS", "1", 1); // hundreds of proxies, no helper threads
    const struct { const char* name; void (*run)(); } tests[] = {
        {"switch and shapes", test_switch_and_shapes},
        {"tree", test_tree},
        {"wire", test_wire},
        {"bits through the ring", test_bits_through_ring},
        {"mixed ops and skew", test_mixed_ops_and_skew},
        {"decoupled bands", [] {
             test_decoupled_bands(0, true);
             test_decoupled_bands(80, true);
             test_decoupled_bands(80, false);
         }},
        {"coupled bands", test_coupled_bands},
        {"withheld rank", test_withheld_rank},
        {"rejected descriptors", test_rejected},
        {"failed posts", test_failed_posts},
        {"missing pair sums", test_missing_pair_sums},
    };
    for (const auto& t : tests) {
        const auto start = Clock::now();
        t.run();
        std::printf("[PASS] %s (%.2f s)\n", t.name, std::chrono::duration<double>(Clock::now() - start).count());
        std::fflush(stdout);
    }
    std::printf("[ALL PASS] test_ring4_paired_rs_host\n");
    return 0;
}
