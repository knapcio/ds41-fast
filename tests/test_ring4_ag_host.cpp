// tests/test_ring4_ag_host.cpp: the opt-in settings of the native ring4 byte all-gather, on four real proxies.
//
//   DS41_RING4_AG_MIN_BYTES       a threshold of its own; reduce-scatter and all-to-all keep the pairwise one
//   DS41_RING4_AG_WAVE_KB         halves in waves, forwarded as they land
//   DS41_RING4_AG_ARRIVAL_UNPACK  rows are unpacked in the order in which they land
//
// The four slabs live in this process. A wire thread delivers each connection in order, like an RC queue pair: the data
// in pieces, then the flag, then the send completion. A test can hold any message back, so "forwarded before the
// half was complete" and "lands before the neighbors" are proved by what happens while a message is held, not by
// timing.
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::comm;
using Clock = std::chrono::steady_clock;

std::atomic<uint64_t> g_checks{0};

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                  \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            std::_Exit(1);                                                  \
        }                                                                   \
    } while (0)

constexpr size_t KiB = 1024u, MiB = 1024u * KiB;
constexpr size_t kPairwise = 512u * KiB, kDualRail = 4096u;

// Bounded wait for something another thread must do. Never a fixed sleep.
bool eventually(const std::function<bool()>& done, int seconds = 20) {
    const auto dl = Clock::now() + std::chrono::seconds(seconds);
    while (!done()) {
        if (Clock::now() > dl) return false;
        std::this_thread::yield();
    }
    return true;
}

struct Msg {
    int      src = 0, dst = 0;
    uint32_t rail = 0;
    size_t   lo = 0, ro = 0, n = 0, flag_off = 0;
    uint64_t flag = 0, id = 0;
};

class Wire {
public:
    Wire() : thread_([this] { run(); }) {}
    ~Wire() {
        stop_.store(true);
        thread_.join();
    }
    void attach(int r, GpuDirectRingControl* c) {
        base_[r]  = reinterpret_cast<uint8_t*>(c);
        bytes_[r] = static_cast<size_t>(c->slab_bytes);
    }

    // While `f` returns true for the first message of a connection, that connection stands still.
    void hold(std::function<bool(const Msg&)> f) {
        std::lock_guard<std::mutex> lk(mtx_);
        hold_ = std::move(f);
    }
    // Send completions of everything already delivered or yet to come stay back.
    void hold_completions(bool v) {
        std::lock_guard<std::mutex> lk(mtx_);
        hold_cq_ = v;
    }
    void jitter(uint64_t seed) {
        std::lock_guard<std::mutex> lk(mtx_);
        rng_ = seed;
    }
    // The nth post of `rank` from now on fails (1 = the next one). 0: none.
    void fail_post(int rank, int nth) {
        std::lock_guard<std::mutex> lk(mtx_);
        fail_[rank] = nth;
    }

    bool post(const Msg& m) {
        std::lock_guard<std::mutex> lk(mtx_);
        CHECK(m.lo + m.n <= bytes_[m.src] && m.ro + m.n <= bytes_[m.dst] && m.flag_off + 8u <= bytes_[m.dst], "outside the slab");
        if (fail_[m.src] > 0 && --fail_[m.src] == 0) return false;
        auto& q = conn(m.src, m.dst, m.rail);
        q.queue.push_back(m);
        ++q.unacked;
        max_unacked_ = std::max(max_unacked_, q.unacked);
        log_.push_back(m);
        return true;
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int max) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto& q = conn(src, dst, rail);
        if (hold_cq_) return 0;
        const int n = std::min<int>(max, static_cast<int>(q.cq.size()));
        for (int i = 0; i < n; ++i) {
            out[i] = q.cq.front();
            q.cq.pop_front();
        }
        q.unacked -= n;
        return n;
    }

    std::vector<Msg> log() {
        std::lock_guard<std::mutex> lk(mtx_);
        return log_;
    }
    void reset_log() {
        std::lock_guard<std::mutex> lk(mtx_);
        log_.clear();
        max_unacked_ = 0;
    }
    int max_unacked() {
        std::lock_guard<std::mutex> lk(mtx_);
        return max_unacked_;
    }

private:
    struct Conn {
        std::deque<Msg>      queue;
        std::deque<uint64_t> cq;
        int                  unacked = 0;
    };
    Conn& conn(int s, int d, uint32_t rail) { return conns_[s][d][rail]; }

    void run() {
        unsigned at = 0;
        while (!stop_.load()) {
            Msg  m{};
            bool have = false, slow = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                for (unsigned i = 0; i < 32u && !have; ++i) {
                    const unsigned c = (at + i) & 31u;
                    auto& q = conn(int(c >> 3), int((c >> 1) & 3u), c & 1u);
                    if (q.queue.empty() || (hold_ && hold_(q.queue.front()))) continue;
                    if (rng_ != 0u) {
                        rng_ ^= rng_ << 13;
                        rng_ ^= rng_ >> 7;
                        rng_ ^= rng_ << 17;
                        if ((rng_ & 3u) == 0u) continue; // this connection is late now
                        slow = (rng_ & 0x70u) == 0u;
                    }
                    m    = q.queue.front();
                    have = true;
                    at   = c + 1u;
                }
            }
            if (!have) {
                std::this_thread::yield();
                continue;
            }
            // Pieces from back to front: whoever reads before the flag sees a hole at the start.
            const size_t piece = m.n / 3u + 1u;
            for (size_t end = m.n; end > 0u;) {
                const size_t off = end > piece ? end - piece : 0u;
                std::memcpy(base_[m.dst] + m.ro + off, base_[m.src] + m.lo + off, end - off);
                end = off;
                if (slow) std::this_thread::yield();
            }
            ring_host_store_release(reinterpret_cast<uint64_t*>(base_[m.dst] + m.flag_off), m.flag);
            std::lock_guard<std::mutex> lk(mtx_);
            auto& q = conn(m.src, m.dst, m.rail);
            q.queue.pop_front();
            q.cq.push_back(m.id);
        }
    }

    uint8_t*             base_[4]{};
    size_t               bytes_[4]{};
    std::mutex           mtx_;
    Conn                 conns_[4][4][2];
    std::function<bool(const Msg&)> hold_;
    bool                 hold_cq_ = false;
    uint64_t             rng_ = 0u;
    int                  fail_[4]{};
    int                  max_unacked_ = 0;
    std::vector<Msg>     log_;
    std::atomic<bool>    stop_{false};
    std::thread          thread_;
};

class Port final : public IRingTransport {
public:
    Port(Wire& w, int rank, bool ring4, size_t max_msg) : wire_(w), rank_(rank), ring4_(ring4), max_msg_(max_msg) {}
    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return max_msg_; }
    bool   supports_direct_mr() const noexcept override { return true; }
    bool   is_ring4() const noexcept override { return ring4_; }
    bool   exchange_round(const RingPeerTransfer*, size_t) override { return false; }
    bool   post_direct_write_with_flag(int peer, uint32_t rail, size_t lo, size_t ro, size_t n, size_t fo, uint64_t v, uint64_t id) override {
        return wire_.post({rank_, peer, rail, lo, ro, n, fo, v, id});
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int max) override { return wire_.poll(rank_, peer, rail, out, max); }

private:
    Wire&  wire_;
    int    rank_;
    bool   ring4_;
    size_t max_msg_;
};

struct Setup {
    bool     ring4 = true;
    size_t   min_bytes = 0u, wave_bytes = 0u, pairwise = kPairwise;
    size_t   rx_cap = 2u * MiB, tx_cap = 2u * MiB;
    uint64_t initial_seq = 0u;
};

struct Cluster {
    explicit Cluster(const Setup& s) : cfg(s) {
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.world_size = 4;
            c.slot_tx_bytes = s.tx_cap;
            c.slot_rx_bytes = s.rx_cap;
            c.slot_aux_bytes = 64u * KiB;
            c.initial_seq = s.initial_seq;
            c.prefer_cu_mem_host_numa = false;
            c.allow_cuda_mapped_fallback = false;
            CHECK(slab[r].allocate_ring_slab(c), "slab");
            wire.attach(r, slab[r].control_host());
        }
        for (int r = 0; r < 4; ++r) {
            port[r] = std::make_unique<Port>(wire, r, s.ring4, s.rx_cap);
            GpuDirectRingProxyConfig p{};
            p.rank = r;
            p.world_size = 4;
            p.initial_seq = s.initial_seq;
            p.rsbal_min_bytes = kDualRail;
            p.pairwise_min_bytes = s.pairwise;
            p.ring4_ag_min_bytes = s.min_bytes;
            p.ring4_ag_wave_bytes = s.wave_bytes;
            CHECK(proxy[r].start(slab[r].control_host(), port[r].get(), p), "proxy");
        }
    }
    ~Cluster() { stop(); }
    void stop() {
        for (auto& p : proxy) p.stop();
    }
    GpuDirectRingControl* ctrl(int r) { return slab[r].control_host(); }
    GpuDirectRingSlot&    slot(int r, uint64_t seq) { return ctrl(r)->slots[ring_slot_index(seq, ctrl(r)->initial_seq)]; }
    uint32_t fault(int r) { return ring_host_load_acquire_u32(&ctrl(r)->fault); }
    // Parts below the rail threshold use rail 0 only.
    bool complete(int r, uint64_t seq, int k, size_t n) { return landed(r, seq, k, 0) && (n < kDualRail || landed(r, seq, k, 1)); }
    bool landed(int r, uint64_t seq, int k, int rail) {
        return ring_seq_reached(ring_host_load_acquire(&slot(r, seq).peer_rx_flag[k][rail].seq), seq);
    }

    Setup                                cfg;
    std::array<GpuDirectRingAllocator, 4> slab;
    Wire                                 wire;
    std::array<std::unique_ptr<Port>, 4> port;
    std::array<GpuDirectRingProxy, 4>    proxy;
};

// Contents that no other rank, op or offset shares.
void fill(uint8_t* p, size_t n, uint64_t op, int rank) {
    uint64_t x = (op * 0x9E3779B97F4A7C15ull) ^ (uint64_t(rank + 1) * 0xBF58476D1CE4E5B9ull) ^ 0x94D049BB133111EBull;
    for (size_t i = 0; i < n; i += 8u) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        std::memcpy(p + i, &x, std::min<size_t>(8u, n - i));
    }
}
std::vector<uint8_t> part_of(size_t n, uint64_t op, int rank) {
    std::vector<uint8_t> v(n);
    fill(v.data(), n, op, rank);
    return v;
}

struct Gather {
    uint64_t seq = 0u, op = 0u;
    size_t   n = 0u;
    std::array<std::vector<uint8_t>, 4> part, full; // full[r]: the in-place result buffer of rank r
};

constexpr uint8_t kPoison = 0xA5u;

// In place: rank r's part already sits in its own row of the result.
Gather submit_ag(Cluster& c, size_t n, uint64_t op, uint32_t flags = kRingFlagDefault) {
    Gather g;
    g.n = n;
    g.op = op;
    for (int r = 0; r < 4; ++r) {
        g.part[r] = part_of(n, op, r);
        g.full[r].assign(4u * n, kPoison);
        std::memcpy(g.full[r].data() + size_t(r) * n, g.part[r].data(), n);
    }
    for (int r = 0; r < 4; ++r) {
        auto* ctrl = c.ctrl(r);
        CHECK(ring_host_wait_send_credit(ctrl, ctrl->gpu_seq_counter + 1u, 20000u), "send credit rank=%d", r);
        auto& slot = c.slot(r, ctrl->gpu_seq_counter + 1u);
        if (n < c.cfg.rx_cap) { // nothing may be written behind a part
            for (auto* rx : slot.rx_buf) rx[n] = kPoison;
        }
        CHECK(ring_host_try_stage_and_submit_bytes(ctrl, g.full[r].data() + size_t(r) * n, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, n, flags,
                                                   &g.seq), "submit rank=%d", r);
    }
    return g;
}

// What the engine launches for one in-place round: wait for a peer, unpack its row, next peer.
void unpack_ag(Cluster& c, Gather& g, bool arrival) {
    for (int r = 0; r < 4; ++r) {
        auto& slot = c.slot(r, g.seq);
        for (int i = 0; i < 3; ++i) {
            const int k = ring4_ag_unpack_peer(i, arrival, ring4_ag_in_waves(g.n, c.cfg.wave_bytes)), peer = ring_peer_rank(r, k);
            CHECK(eventually([&] { return c.complete(r, g.seq, k, g.n) || c.fault(r) != 0u; }),
                  "rank %d never saw peer %d, n=%zu", r, peer, g.n);
            CHECK(c.fault(r) == 0u, "rank %d fault %u n=%zu", r, c.fault(r), g.n);
            std::memcpy(g.full[r].data() + size_t(peer) * g.n, slot.rx_buf[k], g.n);
            if (g.n < c.cfg.rx_cap) CHECK(slot.rx_buf[k][g.n] == kPoison, "rank %d peer %d: a byte behind the part changed", r, peer);
        }
        for (int s = 0; s < 4; ++s) {
            CHECK(std::memcmp(g.full[r].data() + size_t(s) * g.n, g.part[s].data(), g.n) == 0,
                  "rank %d has wrong bytes of rank %d, n=%zu wave=%zu", r, s, g.n, c.cfg.wave_bytes);
        }
    }
}

size_t posts_to_opposite(const std::vector<Msg>& log) {
    return size_t(std::count_if(log.begin(), log.end(), [](const Msg& m) { return m.dst == (m.src ^ 2); }));
}

// Origin of a message of the native ring, from the receive buffer it goes to. -1: tokens and other ops.
int origin_of(Cluster& c, const Msg& m) {
    if (m.n == 0u) return -1;
    for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
        for (int k = 0; k < 3; ++k) {
            const size_t rx = size_t(c.ctrl(m.dst)->slots[s].rx_buf[k] - reinterpret_cast<uint8_t*>(c.ctrl(m.dst)));
            if (m.ro >= rx && m.ro < rx + c.cfg.rx_cap) return ring_peer_rank(m.dst, k);
        }
    }
    return -1;
}
int  hop_of(Cluster& c, const Msg& m) { // 1: the sender's own bytes, 2: the opposite rank's, 3: a neighbor's from the far side
    const int o = origin_of(c, m);
    return o < 0 ? 0 : (o == m.src ? 1 : (o == (m.dst ^ 2) ? 2 : 3));
}
bool clockwise(const Msg& m) { return m.dst == ((m.src + 1) & 3); }

// ---------------------------------------------------------------------------------------------------------------------

void test_settings() {
    const auto min = [](const char* s) { return ring4_ag_config(true, s, nullptr, nullptr).min_bytes; };
    const auto wave = [](const char* s) { return ring4_ag_config(true, nullptr, s, nullptr).wave_bytes; };
    CHECK(min(nullptr) == kRing4AgDefaultMinBytes && min("") == kRing4AgDefaultMinBytes, "default min_bytes on ring4");
    CHECK(wave(nullptr) == 0u && wave("") == 0u, "wave defaults off");
    for (const char* off : {"0", "00", "256K", "-1", "abc", " 65536", "1e6"}) {
        CHECK(min(off) == 0u && wave(off) == 0u, "'%s' must be off", off);
    }
    CHECK(min("65536") == 65536u && min("131072") == 131072u && min("262144") == 262144u, "documented values");
    CHECK(min("1") == 4096u && min("99999999999999999999999999") == 16u * MiB, "clamped");
    CHECK(wave("2048") == 2u * MiB && wave("1") == 64u * KiB && wave("99999999999999999999999999") == 16u * MiB, "clamped");
    for (const char* on : {static_cast<const char*>(nullptr), "", "1"}) CHECK(ring4_ag_config(true, nullptr, nullptr, on).arrival_unpack, "default on");
    CHECK(!ring4_ag_config(true, nullptr, nullptr, "0").arrival_unpack, "explicit off");
    const Ring4AgConfig sw = ring4_ag_config(false, "65536", "2048", "1");
    CHECK(sw.min_bytes == 0u && sw.wave_bytes == 0u && !sw.arrival_unpack, "ignored without a ring4 transport");
    const GpuDirectRingProxyConfig p{};
    CHECK(p.ring4_ag_min_bytes == 0u && p.ring4_ag_wave_bytes == 0u, "the proxy ships with both off");

    // Off: the expression the proxy used before, for every combination.
    for (size_t n : {size_t(1), size_t(63), size_t(64), kPairwise - 1u, kPairwise, kPairwise + 1u, 4u * MiB}) {
        for (size_t pw : {size_t(0), size_t(63), kPairwise, 8u * MiB}) {
            for (int ring4 = 0; ring4 < 2; ++ring4) {
                for (int dual = 0; dual < 2; ++dual) {
                    CHECK(ring4_ag_native(ring4, n, dual, pw, 0u) == (n > pw && ring4 && dual && n >= 64u), "off differs n=%zu", n);
                    CHECK(!ring4_ag_native(false, n, dual, pw, 65536u) && !ring4_ag_native(ring4, n, false, pw, 65536u), "gate");
                }
            }
        }
    }
    CHECK(!ring4_ag_native(true, 65536u, true, kPairwise, 65536u) && ring4_ag_native(true, 65537u, true, kPairwise, 65536u), "strictly above");
    CHECK(!ring4_ag_native(true, 600u * KiB, true, kPairwise, MiB), "a higher threshold than the pairwise one counts too");

    for (const bool in_waves : {false, true}) {
        int legacy[3], arrival[3];
        for (int i = 0; i < 3; ++i) legacy[i] = ring4_ag_unpack_peer(i, false, in_waves), arrival[i] = ring4_ag_unpack_peer(i, true, in_waves);
        CHECK(legacy[0] == 0 && legacy[1] == 1 && legacy[2] == 2, "rank^1, rank^2, rank^3");
        const int opposite = in_waves ? 0 : 2; // first in waves, else last
        CHECK(arrival[0] + arrival[1] + arrival[2] == 3 && arrival[opposite] == 1, "each peer once, the opposite rank in its place");
        for (int r = 0; r < 4; ++r) CHECK(ring_peer_rank(r, arrival[opposite]) == (r ^ 2), "peer index 1 is the opposite rank");
    }
    for (size_t n = 0u; n < 70000u; ++n) {
        const size_t a = ring4_ag_first(n);
        CHECK(n < 2u ? a == 0u : (a > 0u && a <= n - a && n - 2u * a < 2u * kRing4AgAlign), "cut of %zu", n);
        CHECK(n < kRing4AgAlignFrom ? a == n / 2u : a % kRing4AgAlign == 0u, "cut of %zu", n);
    }
    std::printf("[PASS] settings, thresholds and unpack order\n");
}

void test_waves() {
    size_t cases = 0u;
    for (size_t wave : {size_t(0), size_t(4095), size_t(4096), 64u * KiB, 2u * MiB, 16u * MiB}) {
        for (size_t base : {size_t(0), size_t(4096), 64u * KiB, 128u * KiB, 256u * KiB, 2u * MiB, 4u * MiB, 6u * MiB, 8u * MiB}) {
            for (int d : {-4097, -4096, -4095, -33, -1, 0, 1, 2, 63, 4095, 4096, 4097}) {
                if (d < 0 && base < size_t(-d)) continue;
                const size_t half = base + size_t(ptrdiff_t(d));
                const Ring4AgWaves w = ring4_ag_waves(half, wave);
                CHECK(w.count >= 1u && w.count <= kRing4AgMaxWaves && w.bytes == half, "count");
                if (wave < kRing4AgMinWaveBytes || half <= wave) CHECK(w.count == 1u, "one piece");
                size_t at = 0u;
                for (size_t i = 0; i < w.count; ++i) {
                    CHECK(w.off(i) == at, "hole at %zu", at);
                    if (w.count > 1u) CHECK(w.len(i) >= kRing4AgMinWaveBytes && w.len(i) < wave + kRing4AgMinWaveBytes, "wave of %zu", w.len(i));
                    at += w.len(i);
                }
                CHECK(at == half, "half %zu wave %zu covers %zu", half, wave, at);
                ++cases;
            }
        }
    }
    CHECK(ring4_ag_waves(6u * MiB, 2u * MiB).count == 3u && ring4_ag_waves(4u * MiB + 1u, 2u * MiB).count == 2u, "12 MiB and 8 MiB + 1 parts");
    CHECK(ring4_ag_waves(64u * MiB, 4096u).count == 1u, "too many waves: one piece");

    // Flags, also across the wrap of the sequence number.
    for (uint64_t seq : {uint64_t(1), uint64_t(3), uint64_t(1) << 40, UINT64_MAX - 1u, UINT64_MAX, uint64_t(0), uint64_t(2)}) {
        for (size_t count : {size_t(1), size_t(2), size_t(3), size_t(96), kRing4AgMaxWaves}) {
            CHECK(ring4_ag_wave_flag(seq, 0u) == seq, "the last wave writes seq");
            for (size_t w = 0; w < count; ++w) {
                const uint64_t f = ring4_ag_wave_flag(seq, count - 1u - w);
                CHECK(ring4_ag_waves_landed(f, seq, count) == w + 1u, "wave %zu of %zu", w, count);
                if (w + 1u < count) { // no op that uses this cell now or later may take it for done
                    for (uint64_t later = 0; later < 9u; ++later) CHECK(!ring_seq_reached(f, seq + later), "a wave flag looks done");
                }
            }
            for (uint64_t back = 1; back < 1000u; ++back) CHECK(ring4_ag_waves_landed(seq - back, seq, count) == 0u, "older op");
            CHECK(ring4_ag_waves_landed(ring4_ag_wave_flag(seq - 3u, 1u), seq, count) == 0u, "a wave of the op before in this slot");
        }
    }
    std::printf("[PASS] wave cuts (%zu halves) and wave flags\n", cases);
}

void test_startup_agreement() {
    constexpr uint64_t kDigest = 0xCAFEBABE12345678ull;
    const auto ranks = [&](const std::array<Ring4AgConfig, 4>& c) {
        std::array<ds41::StartupAgreement, 4> a{};
        for (int r = 0; r < 4; ++r) {
            a[r].abi_version = 1u;
            a[r].world_size = 4u;
            a[r].max_slots = 16u;
            a[r].kv_pool_tokens = 524288u;
            a[r].max_graph_m = 64u;
            a[r].flags = ds41::STARTUP_FLAG_REUSE_EXACT;
            a[r].pack_digest_u64 = 0x1122334455667788ull;
            a[r].engram_digest_u64 = 0x9988776655443322ull;
            a[r].binary_digest_u64 = ring4_ag_fold_startup_agreement(kDigest, c[r]);
        }
        return a;
    };
    const auto cfg = [](const char* min, const char* wave, const char* arrival = nullptr) { return ring4_ag_config(true, min, wave, arrival); };
    const auto agreed = [&](const Ring4AgConfig& odd, const Ring4AgConfig& rest) {
        bool all = true, none = true;
        for (int r = 0; r < 4; ++r) {
            std::array<Ring4AgConfig, 4> c{rest, rest, rest, rest};
            c[size_t(r)] = odd;
            std::string err;
            const bool ok = ds41::verify_cluster_agreement(ranks(c).data(), 4, &err);
            CHECK(ok == err.empty(), "error text");
            all  = all && ok;
            none = none && !ok;
        }
        CHECK(all || none, "the outcome depends on which rank differs");
        return all;
    };
    CHECK(ring4_ag_fold_startup_agreement(kDigest, cfg("0", "0")) != kDigest, "parts above the pairwise threshold take the ring too");
    CHECK(ring4_ag_fold_startup_agreement(kDigest, cfg("0", "0", "1")) == ring4_ag_fold_startup_agreement(kDigest, cfg("0", "0", "0")), "the unpack order is no part of it");
    CHECK(ring4_ag_fold_startup_agreement(kDigest, ring4_ag_config(false, "65536", "2048", "1")) == kDigest, "no ring4: digest unchanged");
    CHECK(agreed(cfg(nullptr, nullptr), cfg("131072", "0")), "unset matches the default 131072 on ring4");
    CHECK(!agreed(cfg(nullptr, nullptr), cfg("0", "0")), "default on differs from explicit off");
    CHECK(agreed(cfg("65536", "2048"), cfg("65536", "2048")), "equal settings");
    CHECK(agreed(cfg("65536", "2048", "1"), cfg("65536", "2048", "0")), "ranks may unpack in different orders");
    CHECK(!agreed(cfg("65536", nullptr), cfg("0", nullptr)), "one rank with a threshold");
    CHECK(!agreed(cfg("65536", nullptr), cfg("131072", nullptr)), "different thresholds");
    CHECK(!agreed(cfg(nullptr, "2048"), cfg(nullptr, nullptr)), "one rank with waves");
    CHECK(!agreed(cfg(nullptr, "2048"), cfg(nullptr, "1024")), "different waves");
    CHECK(!agreed(cfg("65536", nullptr), cfg("0", "64")), "the same number in the other variable");
    std::printf("[PASS] startup agreement: only a ring4 adds to it, a mismatch on any rank is rejected\n");
}

// Every size around the thresholds and wave borders, all settings, both unpack orders, 64-bit wrap of the sequence.
void test_exact(size_t rx_cap, std::vector<size_t> sizes, const std::vector<std::pair<size_t, size_t>>& settings, uint64_t seed) {
    for (const auto& [min_bytes, wave_bytes] : settings) {
        Setup s;
        s.min_bytes = min_bytes;
        s.wave_bytes = wave_bytes;
        s.rx_cap = s.tx_cap = rx_cap;
        s.initial_seq = UINT64_MAX - 4u;
        Cluster c(s);
        c.wire.jitter(seed);
        uint64_t op = 0u;
        for (size_t n : sizes) {
            for (int arrival = 0; arrival < 2; ++arrival) {
                c.wire.reset_log();
                Gather g = submit_ag(c, n, ++op);
                unpack_ag(c, g, arrival != 0);
                for (auto& p : c.proxy) CHECK(p.wait_direct_sends_drained(20000u), "drain");
                const bool native = n > (min_bytes ? min_bytes : kPairwise);
                const auto log = c.wire.log();
                CHECK((posts_to_opposite(log) == 0u) == native, "n=%zu min=%zu took the wrong path", n, min_bytes);
                if (native) {
                    const size_t first = ring4_ag_first(n);
                    const bool   in_waves = ring4_ag_in_waves(n, wave_bytes);
                    const size_t waves = ring4_ag_waves(first, wave_bytes).count + ring4_ag_waves(n - first, wave_bytes).count;
                    const size_t data = size_t(std::count_if(log.begin(), log.end(), [](const Msg& m) { return m.n != 0u; }));
                    CHECK(data == 4u * 3u * 2u * waves, "n=%zu wave=%zu: %zu posts", n, wave_bytes, data);
                    size_t bytes = 0u;
                    for (const Msg& m : log) bytes += m.n;
                    CHECK(bytes == 4u * 3u * n, "every byte crosses three cables once, n=%zu", n);
                    if (wave_bytes != 0u) CHECK(c.wire.max_unacked() <= int(kRing4AgWavesInFlight), "%d waves in flight", c.wire.max_unacked());
                    for (int r = 0; r < 4; ++r) CHECK(c.slot(r, g.seq).last_wire_rounds == (in_waves ? 3u : 2u), "hops, n=%zu", n);
                    for (const Msg& m : log) { // the slab's buffers start on a page
                        if (in_waves || m.n < kRing4AgAlignFrom) continue;
                        CHECK(m.lo % kRing4AgAlign == 0u && m.ro % kRing4AgAlign == 0u, "n=%zu: a write of %zu bytes starts off a boundary", n, m.n);
                    }
                }
            }
        }
        for (int r = 0; r < 4; ++r) CHECK(c.fault(r) == 0u, "fault");
        CHECK(c.ctrl(0)->gpu_seq_counter < 1000u, "the sequence number must have wrapped");
    }
}

// Reduce-scatter and all-to-all keep the pairwise threshold, whatever the all-gather uses.
void test_only_the_allgather_moves() {
    const auto trace = [](const Setup& s, GpuDirectRingOp op, size_t part) {
        Cluster c(s);
        const size_t parts = op == GpuDirectRingOp::PREFILL_RS_F32_TO_BF16 ? 3u : (op == GpuDirectRingOp::ALLTOALL_FP8_1HOP ? 4u : 1u);
        const uint32_t dt = op == GpuDirectRingOp::PREFILL_RS_F32_TO_BF16 ? 4u : (op == GpuDirectRingOp::ALLGATHER_BF16_1HOP ? 2u : 1u);
        uint64_t seq = 0u;
        for (int r = 0; r < 4; ++r) fill(c.slot(r, 1u).tx_buf, parts * part, 7u, r);
        for (int r = 0; r < 4; ++r) CHECK(ring_host_try_submit_slot(c.ctrl(r), op, part / dt, dt, kRingFlagDefault, &seq), "submit");
        for (int r = 0; r < 4; ++r) CHECK(ring_host_wait_slot(c.ctrl(r), seq, 20000u), "wait");
        for (auto& p : c.proxy) CHECK(p.wait_direct_sends_drained(20000u), "drain");
        std::vector<std::string> out;
        for (const Msg& m : c.wire.log()) {
            char b[160];
            std::snprintf(b, sizeof(b), "%d>%d r%u %zu %zu %zu f%zu v%llu", m.src, m.dst, m.rail, m.lo, m.ro, m.n, m.flag_off,
                          static_cast<unsigned long long>(m.flag));
            out.push_back(b);
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    Setup off, on;
    on.min_bytes = 64u * KiB;
    on.wave_bytes = 64u * KiB;
    for (size_t part : {60u * KiB, 256u * KiB, 640u * KiB}) {
        for (auto op : {GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, GpuDirectRingOp::ALLTOALL_FP8_1HOP, GpuDirectRingOp::ALLGATHER_BF16_1HOP}) {
            off.rx_cap = on.rx_cap = MiB;
            off.tx_cap = on.tx_cap = 4u * MiB;
            CHECK(trace(off, op, part) == trace(on, op, part), "op %u, %zu bytes: the wire trace changed", unsigned(op), part);
        }
    }
    CHECK(trace(off, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 256u * KiB) != trace(on, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 256u * KiB), "control");

    // Behind a switch the settings reach nothing, even if a caller sets them.
    off.ring4 = on.ring4 = false;
    for (size_t part : {60u * KiB, 256u * KiB, 640u * KiB}) {
        CHECK(trace(off, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, part) == trace(on, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, part), "switch, %zu bytes", part);
    }

    // Above the pairwise threshold: payloads in between go to the paced pairwise schedule, not to the unpaced one.
    Setup high;
    high.min_bytes = MiB;
    Cluster c(high);
    Gather g = submit_ag(c, 600u * KiB, 1u);
    unpack_ag(c, g, true);
    for (auto& p : c.proxy) CHECK(p.wait_direct_sends_drained(20000u) && p.stats().direct_phase_acks_posted == 2u, "paced");
    CHECK(posts_to_opposite(c.wire.log()) == 8u, "pairwise");
    std::printf("[PASS] only the byte all-gather of a ring4 moves\n");
}

// What DS41_RING4_AG_ARRIVAL_UNPACK relies on. With all that is passed on held back, both neighbors' rows are complete and
// those of the opposite rank are not. In waves the parts travel around: with every third hop held back, the opposite
// rank's rows are complete and those of both neighbors are not.
void test_order_of_arrival() {
    for (size_t wave : {size_t(0), 64u * KiB}) {
        for (size_t n : {200u * KiB + 6u, MiB + 34u}) { // rails free, and in step
            Setup s;
            s.min_bytes = 64u * KiB;
            s.wave_bytes = wave;
            s.initial_seq = UINT64_MAX; // the op itself is seq 0
            Cluster c(s);
            const bool in_waves = ring4_ag_in_waves(n, wave);
            CHECK(in_waves == (wave != 0u), "both schedules");
            c.wire.hold([&, last = in_waves ? 3 : 2](const Msg& m) { return hop_of(c, m) == last; });
            Gather g = submit_ag(c, n, 1u);
            const auto complete = [&](int r, int k) { return c.landed(r, g.seq, k, 0) && c.landed(r, g.seq, k, 1); };
            for (int r = 0; r < 4; ++r) {
                for (int i = 0; i < (in_waves ? 1 : 2); ++i) {
                    const int k = ring4_ag_unpack_peer(i, true, in_waves);
                    CHECK(eventually([&] { return complete(r, k); }), "rank %d: peer index %d late", r, k);
                    CHECK(std::memcmp(c.slot(r, g.seq).rx_buf[k], g.part[size_t(ring_peer_rank(r, k))].data(), g.n) == 0, "rank %d: bytes of peer index %d", r, k);
                }
            }
            for (int r = 0; r < 4; ++r) {
                for (int i = in_waves ? 1 : 2; i < 3; ++i) CHECK(!complete(r, ring4_ag_unpack_peer(i, true, in_waves)), "rank %d complete without the last hop", r);
            }
            c.wire.hold(nullptr);
            unpack_ag(c, g, true);
        }
    }
    std::printf("[PASS] both neighbors land one hop before the opposite rank, and one hop after it in waves\n");
}

// The wire stands still. Of a part below kRing4AgStepFrom a rank has sent all to both neighbors, so a hop hides behind
// it. From there on it sends one half per direction and waits for the one from behind.
void test_free_and_in_step() {
    for (const auto& form : {std::pair{kRing4AgStepFrom - 2u, 8u}, std::pair{kRing4AgStepFrom, 4u}}) {
        const size_t n = form.first, posts = form.second;
        Setup s;
        s.min_bytes = 64u * KiB;
        Cluster c(s);
        c.wire.hold([](const Msg& m) { return m.n != 0u; });
        Gather g = submit_ag(c, n, 1u);
        const auto posted = [&](int r) {
            size_t k = 0u;
            for (const Msg& m : c.wire.log()) k += m.src == r && m.n != 0u;
            return k;
        };
        for (int r = 0; r < 4; ++r) CHECK(eventually([&] { return posted(r) == posts; }), "rank %d posted %zu", r, posted(r));
        std::this_thread::sleep_for(std::chrono::milliseconds(20)); // no more than that
        for (int r = 0; r < 4; ++r) CHECK(posted(r) == posts, "rank %d posted %zu", r, posted(r));
        c.wire.hold(nullptr);
        unpack_ag(c, g, true);
    }
    std::printf("[PASS] small halves leave at once, large ones in step\n");
}

// The last wave of every own half is held back. With waves the ones before it travel on; without, nothing can.
void test_waves_cut_through() {
    for (size_t wave : {128u * KiB, size_t(0)}) {
        Setup s;
        s.wave_bytes = wave;
        Cluster c(s);
        const size_t n = 768u * KiB + 6u; // three waves per half
        std::atomic<bool> held[4][2]{};
        c.wire.hold([&](const Msg& m) {
            const bool last = hop_of(c, m) == 1 && m.flag == 1u;
            if (last) held[m.src][clockwise(m) ? 0 : 1].store(true);
            return last;
        });
        Gather g = submit_ag(c, n, 1u);
        const auto forwarded = [&](int src, bool cw) {
            size_t k = 0u;
            for (const Msg& m : c.wire.log()) k += m.src == src && clockwise(m) == cw && hop_of(c, m) == 2;
            return k;
        };
        for (int r = 0; r < 4; ++r) {
            for (int d = 0; d < 2; ++d) {
                CHECK(eventually([&] { return held[r][d].load(); }), "last wave never posted");
                if (wave != 0u) {
                    CHECK(eventually([&] { return forwarded(r, d == 0) == 4u; }), "rank %d waits for the whole half", r); // two waves, two rails
                } else {
                    CHECK(forwarded(r, d == 0) == 0u, "forwarded something that is not here");
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) CHECK(!c.landed(r, g.seq, k, 0) && !c.landed(r, g.seq, k, 1), "published an incomplete half");
        }
        c.wire.hold(nullptr);
        unpack_ag(c, g, true);
    }
    std::printf("[PASS] waves are forwarded before their half is complete, and nothing is published early\n");
}

// One direction stands still, the other one finishes.
void test_directions_are_independent() {
    for (int still = 0; still < 2; ++still) {
        Setup s;
        s.wave_bytes = 64u * KiB;
        Cluster c(s);
        c.wire.hold([&](const Msg& m) { return m.n != 0u && clockwise(m) == (still == 0); });
        Gather g = submit_ag(c, MiB + 2u, 1u);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) CHECK(eventually([&] { return c.landed(r, g.seq, k, 1 - still); }), "the free direction waits");
            for (int k = 0; k < 3; ++k) CHECK(!c.landed(r, g.seq, k, still), "the held direction finished");
        }
        c.wire.hold(nullptr);
        unpack_ag(c, g, false);
    }
    std::printf("[PASS] clockwise and counterclockwise advance on their own\n");
}

// Without completions a direction stops at the limit instead of filling the send queue.
void test_send_queue_bound() {
    Setup s;
    s.wave_bytes = 64u * KiB;
    Cluster c(s);
    c.wire.hold_completions(true);
    Gather g = submit_ag(c, 2u * MiB, 1u); // 16 waves per half
    const auto posted = [&] {
        size_t k = 0u;
        for (const Msg& m : c.wire.log()) k += m.rail == 0u;
        return k;
    };
    // Two directions per rank, each at the limit on rail 0 (a ready token takes one place there).
    CHECK(eventually([&] { return posted() == 8u * kRing4AgWavesInFlight; }), "%zu posts", posted());
    CHECK(c.wire.max_unacked() == int(kRing4AgWavesInFlight), "limit");
    c.wire.hold_completions(false);
    unpack_ag(c, g, true);
    CHECK(c.wire.max_unacked() <= int(kRing4AgWavesInFlight), "limit");
    std::printf("[PASS] at most %u waves per direction and rail in flight\n", kRing4AgWavesInFlight);
}

// All-gathers of every kind between reduce-scatters, BF16 all-gathers and wormhole ops, which wait on the same flag cells.
void test_mixed_ops(uint64_t seed) {
    Setup s;
    s.min_bytes = 64u * KiB;
    s.wave_bytes = 64u * KiB;
    s.tx_cap = 4u * MiB;
    s.rx_cap = 2u * MiB;
    s.initial_seq = UINT64_MAX - 20u;
    Cluster c(s);
    c.wire.jitter(seed);
    const size_t ag[] = {MiB + 1u, 65u * KiB, 40u * KiB, 700u * KiB + 13u, 2u * MiB};
    for (int i = 0; i < 60; ++i) {
        const uint64_t op = uint64_t(1000 + i);
        const int kind = i % 4;
        if (kind == 0 || kind == 2) {
            Gather g = submit_ag(c, ag[size_t(i / 2) % 5u], op);
            unpack_ag(c, g, (i & 4) != 0);
            continue;
        }
        const bool wormhole = kind == 3;
        const size_t part = wormhole ? size_t(4) * 5120u * 4u : (i % 8 == 1 ? 640u * KiB : 100u * KiB);
        uint64_t seq = 0u;
        for (int r = 0; r < 4; ++r) {
            CHECK(ring_host_wait_send_credit(c.ctrl(r), c.ctrl(r)->gpu_seq_counter + 1u, 20000u), "credit");
            fill(c.slot(r, c.ctrl(r)->gpu_seq_counter + 1u).tx_buf, wormhole ? part : 3u * part, op, r);
            if (wormhole) {
                CHECK(ring_host_wormhole_begin_op(c.ctrl(r), GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR, 4u, kRingFlagDefault, &seq, 20000u), "begin");
            } else {
                CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, part / 4u, 4u, kRingFlagDefault, &seq), "submit");
            }
        }
        if (wormhole) {
            for (int w = 0; w < 4; ++w) for (int r = 0; r < 4; ++r) ring_host_wormhole_signal_wave(c.ctrl(r), seq, (w + r) & 3);
        }
        for (int r = 0; r < 4; ++r) {
            CHECK(wormhole ? ring_host_wormhole_wait_waves(c.ctrl(r), seq, 20000u) : ring_host_wait_slot(c.ctrl(r), seq, 20000u), "op %d", i);
            for (int k = 0; k < 3; ++k) {
                const int peer = ring_peer_rank(r, k);
                const auto want = part_of(wormhole ? part : 3u * part, op, peer);
                const size_t off = wormhole ? 0u : size_t(ring_peer_index(peer, r)) * part;
                CHECK(std::memcmp(c.slot(r, seq).rx_buf[k], want.data() + off, part) == 0, "op %d kind %d rank %d peer %d", i, kind, r, peer);
            }
        }
    }
    std::printf("[PASS] 60 mixed ops across the sequence wrap\n");
}

// Several all-gathers in flight, two ahead of the reader, ranks submitting at different times.
void test_pipelined_rounds(size_t wave, uint64_t seed) {
    Setup s;
    s.min_bytes = 64u * KiB;
    s.wave_bytes = wave;
    s.initial_seq = UINT64_MAX - 7u;
    Cluster c(s);
    c.wire.jitter(seed);
    constexpr int kRounds = 24;
    std::array<std::thread, 4> gpu;
    const auto size_of = [](int i) { return size_t(1u + (i * 7) % 5) * 300u * KiB + size_t(i % 3); };
    for (int r = 0; r < 4; ++r) {
        gpu[size_t(r)] = std::thread([&, r] {
            const uint64_t first = c.cfg.initial_seq + 1u;
            const auto stage = [&](int i) {
                auto* ctrl = c.ctrl(r);
                CHECK(ring_host_wait_send_credit(ctrl, ctrl->gpu_seq_counter + 1u, 20000u), "credit");
                if (((i * 5 + r * 3) & 7) == 0) std::this_thread::sleep_for(std::chrono::microseconds(200)); // a late rank
                const auto p = part_of(size_of(i), uint64_t(i), r);
                uint64_t seq = 0u;
                CHECK(ring_host_try_stage_and_submit_bytes(ctrl, p.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP, p.size(), kRingFlagDefault, &seq), "submit");
                CHECK(seq == first + uint64_t(i), "sequence");
            };
            const auto take = [&](int i) {
                const uint64_t seq = first + uint64_t(i);
                CHECK(ring_host_wait_slot(c.ctrl(r), seq, 20000u), "wait");
                for (int k = 0; k < 3; ++k) {
                    const auto want = part_of(size_of(i), uint64_t(i), ring_peer_rank(r, k));
                    CHECK(std::memcmp(c.slot(r, seq).rx_buf[k], want.data(), want.size()) == 0, "round %d rank %d peer index %d", i, r, k);
                }
            };
            stage(0);
            for (int i = 0; i + 1 < kRounds; ++i) {
                stage(i + 1);
                take(i);
            }
            take(kRounds - 1);
        });
    }
    for (auto& t : gpu) t.join();
}

// Whatever a rank publishes is right, a failed op never returns its send credit, and every rank gets out.
void check_failed_op(Cluster& c, const Gather& g, int bad_rank) {
    for (int r = 0; r < 4; ++r) {
        auto& slot = c.slot(r, g.seq);
        const size_t first = ring4_ag_first(g.n);
        for (int k = 0; k < 3; ++k) {
            const auto& want = g.part[size_t(ring_peer_rank(r, k))];
            if (c.landed(r, g.seq, k, 0)) CHECK(std::memcmp(slot.rx_buf[k], want.data(), first) == 0, "published a wrong first half");
            if (c.landed(r, g.seq, k, 1)) CHECK(std::memcmp(slot.rx_buf[k] + first, want.data() + first, g.n - first) == 0, "published a wrong second half");
        }
        if (r == bad_rank || bad_rank < 0) {
            CHECK(c.fault(r) != 0u && slot.status != kRingStatusOk, "rank %d did not fault", r);
            CHECK(!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), g.seq), "rank %d returned the send credit of a failed op", r);
            uint64_t seq = 0u;
            CHECK(!ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 64u, 1u, kRingFlagDefault, &seq), "accepts work after a fault");
        }
    }
}

void test_failures() {
    size_t runs = 0u;
    // Rails free, in step, and in waves.
    for (const auto& [n, wave] : {std::pair{600u * KiB + 2u, size_t(0)}, std::pair{MiB + 10u, size_t(0)}, std::pair{MiB + 10u, 128u * KiB}}) {
        // Tokens, then three times each half in both directions, waves * 2 rails: fail every single post once.
        const size_t first = ring4_ag_first(n);
        const int posts = 2 + int(3u * 2u * (ring4_ag_waves(first, wave).count + ring4_ag_waves(n - first, wave).count));
        for (int nth = 1; nth <= posts; ++nth) {
            Setup s;
            s.wave_bytes = wave;
            s.initial_seq = UINT64_MAX;
            Cluster c(s);
            const int bad = nth & 3;
            c.wire.fail_post(bad, nth);
            Gather g = submit_ag(c, n, uint64_t(nth));
            CHECK(eventually([&] { return c.fault(bad) != 0u && c.proxy[size_t(bad)].stats().last_completed_seq == g.seq; }), "post %d", nth);
            CHECK(!ring_host_wait_slot(c.ctrl(bad), g.seq + 1u, 1u), "a wait after a fault");
            c.stop(); // what the engine does with the other ranks; they must not sit out their five seconds
            check_failed_op(c, g, bad);
            ++runs;
        }
    }
    // stop() in the middle of a wave, at every rank at once.
    {
        Setup s;
        s.wave_bytes = 64u * KiB;
        Cluster c(s);
        c.wire.hold([&](const Msg& m) { return hop_of(c, m) == 2; });
        Gather g = submit_ag(c, MiB + 10u, 1u);
        for (int r = 0; r < 4; ++r) { // the first hop is here, the second is stuck
            const int prev = ring_peer_index(r, (r + 3) & 3), next = ring_peer_index(r, (r + 1) & 3);
            CHECK(eventually([&] { return c.landed(r, g.seq, prev, 0) && c.landed(r, g.seq, next, 1); }), "first hop");
        }
        const auto t0 = Clock::now();
        c.stop();
        CHECK(Clock::now() - t0 < std::chrono::seconds(3), "stop() waits for the deadline");
        check_failed_op(c, g, -1);
    }
    std::printf("[PASS] %zu single post failures and a stop in mid-wave fail closed\n", runs);
}

// A neighbor that never sends: the five-second deadline ends the op.
void test_timeout() {
    Setup s;
    s.wave_bytes = 128u * KiB;
    Cluster c(s);
    c.wire.hold([&](const Msg& m) { return m.n != 0u && m.flag != 1u; }); // tokens pass, first waves do not
    Gather g = submit_ag(c, MiB, 1u);
    for (int r = 0; r < 4; ++r) {
        CHECK(eventually([&] { return c.proxy[size_t(r)].stats().last_completed_seq == g.seq; }), "rank %d hangs", r);
        CHECK((c.fault(r) & kRingStatusTimeout) == kRingStatusTimeout, "rank %d: fault %u", r, c.fault(r));
    }
    c.stop();
    check_failed_op(c, g, -1);
    std::printf("[PASS] a silent neighbor ends in a timeout fault\n");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("DS41_RING_RSAG_THREADS", "1", 1); // hundreds of proxies, no helper threads
    std::thread slow(test_timeout);           // five seconds of waiting next to the rest

    test_settings();
    test_waves();
    test_startup_agreement();
    test_only_the_allgather_moves();
    test_order_of_arrival();
    test_free_and_in_step();
    test_waves_cut_through();
    test_directions_are_independent();
    test_send_queue_bound();

    const size_t K = kPairwise;
    test_exact(2u * MiB,
               {64u, 40u * KiB, 64u * KiB - 1u, 64u * KiB, 64u * KiB + 1u, 128u * KiB + 1u, 256u * KiB, 256u * KiB + 2u, K - 1u, K, K + 1u,
                K + 8193u, 768u * KiB + 17u, MiB, MiB + 1u, 1536u * KiB + 3u, 2u * MiB - 1u, 2u * MiB},
               {{0u, 0u}, {64u * KiB, 0u}, {128u * KiB, 0u}, {256u * KiB, 0u}, {0u, 64u * KiB}, {64u * KiB, 64u * KiB}, {64u * KiB, 128u * KiB}},
               0x1234567u);
    std::printf("[PASS] exact up to 2 MiB, all settings\n");
    test_exact(12u * MiB, {K + 1u, MiB, 4u * MiB, 4u * MiB + 3u, 8u * MiB, 8u * MiB + 1u, 12u * MiB - 5u, 12u * MiB},
               {{0u, 0u}, {0u, 2u * MiB}, {64u * KiB, 2u * MiB}, {0u, 1u * MiB}}, 0x7654321u);
    std::printf("[PASS] exact up to 12 MiB, 1 and 2 MiB waves\n");

    test_mixed_ops(0xABCDEFu);
    for (size_t wave : {size_t(0), 64u * KiB, 256u * KiB}) test_pipelined_rounds(wave, 0x99u + wave);
    std::printf("[PASS] pipelined rounds with late ranks\n");
    test_failures();
    slow.join();
    std::printf("[ALL PASS] test_ring4_ag_host (%llu checks, 0 bit differences)\n", static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
