#pragma once

// Three GpuDirectRingProxy instances on the triangle, in one process. Shared by test_ring3_host.cpp and
// test_tp3_moe_2wave_host.cpp.

#include "ds41_gpu_direct_ring.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

namespace ring3_test {

using namespace ds41::comm;

inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint64_t mix(uint64_t seed, int rank, size_t i) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t(rank) + 1) * 0xBF58476D1CE4E5B9ull ^
                 (uint64_t(i) + 1) * 0x94D049BB133111EBull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Wide exponent range, so a different summation order changes the result often.
inline float value(uint64_t seed, int rank, size_t i) {
    const uint64_t x = mix(seed, rank, i);
    if (i % 17 == 0) return (x & 1u) ? -0.0f : 0.0f;
    const float m = 1.0f + float(x & 0x7FFFFFu) / 8388608.0f;
    return std::ldexp((x >> 40) & 1u ? -m : m, int((x >> 48) % 25) - 12);
}

inline uint8_t byte_value(uint64_t seed, int src, int dst, size_t i) { return uint8_t(mix(seed, src * 4 + dst, i) >> 24); }

inline float ref_sum(uint64_t seed, size_t i) {
    const float s01 = value(seed, 0, i) + value(seed, 1, i);
    return s01 + value(seed, 2, i);
}

// By default a write lands at once and its completion is ready. With start_async() the six queue pairs of
// each rank deliver on their own: in order within a queue pair, in any order between them, and the payload
// is read when it is sent, as a NIC does.
struct DirectFabric {
    using Clock = std::chrono::steady_clock;
    struct Cqe {
        uint64_t wr_id;
        Clock::time_point ready;
    };
    struct Write {
        int src, dst;
        uint32_t rail;
        size_t loff, roff, n, foff;
        uint64_t seq, wr_id;
    };
    struct Rank {
        GpuDirectRingControl* ctrl = nullptr;
        std::mutex mtx;
        std::deque<Cqe> cq[3][2]; // [dst][rail]
    };
    std::array<Rank, 3> ranks;
    std::atomic<uint64_t> payload_bytes{0};
    std::atomic<uint64_t> early_writes{0}; // payload written before the receiver entered that seq
    std::atomic<uint64_t> overwrites{0};   // payload written over one that its receiver had not released
    std::atomic<bool> drop_rail1{false};
    std::atomic<uint64_t> second_sender{0}; // payload from `next` before the one from `prev` had landed
    size_t bulk_bytes = SIZE_MAX;
    std::atomic<int> cqe_delay_us{0};
    std::atomic<int> cq_error_rank{-1};    // its completion queues report an error
    std::atomic<int> fail_rank{-1};        // posts of this rank fail from number `fail_at` on
    std::atomic<int> fail_at{0};
    std::array<std::atomic<int>, 3> posts{};
    std::function<bool(const Write&)> lose; // set before any traffic: such a write never arrives and never completes

    ~DirectFabric() { stop_async(); }
    void start_async(uint64_t seed) {
        async_ = true;
        nic_ = std::thread([this, seed] {
            for (uint64_t step = 0; async_; ++step) {
                Write w{};
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(wire_mtx_);
                    const uint64_t first = mix(seed, 0, step);
                    for (uint64_t i = 0; i < 18 && !found; ++i) {
                        auto& q = wire_[(first + i) % 18];
                        if (q.empty()) continue;
                        w = q.front();
                        q.pop_front();
                        found = true;
                    }
                }
                if (!found) { std::this_thread::yield(); continue; }
                if (mix(seed, 1, step) % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(mix(seed, 2, step) % 60));
                deliver(w);
            }
        });
    }
    void stop_async() {
        async_ = false;
        if (nic_.joinable()) nic_.join();
    }

    bool write(int src, int dst, uint32_t rail, size_t loff, size_t roff, size_t n, size_t foff, uint64_t seq,
               uint64_t wr_id) {
        const size_t cap = ranks[dst].ctrl->slab_bytes;
        if (loff + n > cap || roff + n > cap || foff + 8 > cap || rail > 1u) return false;
        if (rail == 1u && drop_rail1.load()) return false;
        const int nr = posts[size_t(src)]++;
        if (fail_rank == src && nr >= fail_at) return false;
        const Write w{src, dst, rail, loff, roff, n, foff, seq, wr_id};
        if (lose && lose(w)) return true;
        if (!async_) {
            deliver(w);
            return true;
        }
        std::lock_guard<std::mutex> lk(wire_mtx_);
        wire_[size_t((src * 3 + dst) * 2) + rail].push_back(w);
        return true;
    }
    void deliver(const Write& w) {
        auto* s = reinterpret_cast<uint8_t*>(ranks[w.src].ctrl);
        auto* d = reinterpret_cast<uint8_t*>(ranks[w.dst].ctrl);
        if (w.n > 0) {
            const GpuDirectRingSlot& slot =
                ranks[w.dst].ctrl->slots[ring_slot_index(w.seq, ranks[w.dst].ctrl->initial_seq)];
            if (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_ready_seq), w.seq)) ++early_writes;
            if (!ring_seq_reached(ring_host_load_acquire(&slot.rx_consumed_seq), w.seq - kGpuDirectRingSlots)) ++overwrites;
            if (w.n >= bulk_bytes && w.src == (w.dst + 1) % 3 &&
                (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][0].seq), w.seq) ||
                 !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][1].seq), w.seq))) ++second_sender;
            payload_bytes += w.n;
            std::memcpy(d + w.roff, s + w.loff, w.n);
        }
        ring_host_store_release(reinterpret_cast<uint64_t*>(d + w.foff), w.seq);
        std::lock_guard<std::mutex> lk(ranks[w.src].mtx);
        ranks[w.src].cq[w.dst][w.rail].push_back({w.wr_id, Clock::now() + std::chrono::microseconds(cqe_delay_us.load())});
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int max) {
        if (cq_error_rank == src) return -1;
        std::lock_guard<std::mutex> lk(ranks[src].mtx);
        auto& q = ranks[src].cq[dst][rail];
        int n = 0;
        for (; n < max && !q.empty() && (cqe_delay_us == 0 || q.front().ready <= Clock::now()); ++n) {
            out[n] = q.front().wr_id;
            q.pop_front();
        }
        return n;
    }

private:
    std::atomic<bool> async_{false};
    std::mutex wire_mtx_;
    std::array<std::deque<Write>, 18> wire_; // [src][dst][rail]
    std::thread nic_;
};

// One cable of the triangle, seen from `self`.
class Link {
public:
    Link(DirectFabric& df, InProcessDirect4Fabric& pf, int self, int peer, size_t cap)
        : df_(df), pf_(pf), self_(self), peer_(peer), tx_(cap), rx_(cap) {}
    uint8_t* direct_wire_send_ptr() noexcept { return tx_.data(); }
    uint8_t* direct_wire_recv_ptr() noexcept { return rx_.data(); }
    size_t direct_wire_capacity_bytes() const noexcept { return tx_.size(); }
    size_t stripe_threshold_bytes() const noexcept { return kSingleRailThresholdBytes; }
    bool post_exchange_full_duplex(size_t n, uint32_t seq, bool dual = false) {
        x_ = RingPeerTransfer{};
        x_.peer_rank = peer_;
        x_.tx_ptr = tx_.data();
        x_.rx_ptr = rx_.data();
        x_.tx_bytes = x_.rx_bytes = x_.wire_bytes = n;
        x_.seq = seq;
        x_.dual_rail = dual;
        return pf_.post_pair(self_, x_);
    }
    bool wait_exchange_full_duplex() { return pf_.wait_pair(self_, x_); }
    bool direct_slab_ready() const noexcept { return true; }
    bool post_direct_write_with_flag(uint32_t rail, size_t loff, size_t roff, size_t n, size_t foff, uint64_t seq,
                                     uint64_t wr_id) {
        return df_.write(self_, peer_, rail, loff, roff, n, foff, seq, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* out, int max) { return df_.poll(self_, peer_, rail, out, max); }

private:
    DirectFabric& df_;
    InProcessDirect4Fabric& pf_;
    int self_, peer_;
    std::vector<uint8_t> tx_, rx_;
    RingPeerTransfer x_{};
};

struct Cluster3 {
    DirectFabric direct_fabric;
    InProcessDirect4Fabric pair_fabric{1u << 20};
    std::array<GpuDirectRingAllocator, 3> slabs;
    std::array<std::unique_ptr<Link>, 3> next, prev;
    std::array<RdmaDirect4MeshT<Link>, 3> mesh;
    std::array<GpuDirectRingProxy, 3> proxy;
    bool direct;

    Cluster3(bool direct_mr, size_t tx, size_t rx, size_t aux, uint64_t initial_seq = 0, size_t gate_bytes = 65536,
             bool shared_port = false)
        : direct(direct_mr) {
        for (int r = 0; r < 3; ++r) {
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.world_size = 3;
            c.slot_tx_bytes = tx;
            c.slot_rx_bytes = rx;
            c.slot_aux_bytes = aux;
            c.initial_seq = initial_seq;
            CHECK(slabs[r].allocate_ring_slab(c), "slab rank %d", r);
            direct_fabric.ranks[r].ctrl = slabs[r].control_host();
        }
        for (int r = 0; r < 3; ++r) {
            // Small wire buffers force the two-sided path to chunk.
            next[r] = std::make_unique<Link>(direct_fabric, pair_fabric, r, (r + 1) % 3, 100000u);
            prev[r] = std::make_unique<Link>(direct_fabric, pair_fabric, r, (r + 2) % 3, 100000u);
            CHECK(mesh[r].init(r, 3, std::array<Link*, 2>{next[r].get(), prev[r].get()}.data(), shared_port), "mesh rank %d", r);
            GpuDirectRingProxyConfig pc{};
            pc.rank = r;
            pc.world_size = 3;
            pc.initial_seq = initial_seq;
            pc.enable_direct_mr = direct_mr;
            pc.pairwise_min_bytes = gate_bytes;
            pc.idle_spin_ns = kGpuDirectRingIdleSpinNs;
            CHECK(proxy[r].start(slabs[r].control_host(), &mesh[r], pc), "proxy rank %d", r);
            CHECK(proxy[r].direct_mr_active() == direct_mr, "direct flag");
        }
    }
    ~Cluster3() {
        pair_fabric.abort_all();
        for (auto& p : proxy) p.stop();
        direct_fabric.stop_async(); // before the slabs go
    }
    GpuDirectRingControl* ctrl(int r) { return slabs[r].control_host(); }
    GpuDirectRingSlot& next_slot(int r) {
        return ctrl(r)->slots[ring_slot_index(ctrl(r)->gpu_seq_counter + 1, ctrl(r)->initial_seq)];
    }
};

inline void on_ranks(const std::function<void(int)>& fn) {
    std::array<std::thread, 3> t;
    for (int r = 0; r < 3; ++r) t[r] = std::thread(fn, r);
    for (auto& x : t) x.join();
}

// A completed op. The slot is released to the producer and the peers when this goes out of scope.
struct Held {
    GpuDirectRingControl* ctrl;
    uint64_t seq;
    GpuDirectRingSlot& slot;
    Held(GpuDirectRingControl* c, uint64_t s) : ctrl(c), seq(s), slot(c->slots[ring_slot_index(s, c->initial_seq)]) {}
    Held(const Held&) = delete;
    Held& operator=(const Held&) = delete;
    ~Held() { ring_host_release_slot(ctrl, seq); }
};

} // namespace ring3_test
