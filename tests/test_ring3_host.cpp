// Host tests for the world_size 3 ring (ds41_gpu_direct_ring.hpp, GpuDirectRingProxy) and the
// host-side mesh helpers (ds41_mesh3.hpp).
//
// Three proxies run against each other over two transports:
//   two-sided  RdmaDirect4MeshT::exchange_round over in-process pair channels
//   direct     RdmaDirect4MeshT Direct-MR writes into the peers' slabs
// Every result is compared with a reference computed from the inputs, not with another rank.

#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

using namespace ds41::comm;

namespace {

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL [%s:%d] %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

uint64_t mix(uint64_t seed, int rank, size_t i) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull ^ (uint64_t(rank) + 1) * 0xBF58476D1CE4E5B9ull ^
                 (uint64_t(i) + 1) * 0x94D049BB133111EBull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Wide exponent range, so a different summation order changes the result often.
float value(uint64_t seed, int rank, size_t i) {
    const uint64_t x = mix(seed, rank, i);
    if (i % 17 == 0) return (x & 1u) ? -0.0f : 0.0f;
    const float m = 1.0f + float(x & 0x7FFFFFu) / 8388608.0f;
    return std::ldexp((x >> 40) & 1u ? -m : m, int((x >> 48) % 25) - 12);
}

uint8_t byte_value(uint64_t seed, int src, int dst, size_t i) { return uint8_t(mix(seed, src * 4 + dst, i) >> 24); }

float ref_sum(uint64_t seed, size_t i) {
    const float s01 = value(seed, 0, i) + value(seed, 1, i);
    return s01 + value(seed, 2, i);
}

struct DirectFabric {
    struct Rank {
        GpuDirectRingControl* ctrl = nullptr;
        std::mutex mtx;
        std::deque<uint64_t> cq[3][2]; // [dst][rail]
    };
    std::array<Rank, 3> ranks;
    std::atomic<uint64_t> payload_bytes{0};
    std::atomic<uint64_t> early_writes{0}; // payload written before the receiver entered that seq
    std::atomic<uint64_t> overwrites{0};   // payload written over one that its receiver had not released
    std::atomic<bool> drop_rail1{false};
    std::atomic<uint64_t> second_sender{0}; // payload from `next` before the one from `prev` had landed
    size_t bulk_bytes = SIZE_MAX;

    bool write(int src, int dst, uint32_t rail, size_t loff, size_t roff, size_t n, size_t foff, uint64_t seq,
               uint64_t wr_id) {
        auto* s = reinterpret_cast<uint8_t*>(ranks[src].ctrl);
        auto* d = reinterpret_cast<uint8_t*>(ranks[dst].ctrl);
        const size_t cap = ranks[dst].ctrl->slab_bytes;
        if (loff + n > cap || roff + n > cap || foff + 8 > cap || rail > 1u) return false;
        if (rail == 1u && drop_rail1.load()) return false;
        if (n > 0) {
            const GpuDirectRingSlot& slot =
                ranks[dst].ctrl->slots[ring_slot_index(seq, ranks[dst].ctrl->initial_seq)];
            if (!ring_seq_reached(ring_host_load_acquire(&slot.gpu_ready_seq), seq)) ++early_writes;
            if (!ring_seq_reached(ring_host_load_acquire(&slot.rx_consumed_seq), seq - kGpuDirectRingSlots)) ++overwrites;
            if (n >= bulk_bytes && src == (dst + 1) % 3 &&
                (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][0].seq), seq) ||
                 !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[1][1].seq), seq))) ++second_sender;
            payload_bytes += n;
            std::memcpy(d + roff, s + loff, n);
        }
        ring_host_store_release(reinterpret_cast<uint64_t*>(d + foff), seq);
        std::lock_guard<std::mutex> lk(ranks[src].mtx);
        ranks[src].cq[dst][rail].push_back(wr_id);
        return true;
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int max) {
        std::lock_guard<std::mutex> lk(ranks[src].mtx);
        auto& q = ranks[src].cq[dst][rail];
        int n = 0;
        for (; n < max && !q.empty(); ++n) {
            out[n] = q.front();
            q.pop_front();
        }
        return n;
    }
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
    }
    GpuDirectRingControl* ctrl(int r) { return slabs[r].control_host(); }
    GpuDirectRingSlot& next_slot(int r) {
        return ctrl(r)->slots[ring_slot_index(ctrl(r)->gpu_seq_counter + 1, ctrl(r)->initial_seq)];
    }
};

void on_ranks(const std::function<void(int)>& fn) {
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

// Stages `fill(tx_buf)`, submits and waits.
Held run_op(Cluster3& c, int r, GpuDirectRingOp op, size_t elems, uint32_t dtype,
                          const std::function<void(uint8_t*)>& fill) {
    GpuDirectRingControl* ctrl = c.ctrl(r);
    CHECK(ring_host_wait_send_credit(ctrl, ctrl->gpu_seq_counter + 1), "send credit rank %d", r);
    GpuDirectRingSlot& slot = c.next_slot(r);
    fill(slot.tx_buf);
    uint64_t seq = 0;
    CHECK(ring_host_try_submit_slot(ctrl, op, elems, dtype, kRingFlagRsbalDualRail, &seq), "submit rank %d", r);
    CHECK(ring_host_wait_slot(ctrl, seq), "wait rank %d op %u fault %u", r, unsigned(op), ctrl->fault);
    return Held(ctrl, seq);
}

void check_allreduce_f32(Cluster3& c, size_t n, uint64_t seed) {
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, 4, [&](uint8_t* tx) {
            for (size_t i = 0; i < n; ++i) reinterpret_cast<float*>(tx)[i] = value(seed, r, i);
        });
        std::vector<float> out(n);
        ring_host_reduce4_f32(held.slot, r, out.data(), nullptr, n);
        for (size_t i = 0; i < n; ++i) {
            CHECK(bits(out[i]) == bits(ref_sum(seed, i)), "f32 rank %d n %zu i %zu", r, n, i);
        }
    });
}

void check_allreduce_bf16(Cluster3& c, size_t n, uint64_t seed) {
    const auto in = [&](int r, size_t i) { return float_to_bf16_rn(value(seed, r, i)); };
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, n, 2, [&](uint8_t* tx) {
            for (size_t i = 0; i < n; ++i) reinterpret_cast<uint16_t*>(tx)[i] = in(r, i);
        });
        std::vector<uint16_t> out(n);
        ring_host_reduce4_bf16(held.slot, r, out.data(), nullptr, n);
        for (size_t i = 0; i < n; ++i) {
            const float s = (bf16_to_float(in(0, i)) + bf16_to_float(in(1, i))) + bf16_to_float(in(2, i));
            CHECK(out[i] == float_to_bf16_rn(s), "bf16 rank %d n %zu i %zu", r, n, i);
        }
    });
}

void check_rsag(Cluster3& c, size_t n, uint64_t seed) {
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, 4, [&](uint8_t* tx) {
            for (size_t i = 0; i < n; ++i) reinterpret_cast<float*>(tx)[i] = value(seed, r, i);
        });
        std::vector<uint16_t> out(n);
        ring_host_unpack_bf16ag(held.slot, r, nullptr, out.data(), n);
        for (size_t i = 0; i < n; ++i) {
            CHECK(out[i] == float_to_bf16_rn(ref_sum(seed, i)), "rsag rank %d n %zu i %zu", r, n, i);
        }
    });
}

// Each rank owns `third` elements; its slice of rank q's input starts at q * third.
void check_prefill_rs(Cluster3& c, size_t third, uint64_t seed) {
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, third, 4, [&](uint8_t* tx) {
            for (int k = 0; k < 2; ++k) {
                const size_t base = size_t(ring_peer_rank(r, k, 3)) * third;
                for (size_t i = 0; i < third; ++i) {
                    reinterpret_cast<float*>(tx)[size_t(k) * third + i] = value(seed, r, base + i);
                }
            }
        });
        const size_t base = size_t(r) * third;
        std::vector<float> own(third);
        for (size_t i = 0; i < third; ++i) own[i] = value(seed, r, base + i);
        std::vector<uint16_t> out(third);
        ring_host_reduce_rs_f32_to_bf16(held.slot, r, own.data(), out.data(), third);
        for (size_t i = 0; i < third; ++i) {
            CHECK(out[i] == float_to_bf16_rn(ref_sum(seed, base + i)), "rs rank %d third %zu i %zu", r, third, i);
        }
    });
}

void check_allgather(Cluster3& c, GpuDirectRingOp op, size_t elems, uint32_t dtype, uint64_t seed) {
    const size_t bytes = elems * dtype;
    on_ranks([&](int r) {
        const Held held = run_op(c, r, op, elems, dtype, [&](uint8_t* tx) {
            for (size_t i = 0; i < bytes; ++i) tx[i] = byte_value(seed, r, 3, i);
        });
        std::vector<uint8_t> out(3 * bytes);
        ring_host_unpack_allgather_bytes(held.slot, r, out.data(), bytes, bytes);
        for (int p = 0; p < 3; ++p) {
            for (size_t i = 0; i < bytes; ++i) {
                CHECK(out[size_t(p) * bytes + i] == byte_value(seed, p, 3, i), "ag rank %d from %d i %zu", r, p, i);
            }
        }
    });
}

void check_alltoall(Cluster3& c, size_t rows, uint32_t row_bytes, uint64_t seed) {
    const size_t bytes = rows * row_bytes;
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::ALLTOALL_FP8_1HOP, rows, row_bytes, [&](uint8_t* tx) {
            for (int d = 0; d < 3; ++d) {
                for (size_t i = 0; i < bytes; ++i) tx[size_t(d) * bytes + i] = byte_value(seed, r, d, i);
            }
        });
        std::vector<uint8_t> out(3 * bytes);
        ring_host_unpack_alltoall_bytes(held.slot, r, out.data(), bytes);
        for (int p = 0; p < 3; ++p) {
            for (size_t i = 0; i < bytes; ++i) {
                CHECK(out[size_t(p) * bytes + i] == byte_value(seed, p, r, i), "a2a rank %d from %d i %zu", r, p, i);
            }
        }
    });
}

void check_bcast(Cluster3& c, size_t bytes, uint64_t seed) {
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, bytes, 1, [&](uint8_t* tx) {
            for (size_t i = 0; r == 0 && i < bytes; ++i) tx[i] = byte_value(seed, 0, 3, i);
        });
        if (r == 0) return;
        const uint8_t* rx = held.slot.rx_buf[ring_peer_index(r, 0, 3)];
        for (size_t i = 0; i < bytes; ++i) CHECK(rx[i] == byte_value(seed, 0, 3, i), "bcast rank %d i %zu", r, i);
    });
}

// Rank 2 stages one part per peer, in peer order. Ranks 0 and 1 stage nothing and get their own part only.
void check_qtail(Cluster3& c, size_t n, uint64_t seed) {
    const auto in = [&](int owner, size_t i) { return uint16_t(mix(seed, owner, i) >> 40); };
    on_ranks([&](int r) {
        const Held held = run_op(c, r, GpuDirectRingOp::QTAIL_ROOT2_BF16, n, 2, [&](uint8_t* tx) {
            for (int k = 0; r == 2 && k < 2; ++k) {
                for (size_t i = 0; i < n; ++i) reinterpret_cast<uint16_t*>(tx)[size_t(k) * n + i] = in(ring_peer_rank(2, k, 3), i);
            }
        });
        if (r == 2) return;
        const auto* rx = reinterpret_cast<const uint16_t*>(held.slot.rx_buf[ring_peer_index(r, 2, 3)]);
        for (size_t i = 0; i < n; ++i) CHECK(rx[i] == in(r, i), "qtail rank %d n %zu i %zu", r, n, i);
        // Nothing comes from the other receiver, not even a flag.
        const int k = ring_peer_index(r, 1 - r, 3);
        CHECK(!c.direct || held.slot.peer_rx_flag[k][0].seq != held.seq, "qtail rank %d heard from rank %d", r, 1 - r);
    });
}

void test_routing() {
    for (int world : {3, 4}) {
        for (int r = 0; r < world; ++r) {
            for (int k = 0; k < world - 1; ++k) {
                const int p = ring_peer_rank(r, k, world);
                CHECK(p == ds41::tp::peer_rank(r, k, world), "layout header disagrees");
                CHECK(ring_peer_index(r, p, world) == k && ds41::tp::peer_index(r, p, world) == k, "inverse");
                // Index of this rank on its peer: symmetric for K4, mirrored for K3.
                CHECK(ring_peer_index(p, r, world) == (world == 3 ? 1 - k : k), "remote index");
                if (world == 4) CHECK(p == ring_peer_rank(r, k) && p == (r ^ (k + 1)), "TP4 order changed");
            }
        }
    }
    CHECK(ring_world_supported(3) && ring_world_supported(4) && !ring_world_supported(2) && !ring_world_supported(5),
          "worlds");
    // One-to-all ops: who sends, and which world has them. The first part in rank 2's send slot is for rank 0.
    for (uint32_t op = 0; op <= 14; ++op) {
        const auto o = static_cast<GpuDirectRingOp>(op);
        const bool bcast = o == GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, qtail = o == GpuDirectRingOp::QTAIL_ROOT2_BF16;
        CHECK(ring_op_root(o) == (bcast ? 0 : qtail ? 2 : -1), "root of op %u", op);
        CHECK(ring_op_needs_three_ranks(o) == qtail && !(ring_op_needs_three_ranks(o) && ring_op_needs_four_ranks(o)), "world of op %u", op);
    }
    CHECK(ring_peer_rank(2, 0, 3) == 0 && ring_peer_rank(2, 1, 3) == 1, "part order of the query heads");
    CHECK(ring3_op_uses_direct_peer_flags(GpuDirectRingOp::QTAIL_ROOT2_BF16, 6 * 512 * 6, 1u << 20), "completes by peer flag");
    GpuDirectRingSlot four{};
    four.op = GpuDirectRingOp::QTAIL_ROOT2_BF16;
    four.elem_count = 6 * 512 * 6;
    GpuDirectRingControl ctrl4{};
    ctrl4.direct_mr_enabled = 1u;
    ctrl4.world_size = 4u;
    CHECK(!ring_slot_uses_direct_peer_flags(&ctrl4, &four), "four ranks have no such op");
    CHECK(ring_host_payload_bytes(four, 2, 3) == 6u * 512u * 6u * 2u, "bytes per receiver");
    std::printf("[PASS] test_routing\n");
}

// The op of a decode AllReduce, per site. The producer of a Direct-MR op, its wait and the fallback AllReduce all ask
// select_ring_direct_mode with this threshold (ClusterMesh::ring_dispatch_config).
bool two_rounds(int world, const DecodeRsagMinBytes& t, RingArSite site, size_t m) {
    const RingDispatchConfig cfg{true, true, world, 512u * 5120u, t.min_elems(site), true, true};
    CHECK(select_ring_direct_mode(cfg, m * 5120u, false) == RingDispatchMode::RING_ALLREDUCE_F32, "FP32 stays on one hop");
    const RingDispatchMode mode = select_ring_direct_mode(cfg, m * 5120u, true);
    CHECK(mode != RingDispatchMode::FALLBACK_HOST_SYNC, "ring");
    return mode == RingDispatchMode::RING_RS_F32_AG_BF16;
}
void test_rsag_threshold_per_site() {
    // How the engine read the only threshold before there was one per site.
    const auto before = [](int world, const char* env, const char* old_env) {
        size_t bytes = world == 3 ? 524288u : 65536u;
        const char* e = env && env[0] ? env : old_env;
        if (e && e[0] && std::atoll(e) >= 64) bytes = size_t(std::atoll(e));
        return (bytes + 3u) / 4u;
    };
    const RingArSite all[] = {RingArSite::Other, RingArSite::Attention, RingArSite::Moe};
    // Defaults: the first row count with two rounds. 64 KiB is 3.2 rows, 327680 B is 16 rows, 524288 B is 25.6 rows.
    for (int world : {3, 4}) {
        const DecodeRsagMinBytes t = decode_rsag_min_bytes(world, nullptr, nullptr, nullptr);
        for (size_t m = 1; m <= 64; ++m) {
            CHECK(two_rounds(world, t, RingArSite::Attention, m) == (m >= (world == 3 ? 16u : 4u)), "attention, world %d M %zu", world, m);
            CHECK(two_rounds(world, t, RingArSite::Moe, m) == (m >= (world == 3 ? 26u : 4u)), "MoE, world %d M %zu", world, m);
            CHECK(two_rounds(world, t, RingArSite::Other, m) == two_rounds(world, t, RingArSite::Moe, m), "draft model, M %zu", m);
        }
    }
    // Without DS41_DECODE_RSAG_MIN_BYTES_ATTN nothing changes for four ranks, and only attention for three.
    const char* const values[] = {nullptr, "", "0", "63", "64", "20480", "65535", "65537", "163841", "286720", "524288", "9000000000", "x", "-5"};
    for (const char* v : values) for (const char* old_v : {(const char*)nullptr, "", "122880", "7"}) for (const char* attn : {(const char*)nullptr, "", "63", "-1", "x"}) {
        for (int world : {3, 4}) {
            const DecodeRsagMinBytes t = decode_rsag_min_bytes(world, v, old_v, attn);
            for (RingArSite site : all) {
                if (world == 3 && site == RingArSite::Attention) {
                    CHECK(t.at(site) == 327680u, "three ranks do not take the shared value");
                    continue;
                }
                RingDispatchConfig old_cfg{true, true, world, 512u * 5120u, before(world, v, old_v), true, true};
                for (size_t m = 1; m <= 512; ++m) {
                    const bool was = select_ring_direct_mode(old_cfg, m * 5120u, true) == RingDispatchMode::RING_RS_F32_AG_BF16;
                    CHECK(two_rounds(world, t, site, m) == was, "world %d, value %s, M %zu", world, v ? v : "unset", m);
                }
            }
        }
    }
    // Set: attention only, at both world sizes.
    for (int world : {3, 4}) {
        const DecodeRsagMinBytes base = decode_rsag_min_bytes(world, nullptr, nullptr, nullptr);
        for (const auto& [text, first] : {std::pair<const char*, size_t>{"286720", 14}, {"327680", 16}, {"327681", 17}, {"524288", 26}, {"64", 1}}) {
            const DecodeRsagMinBytes t = decode_rsag_min_bytes(world, nullptr, nullptr, text);
            CHECK(t.shared == base.shared && t.at(RingArSite::Moe) == base.shared && t.at(RingArSite::Other) == base.shared, "shared value");
            for (size_t m = 1; m <= 64; ++m) CHECK(two_rounds(world, t, RingArSite::Attention, m) == (m >= first), "%s, M %zu", text, m);
        }
    }
    CHECK(decode_rsag_min_bytes(4, "9000000000", nullptr, "4294967296").shared == UINT32_MAX, "saturates");
    CHECK(decode_rsag_min_bytes(4, "9000000000", nullptr, "4294967296").attn == UINT32_MAX, "saturates");

    // Ranks with different values agree on the larger one, each threshold for itself.
    ClusterCollectiveCaps caps[3], agreed{};
    const char* const attn[3] = {"286720", nullptr, "524288"};
    for (int r = 0; r < 3; ++r) {
        const DecodeRsagMinBytes t = decode_rsag_min_bytes(3, r == 1 ? "655360" : nullptr, nullptr, attn[r]);
        caps[r].decode_rsag_min_bytes = t.shared;
        caps[r].decode_rsag_min_bytes_attn = t.attn;
    }
    bool mismatch = false;
    CHECK(agree_cluster_collective_caps(caps, 3, &agreed, &mismatch) && mismatch, "agreement");
    CHECK(agreed.decode_rsag_min_bytes == 655360u && agreed.decode_rsag_min_bytes_attn == 524288u, "max of the ranks");
    caps[1] = caps[2] = caps[0];
    CHECK(agree_cluster_collective_caps(caps, 3, &agreed, &mismatch) && !mismatch && agreed == caps[0], "equal ranks");
    ++caps[2].decode_rsag_min_bytes_attn;
    CHECK(agree_cluster_collective_caps(caps, 3, &agreed, &mismatch) && mismatch, "a different attention value is a mismatch");
    // A build from before the second threshold sends a record of the same size with another magic.
    caps[2].magic = 0x43415036u;
    CHECK(!agree_cluster_collective_caps(caps, 3, &agreed, &mismatch), "older build");

    // DS41_RING_WAIT_L2PF_AFTER_R1: off unless it is 1, three ranks only.
    for (int world = 1; world <= 4; ++world) {
        CHECK(ring_wait_l2pf_after_r1(world, "1") == (world == 3), "world %d", world);
        for (const char* off : {(const char*)nullptr, "", "0", "off", "2"}) CHECK(!ring_wait_l2pf_after_r1(world, off), "off");
    }
    std::printf("[PASS] test_rsag_threshold_per_site\n");
}

void test_third_partition() {
    for (size_t n = 1; n < 20000; n = n < 70 ? n + 1 : n * 3 / 2 + 1) {
        const RingQuarterPartition p = ring_make_partition(n, 3);
        CHECK(p.q_off[0] == 0 && p.q_off[1] == p.q_len[0] && p.q_off[2] == p.q_len[0] + p.q_len[1], "gap n %zu", n);
        CHECK(p.q_off[2] + p.q_len[2] == n && p.q_off[1] % 64 == 0 && p.q_off[2] % 64 == 0, "tiling n %zu", n);
        CHECK(p.q_len[2] >= p.q_len[0] && p.q_len[2] - p.q_len[0] < 192, "balance n %zu", n);
        const RingQuarterPartition a = ring_make_partition(n, 4), b = ring_make_quarter_partition(n);
        CHECK(std::memcmp(&a, &b, sizeof(a)) == 0, "four parts must match the device partition, n %zu", n);
        const RingRankPartition<3> w3(n); // what the CUDA kernels use
        const RingRankPartition<4> w4(n);
        for (int q = 0; q < 3; ++q) CHECK(w3.off(q) == p.q_off[q] && w3.len(q) == p.q_len[q], "device thirds, n %zu", n);
        for (int q = 0; q < 4; ++q) CHECK(w4.off(q) == a.q_off[q] && w4.len(q) == a.q_len[q], "device quarters, n %zu", n);
        CHECK((p.q_len[0] == 0) == (n < ring_rsag_floor(3)), "RSAG floor, n %zu", n);
    }
    // M hidden rows: every part, and each rail's half of it, is a whole number of cache lines. Rounding
    // to 4 elements put the second part of M = 2 at 3412, which traps a 16-byte load of BF16 values.
    CHECK(ring_make_partition(2 * 5120, 3).q_off[1] == 3392, "M = 2");
    for (size_t m = 1; m <= 1024; ++m) {
        const RingQuarterPartition p = ring_make_partition(m * 5120, 3);
        for (int q = 0; q < 3; ++q) {
            CHECK(p.q_len[q] > 0 && p.q_len[q] / 2 * sizeof(uint16_t) % 64 == 0 && p.q_off[q] * sizeof(uint16_t) % 128 == 0,
                  "M %zu part %d: offset %zu length %zu", m, q, p.q_off[q], p.q_len[q]);
        }
    }
    // Proxy and GPU decide from this one function whether an op completes through peer flags.
    const size_t rx = size_t(12) << 20;
    CHECK(ring3_op_uses_direct_peer_flags(GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 192 * 5120, rx), "RSAG fits");
    CHECK(!ring3_op_uses_direct_peer_flags(GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 1024 * 5120, rx), "RSAG too big");
    CHECK(!ring3_op_uses_direct_peer_flags(GpuDirectRingOp::ALLGATHER_FP8_1HOP, 64, rx), "FP8 AG is two-sided");
    std::printf("[PASS] test_third_partition\n");
}

void test_setup_bounds() {
    GpuDirectRingAllocator slab;
    GpuDirectRingSlabConfig c{};
    c.slot_tx_bytes = c.slot_rx_bytes = c.slot_aux_bytes = 4096;
    c.world_size = 3;
    c.rank = 3;
    CHECK(!slab.allocate_ring_slab(c), "rank 3 of 3");
    c.rank = 2;
    c.world_size = 5;
    CHECK(!slab.allocate_ring_slab(c), "world 5");
    c.world_size = 4;
    CHECK(slab.allocate_ring_slab(c), "world 4");
    const uint64_t bytes4 = slab.control_host()->slab_bytes;
    CHECK(slab.control_host()->slots[0].rx_buf[2] != nullptr, "TP4 keeps three rx buffers");
    c.world_size = 3;
    CHECK(slab.allocate_ring_slab(c), "world 3");
    for (const auto& s : slab.control_host()->slots) CHECK(s.rx_buf[1] && !s.rx_buf[2], "TP3 has two rx buffers");
    CHECK(slab.control_host()->slab_bytes == bytes4 - 3u * 4096u, "one rx buffer less per slot");

    // Capacities that round to the same pages still give different op modes and RSAG offsets.
    const auto checksum = [](size_t tx, size_t rx, size_t aux, int rank) {
        GpuDirectRingAllocator a;
        GpuDirectRingSlabConfig s{};
        s.slot_tx_bytes  = tx;
        s.slot_rx_bytes  = rx;
        s.slot_aux_bytes = aux;
        s.world_size     = 3;
        s.rank           = rank;
        CHECK(a.allocate_ring_slab(s) && a.control_host()->slab_bytes != 0u, "checksum slab");
        return a.layout_checksum();
    };
    const uint64_t sum = checksum(4096, 4096, 4096, 0);
    CHECK(checksum(4096, 4096, 4096, 1) == sum && checksum(4096, 4096, 4096, 2) == sum, "same on every rank");
    CHECK(checksum(4095, 4096, 4096, 0) != sum && checksum(4096, 4095, 4096, 0) != sum &&
          checksum(4096, 4096, 4095, 0) != sum, "raw capacities are part of the checksum");

    // Slab, transport and proxy must agree on the world size.
    InProcessDirect4Fabric fabric;
    InProcessDirect4Transport t4(fabric, 2), t3(fabric, 2, 3);
    CHECK(t4.world_size() == 4 && t3.world_size() == 3, "transport world");
    GpuDirectRingProxyConfig pc{};
    pc.rank = 2;
    pc.world_size = 4;
    GpuDirectRingProxy proxy;
    CHECK(!proxy.start(slab.control_host(), &t4, pc), "TP4 proxy on a TP3 slab");
    pc.world_size = 3;
    CHECK(!proxy.start(slab.control_host(), &t4, pc), "TP3 proxy on a TP4 transport");
    // Rank and first sequence number must match the slab too.
    InProcessDirect4Transport other_rank(fabric, 1, 3);
    pc.rank = 1;
    CHECK(!proxy.start(slab.control_host(), &other_rank, pc), "rank 1 proxy on the slab of rank 2");
    pc.rank = 2;
    pc.initial_seq = 1;
    CHECK(!proxy.start(slab.control_host(), &t3, pc), "proxy starts at another sequence number");
    pc.initial_seq = 0;
    CHECK(proxy.start(slab.control_host(), &t3, pc), "matching world 3");
    proxy.stop();

    DirectFabric df;
    Link a(df, fabric, 0, 1, 4096), b(df, fabric, 0, 2, 4096);
    RdmaDirect4MeshT<Link> mesh;
    const auto init3 = [&](int r, Link* next, Link* prev) {
        Link* const links[]{next, prev};
        return mesh.init(r, 3, links);
    };
    CHECK(!init3(3, &a, &b) && !init3(0, &a, nullptr) && !init3(0, &a, &a), "bad ring3");
    CHECK(init3(0, &a, &b) && mesh.world_size() == 3 && mesh.supports_direct_mr() && !mesh.is_ring4(),
          "ring3");
    CHECK(!mesh.post_direct_write_with_flag(3, 0, 0, 0, 0, 0, 1, 1) && mesh.poll_direct_send_cq(3, 0, nullptr, 0) < 0,
          "rank 3 does not exist");
    std::printf("[PASS] test_setup_bounds\n");
}

void test_all_ops(bool direct) {
    const uint64_t starts[] = {0ull, std::numeric_limits<uint64_t>::max() - 5ull};
    for (uint64_t start : starts) { // the second start wraps the 64-bit sequence
        Cluster3 c(direct, 1u << 21, 1u << 20, 1u << 19, start);
        uint64_t seed = 1;
        for (size_t n : {size_t(1), size_t(2), size_t(5), size_t(11), size_t(12), size_t(191), size_t(192), size_t(255), size_t(5120),
                         size_t(2 * 5120), size_t(5 * 5120), size_t(6 * 5120), size_t(16 * 5120 + 3), size_t(48 * 5120)}) {
            check_allreduce_f32(c, n, seed++);
            check_allreduce_bf16(c, n, seed++);
            check_rsag(c, n, seed++);
        }
        // 1 and 100 bytes, both sides of the 24 KiB dual-rail and 64 KiB rendezvous thresholds.
        for (size_t third : {size_t(1), size_t(25), size_t(6143), size_t(6144), size_t(16384), size_t(16385),
                             size_t(100001)}) {
            check_prefill_rs(c, third, seed++);
            check_allgather(c, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, third * 4, 1, seed++);
            check_bcast(c, third * 4, seed++);
        }
        // Query heads: 2 to 32 rows, one rail (up to 24 KiB) and two.
        for (size_t heads : {2, 4, 6}) {
            for (size_t rows : {2, 4, 5, 6, 12, 13, 32}) check_qtail(c, heads * 512 * rows, seed++);
        }
        check_allgather(c, GpuDirectRingOp::ALLGATHER_BF16_1HOP, 448 * 7, 2, seed++);
        check_allgather(c, GpuDirectRingOp::ALLGATHER_FP8_1HOP, 19, 5280, seed++);
        check_alltoall(c, 1, 2112, seed++);
        check_alltoall(c, 200, 2112, seed++);
        for (int r = 0; r < 3; ++r) CHECK(c.ctrl(r)->fault == 0u, "fault rank %d", r);
        if (!direct) CHECK(c.direct_fabric.payload_bytes == 0u, "two-sided run used Direct-MR");
    }
    std::printf("[PASS] test_all_ops (%s)\n", direct ? "Direct-MR" : "two-sided");
}

void test_back_to_back(bool direct) {
    Cluster3 c(direct, 1u << 19, 1u << 18, 1u << 17);
    for (uint64_t i = 0; i < 400; ++i) {
        check_rsag(c, 5120 * (1 + i % 5), 7000 + i);
        check_allreduce_f32(c, 5120, 8000 + i);
        check_allgather(c, GpuDirectRingOp::ALLGATHER_BF16_1HOP, 448, 2, 9000 + i);
    }
    CHECK(c.proxy[0].stats().ops_completed == 1200u, "op count");
    std::printf("[PASS] test_back_to_back (%s, 1200 ops)\n", direct ? "Direct-MR" : "two-sided");
}

// Bytes sent per rank for an FP32 vector of S bytes: 2 S one-hop, 2/3 S + 1/3 S = S for RS + AG
// (TP4: 3 S and 1.125 S).
void test_wire_volume() {
    Cluster3 c(true, 1u << 20, 1u << 20, 1u << 18);
    const size_t n = 12 * 5120; // divisible by 12: equal thirds
    const auto sent = [&](const std::function<void()>& op) {
        const uint64_t before = c.direct_fabric.payload_bytes;
        op();
        return (c.direct_fabric.payload_bytes - before) / 3u;
    };
    CHECK(sent([&] { check_allreduce_f32(c, n, 1); }) == 2u * n * 4u, "one-hop volume");
    // Round 1 sends two FP32 thirds, round 2 sends the own BF16 third twice.
    CHECK(sent([&] { check_rsag(c, n, 2); }) == 2u * (n / 3u) * 4u + 2u * (n / 3u) * 2u, "rsag volume");
    CHECK(sent([&] { check_bcast(c, 90000, 3); }) == 2u * 90000u / 3u, "bcast volume");
    CHECK(sent([&] { check_qtail(c, 6 * 512 * 6, 4); }) == 2u * (6u * 512u * 6u) * 2u / 3u, "qtail volume");
    std::printf("[PASS] test_wire_volume\n");
}

// Ops that take their input and output as FP32 or BF16 vectors, with a reference per seq.
struct PipeOp {
    GpuDirectRingOp op;
    size_t elems;
    const char* name;
};
constexpr PipeOp kPipeOps[] = {
    {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 5120, "FP32 all-reduce"},
    {GpuDirectRingOp::ALLREDUCE_BF16_1HOP, 5120, "BF16 all-reduce"},
    {GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 2 * 5120, "RSAG, parts 3392/3392/3456"},
    {GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 100, "RSAG, parts 0/0/100"},
    {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 8 * 5120 + 3, "FP32 all-reduce, two rails"}, // fills both halves of rx_buf
    {GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, 4 * 5120, "prefill reduce-scatter"},      // elements of one part
    {GpuDirectRingOp::QTAIL_ROOT2_BF16, 6 * 512 * 6, "query heads of rank 2, two rails"}, // elements of one part
};

uint16_t qtail_value(uint64_t seed, int owner, size_t i) { return uint16_t(mix(seed, owner, i) >> 40); }

void pipe_stage(const PipeOp& o, uint64_t seed, int r, uint8_t* tx) {
    if (o.op == GpuDirectRingOp::QTAIL_ROOT2_BF16) {
        for (size_t i = 0; r == 2 && i < 2 * o.elems; ++i) {
            reinterpret_cast<uint16_t*>(tx)[i] = qtail_value(seed, int(i / o.elems), i % o.elems);
        }
        return;
    }
    if (o.op == GpuDirectRingOp::PREFILL_RS_F32_TO_BF16) {
        for (int k = 0; k < 2; ++k) {
            const size_t base = size_t(ring_peer_rank(r, k, 3)) * o.elems;
            for (size_t i = 0; i < o.elems; ++i) reinterpret_cast<float*>(tx)[size_t(k) * o.elems + i] = value(seed, r, base + i);
        }
        return;
    }
    for (size_t i = 0; i < o.elems; ++i) {
        if (o.op == GpuDirectRingOp::ALLREDUCE_BF16_1HOP) reinterpret_cast<uint16_t*>(tx)[i] = float_to_bf16_rn(value(seed, r, i));
        else reinterpret_cast<float*>(tx)[i] = value(seed, r, i);
    }
}

// Number of elements in which the slot does not hold the result of `seed`.
size_t pipe_errors(const PipeOp& o, uint64_t seed, int r, const GpuDirectRingSlot& slot) {
    std::vector<uint16_t> out(o.elems);
    size_t bad = 0;
    if (o.op == GpuDirectRingOp::QTAIL_ROOT2_BF16) {
        if (r == 2) return 0; // gets nothing
        const auto* rx = reinterpret_cast<const uint16_t*>(slot.rx_buf[ring_peer_index(r, 2, 3)]);
        for (size_t i = 0; i < o.elems; ++i) bad += rx[i] != qtail_value(seed, r, i);
        return bad;
    }
    if (o.op == GpuDirectRingOp::PREFILL_RS_F32_TO_BF16) {
        const size_t base = size_t(r) * o.elems;
        std::vector<float> own(o.elems);
        for (size_t i = 0; i < o.elems; ++i) own[i] = value(seed, r, base + i);
        ring_host_reduce_rs_f32_to_bf16(slot, r, own.data(), out.data(), o.elems);
        for (size_t i = 0; i < o.elems; ++i) bad += out[i] != float_to_bf16_rn(ref_sum(seed, base + i));
        return bad;
    }
    if (o.op == GpuDirectRingOp::ALLREDUCE_F32_1HOP) {
        std::vector<float> sum(o.elems);
        ring_host_reduce4_f32(slot, r, sum.data(), nullptr, o.elems);
        for (size_t i = 0; i < o.elems; ++i) bad += bits(sum[i]) != bits(ref_sum(seed, i));
        return bad;
    }
    const bool bf16 = o.op == GpuDirectRingOp::ALLREDUCE_BF16_1HOP;
    if (bf16) ring_host_reduce4_bf16(slot, r, out.data(), nullptr, o.elems);
    else ring_host_unpack_bf16ag(slot, r, nullptr, out.data(), o.elems);
    for (size_t i = 0; i < o.elems; ++i) {
        const auto in = [&](int p) { return bf16_to_float(float_to_bf16_rn(value(seed, p, i))); };
        bad += out[i] != float_to_bf16_rn(bf16 ? (in(0) + in(1)) + in(2) : ref_sum(seed, i));
    }
    return bad;
}

uint32_t pipe_dtype(const PipeOp& o) {
    return o.op == GpuDirectRingOp::ALLREDUCE_BF16_1HOP || o.op == GpuDirectRingOp::QTAIL_ROOT2_BF16 ? 2u : 4u;
}

void pipe_submit(Cluster3& c, int r, const PipeOp& o, uint64_t s) {
    GpuDirectRingControl* ctrl = c.ctrl(r);
    CHECK(ring_host_wait_send_credit(ctrl, s), "credit rank %d seq %llu fault %u", r, static_cast<unsigned long long>(s), ctrl->fault);
    pipe_stage(o, s, r, c.next_slot(r).tx_buf);
    uint64_t seq = 0;
    CHECK(ring_host_try_submit_slot(ctrl, o.op, o.elems, pipe_dtype(o), kRingFlagRsbalDualRail, &seq) && seq == s, "submit");
}

// The hazard of slot reuse, step by step. All ranks fill their three slots with an all-reduce that uses
// both halves of rx_buf. Ranks 0 and 1 consume theirs and submit three more ops. Rank 2 has not read
// seq 1 yet, so nothing for seq 4 may land on it, also not round 1 of an RSAG.
void test_slot_reuse_waits_for_consumer() {
    const PipeOp& full = kPipeOps[4];
    for (const PipeOp& o : kPipeOps) {
        Cluster3 c(true, 1u << 18, 1u << 18, 1u << 17);
        on_ranks([&](int r) {
            for (uint64_t s = 1; s <= 3; ++s) pipe_submit(c, r, full, s);
            for (uint64_t s = 1; s <= 3; ++s) CHECK(ring_host_wait_slot(c.ctrl(r), s), "%s: rank %d", o.name, r);
        });
        on_ranks([&](int r) {
            if (r == 2) return;
            for (uint64_t s = 1; s <= 3; ++s) {
                CHECK(pipe_errors(full, s, r, c.ctrl(r)->slots[s - 1]) == 0, "%s: rank %d seq %d", o.name, r, int(s));
                ring_host_release_slot(c.ctrl(r), s);
            }
            for (uint64_t s = 4; s <= 6; ++s) pipe_submit(c, r, o, s);
        });
        // Both have local send completion for seq 1 and their proxies are working on seq 4.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const GpuDirectRingSlot& slot = c.ctrl(2)->slots[0];
        const auto reused = [&] {
            for (int k = 0; k < 2; ++k) {
                for (const auto* f : {slot.peer_rx_flag[k], slot.peer_rx_flag_r1[k]}) {
                    if (ring_host_load_acquire(&f[0].seq) > 1u || ring_host_load_acquire(&f[1].seq) > 1u) return true;
                }
            }
            return false;
        };
        const size_t bad = pipe_errors(full, 1, 2, slot);
        CHECK(bad == 0, "%s: overwrote %zu values of an unread payload", o.name, bad);
        CHECK(!reused(), "%s: slot reused before its release", o.name);
        // Submitting ahead does not free the slot either, only the release does.
        pipe_stage(o, 4, 2, c.ctrl(2)->slots[0].tx_buf);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(2), o.op, o.elems, pipe_dtype(o), kRingFlagRsbalDualRail, &seq) && seq == 4, "submit");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(!reused(), "%s: slot reused before its release", o.name);
        for (uint64_t s = 1; s <= 3; ++s) ring_host_release_slot(c.ctrl(2), s);
        for (uint64_t s = 5; s <= 6; ++s) pipe_submit(c, 2, o, s);
        on_ranks([&](int r) {
            for (uint64_t s = 4; s <= 6; ++s) {
                CHECK(ring_host_wait_slot(c.ctrl(r), s) && pipe_errors(o, s, r, c.ctrl(r)->slots[s - 4]) == 0, "%s: rank %d seq %d",
                      o.name, r, int(s));
            }
        });
        CHECK(c.direct_fabric.overwrites == 0u, "%s: %llu writes over an unread payload", o.name,
              static_cast<unsigned long long>(c.direct_fabric.overwrites.load()));
    }
    std::printf("[PASS] test_slot_reuse_waits_for_consumer\n");
}

// A producer and a consumer thread per rank. Producers submit as fast as credits allow, rank 2 reads
// late, every op has its own data. Mixed ops, all three slots in flight, across the 2^64 wrap.
void test_pipelined_with_delayed_consumer(bool direct) {
    constexpr uint64_t kOps = 240, kStart = ~0ull - 100;
    Cluster3 c(direct, 1u << 18, 1u << 18, 1u << 17, kStart);
    std::atomic<uint64_t> full{0}; // rank 2 found all three slots submitted when it began to read
    std::array<std::thread, 6> t;
    for (int r = 0; r < 3; ++r) {
        t[size_t(r)] = std::thread([&, r] {
            for (uint64_t i = 1; i <= kOps; ++i) pipe_submit(c, r, kPipeOps[i % std::size(kPipeOps)], kStart + i);
        });
        t[size_t(r) + 3] = std::thread([&, r] {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            for (uint64_t i = 1; i <= kOps; ++i) {
                const uint64_t s = kStart + i;
                const PipeOp& o = kPipeOps[i % std::size(kPipeOps)];
                const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(s, kStart)];
                CHECK(ring_host_spin_until(ctrl, 5000u, [&] { return ring_seq_reached(ring_host_load_acquire(&slot.gpu_ready_seq), s); }) &&
                          ring_host_wait_slot(ctrl, s), "wait rank %d op %d fault %u", r, int(i), ctrl->fault);
                if (r == 2) {
                    std::this_thread::sleep_for(std::chrono::microseconds(i % 8 == 0 ? 3000 : 200));
                    const uint64_t ahead = s + kGpuDirectRingSlots - 1;
                    full += ring_seq_reached(ring_host_load_acquire(&ctrl->slots[ring_slot_index(ahead, kStart)].gpu_ready_seq), ahead);
                }
                const size_t bad = pipe_errors(o, s, r, slot);
                CHECK(bad == 0, "%s: rank %d op %d: %zu wrong values", o.name, r, int(i), bad);
                ring_host_release_slot(ctrl, s);
            }
        });
    }
    for (auto& x : t) x.join();
    CHECK(full > kOps / 16, "ops were not pipelined (%llu)", static_cast<unsigned long long>(full.load()));
    CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "%llu writes over an unread payload",
          static_cast<unsigned long long>(c.direct_fabric.overwrites.load()));
    std::printf("[PASS] test_pipelined_with_delayed_consumer (%s, %d ops, %llu with all slots in flight)\n",
                direct ? "Direct-MR" : "two-sided", int(kOps), static_cast<unsigned long long>(full.load()));
}

// The release rule of the GPU (ds41_ring_release_prev_slot): a wait for `s` first publishes `s - 1`, and
// nothing publishes the last op. Two ops in flight, each rank reads late in turn. Must neither stall nor
// lose a payload.
void test_release_by_next_wait() {
    constexpr uint64_t kOps = 60;
    for (int slow = 0; slow < 3; ++slow) {
        Cluster3 c(true, 1u << 18, 1u << 18, 1u << 17);
        const auto kind = [](uint64_t s) -> const PipeOp& { return kPipeOps[s % std::size(kPipeOps)]; };
        on_ranks([&](int r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            const auto read = [&](uint64_t s) {
                ring_host_release_slot(ctrl, s - 1);
                CHECK(ring_host_wait_slot(ctrl, s), "rank %d op %d fault %u", r, int(s), ctrl->fault);
                if (r == slow) std::this_thread::sleep_for(std::chrono::microseconds(300));
                const size_t bad = pipe_errors(kind(s), s, r, ctrl->slots[ring_slot_index(s, 0)]);
                CHECK(bad == 0, "%s: rank %d op %d: %zu wrong values", kind(s).name, r, int(s), bad);
            };
            for (uint64_t s = 1; s <= kOps; ++s) {
                pipe_submit(c, r, kind(s), s);
                if (s > 1) read(s - 1);
            }
            read(kOps);
        });
        CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write over an unread payload");
    }
    std::printf("[PASS] test_release_by_next_wait\n");
}

// The four ops of a decode layer with DS41_TP3_QTAIL_HEADS on three slots, in the order of the GPU: each op is
// read before the next is submitted, and only the wait for op s + 1 releases op s. Rank 2 reads nothing of the
// query heads, so its producer releases the QKV slot. Without that release the ring has to stop at the MoE
// all-reduce, the op that needs the QKV slot again.
void test_qtail_layers() {
    const PipeOp layer[] = {{GpuDirectRingOp::ALLREDUCE_BF16_1HOP, 640 * 6, "QKV"}, // in place of the all-gather, same slot use
                            {GpuDirectRingOp::QTAIL_ROOT2_BF16, 6 * 512 * 6, "query heads"},
                            {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 5120 * 6, "attention"},
                            {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 5120 * 6, "MoE"}};
    for (const bool release : {true, false}) {
        const uint64_t ops = release ? 4 * 40 : 4;
        Cluster3 c(true, 1u << 18, 1u << 18, 1u << 17);
        std::array<uint64_t, 3> done{};
        on_ranks([&](int r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            for (uint64_t s = 1; s <= ops; ++s) {
                const PipeOp& o = layer[(s - 1) % 4];
                const bool root = o.op == GpuDirectRingOp::QTAIL_ROOT2_BF16 && r == 2;
                if (!release && !ring_host_wait_send_credit(ctrl, s, 200u)) return;
                pipe_submit(c, r, o, s);
                if (!root || release) ring_host_release_slot(ctrl, s - 1);
                if (root) { ++done[size_t(r)]; continue; } // the GPU does not wait for its own sends here
                if (!ring_host_wait_slot(ctrl, s, release ? 60000u : 200u)) return;
                const size_t bad = pipe_errors(o, s, r, ctrl->slots[ring_slot_index(s, 0)]);
                CHECK(bad == 0, "%s: rank %d op %d: %zu wrong values", o.name, r, int(s), bad);
                ++done[size_t(r)];
            }
        });
        for (int r = 0; r < 3; ++r) {
            if (release) CHECK(done[size_t(r)] == ops && c.ctrl(r)->fault == 0u, "rank %d stopped after %d ops", r, int(done[size_t(r)]));
        }
        // Rank 2 never frees slot 1, so nobody gets its sums of op 4.
        if (!release) CHECK(done[0] == 3 && done[1] == 3 && done[2] == 3, "ops %d %d %d without the release", int(done[0]), int(done[1]), int(done[2]));
        CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write over an unread payload");
    }
    std::printf("[PASS] test_qtail_layers (40 layers of four ops on three slots)\n");
}

// Prefill reduce-scatters in a row, as the W2 bands of split prefill send them: two ops in flight, and only
// the wait for the next op releases a slot (ds41_ring_wait_prefill_rs3_device). With the release no wait may
// time out. Without it the ring has to stop at the 4th op, or this test would prove nothing.
void test_prefill_rs_in_a_row() {
    const PipeOp& o = kPipeOps[5];
    for (const bool release : {true, false}) {
        const uint64_t ops = release ? 48 : 4;
        Cluster3 c(true, 1u << 18, 1u << 18, 1u << 17);
        std::atomic<uint64_t> read{0};
        std::atomic<int> stopped{0};
        on_ranks([&](int r) {
            GpuDirectRingControl* ctrl = c.ctrl(r);
            const auto consume = [&](uint64_t s) {
                if (release) ring_host_release_slot(ctrl, s - 1);
                if (!ring_host_wait_slot(ctrl, s, release ? 60000u : 200u)) return false;
                const size_t bad = pipe_errors(o, s, r, ctrl->slots[ring_slot_index(s, 0)]);
                CHECK(bad == 0, "rank %d op %d: %zu wrong values", r, int(s), bad);
                ++read;
                return true;
            };
            for (uint64_t s = 1; s <= ops; ++s) {
                if (!release && !ring_host_wait_send_credit(ctrl, s, 200)) { ++stopped; return; }
                pipe_submit(c, r, o, s);
                if (s > 1 && !consume(s - 1)) { ++stopped; return; }
            }
            if (!consume(ops)) ++stopped;
        });
        if (release) {
            CHECK(stopped == 0 && read == 3u * ops, "%llu of %llu reads", static_cast<unsigned long long>(read.load()),
                  static_cast<unsigned long long>(3u * ops));
            for (int r = 0; r < 3; ++r) CHECK(c.ctrl(r)->fault == 0u, "fault %u on rank %d", c.ctrl(r)->fault, r);
        } else {
            CHECK(stopped == 3 && read == 3u * 2u, "%d of 3 ranks stopped without a release, after %llu reads", stopped.load(),
                  static_cast<unsigned long long>(read.load()));
        }
        CHECK(c.direct_fabric.overwrites == 0u && c.direct_fabric.early_writes == 0u, "write over an unread payload");
    }
    std::printf("[PASS] test_prefill_rs_in_a_row (48 ops, no timeout)\n");
}

// No payload may reach a rank before it has entered that sequence number, whatever the size.
// The 4-bit LM head sends one FP32 threshold per row over the ring and keeps the maximum of the three ranks.
// The fourth row of the gather buffer holds a value that would win if the merge read it.
void test_lmhead_threshold_exchange() {
    namespace g16 = ds41::lmhead_g16;
    Cluster3 c(true, 65536, 131072, 65536);
    for (int rows : {1, 16, 17, 64}) {
        const uint64_t seed = 900 + uint64_t(rows);
        // Row 0: only rank 2 has a seed. Row 5: no rank has one.
        const auto score = [&](int r, int m) {
            if ((m == 0 && r != 2) || m == 5) return g16::kNoScore;
            return -1.0 - double(mix(seed, r, m) % 100000u) / 1024.0;
        };
        const size_t bytes = g16::threshold_bytes(rows);
        on_ranks([&](int r) {
            const Held held = run_op(c, r, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, bytes, 1, [&](uint8_t* tx) {
                for (int m = 0; m < rows; ++m) reinterpret_cast<float*>(tx)[m] = g16::wire_threshold(score(r, m));
            });
            std::vector<float> got(size_t(4 * rows), 1e30f);
            ring_host_unpack_allgather_bytes(held.slot, r, reinterpret_cast<uint8_t*>(got.data()), bytes, bytes);
            for (int m = 0; m < rows; ++m) {
                double want = score(r, m);
                for (int q = 0; q < 3; ++q) want = std::max(want, double(g16::wire_threshold(score(q, m))));
                CHECK(g16::merge_threshold<3>(score(r, m), got.data(), rows, m) == want, "threshold rank %d row %d of %d", r, m, rows);
            }
        });
    }
}

void test_rendezvous_with_slow_rank() {
    Cluster3 c(true, 1u << 19, 1u << 18, 1u << 17);
    for (size_t bytes : {size_t(100), size_t(30000), size_t(100000)}) { // the last one is above the bulk threshold
        on_ranks([&](int r) {
            for (uint64_t i = 0; i < 6; ++i) {
                if (r == 2) std::this_thread::sleep_for(std::chrono::milliseconds(3));
                const Held held = run_op(c, r, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, bytes, 1, [&](uint8_t* tx) {
                    for (size_t b = 0; b < bytes; ++b) tx[b] = byte_value(i, r, 3, b);
                });
                for (int k = 0; k < 2; ++k) {
                    for (size_t b = 0; b < bytes; b += 7) {
                        CHECK(held.slot.rx_buf[k][b] == byte_value(i, ring_peer_rank(r, k, 3), 3, b), "rank %d op %d", r, int(i));
                    }
                }
            }
        });
    }
    CHECK(c.direct_fabric.early_writes == 0u && c.direct_fabric.overwrites == 0u, "%llu early writes",
          static_cast<unsigned long long>(c.direct_fabric.early_writes.load()));

    // The detectors see a write that nobody granted: seq 22 into the slot of seq 19, from rank 0 to 1.
    const GpuDirectRingControl* d = c.ctrl(1);
    CHECK(d->gpu_seq_counter == 18u, "18 ops");
    const GpuDirectRingSlot& slot = d->slots[ring_slot_index(22, 0)];
    const auto off = [&](const void* p) { return size_t(static_cast<const uint8_t*>(p) - reinterpret_cast<const uint8_t*>(d)); };
    CHECK(c.direct_fabric.write(0, 1, 0, off(slot.tx_buf), off(slot.rx_buf[1]), 8, off(&slot.peer_rx_flag_r1[1][0]), 22, 0) &&
              c.direct_fabric.early_writes == 1u && c.direct_fabric.overwrites == 1u, "a detector is blind");
    std::printf("[PASS] test_rendezvous_with_slow_rank\n");
}

// A consumer that never releases a slot stops the ring with a timeout. It must not be overwritten.
void test_missing_release_times_out() {
    Cluster3 c(true, 1u << 16, 1u << 16, 1u << 15);
    on_ranks([&](int r) {
        for (uint64_t s = 1; s <= 3; ++s) pipe_submit(c, r, kPipeOps[0], s);
        for (uint64_t s = 1; s <= 3; ++s) CHECK(ring_host_wait_slot(c.ctrl(r), s), "wait");
    });
    CHECK(!ring_host_wait_send_credit(c.ctrl(0), 4, 20) &&
              ring_host_load_acquire_u32(&c.ctrl(0)->fault) == kRingStatusTimeout, "no timeout without a release");
    CHECK(pipe_errors(kPipeOps[0], 1, 0, c.ctrl(0)->slots[0]) == 0, "unread payload lost");
    std::printf("[PASS] test_missing_release_times_out\n");
}

void test_shared_port_has_one_sender() {
    uint64_t seen[2]{};
    for (bool shared : {false, true}) {
        Cluster3 c(true, 1u << 20, 1u << 19, 4096, ~0ull - 5, 65536, shared);
        c.direct_fabric.bulk_bytes = 65536; // per rail
        for (uint64_t i = 0; i < 200; ++i) {
            check_allgather(c, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 200000 + i, 1, 77 + i);
            check_prefill_rs(c, 40000, 177 + i);
            check_alltoall(c, 50000, 3, 277 + i);
        }
        seen[shared] = c.direct_fabric.second_sender.load();
    }
    CHECK(seen[0] > 0u && seen[1] == 0u, "second sender: direct cables %llu, shared port %llu", (unsigned long long)seen[0],
          (unsigned long long)seen[1]);
    std::printf("[PASS] test_shared_port_has_one_sender (direct cables overlap %llu times, shared port 0)\n", (unsigned long long)seen[0]);
}

void test_reduction_semantics() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float r0[] = {1e8f, -0.0f, inf, 1.0f, nan, 1.0f};
    const float r1[] = {-1e8f, -0.0f, -inf, 0.00390625f, 1.0f, std::ldexp(1.0f, -8)};
    const float r2[] = {1.0f, -0.0f, 1.0f, 0.0f, 1.0f, std::ldexp(1.0f, -20)};
    uint16_t out[6];
    const float* const r[4]{r0, r1, r2, nullptr};
    ds41_ring_add_ranks_f32_to_bf16_rn(r, 3, 0, out, 6);
    CHECK(out[0] == 0x3F80u, "(1e8 - 1e8) + 1 must be 1, got %04x", out[0]);
    CHECK(out[1] == 0x8000u, "three negative zeros stay negative");
    CHECK(out[2] == 0x7FFFu && out[4] == 0x7FFFu, "canonical NaN");
    CHECK(out[3] == 0x3F80u, "tie rounds to even");
    CHECK(out[5] == 0x3F81u, "above the tie rounds up");
    // The order matters on this data: otherwise the exactness tests prove nothing.
    size_t differs = 0;
    for (size_t i = 0; i < 4096; ++i) {
        const float other = value(3, 0, i) + (value(3, 1, i) + value(3, 2, i));
        differs += bits(other) != bits(ref_sum(3, i));
    }
    CHECK(differs > 100, "inputs do not expose the summation order (%zu)", differs);
    std::printf("[PASS] test_reduction_semantics (%zu/4096 values depend on the order)\n", differs);
}

void test_cabling() {
    Ring3Cabling c;
    std::string err;
    CHECK(ring3_parse_verbs(nullptr, false, c, err) && c.next.rail0 == "rocep1s0f0" && c.prev.rail1 == "roceP2p1s0f1",
          "defaults");
    CHECK(ring3_parse_verbs("a:1,b:1,c:5,d:5", false, c, err), "%s", err.c_str());
    CHECK(c.next.rail0 == "a" && c.next.rail1 == "b" && c.next.gid == 1, "next cable");
    CHECK(c.prev.rail0 == "c" && c.prev.rail1 == "d" && c.prev.gid == 5, "prev cable");
    for (int r = 0; r < 3; ++r) {
        const int peer = (r + 1) % 3;
        // One end of a cable is port 0, the other port 1.
        CHECK(ring3_cable(c, r, peer).rail0 == "a" && ring3_cable(c, peer, r).rail0 == "c", "cable ends");
    }
    for (const char* bad : {"rocep1s0f0:3,roceP2p1s0f0:3", "a:1,b:1,c:1", "a:1,b:1,c:1,d:1,e:1", "a:1,b:1,c:1,a:1",
                            "a:1,b:2,c:3,d:3", "a,b,c,d", ":1,b:1,c:1,d:1", "a:,b:1,c:1,d:1", "a:x,b:1,c:1,d:1",
                            "a:256,b:256,c:1,d:1", "a:1,b:1,c:1,d:1,", "a:-1,b:-1,c:1,d:1"}) {
        CHECK(!ring3_parse_verbs(bad, false, c, err) && !err.empty(), "accepted '%s'", bad);
    }
    CHECK(!ring3_parse_verbs("a:3,b:3", false, c, err) && err.find(kTp3SwitchedEnv) != std::string::npos,
          "two devices without the switched mode must name it: %s", err.c_str());
    std::printf("[PASS] test_cabling\n");
}

// DS41_TP3_SWITCHED=1: one port per node behind a switch, so both peers use the same two devices.
void test_switched_cabling() {
    std::string err;
    bool on = true;
    for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) {
        CHECK(ring3_parse_switched(v, on, err) && !on && err.empty(), "'%s' must keep the direct cables", v ? v : "unset");
    }
    CHECK(ring3_parse_switched("1", on, err) && on, "1 must select the switch");
    for (const char* v : {"2", "01", "1 ", "true", "on", "-1"}) {
        CHECK(!ring3_parse_switched(v, on, err) && !on && !err.empty(), "accepted '%s'", v);
    }
    CHECK(std::strcmp(kTp3SwitchedEnv, "DS41_TP3_SWITCHED") == 0, "name used by the launcher");

    Ring3Cabling c;
    for (const char* v : {static_cast<const char*>(nullptr), "", "rocep1s0f0:3,roceP2p1s0f0:3"}) { // the four-node default
        CHECK(ring3_parse_verbs(v, true, c, err), "%s", err.c_str());
        for (int r = 0; r < 3; ++r) {
            for (int peer = 0; peer < 3; ++peer) {
                if (peer == r) continue;
                const Ring3Cable& cable = ring3_cable(c, r, peer);
                CHECK(cable.rail0 == "rocep1s0f0" && cable.rail1 == "roceP2p1s0f0" && cable.gid == 3, "rank %d peer %d", r, peer);
            }
        }
    }
    CHECK(ring3_parse_verbs("x:5,y:5", true, c, err) && c.next.rail0 == "x" && c.prev.rail0 == "x" && c.next.rail1 == "y" &&
              c.prev.rail1 == "y" && c.next.gid == 5 && c.prev.gid == 5, "own devices");
    for (const char* bad : {"a:3", "a:3,a:3", "a:3,b:4", "a:3,b:3,c:3", "a:3,b:3,c:3,d:3", "a:3,b:3,", "a,b", ":3,b:3", "a:3,b:256"}) {
        CHECK(!ring3_parse_verbs(bad, true, c, err) && !err.empty(), "accepted '%s'", bad);
    }
    // A failed or switched parse must not leak into the next direct one.
    CHECK(ring3_parse_verbs(nullptr, false, c, err) && c.next.rail0 == "rocep1s0f0" && c.prev.rail0 == "rocep1s0f1", "defaults again");
    std::printf("[PASS] test_switched_cabling\n");
}

// The `par` argument of the host collectives: on the calling thread, or split like the engine's pool does.
constexpr auto kSerial = [](size_t n, auto&& body) { body(size_t(0), n); };
constexpr auto kThreaded = [](size_t n, auto&& body) {
    std::array<std::thread, 4> t;
    for (size_t k = 0; k < t.size(); ++k) t[k] = std::thread([&body, n, k] { body(n * k / 4, n * (k + 1) / 4); });
    for (auto& x : t) x.join();
};

void test_mesh_collectives() {
    struct Cand {
        double score;
        int32_t token_id;
        int32_t pad;
    };
    DirectFabric df;
    InProcessDirect4Fabric fabric;
    constexpr size_t kCap = 4096;
    on_ranks([&](int r) {
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        uint32_t seq = 100;
        for (size_t n : {size_t(1), size_t(1024), size_t(1025), size_t(5120 * 3)}) { // 1 to 15 chunks
            for (bool mt : {false, true}) {
                std::vector<float> buf(n);
                for (size_t i = 0; i < n; ++i) buf[i] = value(n, r, i);
                // The engine measures the wire through this argument, so every chunk must go through it once.
                size_t chunks = 0, wire = 0;
                const auto counted = [&](auto& a, auto& b, size_t bytes, uint32_t s) {
                    CHECK(&a == &next && &b == &prev && s == seq + chunks, "exchange arguments");
                    ++chunks;
                    wire += bytes;
                    return Ring3Exchange{}(a, b, bytes, s);
                };
                CHECK(mt ? ring3_host_allreduce_f32(r, next, prev, buf.data(), n, seq, kThreaded, counted)
                         : ring3_host_allreduce_f32(r, next, prev, buf.data(), n, seq, kSerial, counted), "allreduce");
                for (size_t i = 0; i < n; ++i) CHECK(bits(buf[i]) == bits(ref_sum(n, i)), "rank %d i %zu", r, i);
                CHECK(wire == n * sizeof(float) && chunks == (wire + kCap - 1) / kCap, "%zu chunks, %zu bytes", chunks, wire);
                seq += 64;
            }
        }
        uint64_t all[3] = {0, 0, 0};
        all[r] = 0xA0u + uint64_t(r);
        int exchanges = 0;
        const auto counted = [&](auto& a, auto& b, size_t bytes, uint32_t s) {
            ++exchanges;
            return Ring3Exchange{}(a, b, bytes, s);
        };
        CHECK(ring3_host_allgather(r, next, prev, &all[r], all, sizeof(uint64_t), seq++, counted), "allgather in place");
        for (int p = 0; p < 3; ++p) CHECK(all[p] == 0xA0u + uint64_t(p), "allgather rank %d from %d", r, p);

        Cand c[4] = {{double(r), 10 + r, 0},       // rank 2 wins
                     {double(-r), 20 + r, 0},      // rank 0 wins
                     {1.0, 32 - r, 0},             // tie: lowest token id, held by rank 2
                     {r == 1 ? 5.0 : 4.0, r, 0}};  // rank 1 wins
        CHECK(ring3_host_argmax(next, prev, c, 4, seq++, counted) && exchanges == 2, "argmax");
        CHECK(c[0].token_id == 12 && c[1].token_id == 20 && c[2].token_id == 30 && c[3].token_id == 1, "argmax rank %d",
              r);
        std::vector<uint8_t> big(kCap + 1), out(3 * (kCap + 1));
        CHECK(!ring3_host_allgather(r, next, prev, big.data(), out.data(), big.size(), seq), "oversized allgather");
    });

    // A peer that dies must fail the call, not hang it.
    on_ranks([&](int r) {
        if (r == 2) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            fabric.abort_all();
            return;
        }
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        float x = 1.0f;
        CHECK(!ring3_host_allreduce_f32(r, next, prev, &x, 1, 9000, kSerial), "peer loss reported as success");
    });
    std::printf("[PASS] test_mesh_collectives\n");
}

// Every rank fills the Engram heads it owns (h % 3) and must end with all 24 heads of every token.
void test_engram_gather() {
    constexpr size_t kHeads = 24, kDim = 256, kCap = 4096;
    DirectFabric df;
    InProcessDirect4Fabric fabric;
    const auto cell = [](size_t i) { // any bit pattern, including -0.0, infinities and NaN payloads
        constexpr uint16_t kSpecial[] = {0x8000u, 0x7F80u, 0xFF80u, 0x7FC1u, 0x0001u, 0x0000u};
        return i % 11 < 6 ? kSpecial[i % 11] : static_cast<uint16_t>(mix(77, 0, i));
    };
    on_ranks([&](int r) {
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        uint32_t seq = 500;
        for (size_t tokens : {size_t(1), size_t(2), size_t(9)}) {
            for (size_t max_chunk : {size_t(1) << 23, size_t(1001)}) { // wire capacity or max_chunk limits the chunk
                for (bool mt : {false, true}) {
                    const size_t n = tokens * kHeads * kDim;
                    std::vector<uint16_t> buf(n, 0u);
                    for (size_t i = 0; i < n; ++i) {
                        if (int(i / kDim % kHeads % 3) == r) buf[i] = cell(i);
                    }
                    const uint32_t seq0 = seq;
                    const bool ok = mt ? ring3_host_gather_disjoint_u16(r, next, prev, buf.data(), n, max_chunk, seq, kThreaded)
                                       : ring3_host_gather_disjoint_u16(r, next, prev, buf.data(), n, max_chunk, seq, kSerial);
                    CHECK(ok, "gather rank %d tokens %zu", r, tokens);
                    const size_t per_chunk = std::min(max_chunk, kCap) / 2;
                    CHECK(seq - seq0 == (n + per_chunk - 1) / per_chunk, "one sequence number per chunk");
                    for (size_t i = 0; i < n; ++i) CHECK(buf[i] == cell(i), "rank %d i %zu got %04x", r, i, buf[i]);
                }
            }
        }
        uint16_t one = 1;
        const uint32_t before = seq;
        CHECK(ring3_host_gather_disjoint_u16(r, next, prev, &one, 0, kCap, seq, kSerial) && seq == before, "empty gather");
        CHECK(!ring3_host_gather_disjoint_u16(r, next, prev, &one, 1, 1, seq, kSerial) && seq == before, "no room for a value");
    });

    on_ranks([&](int r) { // a dead peer fails the gather
        if (r == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            fabric.abort_all();
            return;
        }
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        std::vector<uint16_t> buf(kCap, 1u);
        uint32_t seq = 9500;
        CHECK(!ring3_host_gather_disjoint_u16(r, next, prev, buf.data(), buf.size(), kCap, seq, kSerial),
              "peer loss reported as success");
    });
    std::printf("[PASS] test_engram_gather\n");
}

// Sparse Engram exchange: uneven, empty and long lists. Each rank must get exactly the entries the peers
// meant for it, and all ranks must use the same number of rounds.
void test_engram_sparse_exchange() {
    constexpr size_t kEntry = 268, kCap = 4096; // 15 entries per wire buffer
    DirectFabric df;
    InProcessDirect4Fabric fabric;
    const auto serial = [](size_t n, auto&& body) { body(size_t(0), n); };
    const auto halves = [](size_t n, auto&& body) {
        std::thread t([&] { body(size_t(0), n / 2); });
        body(n / 2, n);
        t.join();
    };
    // n[src][dst] entries
    using Counts = std::array<std::array<size_t, 3>, 3>;
    const std::vector<Counts> cases = {
        {{{0, 7, 3}, {15, 0, 1}, {2, 9, 0}}},    // one round
        {{{0, 16, 0}, {0, 0, 0}, {31, 1, 0}}},   // rank 1 has nothing to send
        {{{0, 0, 0}, {0, 0, 100}, {0, 0, 0}}},   // rank 0 only takes part: its lists are empty in both directions
        {{{0, 45, 30}, {30, 0, 45}, {45, 30, 0}}}, // whole buffers
        {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}},     // only the count round
    };
    std::array<std::atomic<uint32_t>, 3> end_seq{};
    on_ranks([&](int r) {
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        uint32_t seq = 700;
        for (size_t c = 0; c < cases.size(); ++c) {
            for (size_t max_chunk : {size_t(12) << 20, size_t(4 * kEntry + 17)}) {
                const size_t per_round = std::min(max_chunk, kCap) / kEntry;
                const Counts& n = cases[c];
                std::array<std::vector<uint8_t>, 3> tx;
                for (int d = 0; d < 3; ++d) {
                    tx[size_t(d)].resize(n[size_t(r)][size_t(d)] * kEntry);
                    for (size_t i = 0; i < tx[size_t(d)].size(); ++i) tx[size_t(d)][i] = byte_value(40 + c, r, d, i);
                }
                const int nx = (r + 1) % 3, pv = (r + 2) % 3;
                std::array<std::vector<uint8_t>, 3> got;
                size_t total = 99;
                const auto on_rx = [&](const uint8_t* e, size_t cnt) {
                    const int src = e == next.direct_wire_recv_ptr() ? nx : pv;
                    CHECK(cnt > 0 && cnt <= per_round, "part of %zu entries", cnt);
                    got[size_t(src)].insert(got[size_t(src)].end(), e, e + cnt * kEntry);
                    return true;
                };
                const size_t want_n = n[size_t(nx)][size_t(r)], want_p = n[size_t(pv)][size_t(r)];
                const uint32_t seq0 = seq;
                const Ring3Entries a{tx[size_t(nx)].data(), n[size_t(r)][size_t(nx)]}, b{tx[size_t(pv)].data(), n[size_t(r)][size_t(pv)]};
                const size_t max_rx = std::max(want_n, want_p); // the exact limit must pass
                const bool ok = c % 2 ? ring3_host_exchange_entries(next, prev, a, b, kEntry, max_rx, max_chunk, seq, halves, on_rx, &total)
                                      : ring3_host_exchange_entries(next, prev, a, b, kEntry, max_rx, max_chunk, seq, serial, on_rx, &total);
                CHECK(ok, "case %zu rank %d", c, r);
                CHECK(total == want_n + want_p, "case %zu rank %d got %zu entries", c, r, total);
                for (int s : {nx, pv}) {
                    CHECK(got[size_t(s)].size() == n[size_t(s)][size_t(r)] * kEntry, "case %zu rank %d from %d", c, r, s);
                    for (size_t i = 0; i < got[size_t(s)].size(); ++i) {
                        CHECK(got[size_t(s)][i] == byte_value(40 + c, s, r, i), "case %zu rank %d from %d at %zu", c, r, s, i);
                    }
                }
                size_t longest = 0;
                for (const auto& row : n) longest = std::max(longest, *std::max_element(row.begin(), row.end()));
                CHECK(seq - seq0 == 1 + (longest + per_round - 1) / per_round, "case %zu rank %d used %u rounds", c, r, seq - seq0);
            }
        }
        end_seq[size_t(r)] = seq;
        const auto ignore = [](const uint8_t*, size_t) { return true; };
        CHECK(!ring3_host_exchange_entries(next, prev, {}, {}, kEntry, 0, kEntry - 1, seq, serial, ignore), "no room for an entry");
    });
    CHECK(end_seq[0] == end_seq[1] && end_seq[1] == end_seq[2], "sequence numbers differ");

    // A peer that announces one entry too many, a receiver that refuses its rows and a dead peer all fail the call.
    for (int mode = 0; mode < 3; ++mode) {
        InProcessDirect4Fabric f2;
        std::atomic<int> failed{0}, seen{0};
        on_ranks([&](int r) {
            if (mode == 2 && r == 1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                f2.abort_all();
                return;
            }
            Link next(df, f2, r, (r + 1) % 3, kCap), prev(df, f2, r, (r + 2) % 3, kCap);
            const std::vector<uint8_t> tx(5 * kEntry, 7);
            uint32_t seq = 9700;
            const auto on_rx = [&](const uint8_t*, size_t) { ++seen; return mode != 1; };
            const bool ok = ring3_host_exchange_entries(next, prev, {tx.data(), 5}, {tx.data(), 5}, kEntry,
                                                        mode == 0 ? 4 : 5, kCap, seq, serial, on_rx);
            failed += !ok;
        });
        CHECK(failed == (mode == 2 ? 2 : 3), "mode %d: %d ranks failed", mode, failed.load());
        CHECK(mode == 1 || seen == 0, "mode %d: rows were delivered", mode);
    }
    std::printf("[PASS] test_engram_sparse_exchange\n");
}

// Sequence-parallel collectives over the host links. `Mem` queues its copies until sync(), as the GPU
// stream does: a missing sync() shows up as wrong data.
struct QueuedMem {
    struct Copy {
        void* dst;
        const void* src;
        size_t n;
    };
    std::vector<Copy> pending;
    int syncs = 0;
    int fail_after = -1;
    bool to_wire(void* wire, const void* src, size_t n) {
        pending.push_back({wire, src, n});
        return true;
    }
    bool from_wire(void* dst, const void* wire, size_t n) { return to_wire(dst, wire, n); }
    bool sync() {
        for (const Copy& c : pending) std::memcpy(c.dst, c.src, c.n);
        pending.clear();
        return syncs++ != fail_after;
    }
};

void test_sp_collectives() {
    DirectFabric df;
    InProcessDirect4Fabric fabric;
    constexpr size_t kCap = 4096;
    on_ranks([&](int r) {
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        QueuedMem mem;
        uint32_t seq = 1000;
        for (size_t bytes : {size_t(4), size_t(4096), size_t(4100), size_t(33000)}) {
            for (size_t max_chunk : {size_t(1) << 23, size_t(1000)}) { // the wire buffer or max_chunk limits the chunk
                const size_t chunk = std::min(max_chunk, kCap) & ~size_t(15);
                for (bool in_place : {true, false}) {
                    std::vector<uint8_t> all(3 * bytes, 0xEE), mine(bytes);
                    for (size_t i = 0; i < bytes; ++i) mine[i] = byte_value(1, r, 0, i);
                    if (in_place) std::memcpy(&all[size_t(r) * bytes], mine.data(), bytes);
                    CHECK(ring3_chunked_allgather(r, next, prev, in_place ? &all[size_t(r) * bytes] : mine.data(), all.data(),
                                                  bytes, max_chunk, seq, mem), "allgather");
                    seq += uint32_t((bytes + chunk - 1) / chunk);
                    for (int s = 0; s < 3; ++s) {
                        for (size_t i = 0; i < bytes; ++i) {
                            CHECK(all[size_t(s) * bytes + i] == byte_value(1, s, 0, i), "allgather rank %d from %d at %zu", r, s, i);
                        }
                    }
                }
                std::vector<uint8_t> in(3 * bytes), out(3 * bytes, 0xEE);
                for (int d = 0; d < 3; ++d) {
                    for (size_t i = 0; i < bytes; ++i) in[size_t(d) * bytes + i] = byte_value(2, r, d, i);
                }
                CHECK(ring3_chunked_alltoall(r, next, prev, in.data(), out.data(), bytes, max_chunk, seq, mem), "alltoall");
                seq += uint32_t((bytes + chunk - 1) / chunk);
                for (int s = 0; s < 3; ++s) {
                    for (size_t i = 0; i < bytes; ++i) {
                        const uint8_t want = s == r ? 0xEE : byte_value(2, s, r, i); // own slice: the caller's job
                        CHECK(out[size_t(s) * bytes + i] == want, "alltoall rank %d from %d at %zu", r, s, i);
                    }
                }
                // The wire carries FP32, the output has another type.
                const size_t n = bytes / 4;
                std::vector<float> f(3 * n), own(n);
                std::vector<double> res(n, -1.0), h_out(n);
                for (size_t i = 0; i < 3 * n; ++i) f[i] = value(3, r, i);
                CHECK(ring3_chunked_reducescatter(
                          r, next, prev, f.data(), res.data(), n, max_chunk, seq, mem, own.data(), h_out.data(),
                          [](const float* a, const float* b, const float* c, double* o, size_t m) {
                              for (size_t i = 0; i < m; ++i) {
                                  const float s01 = a[i] + b[i];
                                  o[i] = double(s01 + c[i]);
                              }
                          }), "reduce-scatter");
                seq += uint32_t((bytes + chunk - 1) / chunk);
                for (size_t i = 0; i < n; ++i) {
                    CHECK(bits(float(res[i])) == bits(ref_sum(3, size_t(r) * n + i)), "reduce-scatter rank %d at %zu", r, i);
                }
            }
        }
        uint8_t x[48] = {};
        CHECK(!ring3_chunked_allgather(r, next, prev, x, x, 16, 15, seq, mem), "no room for a chunk");
    });

    on_ranks([&](int r) { // a dead peer or a failed copy fails the call
        if (r == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            fabric.abort_all();
            return;
        }
        Link next(df, fabric, r, (r + 1) % 3, kCap), prev(df, fabric, r, (r + 2) % 3, kCap);
        std::vector<uint8_t> all(3 * kCap);
        QueuedMem mem;
        CHECK(!ring3_chunked_allgather(r, next, prev, &all[size_t(r) * kCap], all.data(), kCap, kCap, 9900, mem),
              "peer loss reported as success");
        QueuedMem bad;
        bad.fail_after = 0;
        CHECK(!ring3_chunked_allgather(r, next, prev, &all[size_t(r) * kCap], all.data(), kCap, kCap, 9910, bad),
              "failed copy reported as success");
    });
    std::printf("[PASS] test_sp_collectives\n");
}

void test_fail_closed() {
    for (GpuDirectRingOp op : {GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR, GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16,
                               GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16, GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
                               GpuDirectRingOp::NONE}) {
        Cluster3 c(true, 65536, 65536, 65536);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(1), op, 64, 0, 0, &seq), "submit");
        CHECK(!ring_host_wait_slot(c.ctrl(1), seq), "op %u must fail", unsigned(op));
        CHECK((ring_host_load_acquire_u32(&c.ctrl(1)->fault) & kRingStatusInvalidOp) != 0u, "op %u fault", unsigned(op));
        CHECK(c.direct_fabric.payload_bytes == 0u, "op %u reached the wire", unsigned(op));
    }
    struct { GpuDirectRingOp op; uint64_t n; uint32_t dtype; } bad[] = {
        {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 0, 4},          {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 64, 2},
        {GpuDirectRingOp::ALLREDUCE_F32_1HOP, 16385, 4},      {GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, 8193, 4},
        {GpuDirectRingOp::ALLTOALL_FP8_1HOP, 21846, 1},       {GpuDirectRingOp::ALLTOALL_FP8_1HOP, 64, 0},
        {GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 16385, 4},   {GpuDirectRingOp::ALLGATHER_BYTES_1HOP, ~0ull, 1},
        {GpuDirectRingOp::ALLTOALL_FP8_1HOP, ~0ull / 2, 8},
        {GpuDirectRingOp::QTAIL_ROOT2_BF16, 0, 2},            {GpuDirectRingOp::QTAIL_ROOT2_BF16, 64, 4},
        {GpuDirectRingOp::QTAIL_ROOT2_BF16, 16385, 2}, // two parts do not fit the send slot
    };
    for (const auto& b : bad) {
        Cluster3 c(true, 65536, 65536, 65536);
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c.ctrl(0), b.op, b.n, b.dtype, 0, &seq), "submit");
        CHECK(!ring_host_wait_slot(c.ctrl(0), seq), "op %u n %llu must fail", unsigned(b.op),
              static_cast<unsigned long long>(b.n));
        CHECK((ring_host_load_acquire_u32(&c.ctrl(0)->fault) & kRingStatusInvalidBounds) != 0u, "bounds fault");
        CHECK(c.direct_fabric.payload_bytes == 0u, "invalid op reached the wire");
    }
    // A failed rail-1 post must fault, never report success or release the send credit.
    Cluster3 c(true, 1u << 19, 1u << 18, 1u << 17);
    c.direct_fabric.drop_rail1 = true;
    uint64_t seq = 0;
    for (int r = 0; r < 3; ++r) { // all of them, or rank 0 would wait for a receive credit and never post
        CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::ALLREDUCE_F32_1HOP, 32768, 4, kRingFlagRsbalDualRail,
                                        &seq), "submit");
    }
    CHECK(!ring_host_wait_slot(c.ctrl(0), seq), "failed rail");
    CHECK(ring_host_load_acquire_u32(&c.ctrl(0)->fault) == kRingStatusTransportFailed, "fault %u", c.ctrl(0)->fault);
    CHECK(c.ctrl(0)->slots[0].send_done_seq == 0u, "send credit released after a failed post");
    std::printf("[PASS] test_fail_closed\n");
}

} // namespace

int main() {
    test_routing();
    test_rsag_threshold_per_site();
    test_third_partition();
    test_setup_bounds();
    test_shared_port_has_one_sender();
    test_reduction_semantics();
    for (bool direct : {false, true}) {
        test_all_ops(direct);
        test_back_to_back(direct);
    }
    test_wire_volume();
    test_rendezvous_with_slow_rank();
    test_slot_reuse_waits_for_consumer();
    for (bool direct : {false, true}) test_pipelined_with_delayed_consumer(direct);
    test_release_by_next_wait();
    test_prefill_rs_in_a_row();
    test_qtail_layers();
    test_lmhead_threshold_exchange();
    test_missing_release_times_out();
    test_cabling();
    test_switched_cabling();
    test_mesh_collectives();
    test_engram_gather();
    test_engram_sparse_exchange();
    test_sp_collectives();
    test_fail_closed();
    std::printf("[ALL PASS] test_ring3_host\n");
    return 0;
}
