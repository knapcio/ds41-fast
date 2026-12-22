// tests/test_prefill_ag_direct_mr_host.cpp — in-place MoE-input AllGather of the paired-32K
//   prefill path (DS41_PREFILL_AG_DIRECT_MR): flag, layout, slab, capability agreement and the
//   real CPU proxy on four in-process ranks, for both the switched (K4) and the ring4 schedule.
//
// The fake NIC reads the source memory when it delivers a write, not when the write is posted.
// A producer that overwrites its buffer too early therefore corrupts a peer here as it would on
// the wire.
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_ag_direct_mr.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::comm;
namespace dmr = ds41::prefill_ag_dmr;

namespace {

std::atomic<int> g_fail{0};

#define CHECK(cond, ...)                                                \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
            g_fail.fetch_add(1);                                        \
            return;                                                     \
        }                                                               \
    } while (0)

struct Write {
    int      src = 0, dst = 0;
    uint32_t rail = 0u;
    size_t   local_off = 0u, remote_off = 0u, bytes = 0u, flag_off = 0u;
    uint64_t flag = 0ull, wr_id = 0ull;
};

// Delivers each (src, dst, rail) queue in order, like an RC queue pair, and picks among the
// queues at random.
class Fabric {
public:
    explicit Fabric(uint32_t seed) : rng_(seed), nic_([this] { run(); }) {}
    ~Fabric() {
        stop_.store(true);
        nic_.join();
    }
    void attach(int rank, uint8_t* base, size_t bytes) {
        base_[rank]  = base;
        bytes_[rank] = bytes;
    }
    void hold(int src, int dst, bool on) { held_[src][dst].store(on); }
    void fail_posts(int src, uint32_t rail, bool on) { fail_[src][rail].store(on); }

    bool post(const Write& w) {
        if (fail_[w.src][w.rail].load() && w.bytes > 0u) return false;
        if (w.bytes > 0u && (w.local_off > bytes_[w.src] || w.bytes > bytes_[w.src] - w.local_off ||
                             w.remote_off > bytes_[w.dst] || w.bytes > bytes_[w.dst] - w.remote_off)) {
            return false;
        }
        if (w.flag_off + sizeof(uint64_t) > bytes_[w.dst]) return false;
        std::lock_guard<std::mutex> lk(mtx_);
        queue_[w.src][w.dst][w.rail].push_back(w);
        return true;
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int max_n) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto& q = done_[src][dst][rail];
        int n = 0;
        for (; n < max_n && !q.empty(); ++n) {
            out[n] = q.front();
            q.pop_front();
        }
        return n;
    }
    // Payload bytes delivered to `dst` so far.
    uint64_t payload_to(int dst) const { return payload_[dst].load(); }

private:
    void run() {
        while (!stop_.load()) {
            Write w{};
            bool found = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                const uint32_t first = rng_();
                for (uint32_t i = 0; i < 32u && !found; ++i) {
                    const uint32_t q = (first + i) & 31u;
                    auto& fifo = queue_[q >> 3][(q >> 1) & 3u][q & 1u];
                    if (fifo.empty() || held_[q >> 3][(q >> 1) & 3u].load()) continue;
                    w = fifo.front();
                    fifo.pop_front();
                    found = true;
                }
            }
            if (!found) {
                std::this_thread::yield();
                continue;
            }
            if (w.bytes > 0u) {
                std::memcpy(base_[w.dst] + w.remote_off, base_[w.src] + w.local_off, w.bytes);
                payload_[w.dst].fetch_add(w.bytes);
            }
            ring_host_store_release(reinterpret_cast<uint64_t*>(base_[w.dst] + w.flag_off), w.flag);
            std::lock_guard<std::mutex> lk(mtx_);
            done_[w.src][w.dst][w.rail].push_back(w.wr_id);
        }
    }

    std::array<uint8_t*, 4> base_{};
    std::array<size_t, 4>   bytes_{};
    std::mutex              mtx_;
    std::deque<Write>       queue_[4][4][2];
    std::deque<uint64_t>    done_[4][4][2];
    std::atomic<bool>       held_[4][4]{};
    std::atomic<bool>       fail_[4][2]{};
    std::atomic<uint64_t>   payload_[4]{};
    std::atomic<bool>       stop_{false};
    std::minstd_rand        rng_;
    std::thread             nic_;
};

class Transport final : public IRingTransport {
public:
    Transport(Fabric& fab, int rank, bool ring4, bool direct_mr)
        : fab_(fab), rank_(rank), ring4_(ring4), direct_mr_(direct_mr) {}
    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 1u << 20; }
    bool   supports_direct_mr() const noexcept override { return direct_mr_; }
    bool   is_ring4() const noexcept override { return ring4_; }
    bool   exchange_round(const RingPeerTransfer*, size_t) override { return false; }
    bool   post_direct_write_with_flag(int peer, uint32_t rail, size_t local_off, size_t remote_off, size_t bytes,
                                       size_t flag_off, uint64_t flag, uint64_t wr_id) override {
        // A switchless node has no cable to the opposite rank.
        if (ring4_ && peer == (rank_ ^ 2)) return false;
        return fab_.post(Write{rank_, peer, rail, local_off, remote_off, bytes, flag_off, flag, wr_id});
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int max_n) override {
        return fab_.poll(rank_, peer, rail, out, max_n);
    }

private:
    Fabric& fab_;
    int     rank_;
    bool    ring4_, direct_mr_;
};

constexpr size_t   kSmallSlot = 64u * 1024u;
constexpr uint32_t kFlags     = kRingFlagRsbalDualRail | kRingFlagInlineHint;

GpuDirectRingSlabConfig slab_cfg(int rank, size_t region) {
    GpuDirectRingSlabConfig c{};
    c.rank                       = rank;
    c.world_size                 = 4;
    c.slot_tx_bytes              = kSmallSlot;
    c.slot_rx_bytes              = kSmallSlot;
    c.slot_aux_bytes             = 4096u;
    c.ag_region_bytes            = region;
    c.prefer_cu_mem_host_numa    = false;
    c.allow_cuda_mapped_fallback = false;
    c.allow_posix_fallback       = true;
    return c;
}

struct Cluster {
    Cluster(bool ring4, size_t region, uint32_t seed, int proxies_to_start = 4, bool direct_mr = true,
            bool rsbal = true, size_t pairwise_min = kGpuDirectRingPairwiseMinBytes)
        : fab(seed) {
        for (int r = 0; r < 4; ++r) {
            ok = ok && alloc[r].allocate_ring_slab(slab_cfg(r, region));
            if (!ok) return;
            fab.attach(r, static_cast<uint8_t*>(alloc[r].slab_host_ptr()), alloc[r].slab_bytes());
        }
        for (int r = 0; r < proxies_to_start; ++r) {
            tr[r] = std::make_unique<Transport>(fab, r, ring4, direct_mr);
            GpuDirectRingProxyConfig p{};
            p.rank             = r;
            p.world_size       = 4;
            p.rsbal_enabled    = rsbal;
            p.rsbal_min_bytes  = 4096u;
            p.pairwise_min_bytes = pairwise_min;
            p.enable_direct_mr = direct_mr;
            ok = ok && proxy[r].start(alloc[r].control_host(), tr[r].get(), p);
        }
    }
    ~Cluster() {
        for (auto& p : proxy) p.stop();
    }
    GpuDirectRingControl* ctrl(int r) { return alloc[r].control_host(); }
    uint8_t*              region(int r) { return ctrl(r)->ag_region; }
    uint32_t              fault(int r) { return ring_host_load_acquire_u32(&ctrl(r)->fault); }

    // Order matters: the proxies use the transports, which use the fabric, which uses the slabs.
    std::array<GpuDirectRingAllocator, 4>     alloc;
    Fabric                                    fab;
    std::array<std::unique_ptr<Transport>, 4> tr;
    std::array<GpuDirectRingProxy, 4>         proxy;
    bool                                      ok = true;
};

uint64_t pattern(int layer, int buf, int rank, size_t word) {
    uint64_t x = (static_cast<uint64_t>(layer + 1) << 48) ^ (static_cast<uint64_t>(buf + 1) << 40) ^
                 (static_cast<uint64_t>(rank + 1) << 36) ^ word;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    return x ^ (x >> 27);
}
void fill_quarter(uint8_t* dst, size_t bytes, int layer, int buf, int rank) {
    auto* w = reinterpret_cast<uint64_t*>(dst);
    for (size_t i = 0; i < bytes / 8u; ++i) w[i] = pattern(layer, buf, rank, i);
}
bool quarter_is(const uint8_t* src, size_t bytes, int layer, int buf, int rank) {
    const auto* w = reinterpret_cast<const uint64_t*>(src);
    for (size_t i = 0; i < bytes / 8u; ++i) {
        if (w[i] != pattern(layer, buf, rank, i)) return false;
    }
    return true;
}
bool all_bytes(const uint8_t* p, size_t n, uint8_t v) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != v) return false;
    }
    return true;
}

// --------------------------------------------------------------------------------------------

void test_flag_and_layout() {
    for (const char* v : {"0", "", "2", "01", "1 ", "true", "on", "-1"}) {
        CHECK(!dmr::parse_env(v), "'%s' must not enable it", v);
    }
    CHECK(!dmr::parse_env(nullptr) && dmr::parse_env("1"), "only 1 enables it");
    ::unsetenv("DS41_PREFILL_AG_DIRECT_MR");
    CHECK(!dmr::env_requested(), "default is off");

    CHECK(dmr::slab_region_bytes(true, true, true) == 176160768u, "168 MiB");
    CHECK(dmr::slab_region_bytes(false, true, true) == 0u && dmr::slab_region_bytes(true, false, true) == 0u &&
              dmr::slab_region_bytes(true, true, false) == 0u,
          "no region unless the paired path can use it");

    // Every split of a full 16K chunk with a multiple-of-64 A, and all tails of a short chunk 2.
    for (int ma = 1024; ma <= 15360; ma += 64) {
        for (int m2 : {16384, 16383, 16382, 16381, 13859}) {
            const auto l = dmr::plan_layout(ma, 16384 - ma, ma > m2 - 1024 ? 8192 : ma,
                                            ma > m2 - 1024 ? m2 - 8192 : m2 - ma, dmr::kRegionBytes);
            CHECK(l.valid, "ma=%d m2=%d must fit", ma, m2);
            size_t end = 0u;
            for (int b = 0; b < 4; ++b) {
                const auto i = static_cast<size_t>(b);
                CHECK(l.offset[i] >= end && l.offset[i] % 128u == 0u && l.quarter_bytes[i] % 128u == 0u,
                      "buffers must be disjoint, ordered and 128 B aligned (ma=%d buf=%d)", ma, b);
                end = l.offset[i] + 4u * l.quarter_bytes[i];
            }
            CHECK(end <= dmr::kRegionBytes, "ma=%d must stay inside the region", ma);
        }
    }
    // A = 9364 is one row group above the 12 MiB ring slot limit of the staged path.
    const auto big = dmr::plan_layout(9364, 7020, 9364, 7020, dmr::kRegionBytes);
    CHECK(big.valid && big.quarter_bytes[0] == 12585216u && big.quarter_bytes[0] > kRingSlotRxBytes,
          "a quarter above the slot size must be accepted");
    CHECK(!dmr::plan_layout(9344, 7040, 9344, 7040, dmr::kRegionBytes - 1u).valid, "short region");
    CHECK(!dmr::plan_layout(9344, 7040, 9344, 7040, 0u).valid, "no region");
    CHECK(!dmr::plan_layout(0, 7040, 9344, 7040, dmr::kRegionBytes).valid, "empty microbatch");
    CHECK(!dmr::plan_layout(9344, 7044, 9344, 7040, dmr::kRegionBytes).valid, "chunk 1 too long");
    CHECK(!dmr::plan_layout(9344, 7040, 9344, 7044, dmr::kRegionBytes).valid, "chunk 2 too long");
    CHECK(!dmr::plan_layout(9344, 7040, 9344, 512, dmr::kRegionBytes).valid, "quarter below the dual-rail minimum");

    CHECK(dmr::transport_supported(false, false, SIZE_MAX), "the switched path has no rail requirement");
    CHECK(dmr::transport_supported(true, true, 1u << 20) && !dmr::transport_supported(true, false, 0u) &&
              !dmr::transport_supported(true, true, (1u << 20) + 1u),
          "ring4 needs both rails for every quarter");

    CHECK(dmr::fold_startup_agreement(77ull, false) == 77ull, "an unset flag must not change the digest");
    CHECK(dmr::fold_startup_agreement(77ull, true) != 77ull, "a set flag must change the digest");
    std::printf("[PASS] flag, layout and startup digest\n");
}

void test_capability_agreement() {
    ClusterCollectiveCaps caps[4]{};
    for (auto& c : caps) {
        c.magic          = kClusterCapsMagic;
        c.flags          = kClusterCapValidMask;
        c.ring_max_elems = 512u * 5120u;
    }
    ClusterCollectiveCaps agreed{};
    bool mismatch = false;
    CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && (agreed.flags & kClusterCapPrefillAgDirectMr),
          "all ranks have it");
    caps[2].flags &= ~kClusterCapPrefillAgDirectMr;
    CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && !(agreed.flags & kClusterCapPrefillAgDirectMr) &&
              mismatch,
          "one rank without it turns it off everywhere");
    for (const uint32_t need : {static_cast<uint32_t>(kClusterCapRingDirect), static_cast<uint32_t>(kClusterCapRingZeroCopy),
                                static_cast<uint32_t>(kClusterCapSpPrefill)}) {
        for (auto& c : caps) c.flags = kClusterCapValidMask & ~need;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) &&
                  !(agreed.flags & kClusterCapPrefillAgDirectMr),
              "it depends on capability 0x%x", need);
    }
    std::printf("[PASS] capability agreement\n");
}

void test_slab_layout() {
    GpuDirectRingAllocator off, on, on1, other;
    const size_t region = 1000u * 128u; // Not a multiple of the page size.
    CHECK(off.allocate_ring_slab(slab_cfg(0, 0u)) && on.allocate_ring_slab(slab_cfg(0, region)) &&
              on1.allocate_ring_slab(slab_cfg(1, region)) && other.allocate_ring_slab(slab_cfg(1, region + 128u)),
          "slab allocation");
    CHECK(off.ag_region_dev() == nullptr && off.ag_region_bytes() == 0u, "no region by default");
    CHECK(on.layout_checksum() == on1.layout_checksum() && on.layout_checksum() != off.layout_checksum() &&
              on.layout_checksum() != other.layout_checksum(),
          "the checksum must tell different region sizes apart");
    const auto* base = static_cast<const uint8_t*>(on.slab_host_ptr());
    const auto* c    = on.control_host();
    CHECK(static_cast<size_t>(c->ag_region - base) == off.slab_bytes() &&
              static_cast<size_t>(c->ag_region - base) + region <= on.slab_bytes(),
          "the region must follow the slots inside the registered slab");
    CHECK(reinterpret_cast<uintptr_t>(c->ag_region) % 4096u == 0u, "the region must start on a page");
    for (uint32_t s = 0; s < kGpuDirectRingSlots; ++s) {
        CHECK(c->slots[s].tx_buf - base == off.control_host()->slots[s].tx_buf -
                                               static_cast<const uint8_t*>(off.slab_host_ptr()),
              "slot %u must not move", s);
    }
    GpuDirectRingAllocator huge;
    CHECK(!huge.allocate_ring_slab(slab_cfg(0, SIZE_MAX - 64u)), "size overflow must fail");
    std::printf("[PASS] slab layout and checksum\n");
}

// Four ranks run the paired layer loop: wait for TX credit, write the own quarter of all four
// buffers, gather each, then read all of them. `staged` adds one slot-based gather per layer.
void run_layers(const char* name, bool ring4, int layers, const std::array<size_t, 4>& off,
                const std::array<size_t, 4>& q, size_t region, bool staged) {
    // Low pacing threshold: an unpaced slot gather on ring4 needs the CPU relay, which this
    // transport does not have.
    Cluster cl(ring4, region, 17u + (ring4 ? 1u : 0u), 4, true, true, 4096u);
    CHECK(cl.ok, "%s: setup", name);
    std::vector<uint8_t> slots_before[4];
    for (int r = 0; r < 4; ++r) {
        for (auto& s : cl.ctrl(r)->slots) {
            std::memset(s.tx_buf, 0xA5, kSmallSlot);
            for (auto* rx : s.rx_buf) std::memset(rx, 0xA5, kSmallSlot);
            std::memset(s.aux_buf, 0xA5, 4096u);
        }
    }
    const auto rank_main = [&](int r) {
        auto* c = cl.ctrl(r);
        std::array<uint64_t, 4> tx_seq{};
        std::vector<uint8_t> small(8192u);
        for (int layer = 0; layer < layers; ++layer) {
            for (size_t b = 0; b < 4u; ++b) {
                CHECK(layer == 0 || ring_host_wait_ag_in_place_tx_done(c, tx_seq[b]), "%s: r%d L%d TX credit", name, r, layer);
            }
            for (size_t b = 0; b < 4u; ++b) {
                fill_quarter(cl.region(r) + off[b] + static_cast<size_t>(r) * q[b], q[b], layer, static_cast<int>(b), r);
                CHECK(ring_host_wait_send_credit(c, c->gpu_seq_counter + 1ull) &&
                          ring_host_try_submit_ag_in_place(c, off[b], q[b], kFlags, &tx_seq[b]),
                      "%s: r%d L%d submit", name, r, layer);
                CHECK(ring_host_wait_slot(c, tx_seq[b]), "%s: r%d L%d buf%zu receive, fault=%u", name, r, layer, b, cl.fault(r));
            }
            if (staged) {
                fill_quarter(small.data(), small.size(), layer, 7, r);
                uint64_t seq = 0ull;
                CHECK(ring_host_try_stage_and_submit_bytes(c, small.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                                           small.size(), kFlags, &seq) &&
                          ring_host_wait_slot(c, seq),
                      "%s: r%d L%d staged gather", name, r, layer);
                const auto& slot = c->slots[ring_slot_index(seq, c->initial_seq)];
                for (int k = 0; k < 3; ++k) {
                    CHECK(quarter_is(slot.rx_buf[k], small.size(), layer, 7, ring_peer_rank(r, k)),
                          "%s: r%d L%d staged bytes", name, r, layer);
                }
            }
            for (size_t b = 0; b < 4u; ++b) {
                for (int o = 0; o < 4; ++o) {
                    CHECK(quarter_is(cl.region(r) + off[b] + static_cast<size_t>(o) * q[b], q[b], layer, static_cast<int>(b), o),
                          "%s: r%d L%d buf%zu quarter %d differs", name, r, layer, b, o);
                }
            }
        }
    };
    std::vector<std::thread> ts;
    for (int r = 0; r < 4; ++r) ts.emplace_back(rank_main, r);
    for (auto& t : ts) t.join();
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.fault(r) == 0u, "%s: rank %d fault %u", name, r, cl.fault(r));
        CHECK(cl.proxy[r].wait_direct_sends_drained(), "%s: rank %d drain", name, r);
        if (staged) continue;
        for (auto& s : cl.ctrl(r)->slots) {
            bool untouched = all_bytes(s.tx_buf, kSmallSlot, 0xA5) && all_bytes(s.aux_buf, 4096u, 0xA5);
            for (auto* rx : s.rx_buf) untouched = untouched && all_bytes(rx, kSmallSlot, 0xA5);
            CHECK(untouched, "%s: an in-place gather must not touch the ring slots", name);
        }
    }
    std::printf("[PASS] %s\n", name);
}

void test_four_ranks() {
    // Quarters: above the slot size, odd multiple of the row (uneven rail halves), one row, two rows.
    const std::array<size_t, 4> q{40u * dmr::kRowBytes, 13u * dmr::kRowBytes, dmr::kRowBytes, 2u * dmr::kRowBytes};
    std::array<size_t, 4> off{};
    for (size_t b = 1; b < 4u; ++b) off[b] = off[b - 1u] + 4u * q[b - 1u];
    const size_t region = off[3] + 4u * q[3];
    run_layers("K4, 8 layers in place", false, 8, off, q, region, false);
    run_layers("ring4, 8 layers in place", true, 8, off, q, region, false);
    run_layers("K4, mixed with staged gathers", false, 8, off, q, region, true);
    run_layers("ring4, mixed with staged gathers", true, 8, off, q, region, true);

    const auto l = dmr::plan_layout(9364, 7020, 8192, 8191, dmr::kRegionBytes);
    CHECK(l.valid, "production layout");
    run_layers("K4, production layout with a quarter above 12 MiB", false, 1, l.offset, l.quarter_bytes,
               dmr::kRegionBytes, false);
}

// A rank that has not rung its doorbell may still be reading the previous layer.
void test_no_write_before_doorbell(bool ring4) {
    const size_t q = dmr::kRowBytes; // Far below pairwise_min_bytes.
    Cluster cl(ring4, 4u * q, 5u);
    CHECK(cl.ok, "setup");
    constexpr int late = 2;
    std::memset(cl.region(late), 0x5C, 4u * q);
    uint64_t seq[4]{};
    for (int r = 0; r < 4; ++r) {
        if (r == late) continue;
        fill_quarter(cl.region(r) + static_cast<size_t>(r) * q, q, 0, 0, r);
        CHECK(ring_host_try_submit_ag_in_place(cl.ctrl(r), 0u, q, kFlags, &seq[r]), "submit");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(cl.fab.payload_to(late) == 0u && all_bytes(cl.region(late), 4u * q, 0x5C),
          "peers wrote into a buffer that was not announced (ring4=%d)", ring4 ? 1 : 0);
    fill_quarter(cl.region(late) + late * q, q, 0, 0, late);
    CHECK(ring_host_try_submit_ag_in_place(cl.ctrl(late), 0u, q, kFlags, &seq[late]), "late submit");
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_wait_slot(cl.ctrl(r), seq[r]), "receive r%d", r);
        for (int o = 0; o < 4; ++o) {
            CHECK(quarter_is(cl.region(r) + static_cast<size_t>(o) * q, q, 0, 0, o), "r%d quarter %d", r, o);
        }
    }
    std::printf("[PASS] no peer write before the doorbell (%s)\n", ring4 ? "ring4" : "K4");
}

// Positive control: the unpaced slot path does write early, which is fine for a slot and would
// not be for a live buffer. It also shows that payload_to() sees such writes.
void test_staged_small_gather_writes_early() {
    Cluster cl(false, 0u, 6u);
    CHECK(cl.ok, "setup");
    std::vector<uint8_t> small(4096u, 1u);
    uint64_t seq[4]{};
    for (int r : {0, 1, 3}) {
        CHECK(ring_host_try_stage_and_submit_bytes(cl.ctrl(r), small.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                                   small.size(), kFlags, &seq[r]), "submit");
    }
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (cl.fab.payload_to(2) < 3u * small.size() && std::chrono::steady_clock::now() < dl) std::this_thread::yield();
    CHECK(cl.fab.payload_to(2) == 3u * small.size(), "expected early slot writes");
    CHECK(ring_host_try_stage_and_submit_bytes(cl.ctrl(2), small.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                               small.size(), kFlags, &seq[2]), "late submit");
    for (int r = 0; r < 4; ++r) CHECK(ring_host_wait_slot(cl.ctrl(r), seq[r]), "receive r%d", r);
    std::printf("[PASS] control: unpaced slot gathers write early\n");
}

// Rank 0 has received everything while one of its own sends is still in the NIC.
void test_tx_credit(bool ring4) {
    const size_t q = 4u * dmr::kRowBytes;
    Cluster cl(ring4, 4u * q, 9u);
    CHECK(cl.ok, "setup");
    const int slow_peer = ring4 ? 1 : 3; // ring4: rank 1 also gets two quarters forwarded by rank 0.
    cl.fab.hold(0, slow_peer, true);
    // Flags and tokens share the held queue, so let the entry token through first.
    uint64_t seq[4]{};
    for (int r = 0; r < 4; ++r) {
        fill_quarter(cl.region(r) + static_cast<size_t>(r) * q, q, 0, 0, r);
        CHECK(ring_host_try_submit_ag_in_place(cl.ctrl(r), 0u, q, kFlags, &seq[r]), "submit");
    }
    if (ring4) {
        // The pre-barrier token of rank 0 to rank 1 is held too. Deliver it by hand.
        auto& slot = cl.ctrl(slow_peer)->slots[ring_slot_index(seq[0], 0ull)];
        ring_host_store_release(&slot.phase_ready_flag[0].seq, seq[0]);
    } else {
        // Rank 0 tells rank 3 with this token that it is ready for phase 2.
        auto& slot = cl.ctrl(slow_peer)->slots[ring_slot_index(seq[0], 0ull)];
        ring_host_store_release(&slot.phase_ready_flag[2].seq, seq[0]);
    }
    CHECK(ring_host_wait_slot(cl.ctrl(0), seq[0]), "rank 0 must receive all quarters");
    CHECK(!ring_host_wait_ag_in_place_tx_done(cl.ctrl(0), seq[0], 100u),
          "no TX credit while the NIC still has to read the buffer (ring4=%d)", ring4 ? 1 : 0);
    cl.fab.hold(0, slow_peer, false);
    CHECK(ring_host_wait_ag_in_place_tx_done(cl.ctrl(0), seq[0]), "credit after the last send");
    std::memset(cl.region(0), 0xEE, 4u * q); // The next layer may overwrite it now.
    for (int r = 1; r < 4; ++r) {
        CHECK(ring_host_wait_slot(cl.ctrl(r), seq[r]), "receive r%d", r);
        for (int o = 0; o < 4; ++o) {
            CHECK(quarter_is(cl.region(r) + static_cast<size_t>(o) * q, q, 0, 0, o), "r%d quarter %d", r, o);
        }
    }
    std::printf("[PASS] TX credit follows the last send (%s)\n", ring4 ? "ring4" : "K4");
}

void expect_rejected(const char* what, bool ring4, size_t region, uint64_t off, uint64_t bytes, bool direct_mr = true,
                     bool rsbal = true) {
    Cluster cl(ring4, region, 3u, 1, direct_mr, rsbal);
    CHECK(cl.ok, "%s: setup", what);
    uint64_t seq = 0ull;
    CHECK(ring_host_try_submit_ag_in_place(cl.ctrl(0), off, bytes, kFlags, &seq), "%s: submit", what);
    CHECK(!ring_host_wait_slot(cl.ctrl(0), seq, 3000u), "%s: must fail", what);
    CHECK((cl.fault(0) & kRingStatusInvalidBounds) != 0u, "%s: fault=%u", what, cl.fault(0));
    for (int r = 1; r < 4; ++r) CHECK(cl.fab.payload_to(r) == 0u, "%s: nothing may be sent", what);
}

void test_rejections() {
    const size_t q = dmr::kRowBytes, region = 8u * q;
    for (const bool ring4 : {false, true}) {
        expect_rejected("no region", ring4, 0u, 0u, q);
        expect_rejected("empty", ring4, region, 0u, 0u);
        expect_rejected("quarter not on a 128 B line", ring4, region, 0u, q - 64u);
        expect_rejected("longer than the region", ring4, region, 0u, 2u * q + 128u);
        expect_rejected("ends behind the region", ring4, region, 4u * q + 128u, q);
        expect_rejected("starts behind the region", ring4, region, 0xFFFFFFFFull * 128u, q);
        expect_rejected("size overflow", ring4, region, 0u, 1ull << 62);
        expect_rejected("no direct MR", ring4, region, 0u, q, false);
    }
    expect_rejected("ring4 on one rail", true, region, 0u, q, true, false);
    Cluster cl(false, region, 3u, 0);
    CHECK(cl.ok && !ring_host_try_submit_ag_in_place(cl.ctrl(0), 64u, q, kFlags, nullptr), "unaligned start");
    std::printf("[PASS] invalid gathers are rejected before any send\n");
}

// One rail accepts the write and the other does not. The accepted one may still be reading.
void test_partial_post(bool ring4) {
    const size_t q = dmr::kRowBytes;
    Cluster cl(ring4, 4u * q, 4u, 1);
    CHECK(cl.ok, "setup");
    cl.fab.fail_posts(0, 1u, true);
    auto& slot = cl.ctrl(0)->slots[0];
    uint64_t seq = 0ull;
    CHECK(ring_host_try_submit_ag_in_place(cl.ctrl(0), 0u, q, kFlags, &seq), "submit");
    for (auto& f : slot.phase_ready_flag) ring_host_store_release(&f.seq, seq);
    CHECK(!ring_host_wait_slot(cl.ctrl(0), seq, 3000u) && (cl.fault(0) & kRingStatusTransportFailed) != 0u,
          "a failed post must fault, fault=%u", cl.fault(0));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(!ring_host_wait_ag_in_place_tx_done(cl.ctrl(0), seq, 50u) &&
              !ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), seq),
          "a failed gather must not give TX credit");
    CHECK(!ring_host_try_submit_ag_in_place(cl.ctrl(0), 0u, q, kFlags, nullptr), "a faulted rank must not signal again");
    std::printf("[PASS] partial post (%s)\n", ring4 ? "ring4" : "K4");
}

} // namespace

int main() {
    test_flag_and_layout();
    test_capability_agreement();
    test_slab_layout();
    test_four_ranks();
    for (const bool ring4 : {false, true}) {
        test_no_write_before_doorbell(ring4);
        test_tx_credit(ring4);
        test_partial_post(ring4);
    }
    test_staged_small_gather_writes_early();
    test_rejections();
    if (g_fail.load() != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail.load());
        return 1;
    }
    std::puts("ALL PASS: test_prefill_ag_direct_mr_host");
    return 0;
}
