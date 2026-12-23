// ============================================================================
// tests/test_vision_roce_bcast_host.cpp — Host Unit Tests for WH-10 Opt-In
//                                         Registered-Buffer Vision RoCE Bcast
//
// Covers:
//   1. Env flag parsing (`DS41_VISION_ROCE_BCAST`, default OFF)
//   2. `VisionTransportState` matrix (`Disabled`, `Unavailable`, `Ready`, `Faulted`)
//      and automatic TCP fallback vs fatal error on faulted ring (P1-2)
//   3. WireVisionRoceHeader creation, real `SliceByteReader` metadata parsing,
//      staged-sequence matching, and bounded staged-forward deadline FSM (P1-1)
//   4. Cluster capability agreement (`kClusterCapVisionRoceBcast`) & startup
//      agreement (`fold_vision_roce_bcast_startup_agreement`)
//   5. Asynchronous delayed Direct-MR fabric (independently delayed payloads,
//      reordered Rail-0/Rail-1 flag delivery, delayed ACKs, Rank-2 two-hop
//      `ring4` relay delay, true pipelined 3-slot wraparound, and real
//      interleaved `ALLGATHER_BYTES_1HOP` + `ALLREDUCE_F32_1HOP` + BCAST) (P1-4)
//   6. P0-3 Regression Test: poison worker slab with Image A, receive 4-chunk
//      Image B, fail Rail 1 during chunk 2 of 4 -> prove `VisionRxCompletion`
//      rejects and guarded injection consumes ZERO bytes of stale/partial slab!
//   7. Legacy (`exchange_round`) non-Direct-MR ring round-trip
//   8. Faults, bounds errors, P1-3 pre-post fault suppression, and cancellation
//   9. `DS41_RING4_VISION_ROCE`: switch, startup digest, and the split ring4 broadcast (half clockwise,
//      half counterclockwise, neighbours only): exact bytes at many sizes, every link and rail dropped once,
//      a failed post at every position, a missing rank
// ============================================================================

#include "ds41_vision_roce_bcast.hpp"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::comm;
using namespace ds41::vision_roce;
using namespace ds41::vision;

int g_checks = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// ============================================================================
// Deterministic Adversarial BF16 & Raw Byte Generators
// ============================================================================
std::vector<uint16_t> make_adversarial_bf16(size_t num_elems, uint64_t seed) {
    static constexpr uint16_t kEdges[] = {
        0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x0080u, 0x3F80u, 0xBF80u, 0x7F7Fu,
        0xFF7Fu, 0x7F80u, 0xFF80u, 0x7FFFu, 0x7F81u, 0xFFFFu, 0x3C00u, 0xBEEFu,
    };
    std::vector<uint16_t> out(num_elems);
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ull;
    for (size_t i = 0u; i < num_elems; ++i) {
        if (i < sizeof(kEdges) / sizeof(kEdges[0])) {
            out[i] = kEdges[i];
        } else {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            out[i] = static_cast<uint16_t>((x * 0x2545F4914F6CDD1Dull) >> 48);
        }
    }
    return out;
}

std::vector<uint8_t> make_adversarial_bytes(size_t nbytes, uint64_t seed) {
    std::vector<uint8_t> out(nbytes);
    uint64_t x = seed ^ 0xA0761D6478BD642Full;
    for (size_t i = 0u; i < nbytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        out[i] = static_cast<uint8_t>(((x * 0xE7037ED1A0B428DBull) >> 56) ^ (i & 0xFFu));
    }
    return out;
}

// ============================================================================
// Asynchronous Delayed 4-Rank Direct-MR Fabric (P1-4):
//   - Decouples `post_write` from payload copy, flag publication, and CQE!
//   - Supports independent per-rail delays (including Rail-1 arriving before
//     Rail-0), per-worker ACK jitter, Rank-2 two-hop `ring4` relay latency,
//     and targeted per-(dst, rail, chunk) fault injection!
// ============================================================================
class AsyncDelayedDirectMrFabric {
public:
    struct PendingOp {
        int      src_rank;
        int      dst_rank;
        uint32_t rail;
        size_t   remote_off;
        size_t   remote_flag_off;
        uint64_t flag_val;
        uint64_t wr_id;
        std::vector<uint8_t> wire_copy; // Snapshotted from src slab at post_write (like NIC DMA read)
        std::chrono::steady_clock::time_point deliver_at;
        bool     drop_flag_only = false; // Simulate rail drop after post (no remote flag written!)
        size_t   local_off = 0u;
        size_t   late_bytes = 0u;        // > 0: read the source at delivery, see set_late_dma_read()
    };

    AsyncDelayedDirectMrFabric() = default;
    ~AsyncDelayedDirectMrFabric() { stop(); }

    void attach_rank(int rank, uint8_t* slab_ptr, size_t slab_bytes) {
        slabs_[rank] = slab_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    void start(bool async_delays = true, bool ring4_relay = false) {
        stop();
        async_delays_.store(async_delays, std::memory_order_release);
        ring4_relay_.store(ring4_relay, std::memory_order_release);
        stop_req_.store(false, std::memory_order_release);
        wire_thread_ = std::thread(&AsyncDelayedDirectMrFabric::wire_loop, this);
    }

    void stop() {
        stop_req_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            q_cv_.notify_all();
        }
        if (wire_thread_.joinable()) wire_thread_.join();
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            pending_.clear();
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                for (int rl = 0; rl < 2; ++rl) {
                    std::lock_guard<std::mutex> lk(cq_mtx_[r][k][rl]);
                    cq_[r][k][rl].clear();
                }
            }
        }
    }

    void inject_fail_on_data_write(int fail_after_n) noexcept {
        fail_after_data_writes_.store(fail_after_n, std::memory_order_release);
    }

    // Drop a specific (dst_rank, rail, flag_val==seq) data write on the wire (simulating
    // a mid-chunk Rail-1 hardware drop during chunk `seq` while Rail 0 succeeds!).
    void inject_drop_write(int dst_rank, uint32_t rail, uint64_t seq) noexcept {
        std::lock_guard<std::mutex> lk(fault_mtx_);
        drop_src_  = -1;
        drop_dst_  = dst_rank;
        drop_rail_ = rail;
        drop_seq_  = seq;
    }

    // The same for one sender only.
    void inject_drop_link(int src_rank, int dst_rank, uint32_t rail, uint64_t seq) noexcept {
        inject_drop_write(dst_rank, rail, seq);
        std::lock_guard<std::mutex> lk(fault_mtx_);
        drop_src_ = src_rank;
    }

    // A NIC may read the source at any time before the completion. Reading it at delivery finds a buffer
    // that is released too early; the snapshot at post would hide that.
    void set_late_dma_read(bool on) noexcept { late_dma_read_.store(on, std::memory_order_release); }

    void clear_faults() noexcept {
        fail_after_data_writes_.store(-1, std::memory_order_release);
        std::lock_guard<std::mutex> lk(fault_mtx_);
        drop_src_  = -1;
        drop_dst_  = -1;
        drop_rail_ = 0u;
        drop_seq_  = 0ull;
    }

    bool post_write(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 ||
            src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slabs_[src_rank];
        uint8_t* dst_slab = slabs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) return false;

        PendingOp op{};
        op.src_rank        = src_rank;
        op.dst_rank        = dst_rank;
        op.rail            = rail;
        op.remote_off      = remote_off;
        op.remote_flag_off = remote_flag_off;
        op.flag_val        = flag_val;
        op.wr_id           = wr_id;

        if (data_bytes > 0u) {
            const int limit = fail_after_data_writes_.load(std::memory_order_acquire);
            const uint64_t idx = total_data_writes_.fetch_add(1u, std::memory_order_acq_rel);
            if (limit >= 0 && idx >= static_cast<uint64_t>(limit)) {
                return false;
            }
            if (local_off + data_bytes > slab_bytes_[src_rank] ||
                remote_off + data_bytes > slab_bytes_[dst_rank]) {
                return false;
            }
            // Check targeted rail drop (simulates Rail-1 mid-chunk drop!)
            {
                std::lock_guard<std::mutex> lk(fault_mtx_);
                if (drop_dst_ == dst_rank && drop_rail_ == rail && drop_seq_ == flag_val &&
                    (drop_src_ < 0 || drop_src_ == src_rank)) {
                    op.drop_flag_only = true;
                }
            }
            if (late_dma_read_.load(std::memory_order_acquire)) {
                op.local_off  = local_off;
                op.late_bytes = data_bytes;
            } else {
                op.wire_copy.resize(data_bytes);
                std::memcpy(op.wire_copy.data(), src_slab + local_off, data_bytes);
            }
            total_data_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
            if (rail == 0u) rail0_data_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
            else            rail1_data_bytes_.fetch_add(data_bytes, std::memory_order_relaxed);
        } else {
            total_flag_only_writes_.fetch_add(1u, std::memory_order_relaxed);
        }

        // Compute realistic asynchronous delivery delay (microseconds):
        //   - Independent per-rail skew so Rail 1 often arrives BEFORE Rail 0!
        //   - Extra 2-hop relay latency for opposite ranks (0<->2, 1<->3) in ring4 mode!
        //   - Per-worker ACK jitter!
        uint32_t delay_us = 0u;
        if (async_delays_.load(std::memory_order_acquire)) {
            const bool is_opp = ((src_rank ^ dst_rank) == 2);
            if (data_bytes == 0u) {
                // Worker phase ACK jitter (different per worker rank)
                delay_us = 40u + static_cast<uint32_t>(src_rank * 55u) +
                           static_cast<uint32_t>((flag_val & 3ull) * 20u);
            } else {
                // Deliberately invert Rail-0 vs Rail-1 latency on alternating sequences!
                const bool invert_rails = ((flag_val & 1ull) == 0ull);
                delay_us = (rail == 0u) ? (invert_rails ? 160u : 45u)
                                        : (invert_rails ? 35u : 150u);
                delay_us += static_cast<uint32_t>(dst_rank * 30u);
            }
            if (ring4_relay_.load(std::memory_order_acquire) && is_opp) {
                delay_us += 220u; // Simulated 2-hop switchless ring4 relay hop!
                ring4_relay_ops_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        op.deliver_at = std::chrono::steady_clock::now() + std::chrono::microseconds(delay_us);

        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            pending_.push_back(std::move(op));
        }
        q_cv_.notify_one();
        return true;
    }

    int poll_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* out, int max_n) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = cq_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_n && !q.empty()) {
            out[n++] = q.front();
            q.pop_front();
        }
        return n;
    }

    void reset_counters() noexcept {
        total_data_bytes_.store(0u, std::memory_order_relaxed);
        rail0_data_bytes_.store(0u, std::memory_order_relaxed);
        rail1_data_bytes_.store(0u, std::memory_order_relaxed);
        total_data_writes_.store(0u, std::memory_order_relaxed);
        total_flag_only_writes_.store(0u, std::memory_order_relaxed);
        ring4_relay_ops_.store(0u, std::memory_order_relaxed);
        clear_faults();
    }

    uint64_t total_data_bytes() const noexcept { return total_data_bytes_.load(std::memory_order_relaxed); }
    uint64_t rail0_data_bytes() const noexcept { return rail0_data_bytes_.load(std::memory_order_relaxed); }
    uint64_t rail1_data_bytes() const noexcept { return rail1_data_bytes_.load(std::memory_order_relaxed); }
    uint64_t total_flag_only_writes() const noexcept { return total_flag_only_writes_.load(std::memory_order_relaxed); }
    uint64_t ring4_relay_ops() const noexcept { return ring4_relay_ops_.load(std::memory_order_relaxed); }

private:
    void wire_loop() {
        while (!stop_req_.load(std::memory_order_acquire)) {
            std::vector<PendingOp> due;
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                if (pending_.empty()) {
                    q_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                        return stop_req_.load(std::memory_order_acquire) || !pending_.empty();
                    });
                    if (stop_req_.load(std::memory_order_acquire)) break;
                }
                const auto now = std::chrono::steady_clock::now();
                auto next_tp = now + std::chrono::milliseconds(2);
                for (auto it = pending_.begin(); it != pending_.end(); ) {
                    if (it->deliver_at <= now) {
                        due.push_back(std::move(*it));
                        it = pending_.erase(it);
                    } else {
                        if (it->deliver_at < next_tp) next_tp = it->deliver_at;
                        ++it;
                    }
                }
                if (due.empty() && !stop_req_.load(std::memory_order_acquire)) {
                    q_cv_.wait_until(lk, next_tp);
                    continue;
                }
            }
            for (const auto& op : due) {
                if (stop_req_.load(std::memory_order_acquire)) break;
                if (op.drop_flag_only) {
                    // Simulate lost rail packet: neither payload nor flag lands (causes worker wait fault!).
                    continue;
                }
                uint8_t* dst_slab = slabs_[op.dst_rank];
                if (!op.wire_copy.empty()) {
                    std::memcpy(dst_slab + op.remote_off, op.wire_copy.data(), op.wire_copy.size());
                } else if (op.late_bytes > 0u) {
                    std::memcpy(dst_slab + op.remote_off, slabs_[op.src_rank] + op.local_off, op.late_bytes);
                }
                auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + op.remote_flag_off);
                ring_host_store_release(flag_ptr, op.flag_val);

                const int pidx = ring_peer_index(op.src_rank, op.dst_rank);
                std::lock_guard<std::mutex> lk(cq_mtx_[op.src_rank][pidx][op.rail]);
                cq_[op.src_rank][pidx][op.rail].push_back(op.wr_id);
            }
        }
    }

    uint8_t* slabs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};

    std::mutex              q_mtx_;
    std::condition_variable q_cv_;
    std::vector<PendingOp>  pending_;
    std::atomic<bool>       stop_req_{false};
    std::atomic<bool>       async_delays_{true};
    std::atomic<bool>       ring4_relay_{false};
    std::thread             wire_thread_;

    std::mutex              cq_mtx_[4][3][2];
    std::deque<uint64_t>    cq_[4][3][2];

    std::atomic<uint64_t>   total_data_bytes_{0u};
    std::atomic<uint64_t>   rail0_data_bytes_{0u};
    std::atomic<uint64_t>   rail1_data_bytes_{0u};
    std::atomic<uint64_t>   total_data_writes_{0u};
    std::atomic<uint64_t>   total_flag_only_writes_{0u};
    std::atomic<uint64_t>   ring4_relay_ops_{0u};
    std::atomic<int>        fail_after_data_writes_{-1};

    std::atomic<bool>       late_dma_read_{false};
    std::mutex              fault_mtx_;
    int                     drop_src_  = -1;
    int                     drop_dst_  = -1;
    uint32_t                drop_rail_ = 0u;
    uint64_t                drop_seq_  = 0ull;
};

class SimDirectMrLink {
public:
    SimDirectMrLink(AsyncDelayedDirectMrFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}

    size_t direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool   direct_slab_ready() const noexcept { return true; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write(
            self_rank_, peer_rank_, rail, local_off, remote_off, data_bytes,
            remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    const uint8_t* direct_wire_recv_ptr() const noexcept { return nullptr; }
    bool post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool wait_exchange_full_duplex() { return false; }

private:
    AsyncDelayedDirectMrFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0u;
};

class Ring4MeshAdapter final : public IRingTransport {
public:
    Ring4MeshAdapter(IRingTransport* inner, bool ring4) noexcept : inner_(inner), ring4_(ring4) {}

    int    rank() const noexcept override { return inner_->rank(); }
    int    world_size() const noexcept override { return inner_->world_size(); }
    size_t max_msg_bytes() const noexcept override { return inner_->max_msg_bytes(); }
    bool   supports_direct_mr() const noexcept override { return inner_->supports_direct_mr(); }
    bool   is_ring4() const noexcept override { return ring4_; }

    bool exchange_round(const RingPeerTransfer* xfers, size_t count) override {
        return inner_->exchange_round(xfers, count);
    }
    bool post_direct_write_with_flag(
        int peer_rank, uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) override {
        return inner_->post_direct_write_with_flag(
            peer_rank, rail, local_data_off, remote_data_off,
            data_bytes, remote_flag_off, flag_val, wr_id);
    }
    int poll_direct_send_cq(int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) override {
        return inner_->poll_direct_send_cq(peer_rank, rail, wr_ids_out, max_cqes);
    }
    void record_direct_stats(size_t w, size_t r0, size_t r1, bool inl, bool nr) noexcept override {
        inner_->record_direct_stats(w, r0, r1, inl, nr);
    }
    RingTransportStats stats() const noexcept override { return inner_->stats(); }

private:
    IRingTransport* inner_ = nullptr;
    bool ring4_ = false;
};

struct FourRankHarness {
    bool use_direct_mr = true;
    bool ring4_mode    = false;
    size_t slot_tx_bytes = 0u;
    size_t slot_rx_bytes = 0u;

    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<GpuDirectRingProxy, 4>     proxies;

    AsyncDelayedDirectMrFabric mr_fabric;
    std::array<std::array<std::unique_ptr<SimDirectMrLink>, 3>, 4> mr_links;
    std::array<RdmaDirect4MeshT<SimDirectMrLink>, 4> mr_meshes;
    std::array<std::unique_ptr<Ring4MeshAdapter>, 4> mr_adapters;

    std::unique_ptr<InProcessDirect4Fabric> legacy_fabric;
    std::array<std::unique_ptr<InProcessDirect4Transport>, 4> legacy_transports;

    bool init(size_t tx_bytes, size_t rx_bytes, bool direct_mr, bool ring4 = false,
              bool async_delays = false, size_t rsbal_min = kGpuDirectRingRsbalMinBytes) {
        stop();
        use_direct_mr = direct_mr;
        ring4_mode    = ring4;
        slot_tx_bytes = tx_bytes;
        slot_rx_bytes = rx_bytes;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank           = r;
            scfg.world_size     = 4;
            scfg.slot_tx_bytes  = tx_bytes;
            scfg.slot_rx_bytes  = rx_bytes;
            scfg.slot_aux_bytes = 4096u;
            if (!allocs[r].allocate_ring_slab(scfg)) return false;
            if (direct_mr) {
                mr_fabric.attach_rank(
                    r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
            }
        }

        if (direct_mr) {
            mr_fabric.start(async_delays, ring4);
        } else {
            legacy_fabric = std::make_unique<InProcessDirect4Fabric>(
                std::max<size_t>(rx_bytes, 65536u), rsbal_min);
        }

        for (int r = 0; r < 4; ++r) {
            IRingTransport* tr = nullptr;
            if (direct_mr) {
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    mr_links[r][k] = std::make_unique<SimDirectMrLink>(mr_fabric, r, peer, rx_bytes);
                }
                if (!mr_meshes[r].init(r, mr_links[r][0].get(), mr_links[r][1].get(), mr_links[r][2].get())) {
                    return false;
                }
                mr_meshes[r].set_direct_mr_enabled(true);
                mr_adapters[r] = std::make_unique<Ring4MeshAdapter>(&mr_meshes[r], ring4);
                tr = mr_adapters[r].get();
            } else {
                legacy_transports[r] = std::make_unique<InProcessDirect4Transport>(*legacy_fabric, r);
                tr = legacy_transports[r].get();
            }

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank             = r;
            pcfg.world_size       = 4;
            pcfg.enable_direct_mr = direct_mr;
            pcfg.rsbal_enabled    = true;
            pcfg.rsbal_min_bytes  = rsbal_min;
            pcfg.idle_spin_ns     = 500000ull;
            pcfg.idle_sleep_us    = 50u;
            if (!proxies[r].start(allocs[r].control_host(), tr, pcfg)) return false;
            if (direct_mr && !proxies[r].direct_mr_active()) return false;
        }
        return true;
    }

    void stop() {
        if (legacy_fabric) legacy_fabric->abort_all();
        for (int r = 0; r < 4; ++r) {
            if (allocs[r].control_host()) {
                ring_host_or_release_u32(&allocs[r].control_host()->fault, kRingStatusTransportFailed);
            }
        }
        // Stop proxies FIRST so no proxy posts while wire thread stops, then stop fabric wire thread
        // before freeing ring slabs (matches production quiesce order!).
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        mr_fabric.stop();
        for (int r = 0; r < 4; ++r) allocs[r].release();
        for (int r = 0; r < 4; ++r) {
            mr_adapters[r].reset();
            legacy_transports[r].reset();
            for (int k = 0; k < 3; ++k) mr_links[r][k].reset();
        }
        legacy_fabric.reset();
        mr_fabric.reset_counters();
    }

    ~FourRankHarness() { stop(); }
};

// ============================================================================
// Test 1: Env Flag, VisionTransportState Matrix (P1-2), and Wire Validation
// ============================================================================
void test_env_state_matrix_and_wire_header() {
    CHECK(!vision_roce_bcast_enabled_from_str(nullptr), "null must be off");
    CHECK(!vision_roce_bcast_enabled_from_str(""), "empty must be off");
    CHECK(!vision_roce_bcast_enabled_from_str("0"), "0 must be off");
    CHECK(!vision_roce_bcast_enabled_from_str("false"), "false must be off");
    CHECK(!vision_roce_bcast_enabled_from_str("2"), "non-1 must be off");
    CHECK(vision_roce_bcast_enabled_from_str("1"), "literal 1 must be on");
    ::unsetenv("DS41_VISION_ROCE_BCAST");
    CHECK(!env_vision_roce_bcast(), "unset DS41_VISION_ROCE_BCAST must default off");
    ::setenv("DS41_VISION_ROCE_BCAST", "1", 1);
    CHECK(env_vision_roce_bcast(), "DS41_VISION_ROCE_BCAST=1 must be on");
    ::setenv("DS41_VISION_ROCE_BCAST", "0", 1);
    CHECK(!env_vision_roce_bcast(), "DS41_VISION_ROCE_BCAST=0 must be off");
    ::unsetenv("DS41_VISION_ROCE_BCAST");

    constexpr size_t kSlot12M = 12u * 1024u * 1024u;

    // P1-2: Explicit VisionTransportState matrix separating availability from health!
    {
        const auto p_dis = plan_vision_roce_bcast_rows_state(
            1024u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Disabled);
        CHECK(p_dis.mode == VisionBcastMode::FallbackTcp && p_dis.reason == VisionBcastReason::FlagDisabled,
              "Disabled -> Legacy TCP");

        const auto p_unavail = plan_vision_roce_bcast_rows_state(
            1024u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Unavailable);
        CHECK(p_unavail.mode == VisionBcastMode::FallbackTcp && p_unavail.reason == VisionBcastReason::RoceUnavailable,
              "Unavailable -> Legacy TCP");

        const auto p_ready = plan_vision_roce_bcast_rows_state(
            1024u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Ready);
        CHECK(p_ready.use_roce() && p_ready.num_chunks == 1u, "Ready in-budget -> RoCE");

        const auto p_over = plan_vision_roce_bcast_rows_state(
            1024u, kVisionRowBytesBf16, 65536u, VisionTransportState::Ready);
        CHECK(p_over.mode == VisionBcastMode::FallbackTcp && p_over.reason == VisionBcastReason::ExceedsMaxChunks,
              "Ready over chunk budget -> Legacy TCP");

        // CRITICAL P1-2 invariant: Faulted MUST NEVER fall back to TCP!
        const auto p_fault = plan_vision_roce_bcast_rows_state(
            1024u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Faulted);
        CHECK(p_fault.is_fatal() && !p_fault.use_roce() &&
              p_fault.mode == VisionBcastMode::FatalError &&
              p_fault.reason == VisionBcastReason::TransportFaulted,
              "Faulted MUST return FatalError, NEVER silent TCP fallback");

        const auto p_fault_bytes = plan_vision_roce_bcast_bytes_state(
            10240u, kSlot12M, VisionTransportState::Faulted);
        CHECK(p_fault_bytes.is_fatal() && p_fault_bytes.reason == VisionBcastReason::TransportFaulted,
              "Byte planner Faulted MUST return FatalError");
    }

    // Zero-size no-op
    {
        const auto p0 = plan_vision_roce_bcast_bytes_state(0u, kSlot12M, VisionTransportState::Ready);
        CHECK(p0.is_noop() && p0.reason == VisionBcastReason::ZeroPayload, "0-byte -> EmptyNoop");
        const auto pr0 = plan_vision_roce_bcast_rows_state(0u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Ready);
        CHECK(pr0.is_noop() && pr0.reason == VisionBcastReason::ZeroPayload, "0-row -> EmptyNoop");
    }

    // 4096 rows (40 MiB -> 4 chunks) + wire header fail-closed checks
    {
        const auto p4096 = plan_vision_roce_bcast_rows_state(
            4096u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Ready);
        CHECK(p4096.use_roce() && p4096.num_chunks == 4u && p4096.chunk_bytes(3u) == 4u * 1024u * 1024u,
              "4096 rows must split into 4 chunks (12, 12, 12, 4 MiB)");
        const WireVisionRoceHeader whdr = make_wire_roce_header(p4096);
        CHECK(validate_wire_roce_header(whdr, 4096u, kVisionRowBytesBf16, kSlot12M), "valid wire header");
        WireVisionRoceHeader bad = whdr;
        bad.magic ^= 1u;
        CHECK(!validate_wire_roce_header(bad, 4096u, kVisionRowBytesBf16, kSlot12M), "bad magic fails");
        bad = whdr;
        bad.total_bytes -= 2u;
        CHECK(!validate_wire_roce_header(bad, 4096u, kVisionRowBytesBf16, kSlot12M), "bad total_bytes fails");
        bad = whdr;
        bad.num_chunks = 3u;
        CHECK(!validate_wire_roce_header(bad, 4096u, kVisionRowBytesBf16, kSlot12M), "bad num_chunks fails");
        CHECK(!validate_wire_roce_header(whdr, 4096u, kVisionRowBytesBf16, kSlot12M - 1u), "oversize cap fails");
    }

    std::printf("[PASS] test_env_state_matrix_and_wire_header\n");
}

// ============================================================================
// Test 2: Real Wire Metadata Parser (`SliceByteReader`) + Staged/Forward FSM
//         (P1-1 + P1-4: partial delivery, stale seq, unmatched deadline)
// ============================================================================
void test_wire_metadata_parser_and_staged_fsm() {
    struct MockStepCmdHeader {
        uint32_t magic;
        uint32_t op;
        uint32_t count;
        uint32_t flags;
        uint32_t prompt_total_len;
    };
    constexpr uint32_t kMagic = 0x4453434Du;
    constexpr uint32_t kCmdVis = 18u;

    struct WorkerVisionFsm {
        uint32_t staged_seq = 0u;
        bool     aborted    = false;
        uint32_t staged_elapsed_ms = 0u;
        std::vector<uint32_t> positions;
        WireVisionRoceHeader  roce_hdr{};

        bool parse_vision_roce_pkt(const uint8_t* pkt, size_t len, size_t local_cap, VisionTransportState st) {
            ds41::ctrl::SliceByteReader reader(pkt, len);
            MockStepCmdHeader hdr{};
            if (!reader.read_exact(&hdr, sizeof(hdr)) || hdr.magic != kMagic || hdr.op != kCmdVis) {
                aborted = true;
                return false;
            }
            const uint32_t num_rows = hdr.count;
            const uint32_t vis_seq  = hdr.flags;
            if (num_rows == 0u || num_rows > kVisionRoceMaxRows || vis_seq == 0u) {
                aborted = true;
                return false;
            }
            if (hdr.prompt_total_len != kVisionRoceWireMagic) {
                aborted = true;
                return false;
            }
            WireVisionRoceHeader whdr{};
            if (!reader.read_exact(&whdr, sizeof(whdr)) ||
                st != VisionTransportState::Ready ||
                !validate_wire_roce_header(whdr, num_rows, kVisionRowBytesBf16, local_cap)) {
                aborted = true;
                return false;
            }
            positions.resize(num_rows);
            if (!reader.read_exact(positions.data(), static_cast<size_t>(num_rows) * sizeof(uint32_t))) {
                aborted = true;
                return false;
            }
            roce_hdr = whdr;
            staged_seq = vis_seq;
            staged_elapsed_ms = 0u;
            return true;
        }

        bool on_timeout_poll(uint32_t delta_ms) {
            if (staged_seq != 0u) {
                staged_elapsed_ms += delta_ms;
                if (staged_elapsed_ms >= kVisionStagedForwardDeadlineMs) {
                    staged_seq = 0u;
                    aborted = true;
                    return false; // Fatal bounded deadline expiry!
                }
            }
            return true;
        }

        bool on_forward(uint32_t expected_vis_seq) {
            if (expected_vis_seq != 0u) {
                if (staged_seq != expected_vis_seq) {
                    staged_seq = 0u;
                    aborted = true;
                    return false;
                }
                staged_seq = 0u;
                return true;
            }
            if (staged_seq != 0u) {
                staged_seq = 0u;
                aborted = true;
                return false; // Stale staged vision seq on non-vision forward!
            }
            return true;
        }
    };

    // Build a valid RoCE CMD_VISION_CHUNK wire packet
    constexpr size_t kSlot12M = 12u * 1024u * 1024u;
    const std::vector<uint32_t> pos = {10u, 11u, 12u, 13u};
    const auto plan = plan_vision_roce_bcast_rows_state(4u, kVisionRowBytesBf16, kSlot12M, VisionTransportState::Ready);
    const WireVisionRoceHeader whdr = make_wire_roce_header(plan);
    MockStepCmdHeader hdr{kMagic, kCmdVis, 4u, 77u, kVisionRoceWireMagic};
    std::vector<uint8_t> pkt(sizeof(hdr) + sizeof(whdr) + pos.size() * sizeof(uint32_t));
    std::memcpy(pkt.data(), &hdr, sizeof(hdr));
    std::memcpy(pkt.data() + sizeof(hdr), &whdr, sizeof(whdr));
    std::memcpy(pkt.data() + sizeof(hdr) + sizeof(whdr), pos.data(), pos.size() * sizeof(uint32_t));

    // 1. Valid packet + matching CMD_FORWARD succeeds
    {
        WorkerVisionFsm fsm{};
        CHECK(fsm.parse_vision_roce_pkt(pkt.data(), pkt.size(), kSlot12M, VisionTransportState::Ready),
              "valid RoCE metadata packet must parse");
        CHECK(fsm.positions == pos && fsm.staged_seq == 77u, "positions/seq mismatch");
        CHECK(fsm.on_forward(77u) && !fsm.aborted && fsm.staged_seq == 0u, "matching forward must consume seq");
    }

    // 2. Partial / truncated packet fails closed and aborts
    {
        WorkerVisionFsm fsm{};
        CHECK(!fsm.parse_vision_roce_pkt(pkt.data(), pkt.size() - 4u, kSlot12M, VisionTransportState::Ready),
              "truncated positions must fail closed");
        CHECK(fsm.aborted, "truncated metadata must trigger abort");
    }

    // 3. Reordered / stale forward seq fails closed
    {
        WorkerVisionFsm fsm{};
        CHECK(fsm.parse_vision_roce_pkt(pkt.data(), pkt.size(), kSlot12M, VisionTransportState::Ready), "parse ok");
        CHECK(!fsm.on_forward(78u) && fsm.aborted && fsm.staged_seq == 0u, "mismatched forward seq must fail closed");
    }

    // 4. Non-vision forward while vision seq is staged fails closed
    {
        WorkerVisionFsm fsm{};
        CHECK(fsm.parse_vision_roce_pkt(pkt.data(), pkt.size(), kSlot12M, VisionTransportState::Ready), "parse ok");
        CHECK(!fsm.on_forward(0u) && fsm.aborted && fsm.staged_seq == 0u, "stale staged seq must fail closed");
    }

    // 5. P1-1: Staged-but-unmatched CMD_VISION_CHUNK hits bounded deadline (5000 ms) and aborts!
    {
        WorkerVisionFsm fsm{};
        CHECK(fsm.parse_vision_roce_pkt(pkt.data(), pkt.size(), kSlot12M, VisionTransportState::Ready), "parse ok");
        bool expired = false;
        for (int i = 0; i < 120; ++i) {
            if (!fsm.on_timeout_poll(50u)) {
                expired = true;
                break;
            }
        }
        CHECK(expired && fsm.aborted && fsm.staged_seq == 0u,
              "unmatched staged vision chunk must expire at kVisionStagedForwardDeadlineMs and abort");
    }

    std::printf("[PASS] test_wire_metadata_parser_and_staged_fsm\n");
}

// ============================================================================
// Test 3: Cluster Capability & Startup Agreement
// ============================================================================
void test_capability_and_startup_agreement() {
    ClusterCollectiveCaps caps[4]{};
    for (int r = 0; r < 4; ++r) {
        caps[r].magic = kClusterCapsMagic;
        caps[r].flags = kClusterCapRingDirect | kClusterCapRingZeroCopy | kClusterCapVisionRoceBcast;
        caps[r].ring_max_elems = 1024u * 5120u;
    }
    ClusterCollectiveCaps agreed{};
    bool mismatch = false;
    CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch), "all-4 agree must succeed");
    CHECK(!mismatch && (agreed.flags & kClusterCapVisionRoceBcast) != 0u, "agreed keeps VisionRoceBcast");

    caps[2].flags &= ~kClusterCapVisionRoceBcast;
    CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch), "1-rank opt-out succeeds");
    CHECK(mismatch && (agreed.flags & kClusterCapVisionRoceBcast) == 0u, "1-rank opt-out clears cluster-wide");

    for (int r = 0; r < 4; ++r) caps[r].flags = kClusterCapRingDirect | kClusterCapVisionRoceBcast;
    CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch), "no-zc succeeds");
    CHECK((agreed.flags & kClusterCapVisionRoceBcast) == 0u, "missing RingZeroCopy strips VisionRoceBcast");

    const uint64_t base = 0x123456789ABCDEF0ull;
    CHECK(ds41::fold_vision_roce_bcast_startup_agreement(base, false) == base,
          "effective=false leaves digest unchanged");
    const uint64_t on_digest = ds41::fold_vision_roce_bcast_startup_agreement(base, true);
    CHECK(on_digest != base, "effective=true alters digest");

    ds41::StartupAgreement sa[4]{};
    for (int r = 0; r < 4; ++r) {
        sa[r].abi_version        = 1u;
        sa[r].world_size         = 4u;
        sa[r].max_slots          = 16u;
        sa[r].max_graph_m        = 64u;
        sa[r].max_model_len      = 8192u;
        sa[r].kv_pool_tokens     = 524288u;
        sa[r].flags              = ds41::STARTUP_FLAG_REUSE_EXACT |
                                   ds41::STARTUP_FLAG_SKELETON_SAM |
                                   ds41::STARTUP_FLAG_CONF_ALLOC |
                                   ds41::STARTUP_FLAG_PREFILL_REPL |
                                   ds41::STARTUP_FLAG_EMBED_REPLICATED;
        sa[r].reserved           = 0u;
        sa[r].engram_meta_digest = 0xDEADBEEF12345678ull;
        sa[r].binary_digest_u64  = on_digest;
        sa[r].pack_digest_u64    = 0xCAFEBABE00000001ull;
        sa[r].engram_digest_u64  = 0xCAFEBABE00000002ull;
    }
    std::string err;
    CHECK(ds41::verify_cluster_agreement(sa, 4, &err), "matching StartupAgreement passes");
    sa[3].binary_digest_u64 = base;
    CHECK(!ds41::verify_cluster_agreement(sa, 4, &err) && !err.empty(), "mismatched StartupAgreement fails closed");

    std::printf("[PASS] test_capability_and_startup_agreement\n");
}

// Helper: execute a 4-rank broadcast (optionally pipelined on Root) and verify 0-bit-diff parity + completion record
void run_and_verify_bcast_bytes(
    FourRankHarness& h,
    const std::vector<uint8_t>& payload,
    size_t chunk_cap_bytes,
    uint32_t expected_chunks,
    bool pipeline_root = false,
    uint32_t vision_seq = 1u,
    uint32_t flags = kRingFlagDefault
) {
    std::array<std::vector<uint8_t>, 4> recv_bufs;
    std::array<VisionRxCompletion, 4> comps{};
    for (int r = 1; r < 4; ++r) {
        recv_bufs[r].assign(payload.size(), static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(r)));
    }
    std::array<bool, 4> ok{false, false, false, false};
    std::array<uint32_t, 4> chunks_run{0u, 0u, 0u, 0u};

    std::array<std::thread, 4> threads;
    for (int r = 0; r < 4; ++r) {
        threads[r] = std::thread([&, r]() {
            const uint8_t* src = (r == 0 && !payload.empty()) ? payload.data() : nullptr;
            uint8_t* dst       = (r != 0 && !payload.empty()) ? recv_bufs[r].data() : nullptr;
            VisionRxCompletion* comp = (r != 0) ? &comps[r] : nullptr;
            ok[r] = ring_host_bcast_root0_bytes(
                h.allocs[r].control_host(), src, dst, payload.size(), chunk_cap_bytes,
                flags, 5000u, &chunks_run[r], pipeline_root, comp, vision_seq);
        });
    }
    for (int r = 0; r < 4; ++r) threads[r].join();

    for (int r = 0; r < 4; ++r) {
        CHECK(ok[r], "ring_host_bcast_root0_bytes returned false");
        CHECK(chunks_run[r] == expected_chunks, "unexpected chunks_executed count");
    }
    for (int r = 1; r < 4; ++r) {
        if (!payload.empty()) {
            CHECK(vision_rx_completion_valid(comps[r], vision_seq),
                  "healthy worker receive must commit valid VisionRxCompletion");
            CHECK(std::memcmp(recv_bufs[r].data(), payload.data(), payload.size()) == 0,
                  "bit-exact mismatch on worker received bytes");
        }
    }
}

// ============================================================================
// Test 4 (P0-3 Regression): Poison Destination with Image A, Receive 4-Chunk
//         Image B, Fail Rail 1 During Chunk 2 of 4 -> Prove Guarded Injection
//         Cannot Consume Stale Image A or Partial Image B!
// ============================================================================
void test_p0_3_image_a_b_rail1_mid_chunk_fault() {
    constexpr int kRows = 16;   // 16 vision rows = 163,840 bytes -> 4 chunks of 40,960 bytes!
    constexpr int kH    = static_cast<int>(ds41::kHiddenSize);
    constexpr size_t kChunkCap = 4u * kVisionRowBytesBf16; // 40,960 B (>= 24 KiB -> dual-rail!)
    constexpr size_t kTotalBytes = static_cast<size_t>(kRows) * kVisionRowBytesBf16;

    const std::vector<uint16_t> img_a = make_adversarial_bf16(static_cast<size_t>(kRows) * kH, 0xAAAA0001ull);
    const std::vector<uint16_t> img_b = make_adversarial_bf16(static_cast<size_t>(kRows) * kH, 0xBBBB0002ull);
    std::vector<uint8_t> img_b_bytes(kTotalBytes);
    std::memcpy(img_b_bytes.data(), img_b.data(), kTotalBytes);

    // Verify Image A and Image B differ in every chunk
    for (int c = 0; c < 4; ++c) {
        CHECK(std::memcmp(img_a.data() + static_cast<size_t>(c) * 4u * kH,
                          img_b.data() + static_cast<size_t>(c) * 4u * kH,
                          kChunkCap) != 0,
              "Image A and Image B must differ in every chunk");
    }

    // Part 1: Faulted transfer — Rail 1 dropped on Worker 1 during Chunk 2 of 4 (seq == 2)!
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, /*direct_mr=*/true, /*ring4=*/false, /*async_delays=*/true),
              "P0-3 harness init failed");

        // Drop Rail 1 on Worker 1 for Chunk 2 (seq == 2)!
        h.mr_fabric.inject_drop_write(/*dst_rank=*/1, /*rail=*/1u, /*seq=*/2ull);

        // Pre-poison Worker 1..3 slabs with Image A (simulating reused worker_vis_slab!)
        std::array<std::vector<uint8_t>, 4> worker_slabs;
        std::array<VisionRxCompletion, 4> comps{};
        for (int r = 1; r < 4; ++r) {
            worker_slabs[r].resize(kTotalBytes);
            std::memcpy(worker_slabs[r].data(), img_a.data(), kTotalBytes);
        }
        std::array<bool, 4> ok{true, true, true, true};

        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                const uint8_t* src = (r == 0) ? img_b_bytes.data() : nullptr;
                uint8_t* dst       = (r != 0) ? worker_slabs[r].data() : nullptr;
                VisionRxCompletion* comp = (r != 0) ? &comps[r] : nullptr;
                ok[r] = ring_host_bcast_root0_bytes(
                    h.allocs[r].control_host(), src, dst, kTotalBytes, kChunkCap,
                    kRingFlagDefault, /*timeout_ms=*/200u, nullptr,
                    /*pipeline_root_tx=*/true, comp, /*vision_seq=*/42u);
            });
        }
        for (int r = 0; r < 4; ++r) th[r].join();

        // Worker 1 MUST have failed on Chunk 2!
        CHECK(!ok[1], "Worker 1 must fail when Rail 1 drops during Chunk 2 of 4");
        // Verify Worker 1's slab IS a dangerous hybrid: Chunk 0 == Image B, Chunk 2..3 == stale Image A!
        CHECK(std::memcmp(worker_slabs[1].data(), img_b.data(), kChunkCap) == 0,
              "Chunk 0 should have landed Image B into worker 1 slab");
        CHECK(std::memcmp(worker_slabs[1].data() + 2u * kChunkCap,
                          reinterpret_cast<const uint8_t*>(img_a.data()) + 2u * kChunkCap,
                          kChunkCap) == 0,
              "Chunks 2..3 still hold stale Image A in worker 1 slab");

        // CRITICAL P0-3 ASSERTION: VisionRxCompletion MUST be Fault (NOT Ok) and guarded
        // injection MUST suppress ALL reads from the hybrid slab!
        CHECK(!vision_rx_completion_valid(comps[1], 42u),
              "Worker 1 VisionRxCompletion must be invalid after Rail-1 Chunk-2 drop");
        CHECK(comps[1].status == kVisionRxFault && comps[1].completed_seq == 0u,
              "Worker 1 VisionRxCompletion must record kVisionRxFault and completed_seq=0");

        std::vector<uint32_t> chunk_rows(kRows), embed_idx(kRows);
        for (int i = 0; i < kRows; ++i) {
            chunk_rows[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
            embed_idx[static_cast<size_t>(i)]  = static_cast<uint32_t>(i);
        }
        const uint16_t kTextSentinel = 0x3C00u;
        std::vector<uint16_t> h4(static_cast<size_t>(kRows) * 4u * kH, kTextSentinel);
        const bool injected = vision_inject_mhc_guarded_host(
            reinterpret_cast<const uint16_t*>(worker_slabs[1].data()),
            chunk_rows.data(), embed_idx.data(), h4.data(), kRows, kH,
            &comps[1], /*rx_expected_seq=*/42u);
        CHECK(!injected, "Guarded injection MUST suppress reads when VisionRxCompletion is faulted");
        for (uint16_t v : h4) {
            CHECK(v == kTextSentinel, "NO byte of stale Image A or partial Image B may enter h4!");
        }
    }

    // Part 2: Healthy 4-chunk Image B transfer overwrites Image A -> commits Ok -> bit-exact injection!
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, /*direct_mr=*/true, /*ring4=*/false, /*async_delays=*/true),
              "P0-3 healthy harness init failed");
        std::array<std::vector<uint8_t>, 4> worker_slabs;
        std::array<VisionRxCompletion, 4> comps{};
        for (int r = 1; r < 4; ++r) {
            worker_slabs[r].resize(kTotalBytes);
            std::memcpy(worker_slabs[r].data(), img_a.data(), kTotalBytes);
        }
        std::array<bool, 4> ok{false, false, false, false};
        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                const uint8_t* src = (r == 0) ? img_b_bytes.data() : nullptr;
                uint8_t* dst       = (r != 0) ? worker_slabs[r].data() : nullptr;
                VisionRxCompletion* comp = (r != 0) ? &comps[r] : nullptr;
                ok[r] = ring_host_bcast_root0_bytes(
                    h.allocs[r].control_host(), src, dst, kTotalBytes, kChunkCap,
                    kRingFlagDefault, 5000u, nullptr,
                    /*pipeline_root_tx=*/true, comp, /*vision_seq=*/43u);
            });
        }
        for (int r = 0; r < 4; ++r) th[r].join();

        std::vector<uint32_t> chunk_rows(kRows), embed_idx(kRows);
        for (int i = 0; i < kRows; ++i) {
            chunk_rows[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
            embed_idx[static_cast<size_t>(i)]  = static_cast<uint32_t>(i);
        }
        for (int r = 1; r < 4; ++r) {
            CHECK(ok[r] && vision_rx_completion_valid(comps[r], 43u), "healthy worker must commit seq 43");
            // Mismatched expected seq must still suppress injection!
            std::vector<uint16_t> h4(static_cast<size_t>(kRows) * 4u * kH, 0x1111u);
            CHECK(!vision_inject_mhc_guarded_host(
                      reinterpret_cast<const uint16_t*>(worker_slabs[r].data()),
                      chunk_rows.data(), embed_idx.data(), h4.data(), kRows, kH,
                      &comps[r], /*rx_expected_seq=*/44u),
                  "mismatched expected_seq must suppress injection");
            // Matching seq 43 injects exact Image B into all 4 mHC streams!
            CHECK(vision_inject_mhc_guarded_host(
                      reinterpret_cast<const uint16_t*>(worker_slabs[r].data()),
                      chunk_rows.data(), embed_idx.data(), h4.data(), kRows, kH,
                      &comps[r], /*rx_expected_seq=*/43u),
                  "matching valid completion must allow injection");
            for (int row = 0; row < kRows; ++row) {
                for (int s = 0; s < 4; ++s) {
                    CHECK(std::memcmp(h4.data() + (static_cast<size_t>(row) * 4u + static_cast<size_t>(s)) * kH,
                                      img_b.data() + static_cast<size_t>(row) * kH,
                                      kVisionRowBytesBf16) == 0,
                          "injected BF16 stream must match Image B bit-for-bit");
                }
            }
        }
    }

    std::printf("[PASS] test_p0_3_image_a_b_rail1_mid_chunk_fault\n");
}

// ============================================================================
// Test 5 (P1-4): Asynchronous Delayed Direct-MR Round-Trips:
//   - Independent Rail-0/Rail-1 reordering, ACK jitter, Rank-2 ring4 relay delay
//   - True pipelined 3-slot wraparound (11 chunks, odd chunk cap)
//   - Odd sizes across inline / single-rail / dual-rail boundaries + zero-size
//   - REAL interleaved ALLGATHER_BYTES_1HOP + ALLREDUCE_F32_1HOP + BCAST
// ============================================================================
void test_async_direct_mr_roundtrips(bool ring4_mode, bool ring4_split = false) {
    FourRankHarness h;
    const uint32_t bflags = kRingFlagDefault | (ring4_split ? kRingFlagRing4Split : kRingFlagNone);
    constexpr size_t kSlotBytes = 256u * 1024u;
    // Use 4 KiB RSBAL on ring4 (matching Sparknet ring4 default!) and 24 KiB on switched K4!
    const size_t rsbal_min = ring4_mode ? 4096u : kGpuDirectRingRsbalMinBytes;
    CHECK(h.init(kSlotBytes, kSlotBytes, /*direct_mr=*/true, ring4_mode, /*async_delays=*/true, rsbal_min),
          "Async Direct-MR harness init failed");
    h.mr_fabric.set_late_dma_read(ring4_split); // ranks 1 to 3 pass bytes on from their receive buffers

    // 1. Zero-size no-op
    {
        const uint64_t seq_before = h.allocs[0].control_host()->gpu_seq_counter;
        h.mr_fabric.reset_counters();
        run_and_verify_bcast_bytes(h, {}, kSlotBytes, 0u, /*pipeline_root=*/true, 1u, bflags);
        CHECK(h.allocs[0].control_host()->gpu_seq_counter == seq_before, "zero-size must not advance seq");
        CHECK(h.mr_fabric.total_data_bytes() == 0u && h.mr_fabric.total_flag_only_writes() == 0u,
              "zero-size must issue 0 RDMA writes");
    }

    // 2. Odd byte sizes across inline, single-rail, and dual-rail boundaries
    const size_t odd_sizes[] = {
        1u, 2u, 3u, 7u, 15u, 16u, 17u,
        255u, 256u, 257u,
        4095u, 4096u, 4097u,
        24575u, 24576u, 24577u, 65537u,
    };
    uint32_t vseq = 10u;
    for (size_t i = 0u; i < sizeof(odd_sizes) / sizeof(odd_sizes[0]); ++i) {
        const size_t sz = odd_sizes[i];
        const auto payload = make_adversarial_bytes(sz, 0x1000ull + i);
        h.mr_fabric.reset_counters();
        run_and_verify_bcast_bytes(h, payload, kSlotBytes, 1u, /*pipeline_root=*/true, ++vseq, bflags);
        CHECK(h.mr_fabric.total_data_bytes() == 3u * sz, "unexpected RDMA data byte count");
        if (ring4_split) {
            // Two grants from each worker. One byte leaves the clockwise half empty: three flags without data.
            CHECK(h.mr_fabric.total_flag_only_writes() == (sz == 1u ? 9u : 6u), "ring4 split: unexpected flag-only writes");
            CHECK(h.mr_fabric.ring4_relay_ops() == 0u, "ring4 split must only use direct neighbours");
        } else {
            CHECK(h.mr_fabric.total_flag_only_writes() == 3u, "expected 3 worker phase ACKs");
        }
        if (ring4_mode && !ring4_split) {
            CHECK(h.mr_fabric.ring4_relay_ops() >= 2u, "ring4 must exercise 2-hop relay on Rank 2 ACK + payload");
        }
        if (sz >= rsbal_min) {
            CHECK(h.mr_fabric.rail0_data_bytes() > 0u && h.mr_fabric.rail1_data_bytes() > 0u,
                  "expected dual-rail split >= rsbal_min");
        } else {
            CHECK(h.mr_fabric.rail1_data_bytes() == 0u, "expected single-rail < rsbal_min");
        }
    }

    // 3. True pipelined multi-chunk odd cap wrapping 3-slot ring > 3.5x (11 chunks!)
    //    under independent rail reordering + ACK jitter + Rank-2 ring4 relay delay!
    {
        constexpr size_t kOddCap = 31u * 1024u + 13u; // > 24 KiB -> dual-rail with odd split!
        constexpr size_t kTotal  = 10u * kOddCap + 777u;
        const auto payload = make_adversarial_bytes(kTotal, 0xFACE0011ull);
        run_and_verify_bcast_bytes(h, payload, kOddCap, 11u, /*pipeline_root=*/true, ++vseq, bflags);
    }

    // 4. Realistic BF16 Vision Rows: 184 rows (544x544 image, 8 chunks of 256 KiB) pipelined!
    {
        const uint32_t rows = 184u;
        const auto bf16 = make_adversarial_bf16(static_cast<size_t>(rows) * ds41::kHiddenSize, 0xB16Full);
        std::vector<uint8_t> raw(bf16.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), bf16.data(), raw.size());
        const auto plan = plan_vision_roce_bcast_rows_state(
            rows, kVisionRowBytesBf16, kSlotBytes, VisionTransportState::Ready);
        CHECK(plan.use_roce() && plan.num_chunks == 8u, "184 rows -> 8x 256 KiB chunks");
        run_and_verify_bcast_bytes(h, raw, plan.chunk_cap_bytes, plan.num_chunks, /*pipeline_root=*/true, ++vseq, bflags);
    }

    // 5. Real Interleaved Collectives: ALLREDUCE_F32 -> BCAST -> ALLGATHER_BYTES_1HOP -> BCAST -> ALLREDUCE_F32
    {
        auto run_ar_f32 = [&](uint64_t seed) {
            constexpr size_t kElems = 5120u;
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) {
                in[r].resize(kElems);
                for (size_t i = 0u; i < kElems; ++i) {
                    in[r][i] = static_cast<float>((r + 1) * 10 + static_cast<int>((i + seed) & 7u));
                }
            }
            std::array<std::thread, 4> th;
            std::array<bool, 4> ok{};
            for (int r = 0; r < 4; ++r) {
                th[r] = std::thread([&, r]() {
                    uint64_t seq = 0ull;
                    if (!ring_host_try_stage_and_submit_f32(
                            h.allocs[r].control_host(), in[r].data(),
                            GpuDirectRingOp::ALLREDUCE_F32_1HOP, kElems, kRingFlagDefault, &seq)) {
                        return;
                    }
                    if (!ring_host_wait_slot(h.allocs[r].control_host(), seq, 5000u)) return;
                    const GpuDirectRingSlot& sl =
                        h.allocs[r].control_host()->slots[ring_slot_index(seq, h.allocs[r].control_host()->initial_seq)];
                    for (int k = 0; k < 3; ++k) {
                        const int p = ring_peer_rank(r, k);
                        if (std::memcmp(sl.rx_buf[k], in[p].data(), kElems * sizeof(float)) != 0) return;
                    }
                    ok[r] = true;
                });
            }
            for (int r = 0; r < 4; ++r) th[r].join();
            for (int r = 0; r < 4; ++r) CHECK(ok[r], "interleaved ALLREDUCE_F32_1HOP failed");
        };

        auto run_ag_bytes = [&](size_t qbytes, uint64_t seed) {
            std::array<std::vector<uint8_t>, 4> in;
            for (int r = 0; r < 4; ++r) in[r] = make_adversarial_bytes(qbytes, seed + static_cast<uint64_t>(r) * 97ull);
            std::array<std::thread, 4> th;
            std::array<bool, 4> ok{};
            for (int r = 0; r < 4; ++r) {
                th[r] = std::thread([&, r]() {
                    uint64_t seq = 0ull;
                    if (!ring_host_try_stage_and_submit_bytes(
                            h.allocs[r].control_host(), in[r].data(),
                            GpuDirectRingOp::ALLGATHER_BYTES_1HOP, qbytes, kRingFlagDefault, &seq)) {
                        return;
                    }
                    if (!ring_host_wait_slot(h.allocs[r].control_host(), seq, 5000u)) return;
                    const GpuDirectRingSlot& sl =
                        h.allocs[r].control_host()->slots[ring_slot_index(seq, h.allocs[r].control_host()->initial_seq)];
                    for (int k = 0; k < 3; ++k) {
                        const int p = ring_peer_rank(r, k);
                        if (std::memcmp(sl.rx_buf[k], in[p].data(), qbytes) != 0) return;
                    }
                    ok[r] = true;
                });
            }
            for (int r = 0; r < 4; ++r) th[r].join();
            for (int r = 0; r < 4; ++r) CHECK(ok[r], "interleaved ALLGATHER_BYTES_1HOP failed");
        };

        run_ar_f32(1u);
        run_and_verify_bcast_bytes(h, make_adversarial_bytes(600000u, 0xABCD1u), kSlotBytes, 3u, true, ++vseq, bflags);
        run_ag_bytes(32768u, 0xA601u); // Real ALLGATHER_BYTES_1HOP!
        run_and_verify_bcast_bytes(h, make_adversarial_bytes(10240u * 7u, 0xABCD2u), kSlotBytes, 1u, true, ++vseq, bflags);
        run_ag_bytes(49153u, 0xA602u); // Odd dual-rail ALLGATHER_BYTES_1HOP!
        run_ar_f32(2u);

        const uint64_t s0 = h.allocs[0].control_host()->gpu_seq_counter;
        for (int r = 1; r < 4; ++r) {
            CHECK(h.allocs[r].control_host()->gpu_seq_counter == s0, "ring seq diverged after interleaved ops");
        }
    }

    std::printf("[PASS] test_async_direct_mr_roundtrips (ring4=%d split=%d)\n", ring4_mode ? 1 : 0, ring4_split ? 1 : 0);
}

// ============================================================================
// Test 6: Legacy (`exchange_round`, Non-Direct-MR) Ring Fallback Round-Trip
// ============================================================================
void test_legacy_exchange_roundtrips() {
    FourRankHarness h;
    constexpr size_t kSlotBytes = 64u * 1024u;
    CHECK(h.init(kSlotBytes, kSlotBytes, /*direct_mr=*/false), "Legacy harness init failed");

    run_and_verify_bcast_bytes(h, {}, kSlotBytes, 0u, false, 1u);
    run_and_verify_bcast_bytes(h, make_adversarial_bytes(1337u, 0x55AAu), kSlotBytes, 1u, false, 2u);
    run_and_verify_bcast_bytes(h, make_adversarial_bytes(4u * kSlotBytes + 911u, 0xAA55u), kSlotBytes, 5u, false, 3u);

    std::printf("[PASS] test_legacy_exchange_roundtrips\n");
}

// ============================================================================
// Test 7: Faults, P1-3 Pre-Post Fault Suppression, Bounds, and Abort
// ============================================================================
void test_faults_prepost_check_and_abort() {
    // 7a. P1-3: Sticky fault raised with all worker ACKs already present -> ZERO new data writes posted!
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, /*direct_mr=*/true, false, false), "init 7a failed");
        h.mr_fabric.reset_counters();
        // Pre-populate all 3 worker ACKs for seq=1 on Rank 0 slot 0, AND set sticky fault!
        GpuDirectRingControl* c0 = h.allocs[0].control_host();
        for (int k = 0; k < 3; ++k) {
            ring_host_store_release(&c0->slots[0].phase_ready_flag[k].seq, 1ull);
        }
        ring_host_or_release_u32(&c0->fault, kRingStatusTransportFailed);
        // Directly publish slot 0 doorbell as if GPU had already signaled before observing fault
        c0->slots[0].op          = GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
        c0->slots[0].elem_count  = 4096ull;
        c0->slots[0].dtype_bytes = 1u;
        c0->slots[0].flags       = kRingFlagDefault;
        ring_host_store_release(&c0->slots[0].gpu_ready_seq, 1ull);
        // Wait for proxy to process seq 1 (faulted slots release cpu_done_seq = 1)
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (ring_host_load_acquire(&c0->slots[0].cpu_done_seq) < 1ull &&
               std::chrono::steady_clock::now() < dl) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(ring_host_load_acquire(&c0->slots[0].cpu_done_seq) == 1ull, "proxy must retire faulted slot");
        CHECK(h.mr_fabric.total_data_bytes() == 0u,
              "P1-3: sticky fault with ready ACKs MUST post ZERO data writes");
    }

    // 7b. Invalid bounds (chunk > slot rx_capacity) fails closed
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 32768u, /*direct_mr=*/true), "init 7b failed");
        std::vector<uint8_t> dst(40960u, 0u);
        VisionRxCompletion comp{};
        CHECK(!ring_host_bcast_root0_bytes(
                  h.allocs[1].control_host(), nullptr, dst.data(),
                  dst.size(), 40960u, kRingFlagDefault, 200u, nullptr, false, &comp, 9u),
              "chunk > rx_capacity must fail closed on worker");
        CHECK(!vision_rx_completion_valid(comp, 9u) && comp.status == kVisionRxFault,
              "invalid bounds must mark VisionRxCompletion faulted");
        CHECK((ring_host_load_acquire_u32(&h.allocs[1].control_host()->fault) & kRingStatusInvalidBounds) != 0u,
              "invalid bounds must set kRingStatusInvalidBounds");
    }

    // 7c. Mid-transfer RDMA write failure poisons Rank 0 and fails remaining workers
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, /*direct_mr=*/true, false, true), "init 7c failed");
        h.mr_fabric.inject_fail_on_data_write(1);
        const auto payload = make_adversarial_bytes(16384u, 0x22u);
        std::array<std::vector<uint8_t>, 4> rx;
        std::array<VisionRxCompletion, 4> comps{};
        for (int r = 1; r < 4; ++r) rx[r].resize(payload.size(), 0u);
        std::array<bool, 4> ok{true, true, true, true};

        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                const uint8_t* src = (r == 0) ? payload.data() : nullptr;
                uint8_t* dst       = (r != 0) ? rx[r].data() : nullptr;
                VisionRxCompletion* comp = (r != 0) ? &comps[r] : nullptr;
                ok[r] = ring_host_bcast_root0_bytes(
                    h.allocs[r].control_host(), src, dst, payload.size(), 65536u,
                    kRingFlagDefault, /*timeout_ms=*/150u, nullptr, false, comp, 55u);
            });
        }
        for (int r = 0; r < 4; ++r) th[r].join();

        CHECK(!ok[0], "Rank 0 must observe transport failure");
        int worker_ok = 0, worker_fail = 0;
        for (int r = 1; r < 4; ++r) {
            if (ok[r]) {
                ++worker_ok;
                CHECK(vision_rx_completion_valid(comps[r], 55u), "succeeded worker comp valid");
                CHECK(std::memcmp(rx[r].data(), payload.data(), payload.size()) == 0, "exact bytes");
            } else {
                ++worker_fail;
                CHECK(!vision_rx_completion_valid(comps[r], 55u), "failed worker comp invalid");
            }
        }
        CHECK(worker_ok == 1 && worker_fail == 2, "1 worker succeeded, 2 workers failed");
        CHECK(ring_host_load_acquire_u32(&h.allocs[0].control_host()->fault) != 0u,
              "Rank 0 fault register must be non-zero");
    }

    // 7d. Coordinated abort when Rank 3 misses collective (unblocks Rank 0 & Workers 1..2 promptly!)
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, /*direct_mr=*/true, false, true), "init 7d failed");
        const auto payload = make_adversarial_bytes(16384u, 0x33u);
        std::array<std::vector<uint8_t>, 4> rx;
        std::array<VisionRxCompletion, 4> comps{};
        for (int r = 1; r < 4; ++r) rx[r].resize(payload.size(), 0u);
        std::array<bool, 4> ok{true, true, true, true};

        const auto t0 = std::chrono::steady_clock::now();
        std::array<std::thread, 3> th;
        for (int r = 0; r < 3; ++r) {
            th[r] = std::thread([&, r]() {
                const uint8_t* src = (r == 0) ? payload.data() : nullptr;
                uint8_t* dst       = (r != 0) ? rx[r].data() : nullptr;
                VisionRxCompletion* comp = (r != 0) ? &comps[r] : nullptr;
                ok[r] = ring_host_bcast_root0_bytes(
                    h.allocs[r].control_host(), src, dst, payload.size(), 65536u,
                    kRingFlagDefault, /*timeout_ms=*/2000u, nullptr, false, comp, 66u);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        for (int r = 0; r < 4; ++r) {
            ring_host_or_release_u32(&h.allocs[r].control_host()->fault, kRingStatusTransportFailed);
        }
        for (int r = 0; r < 3; ++r) th[r].join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

        CHECK(!ok[0], "aborted Rank 0 must return false");
        CHECK(elapsed_ms < 1500, "coordinated abort must unblock promptly");
    }

    std::printf("[PASS] test_faults_prepost_check_and_abort\n");
}

void test_local_vision_staging_ring4_gate() {
    // Multi-rank cluster mode: requires negotiated cluster capability and non-ring4 topology.
    CHECK(!effective_local_vision_staging(/*env=*/true,  /*cluster=*/true,  /*agreed=*/false, /*ring4=*/false),
          "disabled negotiated vision_roce_bcast MUST gate off local async staging");
    CHECK( effective_local_vision_staging(/*env=*/true,  /*cluster=*/true,  /*agreed=*/true,  /*ring4=*/false),
          "switched negotiated vision_roce_bcast enables local async staging");
    CHECK(!effective_local_vision_staging(/*env=*/true,  /*cluster=*/true,  /*agreed=*/true,  /*ring4=*/true),
          "ring4 MUST gate off local async staging even when ring4 vision RoCE is negotiated");
    CHECK(!effective_local_vision_staging(/*env=*/true,  /*cluster=*/true,  /*agreed=*/false, /*ring4=*/true),
          "ring4 without negotiated vision RoCE gates off local async staging");
    CHECK(!effective_local_vision_staging(/*env=*/false, /*cluster=*/true,  /*agreed=*/true,  /*ring4=*/false),
          "env=0 keeps local staging off even if capability flag were true");
    CHECK(!effective_local_vision_staging(/*env=*/false, /*cluster=*/true,  /*agreed=*/true,  /*ring4=*/true),
          "env=0 on ring4 keeps local staging off");
    CHECK(!effective_local_vision_staging(/*env=*/false, /*cluster=*/true,  /*agreed=*/false, /*ring4=*/false),
          "both off keeps local staging off");
    // Standalone single-rank mode (no active cluster): follows env request.
    CHECK( effective_local_vision_staging(/*env=*/true,  /*cluster=*/false, /*agreed=*/false),
          "standalone single-rank follows env=1");
    CHECK(!effective_local_vision_staging(/*env=*/false, /*cluster=*/false, /*agreed=*/true),
          "standalone single-rank follows env=0");
    std::printf("[PASS] test_local_vision_staging_ring4_gate\n");
}

// ============================================================================
// Test 9: DS41_RING4_VISION_ROCE, the split ring4 broadcast
// ============================================================================
void test_ring4_vision_switch_and_geometry() {
    ::unsetenv("DS41_RING4_VISION_ROCE");
    CHECK(env_ring4_vision_roce(), "DS41_RING4_VISION_ROCE must default on for ring4");
    for (const char* v : {"0", "false", "no", "off", "2", " 1"}) {
        ::setenv("DS41_RING4_VISION_ROCE", v, 1);
        CHECK(!env_ring4_vision_roce(), "explicit off/invalid turns DS41_RING4_VISION_ROCE off");
    }
    for (const char* v : {"", "1", "true", "on", "yes"}) {
        ::setenv("DS41_RING4_VISION_ROCE", v, 1);
        CHECK(env_ring4_vision_roce() && !env_vision_roce_bcast(), "each switch has its own variable");
    }
    ::unsetenv("DS41_RING4_VISION_ROCE");

    // A switched cluster ignores the ring4 switch, a ring ignores the switched one.
    CHECK(!vision_roce_requested(false, false, false) && !vision_roce_requested(false, false, true), "both off");
    CHECK(vision_roce_requested(true, false, false) && !vision_roce_requested(true, false, true),
          "DS41_VISION_ROCE_BCAST alone keeps TCP on ring4");
    CHECK(!vision_roce_requested(false, true, false) && vision_roce_requested(false, true, true),
          "DS41_RING4_VISION_ROCE alone changes nothing on a switched cluster");

    const uint64_t base = 0x123456789ABCDEF0ull;
    CHECK(ds41::fold_ring4_vision_roce_startup_agreement(base, false) == base, "off leaves the digest unchanged");
    const uint64_t on = ds41::fold_ring4_vision_roce_startup_agreement(base, true);
    CHECK(on != base && on != ds41::fold_vision_roce_bcast_startup_agreement(base, true), "on has its own tag");

    // The flag must not collide with one that a kernel or the proxy already reads.
    CHECK((kRingFlagRing4Split & (kRingFlagDefault | kRingFlagForceDualRail | kRingFlagOutputBf16 | kRingLocalPdlConsumer)) == 0u,
          "kRingFlagRing4Split needs its own bit");

    constexpr size_t kMiB = 1024u * 1024u;
    static_assert(2u * kRing4BcastMaxSegs <= kGpuDirectRingPeers * kRingWormholeNumWaves, "one flag pair per segment");
    for (size_t sz : {size_t{1}, size_t{2}, size_t{3}, size_t{127}, size_t{4095}, size_t{4096}, size_t{4097}, size_t{65537},
                      2u * kMiB - 1u, 2u * kMiB, 2u * kMiB + 1u, 2u * kMiB + 129u, 3u * kMiB + 5u, 7u * kMiB + 1u,
                      12u * kMiB - 3u, 12u * kMiB, 36u * kMiB}) {
        size_t pos = 0u;
        for (int dir = 0; dir < 2; ++dir) {
            const Ring4BcastHalf half = ring4_bcast_half(sz, dir);
            CHECK(half.off == pos && half.n_segs >= 1u && half.n_segs <= kRing4BcastMaxSegs, "bad half");
            CHECK(half.bytes <= sz / 2u + 64u, "the halves must have the same size, up to the alignment");
            for (uint32_t i = 0u; i < half.n_segs; ++i) {
                CHECK(half.seg_off(i) == pos, "segments must follow each other");
                CHECK(half.seg_len(i) > 0u || half.bytes == 0u, "no empty segment in a half with data");
                pos += half.seg_len(i);
            }
        }
        CHECK(pos == sz, "the segments must cover the chunk exactly");
    }
    CHECK(ring4_bcast_half(12u * kMiB, 0).n_segs == 6u && ring4_bcast_half(12u * kMiB, 1).n_segs == 6u,
          "an engine chunk of 12 MiB has six segments per direction");

    const auto plan = plan_vision_roce_bcast_rows_state(
        kVisionRoceMaxRows, kVisionRowBytesBf16, 12u * kMiB, VisionTransportState::Ready);
    CHECK(plan.use_roce() && plan.total_bytes == 160u * kMiB && plan.num_chunks == 14u, "largest request: 14 chunks");
    std::printf("[PASS] test_ring4_vision_switch_and_geometry\n");
}

// Chunks of several segments per direction, with the slot size and chunk size of the engine.
void test_ring4_split_large_chunks() {
    constexpr size_t kMiB = 1024u * 1024u;
    FourRankHarness h;
    CHECK(h.init(12u * kMiB, 12u * kMiB, /*direct_mr=*/true, /*ring4=*/true, /*async_delays=*/true, 4096u),
          "large split harness init failed");
    h.mr_fabric.set_late_dma_read(true);
    const auto payload = make_adversarial_bytes(27u * kMiB + 13u, 0x27A11ull);
    run_and_verify_bcast_bytes(h, payload, 12u * kMiB, 3u, /*pipeline_root=*/true, 7u,
                               kRingFlagDefault | kRingFlagRing4Split);
    CHECK(h.mr_fabric.total_data_bytes() == 3u * payload.size(), "every worker gets every byte once");
    CHECK(h.mr_fabric.ring4_relay_ops() == 0u, "ring4 split must only use direct neighbours");
    std::printf("[PASS] test_ring4_split_large_chunks\n");
}

struct SplitRun {
    std::array<std::vector<uint8_t>, 4> rx;
    std::array<VisionRxCompletion, 4>   comps{};
    std::array<bool, 4>                 ok{};
};

// One broadcast over old content. `skip` = a rank that never joins, -1 for none.
SplitRun run_split(FourRankHarness& h, const std::vector<uint8_t>& payload, const std::vector<uint8_t>& old,
                   size_t cap, uint32_t timeout_ms, uint32_t vseq, int skip = -1) {
    SplitRun run;
    std::array<std::thread, 4> th;
    for (int r = 0; r < 4; ++r) {
        if (r != 0) run.rx[r] = old;
        if (r == skip) continue;
        th[r] = std::thread([&, r]() {
            run.ok[r] = ring_host_bcast_root0_bytes(
                h.allocs[r].control_host(), r == 0 ? payload.data() : nullptr, r != 0 ? run.rx[r].data() : nullptr,
                payload.size(), cap, kRingFlagDefault | kRingFlagRing4Split, timeout_ms, nullptr,
                /*pipeline_root_tx=*/true, r != 0 ? &run.comps[r] : nullptr, vseq);
        });
    }
    for (auto& t : th) if (t.joinable()) t.join();
    return run;
}

// Injection of the received rows: a valid record gives the exact image, anything else touches nothing.
void check_guarded_injection(const SplitRun& run, int r, const std::vector<uint8_t>& payload, uint32_t vseq, bool want_ok) {
    constexpr int kH = static_cast<int>(ds41::kHiddenSize);
    const int rows = static_cast<int>(payload.size() / kVisionRowBytesBf16);
    std::vector<uint32_t> idx(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) idx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    std::vector<uint16_t> h4(static_cast<size_t>(rows) * 4u * kH, 0x3C00u);
    const bool injected = vision_inject_mhc_guarded_host(
        reinterpret_cast<const uint16_t*>(run.rx[r].data()), idx.data(), idx.data(), h4.data(), rows, kH,
        &run.comps[r], vseq);
    CHECK(injected == want_ok, "injection must follow the completion record");
    if (want_ok) {
        for (int row = 0; row < rows; ++row) {
            CHECK(std::memcmp(h4.data() + static_cast<size_t>(row) * 4u * kH,
                              payload.data() + static_cast<size_t>(row) * kVisionRowBytesBf16, kVisionRowBytesBf16) == 0,
                  "injected row differs from the image");
        }
    } else {
        CHECK(std::all_of(h4.begin(), h4.end(), [](uint16_t v) { return v == 0x3C00u; }), "a failed transfer was injected");
    }
}

// One rail of one cable loses one chunk: exactly the ranks behind that cable must fail, whatever the hop.
void test_ring4_split_dropped_rails() {
    constexpr size_t kCap = 4u * kVisionRowBytesBf16; // 40,960 bytes, two rails
    const auto old = make_adversarial_bytes(4u * kCap, 0xAAAA1ull);
    const auto img = make_adversarial_bytes(4u * kCap, 0xBBBB2ull);
    struct Link { int src, dst; std::array<bool, 4> fails; };
    const Link links[] = {
        {0, 1, {false, true, true, true}},  {1, 2, {false, false, true, true}}, {2, 3, {false, false, false, true}},
        {0, 3, {false, true, true, true}},  {3, 2, {false, true, true, false}}, {2, 1, {false, true, false, false}},
    };
    uint32_t vseq = 100u;
    for (const Link& l : links) {
        for (uint32_t rail = 0u; rail < 2u; ++rail) {
            FourRankHarness h;
            CHECK(h.init(65536u, 65536u, true, /*ring4=*/true, /*async_delays=*/true, 4096u), "drop harness init failed");
            h.mr_fabric.set_late_dma_read(true);
            h.mr_fabric.inject_drop_link(l.src, l.dst, rail, /*seq=*/4ull); // the last of four chunks
            ++vseq;
            const SplitRun run = run_split(h, img, old, kCap, /*timeout_ms=*/400u, vseq);
            for (int r = 1; r < 4; ++r) {
                CHECK(run.ok[r] == !l.fails[r], "a rank behind the lost cable must fail, no other one");
                CHECK(run.comps[r].status == (l.fails[r] ? kVisionRxFault : kVisionRxOk), "wrong completion status");
                // Before the lost chunk the bytes are there: the record alone keeps the mix of images out.
                CHECK(std::memcmp(run.rx[r].data(), img.data(), 3u * kCap) == 0, "the first three chunks must arrive");
                if (l.fails[r]) CHECK(std::memcmp(run.rx[r].data() + 3u * kCap, old.data() + 3u * kCap, kCap) == 0,
                                      "a lost chunk must not be unpacked");
                check_guarded_injection(run, r, img, vseq, !l.fails[r]);
            }
        }
    }
    // Lost in the middle: no rank may finish, because the next chunk needs all of them.
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, true, true, true, 4096u), "mid-drop harness init failed");
        h.mr_fabric.inject_drop_link(2, 3, 1u, 2ull);
        const SplitRun run = run_split(h, img, old, kCap, 250u, 200u);
        for (int r = 1; r < 4; ++r) check_guarded_injection(run, r, img, 200u, false);
    }
    std::printf("[PASS] test_ring4_split_dropped_rails\n");
}

void test_ring4_split_post_failures_and_missing_rank() {
    constexpr size_t kCap = 4u * kVisionRowBytesBf16;
    const auto old = make_adversarial_bytes(kCap, 0xCCCC3ull);
    const auto img = make_adversarial_bytes(kCap, 0xDDDD4ull);
    // One chunk is 12 data writes: 6 hops, 2 rails. Every one of them fails once.
    for (int n = 0; n < 12; ++n) {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, true, true, true, 4096u), "post-failure harness init failed");
        h.mr_fabric.inject_fail_on_data_write(n);
        const SplitRun run = run_split(h, img, old, kCap, 250u, 300u);
        int failed = 0, faults = 0;
        for (int r = 0; r < 4; ++r) faults += ring_host_load_acquire_u32(&h.allocs[r].control_host()->fault) != 0u;
        for (int r = 1; r < 4; ++r) {
            failed += !run.ok[r];
            check_guarded_injection(run, r, img, 300u, run.ok[r]);
        }
        CHECK(failed >= 1 && faults >= 1, "a failed post must reach a worker and a fault register");
    }
    // A worker that never enters the op. Rank 0 may not leave it before all of them have entered, because the
    // ops that follow write into their slots. Ranks 1 and 3 hold back their own grant until rank 2 is there.
    for (int missing = 1; missing < 4; ++missing) {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, true, true, true, 4096u), "missing-rank harness init failed");
        std::thread abort([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            for (int r = 0; r < 4; ++r) {
                ring_host_or_release_u32(&h.allocs[r].control_host()->fault, kRingStatusTransportFailed);
            }
        });
        const auto t0 = std::chrono::steady_clock::now();
        const SplitRun run = run_split(h, img, old, kCap, /*timeout_ms=*/4000u, 400u, missing);
        abort.join();
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2000), "an abort must unblock all ranks");
        for (int r = 1; r < 4; ++r) if (r != missing) check_guarded_injection(run, r, img, 400u, false);
        if (missing == 2) CHECK(h.mr_fabric.total_data_bytes() == 0u, "rank 0 must wait for rank 2, two hops away");
    }
    // Without the ring4 topology the flag has no effect: three plain copies from rank 0.
    {
        FourRankHarness h;
        CHECK(h.init(65536u, 65536u, true, /*ring4=*/false, true), "switched harness init failed");
        run_and_verify_bcast_bytes(h, img, kCap, 1u, true, 500u, kRingFlagDefault | kRingFlagRing4Split);
        CHECK(h.mr_fabric.total_flag_only_writes() == 3u, "a switched cluster keeps the plain broadcast");
    }
    std::printf("[PASS] test_ring4_split_post_failures_and_missing_rank\n");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    test_env_state_matrix_and_wire_header();
    test_local_vision_staging_ring4_gate();
    test_wire_metadata_parser_and_staged_fsm();
    test_capability_and_startup_agreement();
    test_p0_3_image_a_b_rail1_mid_chunk_fault();
    test_async_direct_mr_roundtrips(/*ring4_mode=*/false);
    test_async_direct_mr_roundtrips(/*ring4_mode=*/true);
    test_legacy_exchange_roundtrips();
    test_faults_prepost_check_and_abort();
    test_ring4_vision_switch_and_geometry();
    test_async_direct_mr_roundtrips(/*ring4_mode=*/true, /*ring4_split=*/true);
    test_ring4_split_large_chunks();
    test_ring4_split_dropped_rails();
    test_ring4_split_post_failures_and_missing_rank();
    std::printf("PASS: test_vision_roce_bcast_host (%d checks)\n", g_checks);
    return 0;
}
