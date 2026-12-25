// ============================================================================
// tests/test_tp2_ring_host.cpp
// Standalone host CI suite for WORLD=2 1-Peer Direct-MR Dual/Quad-Rail Ring:
//   - Policy, slab sizing (~153 MiB), 64-elem RingHalfPartition, thresholds
//   - All 8 W=2 ops (Direct-MR + Two-Sided fallback):
//       ALLREDUCE_F32_1HOP, ALLREDUCE_BF16_1HOP, RS_F32_AG_BF16_2ROUND,
//       PREFILL_RS_F32_TO_BF16, ALLGATHER_BF16_1HOP, ALLGATHER_BYTES_1HOP,
//       ALLTOALL_FP8_1HOP, BCAST_ROOT0_BYTES_1HOP
//   - IEEE-754 edge floats & exact 0-ULP __fadd_rn(r0, r1) -> RNE BF16 parity
//   - Dual-rail 4096 B striping & optional Quad-Rail 400G (4 rails, peer_rx_flag[1][0..1])
//   - Sequence wraparound across UINT64_MAX - 20 -> 0 -> ...
//   - 3-slot RX credit flow control (phase_ready_flag[0] hold + release, zero overwrite)
//   - Fail-closed fault propagation (invalid 3/4-rank ops, post failure, CQ error, config mismatch)
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_sharded_reads.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::comm;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, (msg), #cond);    \
            ++g_failures;                                                                         \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

inline uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float make_f32(int rank, size_t idx, uint64_t seed) noexcept {
    const uint64_t h = (seed * 6364136223846793005ULL +
                        static_cast<uint64_t>(rank + 1) * 1442695040888963407ULL +
                        static_cast<uint64_t>(idx) * 2654435761ULL);
    const int32_t s = static_cast<int32_t>((h >> 24) & 0xFFFFu) - 32768;
    return static_cast<float>(s) * (1.0f / 4096.0f);
}

inline uint16_t make_bf16(int rank, size_t idx, uint64_t seed) noexcept {
    return float_to_bf16_rn(make_f32(rank, idx, seed));
}

// ============================================================================
// Simulated 2-Rank Direct-MR + Two-Sided Fabric (2-Rail or 4-Rail Quad-Rail)
// ============================================================================
class Ring2Fabric {
public:
    explicit Ring2Fabric(size_t max_msg_bytes = 64u * 1024u, uint32_t num_rails = 2u)
        : max_msg_bytes_(max_msg_bytes), num_rails_(num_rails) {}

    void attach_slab(int rank, uint8_t* base, size_t bytes) {
        std::lock_guard<std::mutex> lk(mtx_);
        slab_base_[rank]  = base;
        slab_bytes_[rank] = bytes;
    }

    void set_fail_post_rank(int rank, bool fail) {
        fail_post_[rank].store(fail, std::memory_order_release);
    }

    void set_fail_cq_rank(int rank, bool fail) {
        fail_cq_[rank].store(fail, std::memory_order_release);
    }

    void set_fail_exchange_rank(int rank, bool fail) {
        fail_exchange_[rank].store(fail, std::memory_order_release);
    }

    void set_direct_mr_enabled(bool en) {
        direct_mr_enabled_.store(en, std::memory_order_release);
    }

    uint64_t rail_bytes(int rank, uint32_t rail) const noexcept {
        return rail_tx_bytes_[rank][rail].load(std::memory_order_acquire);
    }

    uint64_t rail_posts(int rank, uint32_t rail) const noexcept {
        return rail_tx_posts_[rank][rail].load(std::memory_order_acquire);
    }

    void reset_rail_counters() noexcept {
        for (int r = 0; r < 2; ++r) {
            for (uint32_t q = 0; q < 4u; ++q) {
                rail_tx_bytes_[r][q].store(0u, std::memory_order_relaxed);
                rail_tx_posts_[r][q].store(0u, std::memory_order_relaxed);
            }
        }
    }

    bool post_direct_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 2 || dst_rank < 0 || dst_rank >= 2 || src_rank == dst_rank) return false;
        if (rail >= num_rails_) return false;
        if (fail_post_[src_rank].load(std::memory_order_acquire)) return false;

        uint8_t* lbase = nullptr;
        uint8_t* rbase = nullptr;
        size_t lbytes = 0u, rbytes = 0u;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            lbase = slab_base_[src_rank];
            rbase = slab_base_[dst_rank];
            lbytes = slab_bytes_[src_rank];
            rbytes = slab_bytes_[dst_rank];
        }
        if (!lbase || !rbase) return false;
        if (data_bytes > 0u) {
            if (local_data_off > lbytes || data_bytes > lbytes - local_data_off) return false;
            if (remote_data_off > rbytes || data_bytes > rbytes - remote_data_off) return false;
            std::memcpy(rbase + remote_data_off, lbase + local_data_off, data_bytes);
        }
        if (remote_flag_off + sizeof(uint64_t) > rbytes) return false;
        std::atomic_thread_fence(std::memory_order_release);
        ring_host_store_release(reinterpret_cast<uint64_t*>(rbase + remote_flag_off), flag_val);

        if (data_bytes > 0u) {
            rail_tx_bytes_[src_rank][rail].fetch_add(data_bytes, std::memory_order_relaxed);
            rail_tx_posts_[src_rank][rail].fetch_add(1u, std::memory_order_relaxed);
        }

        {
            std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][rail]);
            cq_[src_rank][rail].push_back(wr_id);
        }
        return true;
    }

    int poll_direct_send_cq(int src_rank, uint32_t rail, uint64_t* out, int max_cqes) {
        if (src_rank < 0 || src_rank >= 2 || rail >= num_rails_ || max_cqes <= 0) return -1;
        if (fail_cq_[src_rank].load(std::memory_order_acquire)) return -1;
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][rail]);
        const int n = std::min<int>(max_cqes, static_cast<int>(cq_[src_rank][rail].size()));
        for (int i = 0; i < n; ++i) out[i] = cq_[src_rank][rail][static_cast<size_t>(i)];
        cq_[src_rank][rail].erase(cq_[src_rank][rail].begin(), cq_[src_rank][rail].begin() + n);
        return n;
    }

    bool exchange_one(int self_rank, const RingPeerTransfer& x) {
        if (self_rank < 0 || self_rank >= 2 || x.peer_rank != (self_rank ^ 1)) return false;
        if (fail_exchange_[self_rank].load(std::memory_order_acquire)) return false;
        if (x.wire_bytes > max_msg_bytes_ || x.tx_bytes > x.wire_bytes || x.rx_bytes > x.wire_bytes) return false;

        std::unique_lock<std::mutex> lk(ex_mtx_);
        const uint64_t gen = ex_gen_;
        ex_present_[self_rank] = true;
        ex_seq_[self_rank]     = x.seq;
        ex_wire_[self_rank]    = x.wire_bytes;
        ex_buf_[self_rank].assign(x.wire_bytes, 0u);
        if (x.tx_bytes > 0u && x.tx_ptr) {
            std::memcpy(ex_buf_[self_rank].data(), x.tx_ptr, x.tx_bytes);
        }

        if (ex_present_[0] && ex_present_[1]) {
            ex_mismatch_ = (ex_seq_[0] != ex_seq_[1]) || (ex_wire_[0] != ex_wire_[1]);
            ex_cv_.notify_all();
        } else {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            if (!ex_cv_.wait_until(lk, dl, [&] {
                    return (ex_present_[0] && ex_present_[1]) ||
                           fail_exchange_[0].load(std::memory_order_acquire) ||
                           fail_exchange_[1].load(std::memory_order_acquire);
                })) {
                return false;
            }
            if (!(ex_present_[0] && ex_present_[1])) return false;
        }

        if (ex_mismatch_) return false;
        const int peer = self_rank ^ 1;
        if (x.rx_bytes > 0u && x.rx_ptr) {
            std::memcpy(x.rx_ptr, ex_buf_[peer].data(), x.rx_bytes);
        }
        ++ex_done_;
        if (ex_done_ == 2) {
            ex_present_[0] = ex_present_[1] = false;
            ex_done_ = 0;
            ++ex_gen_;
            ex_cv_.notify_all();
        } else {
            ex_cv_.wait(lk, [&] { return ex_gen_ != gen; });
        }
        return true;
    }

    size_t   max_msg_bytes() const noexcept { return max_msg_bytes_; }
    uint32_t num_rails() const noexcept { return num_rails_; }
    bool     direct_mr_enabled() const noexcept { return direct_mr_enabled_.load(std::memory_order_acquire); }

private:
    size_t   max_msg_bytes_;
    uint32_t num_rails_;
    std::atomic<bool> direct_mr_enabled_{true};
    std::atomic<bool> fail_post_[2]{{false}, {false}};
    std::atomic<bool> fail_cq_[2]{{false}, {false}};
    std::atomic<bool> fail_exchange_[2]{{false}, {false}};

    std::mutex mtx_;
    uint8_t* slab_base_[2]{nullptr, nullptr};
    size_t   slab_bytes_[2]{0u, 0u};

    std::mutex cq_mtx_[2][4];
    std::vector<uint64_t> cq_[2][4];

    std::atomic<uint64_t> rail_tx_bytes_[2][4]{};
    std::atomic<uint64_t> rail_tx_posts_[2][4]{};

    std::mutex ex_mtx_;
    std::condition_variable ex_cv_;
    bool     ex_present_[2]{false, false};
    uint32_t ex_seq_[2]{0u, 0u};
    size_t   ex_wire_[2]{0u, 0u};
    std::vector<uint8_t> ex_buf_[2];
    bool     ex_mismatch_ = false;
    int      ex_done_ = 0;
    uint64_t ex_gen_ = 0u;
};

class Ring2Transport final : public IRingTransport {
public:
    Ring2Transport(Ring2Fabric* fab, int rank) : fab_(fab), rank_(rank) {}

    int      rank() const noexcept override { return rank_; }
    int      world_size() const noexcept override { return 2; }
    size_t   max_msg_bytes() const noexcept override { return fab_->max_msg_bytes(); }
    uint32_t num_rails() const noexcept override { return fab_->num_rails(); }
    bool     supports_direct_mr() const noexcept override { return fab_->direct_mr_enabled(); }

    bool post_direct_write_with_flag(
        int peer_rank, uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) override {
        return fab_->post_direct_write_with_flag(
            rank_, peer_rank, rail, local_data_off, remote_data_off, data_bytes, remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) override {
        if (peer_rank != (rank_ ^ 1)) return -1;
        return fab_->poll_direct_send_cq(rank_, rail, wr_ids_out, max_cqes);
    }

    void record_direct_stats(
        size_t wire_bytes, size_t r0_bytes, size_t r1_bytes, bool inline_hit, bool new_round
    ) noexcept override {
        std::lock_guard<std::mutex> lk(st_mtx_);
        stats_.exchanges_completed += 1u;
        stats_.total_tx_bytes      += wire_bytes;
        stats_.rail0_tx_bytes      += r0_bytes;
        stats_.rail1_tx_bytes      += r1_bytes;
        if (inline_hit) stats_.inline_tx_count += 1u;
        if (new_round)  stats_.rounds_completed += 1u;
    }

    bool exchange_round(const RingPeerTransfer* xfers, size_t count) override {
        if (count == 0u) return true;
        if (!xfers || count != 1u) return false;
        if (!fab_->exchange_one(rank_, xfers[0])) return false;
        std::lock_guard<std::mutex> lk(st_mtx_);
        stats_.exchanges_completed += 1u;
        stats_.rounds_completed    += 1u;
        stats_.total_tx_bytes      += xfers[0].wire_bytes;
        return true;
    }

    RingTransportStats stats() const noexcept override {
        std::lock_guard<std::mutex> lk(st_mtx_);
        return stats_;
    }

private:
    Ring2Fabric* fab_;
    int rank_;
    mutable std::mutex st_mtx_;
    RingTransportStats stats_{};
};

// Mock link for testing RdmaDirect4MeshT<MockDualLink> with set_aux_peer_link (4-rail routing!)
class MockDualLink {
public:
    MockDualLink(Ring2Fabric* fab, int self, int peer, uint32_t rail_base)
        : fab_(fab), self_(self), peer_(peer), rail_base_(rail_base) {}

    size_t direct_wire_capacity_bytes() const noexcept { return fab_->max_msg_bytes(); }
    bool   direct_slab_ready() const noexcept { return true; }
    size_t stripe_threshold_bytes() const noexcept { return kGpuDirectRing2RsbalMinBytes; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fab_->post_direct_write_with_flag(
            self_, peer_, rail_base_ + rail, local_data_off, remote_data_off, data_bytes,
            remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fab_->poll_direct_send_cq(self_, rail_base_ + rail, wr_ids_out, max_cqes);
    }

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    const uint8_t* direct_wire_recv_ptr() const noexcept { return nullptr; }
    bool post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool wait_exchange_full_duplex() { return false; }

private:
    Ring2Fabric* fab_;
    int self_;
    int peer_;
    uint32_t rail_base_;
};

struct Ring2Cluster {
    Ring2Fabric fab;
    std::unique_ptr<Ring2Transport> tr[2];
    GpuDirectRingAllocator alloc[2];
    GpuDirectRingProxy proxy[2];
    bool started = false;

    Ring2Cluster(
        size_t slot_tx, size_t slot_rx, size_t slot_aux,
        bool direct_mr = true, uint32_t num_rails = 2u,
        uint64_t initial_seq = 0ull, size_t rsbal_min = kGpuDirectRing2RsbalMinBytes,
        size_t max_msg = 64u * 1024u
    ) : fab(max_msg, num_rails) {
        fab.set_direct_mr_enabled(direct_mr);
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 2;
            scfg.slot_tx_bytes = slot_tx;
            scfg.slot_rx_bytes = slot_rx;
            scfg.slot_aux_bytes = slot_aux;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            scfg.initial_seq = initial_seq;
            if (!alloc[r].allocate_ring_slab(scfg)) return;
            fab.attach_slab(r, static_cast<uint8_t*>(alloc[r].slab_host_ptr()), alloc[r].slab_bytes());
            tr[r] = std::make_unique<Ring2Transport>(&fab, r);
        }
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 2;
            pcfg.enable_direct_mr = direct_mr;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = rsbal_min;
            pcfg.initial_seq = initial_seq;
            pcfg.idle_spin_ns = 100000ull;
            pcfg.idle_sleep_us = 20u;
            if (!proxy[r].start(alloc[r].control_host(), tr[r].get(), pcfg)) return;
        }
        started = true;
    }

    ~Ring2Cluster() {
        for (int r = 0; r < 2; ++r) proxy[r].stop();
    }
};

// ============================================================================
// Suite 1: Policy, Slab Layout (~153 MiB), Partitions & Thresholds
// ============================================================================
bool test_policy_slab_and_partitions() {
    std::printf("[Suite 1] Policy, slab sizing (~153 MiB), RingHalfPartition, thresholds...\n");
    CHECK(ring_world_supported(2), "world=2 must be supported");
    CHECK(ring_world_supported(3), "world=3 must stay supported");
    CHECK(ring_world_supported(4), "world=4 must stay supported");
    CHECK(!ring_world_supported(1) && !ring_world_supported(5), "world=1,5 rejected");

    CHECK(ring_uses_rx_credit(2), "world=2 must use rx credit");
    CHECK(ring_uses_rx_credit(3), "world=3 must use rx credit");
    CHECK(!ring_uses_rx_credit(4), "world=4 must NOT use rx credit");

    CHECK(kRing2WireRev == 1ULL, "kRing2WireRev == 1");
    CHECK(kRing3WireRev == 1ULL, "kRing3WireRev unchanged");
    CHECK(ring_rsag_floor(2) == 128u, "ring_rsag_floor(2) == 128");
    CHECK(ring_rsag_floor(3) == 192u, "ring_rsag_floor(3) == 192");
    CHECK(ring_rsag_floor(4) == 16u, "ring_rsag_floor(4) == 16");

    int dispatched = 0;
    dispatched = ring_dispatch_world(2, [](auto w) { return decltype(w)::value; });
    CHECK(dispatched == 2, "ring_dispatch_world(2)");
    dispatched = ring_dispatch_world(3, [](auto w) { return decltype(w)::value; });
    CHECK(dispatched == 3, "ring_dispatch_world(3)");
    dispatched = ring_dispatch_world(4, [](auto w) { return decltype(w)::value; });
    CHECK(dispatched == 4, "ring_dispatch_world(4)");

    CHECK(ring_peer_rank(0, 0, 2) == 1 && ring_peer_rank(1, 0, 2) == 0, "peer_rank(2)");
    CHECK(ring_peer_index(0, 1, 2) == 0 && ring_peer_index(1, 0, 2) == 0, "peer_index(2)");

    // Slab size: default W=2 must be ~153 MiB (72 MiB less than W=4's ~225 MiB)
    const size_t sb2 = ring_slab_bytes(2);
    const size_t sb3 = ring_slab_bytes(3);
    const size_t sb4 = ring_slab_bytes(4);
    CHECK(sb4 - sb3 == 3u * kRingSlotRxBytes, "W4 - W3 == 36 MiB");
    CHECK(sb3 - sb2 == 3u * kRingSlotRxBytes, "W3 - W2 == 36 MiB");
    CHECK(sb2 > 153u * 1024u * 1024u && sb2 < 154u * 1024u * 1024u, "W2 default slab ~153 MiB");
    CHECK(ring_slab_bytes(1) == 0u && ring_slab_bytes(5) == 0u, "unsupported slab bytes == 0");

    // Verify actual allocator matches ring_slab_bytes(2) and allocates only rx_buf[0]
    {
        GpuDirectRingAllocator a;
        GpuDirectRingSlabConfig cfg{};
        cfg.rank = 0;
        cfg.world_size = 2;
        cfg.slot_tx_bytes = 64u * 1024u;
        cfg.slot_rx_bytes = 32u * 1024u;
        cfg.slot_aux_bytes = 16u * 1024u;
        cfg.prefer_cu_mem_host_numa = false;
        cfg.allow_cuda_mapped_fallback = false;
        cfg.allow_posix_fallback = true;
        CHECK(a.allocate_ring_slab(cfg), "allocate W=2 slab");
        CHECK(a.slab_bytes() == ring_slab_bytes(2, cfg.slot_tx_bytes, cfg.slot_rx_bytes, cfg.slot_aux_bytes),
              "allocator slab_bytes matches ring_slab_bytes(2)");
        CHECK(a.control_host()->rsbal_min_bytes == 4096u, "allocator default rsbal_min_bytes == 4096 on W=2");
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            const auto& sl = a.control_host()->slots[s];
            CHECK(sl.tx_buf != nullptr && sl.rx_buf[0] != nullptr && sl.aux_buf != nullptr, "slot ptrs non-null");
            CHECK(sl.rx_buf[1] == nullptr && sl.rx_buf[2] == nullptr, "W=2 rx_buf[1..2] must be null");
            CHECK(ring_slot_world(sl) == 2, "ring_slot_world == 2");
        }
    }

    // RingHalfPartition / RingRankPartition<2> strictly equal M * 2560 halves for every M = 1..128
    for (size_t M = 1u; M <= 128u; ++M) {
        const size_t n = M * 5120u;
        const RingHalfPartition hp = ring_make_half_partition(n);
        const RingRankPartition<2> rp(n);
        const RingQuarterPartition qp = ring_make_partition(n, 2);
        CHECK(hp.off[0] == 0u && hp.len[0] == M * 2560u, "half 0 == M*2560");
        CHECK(hp.off[1] == M * 2560u && hp.len[1] == M * 2560u, "half 1 == M*2560");
        CHECK((hp.len[0] % 64u) == 0u && (hp.len[1] % 64u) == 0u, "64-elem aligned");
        CHECK(rp.off(0) == hp.off[0] && rp.len(0) == hp.len[0] &&
              rp.off(1) == hp.off[1] && rp.len(1) == hp.len[1], "RingRankPartition<2> matches");
        CHECK(qp.q_off[0] == hp.off[0] && qp.q_len[0] == hp.len[0] &&
              qp.q_off[1] == hp.off[1] && qp.q_len[1] == hp.len[1] && qp.q_off[2] == n,
              "ring_make_partition(n, 2) matches");
    }
    // General odd / non-multiple sizes
    for (size_t n : {size_t(0), size_t(1), size_t(63), size_t(127), size_t(128), size_t(129),
                     size_t(255), size_t(256), size_t(300), size_t(1000)}) {
        const RingHalfPartition hp = ring_make_half_partition(n);
        CHECK(hp.off[0] == 0u && (hp.len[0] % 64u) == 0u, "general half0 aligned");
        CHECK(hp.off[1] == hp.len[0] && hp.len[0] + hp.len[1] == n && hp.len[1] >= hp.len[0],
              "general half partition covers n with len[1] >= len[0]");
        if (n < 128u) CHECK(hp.len[0] == 0u && hp.len[1] == n, "<128 all in rank 1");
        else CHECK(hp.len[0] >= 64u, ">=128 non-empty rank 0");
    }

    // Optimal W=2 thresholds (leaving W=3 and W=4 untouched!)
    const DecodeRsagMinBytes d2 = decode_rsag_min_bytes(2, nullptr, nullptr, nullptr);
    const DecodeRsagMinBytes d3 = decode_rsag_min_bytes(3, nullptr, nullptr, nullptr);
    const DecodeRsagMinBytes d4 = decode_rsag_min_bytes(4, nullptr, nullptr, nullptr);
    CHECK(d2.shared == 1048576u && d2.attn == 655360u, "W=2 RSAG defaults 1048576 / 655360");
    CHECK(d3.shared == 524288u  && d3.attn == 327680u, "W=3 RSAG defaults untouched");
    CHECK(d4.shared == 65536u   && d4.attn == 65536u,  "W=4 RSAG defaults untouched");
    CHECK(ring_default_rsbal_min_bytes(2) == 4096u,  "W=2 rsbal default 4096 B");
    CHECK(ring_default_rsbal_min_bytes(3) == 24576u, "W=3 rsbal default 24576 B");
    CHECK(ring_default_rsbal_min_bytes(4) == 24576u, "W=4 rsbal default 24576 B");
    if (!std::getenv("DS41_RING_RSBAL_MIN_BYTES")) {
        CHECK(GpuDirectRingProxy::parse_rsbal_min_bytes_env(2) == 4096u, "parse_rsbal_min_bytes_env(2) == 4096");
        CHECK(GpuDirectRingProxy::parse_rsbal_min_bytes_env(4) == 24576u, "parse_rsbal_min_bytes_env(4) == 24576");
    }

    // Sharded read QKV span at W=2
    const auto sp0 = ds41::sharded::qkv_weight_span(0, 1536, 5120, 1536, 2);
    const auto sp1 = ds41::sharded::qkv_weight_span(1, 1536, 5120, 1536, 2);
    CHECK(sp0.offset == 0u && sp0.bytes == 768u * 5120u, "qkv_weight_span W=2 rank 0");
    CHECK(sp1.offset == 768u * 5120u && sp1.bytes == 768u * 5120u, "qkv_weight_span W=2 rank 1");

    return true;
}

// ============================================================================
// Suite 2: Exact 0-ULP IEEE-754 Edge Floats (ds41_ring_add_ranks_f32_to_bf16_rn<2>)
// ============================================================================
bool test_ieee754_edge_floats_w2() {
    std::printf("[Suite 2] IEEE-754 edge floats & exact 0-ULP __fadd_rn(r0, r1) -> RNE BF16...\n");
    const std::vector<std::pair<uint32_t, uint32_t>> pairs = {
        {0x00000000u, 0x00000000u}, // +0 + +0 = +0
        {0x80000000u, 0x80000000u}, // -0 + -0 = -0 (sign bit preserved!)
        {0x80000000u, 0x00000000u}, // -0 + +0 = +0
        {0x00000000u, 0x80000000u}, // +0 + -0 = +0
        {0x00000001u, 0x00000001u}, // tiny subnormals
        {0x007FFFFFu, 0x00000001u}, // subnormal -> normal boundary
        {0x3F808000u, 0x00000000u}, // exact RNE tie with even LSB (0x3F80 -> stays 0x3F80)
        {0x3F818000u, 0x00000000u}, // exact RNE tie with odd LSB  (0x3F81 -> rounds up to 0x3F82)
        {0x3F808001u, 0x00000000u}, // just above tie -> rounds up to 0x3F81
        {0xBF808000u, 0x00000000u}, // negative even tie -> stays 0xBF80
        {0xBF818000u, 0x00000000u}, // negative odd tie  -> rounds to 0xBF82
        {0x7F7F7FFFu, 0x00000000u}, // max BF16 finite
        {0x7F7F8000u, 0x00000000u}, // rounds up to +Inf
        {0x7F7FFFFFu, 0x7F7FFFFFu}, // finite + finite overflow to +Inf
        {0xFF7FFFFFu, 0xFF7FFFFFu}, // negative overflow to -Inf
        {0x7F800000u, 0x7F800000u}, // +Inf + +Inf = +Inf
        {0x7F800000u, 0xFF800000u}, // +Inf + -Inf = qNaN
        {0x7F800001u, 0x00000000u}, // sNaN with low-only payload -> canonical 0x7FFF
        {0x7FC00000u, 0x3F800000u}, // qNaN + 1.0 -> canonical 0x7FFF
        {0xFFFFFFFFu, 0x00000000u}, // negative qNaN -> canonical 0x7FFF
    };
    // Test every length 1..67 (covers NEON 16/8/4 + scalar tails)
    std::vector<float> r0(67), r1(67);
    for (size_t i = 0; i < 67; ++i) {
        const auto& pr = pairs[i % pairs.size()];
        r0[i] = bits_f32(pr.first);
        r1[i] = bits_f32(pr.second);
    }
    for (size_t n = 1; n <= 67; ++n) {
        std::vector<uint16_t> got(n, 0xBEEFu);
        const float* src[4]{r0.data(), r1.data(), nullptr, nullptr};
        ds41_ring_add_ranks_f32_to_bf16_rn(src, 2, 0u, got.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const float sum = r0[i] + r1[i];
            const uint16_t exp = float_to_bf16_rn(sum);
            if (got[i] != exp) {
                std::fprintf(stderr, "FAIL edge n=%zu i=%zu r0=0x%08x r1=0x%08x got=0x%04x exp=0x%04x\n",
                             n, i, f32_bits(r0[i]), f32_bits(r1[i]), got[i], exp);
                ++g_failures;
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// Suite 3: All 8 W=2 Ops (Direct-MR AND Two-Sided Fallback)
// ============================================================================
bool run_all_ops_suite(bool direct_mr, uint32_t num_rails, const char* label) {
    std::printf("[Suite 3:%s] All 8 W=2 ops (direct_mr=%d rails=%u)...\n", label, direct_mr ? 1 : 0, num_rails);
    // 256 KiB rx_buf -> RSAG round-1 fits up to 128 KiB / 4 = 32768 elems/half -> 65536 total elems (M <= 12)
    // and 2048 KiB tx_buf -> fits M=52 (266240 floats = 1040 KiB) for two-sided RSAG fallback test!
    Ring2Cluster cl(2048u * 1024u, 256u * 1024u, 512u * 1024u, direct_mr, num_rails, 0ull, kGpuDirectRing2RsbalMinBytes, 32u * 1024u);
    CHECK(cl.started, "Ring2Cluster started");
    CHECK(cl.proxy[0].direct_mr_active() == direct_mr && cl.proxy[1].direct_mr_active() == direct_mr, "direct_mr_active matches");
    const bool expect_quad = direct_mr && (num_rails == 4u);
    CHECK(cl.proxy[0].quad_rail_active() == expect_quad && cl.proxy[1].quad_rail_active() == expect_quad, "quad_rail_active matches");
    CHECK(cl.alloc[0].control_host()->rsbal_enabled == (expect_quad ? 2u : 1u), "ctrl->rsbal_enabled mode matches");

    auto run_both = [&](auto&& fn0, auto&& fn1) -> bool {
        bool ok0 = false, ok1 = false;
        std::thread t0([&] { ok0 = fn0(); });
        std::thread t1([&] { ok1 = fn1(); });
        t0.join();
        t1.join();
        return ok0 && ok1;
    };

    // 1) ALLREDUCE_F32_1HOP: small (<4096 B single-rail), M=1 (20 KiB dual/quad-rail), M=4 (80 KiB), + IEEE-754 edge floats
    for (size_t n : {size_t(128), size_t(5120), size_t(4 * 5120)}) {
        std::vector<float> in[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(n);
            for (size_t i = 0; i < n; ++i) in[r][i] = make_f32(r, i, 100u + n);
        }
        // Inject exact -0.0f / +0.0f / RNE ties at head
        in[0][0] = bits_f32(0x80000000u); in[1][0] = bits_f32(0x80000000u);
        in[0][1] = bits_f32(0x3F818000u); in[1][1] = 0.0f;
        in[0][2] = bits_f32(0x3F808000u); in[1][2] = 0.0f;

        std::vector<float> out_f32[2];
        std::vector<uint16_t> out_bf16[2];
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), n * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_f32[0].resize(n); out_bf16[0].resize(n);
                ring_host_reduce4_f32(sl, 0, out_f32[0].data(), out_bf16[0].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), n * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_f32[1].resize(n); out_bf16[1].resize(n);
                ring_host_reduce4_f32(sl, 1, out_f32[1].data(), out_bf16[1].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "ALLREDUCE_F32_1HOP completed");
        for (size_t i = 0; i < n; ++i) {
            const float exp_f = in[0][i] + in[1][i];
            const uint16_t exp_b = float_to_bf16_rn(exp_f);
            CHECK(f32_bits(out_f32[0][i]) == f32_bits(exp_f) && f32_bits(out_f32[1][i]) == f32_bits(exp_f),
                  "ALLREDUCE_F32_1HOP f32 0-ULP");
            CHECK(out_bf16[0][i] == exp_b && out_bf16[1][i] == exp_b, "ALLREDUCE_F32_1HOP bf16 0-ULP");
        }
    }

    // 2) ALLREDUCE_BF16_1HOP
    {
        const size_t n = 10240u; // 20 KiB -> dual/quad rail
        std::vector<uint16_t> in[2], out_b[2];
        std::vector<float> out_f[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(n);
            for (size_t i = 0; i < n; ++i) in[r][i] = make_bf16(r, i, 200u);
        }
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), n * sizeof(uint16_t));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[0].resize(n); out_f[0].resize(n);
                ring_host_reduce4_bf16(sl, 0, out_b[0].data(), out_f[0].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), n * sizeof(uint16_t));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[1].resize(n); out_f[1].resize(n);
                ring_host_reduce4_bf16(sl, 1, out_b[1].data(), out_f[1].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "ALLREDUCE_BF16_1HOP completed");
        for (size_t i = 0; i < n; ++i) {
            const float exp_f = bf16_to_float(in[0][i]) + bf16_to_float(in[1][i]);
            const uint16_t exp_b = float_to_bf16_rn(exp_f);
            CHECK(out_b[0][i] == exp_b && out_b[1][i] == exp_b, "ALLREDUCE_BF16_1HOP bf16 0-ULP");
            CHECK(f32_bits(out_f[0][i]) == f32_bits(exp_f) && f32_bits(out_f[1][i]) == f32_bits(exp_f), "ALLREDUCE_BF16_1HOP f32 0-ULP");
        }
    }

    // 3) RS_F32_AG_BF16_2ROUND: odd size (129), M=1 (5120), M=8 (40960 -> 80 KiB/half), AND oversized M=20 (falls back to two-sided when !ring2_rsag_fits!)
    for (size_t n : {size_t(129), size_t(5120), size_t(8 * 5120), size_t(20 * 5120)}) {
        // Skip oversized when direct_mr && !ring2_rsag_fits? No! Test it too — it exercises the automatic two-sided fallback cleanly!
        std::vector<float> in[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(n);
            for (size_t i = 0; i < n; ++i) in[r][i] = make_f32(r, i, 300u + n);
        }
        in[0][0] = bits_f32(0x80000000u); in[1][0] = bits_f32(0x80000000u); // -0 + -0 = -0
        in[0][n - 1] = bits_f32(0x3F818000u); in[1][n - 1] = 0.0f;          // odd RNE tie

        std::vector<uint16_t> out_b[2];
        std::vector<float> out_f[2];
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), n * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[0].resize(n); out_f[0].resize(n);
                ring_host_unpack_bf16ag(sl, 0, out_f[0].data(), out_b[0].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), n * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[1].resize(n); out_f[1].resize(n);
                ring_host_unpack_bf16ag(sl, 1, out_f[1].data(), out_b[1].data(), n);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "RS_F32_AG_BF16_2ROUND completed");
        for (size_t i = 0; i < n; ++i) {
            const uint16_t exp_b = float_to_bf16_rn(in[0][i] + in[1][i]);
            const float exp_f = bf16_to_float(exp_b);
            CHECK(out_b[0][i] == exp_b && out_b[1][i] == exp_b, "RS_F32_AG_BF16_2ROUND bf16 0-ULP");
            CHECK(f32_bits(out_f[0][i]) == f32_bits(exp_f) && f32_bits(out_f[1][i]) == f32_bits(exp_f),
                  "RS_F32_AG_BF16_2ROUND f32 0-ULP");
        }
    }

    // 4) PREFILL_RS_F32_TO_BF16
    {
        const size_t q_elems = 10240u; // 40 KiB/half
        std::vector<float> full[2];
        for (int r = 0; r < 2; ++r) {
            full[r].resize(2u * q_elems);
            for (size_t i = 0; i < 2u * q_elems; ++i) full[r][i] = make_f32(r, i, 400u);
        }
        std::vector<uint16_t> out_b[2];
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                // Peer 0 of rank 0 is rank 1 -> stage half 1
                std::memcpy(sl.tx_buf, full[0].data() + q_elems, q_elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, q_elems, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[0].resize(q_elems);
                ring_host_reduce_rs_f32_to_bf16(sl, 0, full[0].data(), out_b[0].data(), q_elems);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                // Peer 0 of rank 1 is rank 0 -> stage half 0
                std::memcpy(sl.tx_buf, full[1].data(), q_elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, q_elems, sizeof(float), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out_b[1].resize(q_elems);
                ring_host_reduce_rs_f32_to_bf16(sl, 1, full[1].data() + q_elems, out_b[1].data(), q_elems);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "PREFILL_RS_F32_TO_BF16 completed");
        for (int r = 0; r < 2; ++r) {
            for (size_t i = 0; i < q_elems; ++i) {
                const uint16_t exp = float_to_bf16_rn(full[0][static_cast<size_t>(r) * q_elems + i] +
                                                      full[1][static_cast<size_t>(r) * q_elems + i]);
                CHECK(out_b[r][i] == exp, "PREFILL_RS_F32_TO_BF16 0-ULP");
            }
        }
    }

    // 5) ALLGATHER_BF16_1HOP (rows = 1 and rows = 8 row-sharded)
    for (size_t rows : {size_t(1), size_t(8)}) {
        const size_t cpr = 1024u;
        const size_t n = rows * cpr;
        std::vector<uint16_t> in[2], out[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(n);
            for (size_t i = 0; i < n; ++i) in[r][i] = make_bf16(r, i, 500u + rows);
        }
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), n * sizeof(uint16_t));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[0].resize(2u * n);
                ring_host_unpack_allgather_bf16(sl, 0, out[0].data(), n, rows, cpr);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), n * sizeof(uint16_t));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[1].resize(2u * n);
                ring_host_unpack_allgather_bf16(sl, 1, out[1].data(), n, rows, cpr);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "ALLGATHER_BF16_1HOP completed");
        for (size_t m = 0; m < rows; ++m) {
            for (int r = 0; r < 2; ++r) {
                for (size_t c = 0; c < cpr; ++c) {
                    const uint16_t exp = in[r][m * cpr + c];
                    const size_t idx = (m * 2u + static_cast<size_t>(r)) * cpr + c;
                    CHECK(out[0][idx] == exp && out[1][idx] == exp, "ALLGATHER_BF16_1HOP exact");
                }
            }
        }
    }

    // 6) ALLGATHER_BYTES_1HOP (odd bytes 777 + aligned 24576 B)
    for (size_t nb : {size_t(777), size_t(24576)}) {
        std::vector<uint8_t> in[2], out[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(nb);
            for (size_t i = 0; i < nb; ++i) in[r][i] = static_cast<uint8_t>((r * 97u + i * 31u + 13u) & 0xFFu);
        }
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), nb);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nb, 1u, kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[0].resize(2u * nb);
                ring_host_unpack_allgather_bytes(sl, 0, out[0].data(), nb, nb);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), nb);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nb, 1u, kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[1].resize(2u * nb);
                ring_host_unpack_allgather_bytes(sl, 1, out[1].data(), nb, nb);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "ALLGATHER_BYTES_1HOP completed");
        for (int r = 0; r < 2; ++r) {
            CHECK(std::memcmp(out[0].data() + static_cast<size_t>(r) * nb, in[r].data(), nb) == 0 &&
                  std::memcmp(out[1].data() + static_cast<size_t>(r) * nb, in[r].data(), nb) == 0,
                  "ALLGATHER_BYTES_1HOP exact");
        }
    }

    // 7) ALLTOALL_FP8_1HOP (wo_a -> wo_b 2112 B/row x 12 rows = 25344 B/peer)
    {
        const size_t rows = 12u;
        const size_t db   = kGpuDirectRingWoA2aRowBytes; // 2112
        const size_t slice = rows * db;
        std::vector<uint8_t> in[2], out[2];
        for (int r = 0; r < 2; ++r) {
            in[r].resize(2u * slice);
            for (int dst = 0; dst < 2; ++dst) {
                for (size_t i = 0; i < slice; ++i) {
                    in[r][static_cast<size_t>(dst) * slice + i] =
                        static_cast<uint8_t>((r * 61u + dst * 17u + i * 7u + 3u) & 0xFFu);
                }
            }
        }
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[0].data(), 2u * slice);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, rows, static_cast<uint32_t>(db), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[0].resize(2u * slice);
                ring_host_unpack_alltoall_bytes(sl, 0, out[0].data(), slice);
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, in[1].data(), 2u * slice);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, rows, static_cast<uint32_t>(db), kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                out[1].resize(2u * slice);
                ring_host_unpack_alltoall_bytes(sl, 1, out[1].data(), slice);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "ALLTOALL_FP8_1HOP completed");
        for (int dst = 0; dst < 2; ++dst) {
            for (int src = 0; src < 2; ++src) {
                CHECK(std::memcmp(out[dst].data() + static_cast<size_t>(src) * slice,
                                  in[src].data() + static_cast<size_t>(dst) * slice, slice) == 0,
                      "ALLTOALL_FP8_1HOP exact");
            }
        }
    }

    // 8) BCAST_ROOT0_BYTES_1HOP (33333 B, root=0 -> rank=1)
    {
        const size_t nb = 33333u;
        std::vector<uint8_t> root_data(nb);
        for (size_t i = 0; i < nb; ++i) root_data[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xFFu);
        std::vector<uint8_t> r1_got(nb, 0u);
        const bool ok = run_both(
            [&]() {
                auto* ctrl = cl.alloc[0].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                std::memcpy(sl.tx_buf, root_data.data(), nb);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, nb, 1u, kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                ring_host_release_slot(ctrl, seq);
                return true;
            },
            [&]() {
                auto* ctrl = cl.alloc[1].control_host();
                const uint64_t next = ctrl->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(ctrl, next)) return false;
                auto& sl = ctrl->slots[ring_slot_index(next, ctrl->initial_seq)];
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(ctrl, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, nb, 1u, kRingFlagDefault, &seq)) return false;
                if (!ring_host_wait_slot(ctrl, seq)) return false;
                std::memcpy(r1_got.data(), sl.rx_buf[0], nb);
                ring_host_release_slot(ctrl, seq);
                return true;
            });
        CHECK(ok, "BCAST_ROOT0_BYTES_1HOP completed");
        CHECK(std::memcmp(r1_got.data(), root_data.data(), nb) == 0, "BCAST_ROOT0_BYTES_1HOP exact");
    }

    CHECK(cl.proxy[0].wait_direct_sends_drained() && cl.proxy[1].wait_direct_sends_drained(), "sends drained cleanly");
    return true;
}

// ============================================================================
// Suite 4: Dual-Rail 4096 B Striping & Optional Quad-Rail 400G RdmaDirect4MeshT
// ============================================================================
bool test_dual_and_quad_rail_striping() {
    std::printf("[Suite 4] Dual-rail 4096 B striping & optional Quad-Rail 400G (RdmaDirect4MeshT)...\n");

    // 4a) Dual-rail threshold at 4096 B: 2048 B single-rail vs 20480 B (M=1 FP32 AR) 50/50 split
    {
        Ring2Cluster cl(128u * 1024u, 64u * 1024u, 32u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "dual-rail cluster started");

        auto run_ar = [&](size_t elems) -> bool {
            std::vector<float> a(elems, 1.5f), b(elems, 2.25f);
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                auto* c = cl.alloc[0].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                std::memcpy(c->slots[ring_slot_index(next, c->initial_seq)].tx_buf, a.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_release_slot(c, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                auto* c = cl.alloc[1].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                std::memcpy(c->slots[ring_slot_index(next, c->initial_seq)].tx_buf, b.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_release_slot(c, seq);
                ok1 = true;
            });
            t0.join(); t1.join();
            return ok0 && ok1;
        };

        cl.fab.reset_rail_counters();
        CHECK(run_ar(512u), "2048 B AR ok"); // 512 * 4 = 2048 B < 4096 B -> single rail
        CHECK(cl.fab.rail_bytes(0, 0) == 2048u && cl.fab.rail_bytes(0, 1) == 0u, "<4096 B single-rail");

        cl.fab.reset_rail_counters();
        CHECK(run_ar(5120u), "M=1 20 KiB AR ok"); // 5120 * 4 = 20480 B >= 4096 B -> 50/50 dual rail!
        CHECK(cl.fab.rail_bytes(0, 0) == 10240u && cl.fab.rail_bytes(0, 1) == 10240u, "M=1 20 KiB 50/50 split on W=2");
        CHECK(cl.fab.rail_bytes(1, 0) == 10240u && cl.fab.rail_bytes(1, 1) == 10240u, "rank 1 50/50 split on W=2");
    }

    // 4b) Optional Quad-Rail 400G via RdmaDirect4MeshT<MockDualLink> + set_aux_peer_link
    {
        Ring2Fabric fab(64u * 1024u, 4u);
        GpuDirectRingAllocator alloc[2];
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r; scfg.world_size = 2;
            scfg.slot_tx_bytes = 128u * 1024u;
            scfg.slot_rx_bytes = 64u * 1024u;
            scfg.slot_aux_bytes = 32u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(alloc[r].allocate_ring_slab(scfg), "quad slab alloc");
            fab.attach_slab(r, static_cast<uint8_t*>(alloc[r].slab_host_ptr()), alloc[r].slab_bytes());
        }
        MockDualLink pri0(&fab, 0, 1, 0u), aux0(&fab, 0, 1, 2u);
        MockDualLink pri1(&fab, 1, 0, 0u), aux1(&fab, 1, 0, 2u);
        RdmaDirect4MeshT<MockDualLink> mesh[2];
        MockDualLink* l0[1]{&pri0};
        MockDualLink* l1[1]{&pri1};
        CHECK(mesh[0].init(0, 2, l0) && mesh[1].init(1, 2, l1), "RdmaDirect4MeshT<MockDualLink> W=2 init");
        mesh[0].set_direct_mr_enabled(true); mesh[0].set_aux_peer_link(&aux0);
        mesh[1].set_direct_mr_enabled(true); mesh[1].set_aux_peer_link(&aux1);
        CHECK(mesh[0].num_rails() == 4u && mesh[1].num_rails() == 4u, "RdmaDirect4MeshT num_rails == 4");

        GpuDirectRingProxy proxy[2];
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r; pcfg.world_size = 2;
            pcfg.enable_direct_mr = true; pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = 4096u;
            pcfg.idle_spin_ns = 100000ull; pcfg.idle_sleep_us = 20u;
            CHECK(proxy[r].start(alloc[r].control_host(), &mesh[r], pcfg), "quad proxy start");
            CHECK(proxy[r].quad_rail_active() && alloc[r].control_host()->rsbal_enabled == 2u, "quad mode active");
        }

        auto run_ar_bytes = [&](size_t elems) -> bool {
            std::vector<float> v0(elems), v1(elems), o0(elems), o1(elems);
            for (size_t i = 0; i < elems; ++i) { v0[i] = make_f32(0, i, 700u + elems); v1[i] = make_f32(1, i, 700u + elems); }
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                auto* c = alloc[0].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
                std::memcpy(sl.tx_buf, v0.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_reduce4_f32(sl, 0, o0.data(), nullptr, elems);
                ring_host_release_slot(c, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                auto* c = alloc[1].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
                std::memcpy(sl.tx_buf, v1.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_reduce4_f32(sl, 1, o1.data(), nullptr, elems);
                ring_host_release_slot(c, seq);
                ok1 = true;
            });
            t0.join(); t1.join();
            if (!ok0 || !ok1) return false;
            for (size_t i = 0; i < elems; ++i) {
                const float exp = v0[i] + v1[i];
                if (f32_bits(o0[i]) != f32_bits(exp) || f32_bits(o1[i]) != f32_bits(exp)) return false;
            }
            return true;
        };

        // 8192 B (between 4096 B and 16384 B) -> 2 rails only
        fab.reset_rail_counters();
        CHECK(run_ar_bytes(2048u), "8 KiB AR on quad mesh ok");
        CHECK(fab.rail_bytes(0, 0) == 4096u && fab.rail_bytes(0, 1) == 4096u &&
              fab.rail_bytes(0, 2) == 0u && fab.rail_bytes(0, 3) == 0u, "8 KiB uses 2 rails");

        // 20480 B (M=1 FP32 AR >= 16384 B) -> 4 rails (5120 B each, reusing peer_rx_flag[1][0..1]!)
        fab.reset_rail_counters();
        CHECK(run_ar_bytes(5120u), "20 KiB AR on quad mesh ok");
        for (int r = 0; r < 2; ++r) {
            for (uint32_t q = 0; q < 4u; ++q) {
                CHECK(fab.rail_bytes(r, q) == 5120u && fab.rail_posts(r, q) == 1u, "20 KiB splits 25/25/25/25 across 4 rails");
            }
        }
        // Verify peer_rx_flag[1][0..1] were actually written on the reused cachelines!
        const uint64_t last_seq = alloc[0].control_host()->gpu_seq_counter;
        const auto& sl0 = alloc[0].control_host()->slots[ring_slot_index(last_seq, 0ull)];
        CHECK(sl0.peer_rx_flag[0][0].seq == last_seq && sl0.peer_rx_flag[0][1].seq == last_seq &&
              sl0.peer_rx_flag[1][0].seq == last_seq && sl0.peer_rx_flag[1][1].seq == last_seq,
              "quad-rail writes peer_rx_flag[0][0..1] and peer_rx_flag[1][0..1]");

        proxy[0].stop();
        proxy[1].stop();
    }

    // 4c) Regression for rsbal_min_bytes = 32768 with wire_bytes = 20480 in Quad-Rail mode:
    //     ring_use_quad_rail MUST gate on wire_bytes >= rsbal_min_bytes && wire_bytes >= 16384u
    //     so sender and receiver agree on single-rail TX/wait (preventing 4-rail TX vs 3-rail wait).
    {
        CHECK(!ring_use_dual_rail(20480u, kRingFlagDefault, true, 32768u),
              "20480 B < rsbal_min=32768 B must disable dual-rail");
        CHECK(!ring_use_quad_rail(20480u, kRingFlagDefault, 2u, 32768u),
              "20480 B < rsbal_min=32768 B must disable quad-rail");
        CHECK(!ring_use_quad_rail(8192u, kRingFlagDefault, 2u, 4096u),
              "8192 B < 16384 B floor must disable quad-rail");
        CHECK(ring_use_quad_rail(32768u, kRingFlagDefault, 2u, 32768u),
              "32768 B >= rsbal_min=32768 B must enable quad-rail");

        Ring2Fabric fab(64u * 1024u, 4u);
        GpuDirectRingAllocator alloc[2];
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r; scfg.world_size = 2;
            scfg.slot_tx_bytes = 128u * 1024u;
            scfg.slot_rx_bytes = 64u * 1024u;
            scfg.slot_aux_bytes = 32u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(alloc[r].allocate_ring_slab(scfg), "quad rsbal=32K slab alloc");
            fab.attach_slab(r, static_cast<uint8_t*>(alloc[r].slab_host_ptr()), alloc[r].slab_bytes());
        }
        MockDualLink pri0(&fab, 0, 1, 0u), aux0(&fab, 0, 1, 2u);
        MockDualLink pri1(&fab, 1, 0, 0u), aux1(&fab, 1, 0, 2u);
        RdmaDirect4MeshT<MockDualLink> mesh[2];
        MockDualLink* l0[1]{&pri0};
        MockDualLink* l1[1]{&pri1};
        CHECK(mesh[0].init(0, 2, l0) && mesh[1].init(1, 2, l1), "quad rsbal=32K mesh init");
        mesh[0].set_direct_mr_enabled(true); mesh[0].set_aux_peer_link(&aux0);
        mesh[1].set_direct_mr_enabled(true); mesh[1].set_aux_peer_link(&aux1);

        GpuDirectRingProxy proxy[2];
        for (int r = 0; r < 2; ++r) {
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r; pcfg.world_size = 2;
            pcfg.enable_direct_mr = true; pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = 32768u;
            pcfg.idle_spin_ns = 100000ull; pcfg.idle_sleep_us = 20u;
            CHECK(proxy[r].start(alloc[r].control_host(), &mesh[r], pcfg), "quad rsbal=32K proxy start");
            CHECK(proxy[r].quad_rail_active() && alloc[r].control_host()->rsbal_enabled == 2u &&
                  alloc[r].control_host()->rsbal_min_bytes == 32768u,
                  "quad mode active with rsbal_min_bytes=32768");
        }

        auto run_ar_check = [&](size_t elems) -> bool {
            std::vector<float> v0(elems), v1(elems), o0(elems), o1(elems);
            for (size_t i = 0; i < elems; ++i) {
                v0[i] = make_f32(0, i, 777u + elems);
                v1[i] = make_f32(1, i, 777u + elems);
            }
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                auto* c = alloc[0].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
                std::memcpy(sl.tx_buf, v0.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_reduce4_f32(sl, 0, o0.data(), nullptr, elems);
                ring_host_release_slot(c, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                auto* c = alloc[1].control_host();
                const uint64_t next = c->gpu_seq_counter + 1ull;
                if (!ring_host_wait_send_credit(c, next)) return;
                auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
                std::memcpy(sl.tx_buf, v1.data(), elems * sizeof(float));
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_reduce4_f32(sl, 1, o1.data(), nullptr, elems);
                ring_host_release_slot(c, seq);
                ok1 = true;
            });
            t0.join(); t1.join();
            if (!ok0 || !ok1) return false;
            for (size_t i = 0; i < elems; ++i) {
                const float exp = v0[i] + v1[i];
                if (f32_bits(o0[i]) != f32_bits(exp) || f32_bits(o1[i]) != f32_bits(exp)) return false;
            }
            return true;
        };

        // wire_bytes = 20480 B (in [16384, 32768)) -> single-rail TX on rail 0 only
        fab.reset_rail_counters();
        CHECK(run_ar_check(5120u), "20480 B AR with rsbal_min=32768 in quad-rail mode ok");
        for (int r = 0; r < 2; ++r) {
            CHECK(fab.rail_bytes(r, 0) == 20480u && fab.rail_posts(r, 0) == 1u &&
                  fab.rail_bytes(r, 1) == 0u && fab.rail_bytes(r, 2) == 0u && fab.rail_bytes(r, 3) == 0u,
                  "20480 B < rsbal_min=32768 uses single rail 0 in quad-rail mode");
        }
        const uint64_t seq_20k = alloc[0].control_host()->gpu_seq_counter;
        const auto& sl_20k = alloc[0].control_host()->slots[ring_slot_index(seq_20k, 0ull)];
        CHECK(sl_20k.peer_rx_flag[0][0].seq == seq_20k && sl_20k.peer_rx_flag[0][1].seq == 0ull &&
              sl_20k.peer_rx_flag[1][0].seq == 0ull && sl_20k.peer_rx_flag[1][1].seq == 0ull,
              "20480 B < rsbal_min=32768 signals only peer_rx_flag[0][0]");

        // wire_bytes = 32768 B (>= rsbal_min=32768) -> 4-rail 25/25/25/25 split (8192 B each)
        fab.reset_rail_counters();
        CHECK(run_ar_check(8192u), "32768 B AR with rsbal_min=32768 in quad-rail mode ok");
        for (int r = 0; r < 2; ++r) {
            for (uint32_t q = 0; q < 4u; ++q) {
                CHECK(fab.rail_bytes(r, q) == 8192u && fab.rail_posts(r, q) == 1u,
                      "32768 B >= rsbal_min=32768 splits 25/25/25/25 across 4 rails");
            }
        }
        const uint64_t seq_32k = alloc[0].control_host()->gpu_seq_counter;
        const auto& sl_32k = alloc[0].control_host()->slots[ring_slot_index(seq_32k, 0ull)];
        CHECK(sl_32k.peer_rx_flag[0][0].seq == seq_32k && sl_32k.peer_rx_flag[0][1].seq == seq_32k &&
              sl_32k.peer_rx_flag[1][0].seq == seq_32k && sl_32k.peer_rx_flag[1][1].seq == seq_32k,
              "32768 B >= rsbal_min=32768 signals all 4 peer_rx_flag cachelines");

        proxy[0].stop();
        proxy[1].stop();
    }
    return true;
}

// ============================================================================
// Suite 5: Sequence Wraparound Across UINT64_MAX - 20 -> 0 -> 29
// ============================================================================
bool test_sequence_wraparound() {
    std::printf("[Suite 5] Sequence wraparound across UINT64_MAX - 20...\n");
    const uint64_t init_seq = std::numeric_limits<uint64_t>::max() - 20ull;
    Ring2Cluster cl(128u * 1024u, 64u * 1024u, 32u * 1024u, true, 2u, init_seq, 4096u);
    CHECK(cl.started, "wraparound cluster started");

    constexpr int kOps = 50;
    for (int step = 0; step < kOps; ++step) {
        const size_t n = 5120u;
        const bool do_rsag = ((step % 3) == 1);
        const bool do_bcast = ((step % 5) == 4);
        std::vector<float> a(n), b(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = make_f32(0, i, static_cast<uint64_t>(step) + 900u);
            b[i] = make_f32(1, i, static_cast<uint64_t>(step) + 900u);
        }
        std::vector<uint16_t> ob0(n), ob1(n);
        std::vector<uint8_t> bc_got(4096u, 0u), bc_src(4096u, static_cast<uint8_t>(step & 0xFF));

        bool ok0 = false, ok1 = false;
        std::thread t0([&] {
            auto* c = cl.alloc[0].control_host();
            const uint64_t next = c->gpu_seq_counter + 1ull;
            if (!ring_host_wait_send_credit(c, next)) return;
            auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
            uint64_t seq = 0;
            if (do_bcast) {
                std::memcpy(sl.tx_buf, bc_src.data(), bc_src.size());
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, bc_src.size(), 1u, kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
            } else {
                std::memcpy(sl.tx_buf, a.data(), n * sizeof(float));
                const auto op = do_rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
                if (!ring_host_try_submit_slot(c, op, n, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                if (do_rsag) ring_host_unpack_bf16ag(sl, 0, nullptr, ob0.data(), n);
                else         ring_host_reduce4_f32(sl, 0, nullptr, ob0.data(), n);
            }
            ring_host_release_slot(c, seq);
            ok0 = true;
        });
        std::thread t1([&] {
            auto* c = cl.alloc[1].control_host();
            const uint64_t next = c->gpu_seq_counter + 1ull;
            if (!ring_host_wait_send_credit(c, next)) return;
            auto& sl = c->slots[ring_slot_index(next, c->initial_seq)];
            uint64_t seq = 0;
            if (do_bcast) {
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, bc_src.size(), 1u, kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                std::memcpy(bc_got.data(), sl.rx_buf[0], bc_got.size());
            } else {
                std::memcpy(sl.tx_buf, b.data(), n * sizeof(float));
                const auto op = do_rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
                if (!ring_host_try_submit_slot(c, op, n, sizeof(float), kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                if (do_rsag) ring_host_unpack_bf16ag(sl, 1, nullptr, ob1.data(), n);
                else         ring_host_reduce4_f32(sl, 1, nullptr, ob1.data(), n);
            }
            ring_host_release_slot(c, seq);
            ok1 = true;
        });
        t0.join(); t1.join();
        CHECK(ok0 && ok1, "wraparound step completed");
        if (do_bcast) {
            CHECK(std::memcmp(bc_got.data(), bc_src.data(), bc_src.size()) == 0, "wraparound bcast exact");
        } else {
            for (size_t i = 0; i < n; ++i) {
                const uint16_t exp = float_to_bf16_rn(a[i] + b[i]);
                CHECK(ob0[i] == exp && ob1[i] == exp, "wraparound ar/rsag 0-ULP");
            }
        }
    }
    CHECK(cl.alloc[0].control_host()->gpu_seq_counter == init_seq + static_cast<uint64_t>(kOps),
          "seq counter wrapped past UINT64_MAX cleanly");
    return true;
}

// ============================================================================
// Suite 6: 3-Slot RX Credit Flow Control (phase_ready_flag[0], Zero Overwrite)
// ============================================================================
bool test_rx_credit_flow_control() {
    std::printf("[Suite 6] 3-slot RX credit (bulk/bcast/large hold) & W=2 credit-free small decode ops...\n");

    // 6a) Policy matrix across W=2, W=3, W=4
    constexpr size_t kPw = kGpuDirectRingPairwiseMinBytes;
    CHECK(!ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 160u * 1024u, kPw), "W=2 small AR credit-free");
    CHECK(!ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, 160u * 1024u, kPw), "W=2 small AR BF16 credit-free");
    CHECK(!ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLGATHER_BF16_1HOP, kPw, kPw), "W=2 boundary AG BF16 credit-free");
    CHECK(!ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLGATHER_FP8_1HOP, kPw, kPw), "W=2 boundary AG FP8 credit-free");
    CHECK(!ring_uses_rx_credit_for_op(2, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 480u * 1024u, kPw), "W=2 small RSAG credit-free");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLREDUCE_F32_1HOP, kPw + 4u, kPw), "W=2 oversized AR keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, kPw + 4u, kPw), "W=2 oversized RSAG keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, 4096u, kPw), "W=2 bulk PREFILL_RS keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 4096u, kPw), "W=2 bulk AG_BYTES keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLTOALL_FP8_1HOP, 4096u, kPw), "W=2 bulk A2A_FP8 keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP, 4096u, kPw), "W=2 bulk A2A_VAR keeps credit");
    CHECK(ring_uses_rx_credit_for_op(2, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, 64u, kPw), "W=2 BCAST keeps credit");
    CHECK(ring_uses_rx_credit_for_op(3, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 64u, kPw), "W=3 small AR keeps credit");
    CHECK(!ring_uses_rx_credit_for_op(4, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 64u, kPw), "W=4 small AR credit-free");

    // 6b) Bulk op (ALLGATHER_BYTES_1HOP) STILL blocks op 4 on phase_ready_flag[0] with zero overwrite!
    {
        Ring2Cluster cl(64u * 1024u, 32u * 1024u, 16u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "rx credit cluster started");

        const size_t nbytes = 4096u; // dual rail, bulk op keeps credit
        for (uint64_t step = 1ull; step <= 3ull; ++step) {
            std::vector<uint8_t> a(nbytes, static_cast<uint8_t>(step * 10u));
            std::vector<uint8_t> b(nbytes, static_cast<uint8_t>(step * 10u + 1u));
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                auto* c = cl.alloc[0].control_host();
                if (!ring_host_wait_send_credit(c, step)) return;
                std::memcpy(c->slots[ring_slot_index(step, 0ull)].tx_buf, a.data(), nbytes);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, 1u, kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                ring_host_release_slot(c, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                auto* c = cl.alloc[1].control_host();
                if (!ring_host_wait_send_credit(c, step)) return;
                std::memcpy(c->slots[ring_slot_index(step, 0ull)].tx_buf, b.data(), nbytes);
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, 1u, kRingFlagDefault, &seq)) return;
                if (!ring_host_wait_slot(c, seq)) return;
                // Intentionally hold slot 0..2 on rank 1!
                ok1 = true;
            });
            t0.join(); t1.join();
            CHECK(ok0 && ok1, "initial 3 bulk slots filled");
        }

        auto* c0 = cl.alloc[0].control_host();
        auto* c1 = cl.alloc[1].control_host();
        auto& sl1_0 = c1->slots[0];

        std::vector<uint8_t> a4(nbytes, 0xEEu), b4(nbytes, 0xDDu);
        CHECK(ring_host_wait_send_credit(c0, 4ull), "rank 0 send credit for bulk op 4");
        std::memcpy(c0->slots[0].tx_buf, a4.data(), nbytes);
        uint64_t seq0 = 0;
        CHECK(ring_host_try_submit_slot(c0, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, 1u, kRingFlagDefault, &seq0) && seq0 == 4ull,
              "rank 0 submits bulk op 4");

        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        CHECK(ring_host_load_acquire(&sl1_0.peer_rx_flag[0][0].seq) == 1ull, "bulk op 4 blocked by RX credit on phase_ready_flag[0]");
        CHECK(sl1_0.rx_buf[0][0] == 10u && sl1_0.rx_buf[0][nbytes - 1] == 10u, "zero early overwrite while consumer holds bulk slot 0");

        ring_host_release_slot(c1, 1ull);
        ring_host_release_slot(c1, 2ull);
        ring_host_release_slot(c1, 3ull);

        CHECK(ring_host_wait_send_credit(c1, 4ull), "rank 1 send credit for bulk op 4");
        std::memcpy(c1->slots[0].tx_buf, b4.data(), nbytes);
        uint64_t seq1 = 0;
        CHECK(ring_host_try_submit_slot(c1, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, 1u, kRingFlagDefault, &seq1) && seq1 == 4ull,
              "rank 1 submits bulk op 4");

        CHECK(ring_host_wait_slot(c0, 4ull) && ring_host_wait_slot(c1, 4ull), "bulk op 4 completes after RX credit release");
        CHECK(c0->slots[0].rx_buf[0][0] == 0xDDu && sl1_0.rx_buf[0][0] == 0xEEu, "bulk op 4 exact after credit release");
        ring_host_release_slot(c0, 4ull);
        ring_host_release_slot(c1, 4ull);
    }

    // 6c) End-to-end W=2 credit-free small decode ops (0 phase_ready_flag RTTs!) + transition to credit-gated ops
    {
        Ring2Cluster cl(128u * 1024u, 64u * 1024u, 32u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "credit-free cluster started");
        auto* c0 = cl.alloc[0].control_host();
        auto* c1 = cl.alloc[1].control_host();

        constexpr size_t kN = 1024u; // 4096 B FP32 / 2048 B BF16 (<= pairwise_min_bytes)
        for (uint64_t step = 1ull; step <= 24ull; ++step) {
            const uint32_t kind = static_cast<uint32_t>((step - 1ull) % 3u);
            std::vector<float> a(kN, static_cast<float>(step * 3u));
            std::vector<float> b(kN, static_cast<float>(step * 3u + 1u));
            std::vector<uint16_t> ab(kN, static_cast<uint16_t>(0x3C00u + step));
            std::vector<uint16_t> bb(kN, static_cast<uint16_t>(0x4000u + step));
            std::vector<float> out0(kN), out1(kN);
            std::vector<uint16_t> ob0(kN), ob1(kN);
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                if (!ring_host_wait_send_credit(c0, step)) return;
                auto& sl = c0->slots[ring_slot_index(step, 0ull)];
                uint64_t seq = 0;
                if (kind == 0u) {
                    std::memcpy(sl.tx_buf, a.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c0, GpuDirectRingOp::ALLREDUCE_F32_1HOP, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c0, seq)) return;
                    ring_host_reduce4_f32(sl, 0, out0.data(), nullptr, kN);
                } else if (kind == 1u) {
                    std::memcpy(sl.tx_buf, ab.data(), kN * sizeof(uint16_t));
                    if (!ring_host_try_submit_slot(c0, GpuDirectRingOp::ALLGATHER_BF16_1HOP, kN, sizeof(uint16_t), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c0, seq)) return;
                    std::memcpy(ob0.data(), sl.rx_buf[0], kN * sizeof(uint16_t));
                } else {
                    std::memcpy(sl.tx_buf, a.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c0, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c0, seq)) return;
                    ring_host_unpack_bf16ag(sl, 0, nullptr, ob0.data(), kN);
                }
                ring_host_release_slot(c0, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                if (!ring_host_wait_send_credit(c1, step)) return;
                auto& sl = c1->slots[ring_slot_index(step, 0ull)];
                uint64_t seq = 0;
                if (kind == 0u) {
                    std::memcpy(sl.tx_buf, b.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c1, GpuDirectRingOp::ALLREDUCE_F32_1HOP, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c1, seq)) return;
                    ring_host_reduce4_f32(sl, 1, out1.data(), nullptr, kN);
                } else if (kind == 1u) {
                    std::memcpy(sl.tx_buf, bb.data(), kN * sizeof(uint16_t));
                    if (!ring_host_try_submit_slot(c1, GpuDirectRingOp::ALLGATHER_BF16_1HOP, kN, sizeof(uint16_t), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c1, seq)) return;
                    std::memcpy(ob1.data(), sl.rx_buf[0], kN * sizeof(uint16_t));
                } else {
                    std::memcpy(sl.tx_buf, b.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c1, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c1, seq)) return;
                    ring_host_unpack_bf16ag(sl, 1, nullptr, ob1.data(), kN);
                }
                ring_host_release_slot(c1, seq);
                ok1 = true;
            });
            t0.join(); t1.join();
            CHECK(ok0 && ok1, "credit-free small op completed");
            if (kind == 0u) {
                const float exp = static_cast<float>(step * 6u + 1u);
                CHECK(out0[0] == exp && out1[0] == exp && out0[kN - 1] == exp && out1[kN - 1] == exp,
                      "credit-free AR exact");
            } else if (kind == 1u) {
                CHECK(ob0[0] == bb[0] && ob1[0] == ab[0] && ob0[kN - 1] == bb[kN - 1] && ob1[kN - 1] == ab[kN - 1],
                      "credit-free AG BF16 exact");
            } else {
                const uint16_t exp = float_to_bf16_rn(static_cast<float>(step * 6u + 1u));
                CHECK(ob0[0] == exp && ob1[0] == exp && ob0[kN - 1] == exp && ob1[kN - 1] == exp,
                      "credit-free RSAG exact");
            }
        }
        // Verify ZERO phase_ready_flag credit traffic occurred across all 24 small decode ops!
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            CHECK(ring_host_load_acquire(&c0->slots[s].phase_ready_flag[0].seq) == 0ull,
                  "rank 0 phase_ready_flag stayed 0 during credit-free small ops");
            CHECK(ring_host_load_acquire(&c1->slots[s].phase_ready_flag[0].seq) == 0ull,
                  "rank 1 phase_ready_flag stayed 0 during credit-free small ops");
        }
        // Transition cleanly to credit-gated PREFILL_RS_F32_TO_BF16 (seq=25) and BCAST (seq=26).
        for (uint64_t step : {25ull, 26ull}) {
            const bool is_bcast = (step == 26ull);
            std::vector<float> v0(kN, 7.0f), v1(kN, 9.0f);
            std::vector<uint8_t> src(4096u, 0x5Au), got(4096u, 0u);
            std::vector<uint16_t> p0(kN), p1(kN);
            bool ok0 = false, ok1 = false;
            std::thread t0([&] {
                if (!ring_host_wait_send_credit(c0, step)) return;
                auto& sl = c0->slots[ring_slot_index(step, 0ull)];
                uint64_t seq = 0;
                if (is_bcast) {
                    std::memcpy(sl.tx_buf, src.data(), src.size());
                    if (!ring_host_try_submit_slot(c0, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, src.size(), 1u, kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c0, seq)) return;
                } else {
                    std::memcpy(sl.tx_buf, v0.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c0, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c0, seq)) return;
                    const float* rx = reinterpret_cast<const float*>(sl.rx_buf[0]);
                    for (size_t i = 0; i < kN; ++i) p0[i] = float_to_bf16_rn(v0[i] + rx[i]);
                }
                ring_host_release_slot(c0, seq);
                ok0 = true;
            });
            std::thread t1([&] {
                if (!ring_host_wait_send_credit(c1, step)) return;
                auto& sl = c1->slots[ring_slot_index(step, 0ull)];
                uint64_t seq = 0;
                if (is_bcast) {
                    if (!ring_host_try_submit_slot(c1, GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, src.size(), 1u, kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c1, seq)) return;
                    std::memcpy(got.data(), sl.rx_buf[0], got.size());
                } else {
                    std::memcpy(sl.tx_buf, v1.data(), kN * sizeof(float));
                    if (!ring_host_try_submit_slot(c1, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, kN, sizeof(float), kRingFlagDefault, &seq)) return;
                    if (!ring_host_wait_slot(c1, seq)) return;
                    const float* rx = reinterpret_cast<const float*>(sl.rx_buf[0]);
                    for (size_t i = 0; i < kN; ++i) p1[i] = float_to_bf16_rn(rx[i] + v1[i]);
                }
                ring_host_release_slot(c1, seq);
                ok1 = true;
            });
            t0.join(); t1.join();
            CHECK(ok0 && ok1, "post-credit-free bulk/bcast op completed");
            if (is_bcast) {
                CHECK(std::memcmp(got.data(), src.data(), src.size()) == 0, "post-credit-free bcast exact");
                CHECK(ring_host_load_acquire(&c0->slots[ring_slot_index(step, 0ull)].phase_ready_flag[0].seq) == step,
                      "bcast resumed phase_ready_flag credit");
            } else {
                const uint16_t exp = float_to_bf16_rn(16.0f);
                CHECK(p0[0] == exp && p1[0] == exp, "post-credit-free PREFILL_RS exact");
                CHECK(ring_host_load_acquire(&c0->slots[ring_slot_index(step, 0ull)].phase_ready_flag[0].seq) == step,
                      "PREFILL_RS resumed phase_ready_flag credit");
            }
        }
    }
    return true;
}

// ============================================================================
// Suite 7: Fail-Closed Fault Propagation & Config/Op Rejection
// ============================================================================
bool test_fail_closed_faults() {
    std::printf("[Suite 7] Fail-closed fault propagation (invalid ops, post fail, CQ error, config mismatch)...\n");

    // 7a) Config mismatch rejected by start()
    {
        GpuDirectRingAllocator a2;
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = 0; scfg.world_size = 2;
        scfg.slot_tx_bytes = 64u * 1024u; scfg.slot_rx_bytes = 32u * 1024u; scfg.slot_aux_bytes = 16u * 1024u;
        scfg.prefer_cu_mem_host_numa = false; scfg.allow_cuda_mapped_fallback = false; scfg.allow_posix_fallback = true;
        CHECK(a2.allocate_ring_slab(scfg), "alloc slab for mismatch test");
        Ring2Fabric fab;
        Ring2Transport tr(&fab, 0);
        GpuDirectRingProxy p;
        GpuDirectRingProxyConfig bad{};
        bad.rank = 0; bad.world_size = 4; // mismatches world=2 slab
        CHECK(!p.start(a2.control_host(), &tr, bad), "world mismatch rejected");
        bad.world_size = 2; bad.rank = 1; // mismatches self_rank=0 slab
        CHECK(!p.start(a2.control_host(), &tr, bad), "rank mismatch rejected");
        bad.rank = 0; bad.initial_seq = 7ull; // mismatches initial_seq=0 slab
        CHECK(!p.start(a2.control_host(), &tr, bad), "initial_seq mismatch rejected");
    }

    // 7b) Both 4-rank-only AND 3-rank-only ops rejected with kRingStatusInvalidOp at W=2!
    const GpuDirectRingOp invalid_ops[] = {
        GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP,
        GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR,
        GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16,
        GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16,
        GpuDirectRingOp::QTAIL_ROOT2_BF16,
        GpuDirectRingOp::MESH3_2WAVE_F32_1HOP,
    };
    for (GpuDirectRingOp bad_op : invalid_ops) {
        Ring2Cluster cl(64u * 1024u, 32u * 1024u, 16u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "invalid-op cluster started");
        auto* c = cl.alloc[0].control_host();
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c, bad_op, 128u, sizeof(float), kRingFlagDefault, &seq), "submit invalid op");
        CHECK(!ring_host_wait_slot(c, seq, 1000u), "invalid op must fail wait");
        const uint32_t fault = ring_host_load_acquire_u32(&c->fault);
        CHECK((fault & kRingStatusInvalidOp) != 0u, "fault bit kRingStatusInvalidOp set");
        uint64_t seq2 = 0;
        CHECK(!ring_host_try_submit_slot(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 128u, sizeof(float), kRingFlagDefault, &seq2),
              "subsequent submit rejected once faulted");
    }

    // 7c) Transport post failure -> sticky kRingStatusTransportFailed
    {
        Ring2Cluster cl(64u * 1024u, 32u * 1024u, 16u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "post-fail cluster started");
        cl.fab.set_fail_post_rank(0, true);
        auto* c0 = cl.alloc[0].control_host();
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(c0, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 256u, sizeof(float), kRingFlagDefault, &seq),
              "submit before post fail");
        CHECK(!ring_host_wait_slot(c0, seq, 1000u), "wait must fail on post failure");
        CHECK((ring_host_load_acquire_u32(&c0->fault) & kRingStatusTransportFailed) != 0u,
              "kRingStatusTransportFailed set on post failure");
    }

    // 7d) Direct Send CQ poll error -> sticky kRingStatusTransportFailed
    {
        Ring2Cluster cl(64u * 1024u, 32u * 1024u, 16u * 1024u, true, 2u, 0ull, 4096u);
        CHECK(cl.started, "cq-fail cluster started");
        cl.fab.set_fail_cq_rank(0, true);
        auto* c0 = cl.alloc[0].control_host();
        auto* c1 = cl.alloc[1].control_host();
        uint64_t s0 = 0, s1 = 0;
        CHECK(ring_host_try_submit_slot(c0, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 256u, sizeof(float), kRingFlagDefault, &s0), "submit r0");
        CHECK(ring_host_try_submit_slot(c1, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 256u, sizeof(float), kRingFlagDefault, &s1), "submit r1");
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (ring_host_load_acquire_u32(&c0->fault) == 0u && std::chrono::steady_clock::now() < dl) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK((ring_host_load_acquire_u32(&c0->fault) & kRingStatusTransportFailed) != 0u,
              "kRingStatusTransportFailed set on CQ error");
        CHECK(!cl.proxy[0].wait_direct_sends_drained(200u), "wait_direct_sends_drained fails closed on fault");
    }

    return true;
}

} // namespace

int main() {
    bool ok = true;
    ok = ok && test_policy_slab_and_partitions();
    ok = ok && test_ieee754_edge_floats_w2();
    ok = ok && run_all_ops_suite(/*direct_mr=*/true,  /*num_rails=*/2u, "DirectMR-2Rail");
    ok = ok && run_all_ops_suite(/*direct_mr=*/false, /*num_rails=*/2u, "TwoSided-2Rail");
    ok = ok && run_all_ops_suite(/*direct_mr=*/true,  /*num_rails=*/4u, "DirectMR-4Rail-Quad");
    ok = ok && test_dual_and_quad_rail_striping();
    ok = ok && test_sequence_wraparound();
    ok = ok && test_rx_credit_flow_control();
    ok = ok && test_fail_closed_faults();

    if (!ok || g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_tp2_ring_host (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("[ALL PASS] test_tp2_ring_host (all 7 suites: policy/slab/partitions, IEEE-754 0-ULP, 8x W=2 ops DirectMR+TwoSided+QuadRail, 4096B/16KiB striping, UINT64_MAX wraparound, 3-slot RX credit, fail-closed faults)\n");
    return 0;
}
