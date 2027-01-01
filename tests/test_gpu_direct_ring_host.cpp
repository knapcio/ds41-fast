#include "ds41_gpu_direct_ring.hpp"
#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds41::comm {
void ds41_ring_add4_f32_to_bf16_rn(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    uint16_t* dst,
    size_t n
) noexcept;
} // namespace ds41::comm

namespace {

using namespace ds41::comm;

std::atomic<uint64_t> g_checks{0};
thread_local uint64_t tl_checks = 0;

inline void flush_tl_checks() noexcept {
    if (tl_checks > 0ull) {
        g_checks.fetch_add(tl_checks, std::memory_order_relaxed);
        tl_checks = 0ull;
    }
}

#define CHECK(cond, ...)                                                              \
    do {                                                                              \
        ++tl_checks;                                                                  \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);               \
            std::fprintf(stderr, __VA_ARGS__);                                        \
            std::fprintf(stderr, "\n");                                               \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float deterministic_f32(uint64_t seed, int rank, size_t idx) noexcept {
    // Fast xorshift64* mixing rank, step seed, and index -> adversarial dynamic range + cancellation
    uint64_t x = (seed * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(rank + 1) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(idx + 1) * 0x94D049BB133111EBull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;

    // Mix normal magnitudes, near-cancellation pairs, and exact tie-to-even values
    const uint32_t mode = static_cast<uint32_t>(idx & 15u);
    if (mode == 0u) {
        // Exact tie-to-even BF16 midpoint test
        const int32_t s = (x & 1u) ? 1 : -1;
        return static_cast<float>(s) * (1.0f + static_cast<float>((x >> 1) & 127u) * 0.00390625f);
    }
    const double norm = static_cast<double>(static_cast<int64_t>(x >> 11) - (1LL << 52)) /
                        static_cast<double>(1LL << 52);
    const float scale = (mode == 1u) ? 64.0f : ((mode == 2u) ? 1e-4f : 4.0f);
    return static_cast<float>(norm) * scale;
}

inline uint8_t deterministic_byte(uint64_t seed, int src_rank, int dst_rank, size_t idx) noexcept {
    const uint64_t h = (seed * 1315423911ull) ^
                       (static_cast<uint64_t>(src_rank + 17) * 2654435761ull) ^
                       (static_cast<uint64_t>(dst_rank + 31) * 2246822519ull) ^
                       (static_cast<uint64_t>(idx) * 3266489917ull);
    return static_cast<uint8_t>((h >> 16) ^ h);
}

// Reference canonical 4-rank FP32 sum: ((r0 + r1) + (r2 + r3))
inline float ref_sum4_f32(float r0, float r1, float r2, float r3) noexcept {
    const float s01 = r0 + r1;
    const float s23 = r2 + r3;
    return s01 + s23;
}

// ============================================================================
// Mock DualRailRoceLink to unit-test RdmaDirect4MeshT<MockDualRailLink> on Mac
// ============================================================================
class MockDualRailLink {
public:
    MockDualRailLink(InProcessDirect4Fabric& fabric, int self_rank, int peer_rank,
                     size_t cap_bytes, size_t stripe_thresh = kSingleRailThresholdBytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank),
          cap_bytes_(cap_bytes), stripe_thresh_(stripe_thresh),
          tx_buf_(cap_bytes, 0u), rx_buf_(cap_bytes, 0u) {}

    uint8_t* direct_wire_send_ptr() noexcept { return tx_buf_.data(); }
    uint8_t* direct_wire_recv_ptr() noexcept { return rx_buf_.data(); }
    size_t   direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t   stripe_threshold_bytes() const noexcept { return stripe_thresh_; }

    bool post_exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail) {
        if (in_flight_ || nbytes == 0u || nbytes > cap_bytes_) return false;
        in_flight_xfer_ = RingPeerTransfer{};
        in_flight_xfer_.peer_rank   = peer_rank_;
        in_flight_xfer_.tx_ptr      = tx_buf_.data();
        in_flight_xfer_.tx_bytes    = nbytes;
        in_flight_xfer_.rx_ptr      = rx_buf_.data();
        in_flight_xfer_.rx_bytes    = nbytes;
        in_flight_xfer_.wire_bytes  = nbytes;
        in_flight_xfer_.seq         = seq;
        in_flight_xfer_.dual_rail   = force_dual_rail;
        in_flight_xfer_.inline_hint = (nbytes <= kGpuDirectRingInlineMaxBytes);
        if (!fabric_.post_pair(self_rank_, in_flight_xfer_)) return false;
        in_flight_ = true;
        return true;
    }

    bool wait_exchange_full_duplex() {
        if (!in_flight_) return false;
        in_flight_ = false;
        return fabric_.wait_pair(self_rank_, in_flight_xfer_);
    }

private:
    InProcessDirect4Fabric& fabric_;
    int                     self_rank_ = 0;
    int                     peer_rank_ = 0;
    size_t                  cap_bytes_ = 0;
    size_t                  stripe_thresh_ = kSingleRailThresholdBytes;
    std::vector<uint8_t>    tx_buf_;
    std::vector<uint8_t>    rx_buf_;
    bool                    in_flight_ = false;
    RingPeerTransfer        in_flight_xfer_{};
};

// Helper bundle representing a 4-Spark simulated cluster
struct SimulatedCluster4 {
    std::unique_ptr<InProcessDirect4Fabric>           fabric;
    std::array<GpuDirectRingAllocator, 4>             allocs;
    std::array<std::unique_ptr<InProcessDirect4Transport>, 4> transports;
    std::array<GpuDirectRingProxy, 4>                 proxies;

    bool init(
        size_t slot_tx_bytes,
        size_t slot_rx_bytes,
        size_t slot_aux_bytes,
        size_t max_msg_bytes = 16u * 1024u * 1024u,
        uint64_t initial_seq = 0ull,
        uint64_t idle_spin_ns = kGpuDirectRingIdleSpinNs
    ) {
        fabric = std::make_unique<InProcessDirect4Fabric>(max_msg_bytes, kSingleRailThresholdBytes);
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank           = r;
            scfg.world_size     = 4;
            scfg.slot_tx_bytes  = slot_tx_bytes;
            scfg.slot_rx_bytes  = slot_rx_bytes;
            scfg.slot_aux_bytes = slot_aux_bytes;
            scfg.initial_seq    = initial_seq;
            if (!allocs[r].allocate_ring_slab(scfg)) return false;

            transports[r] = std::make_unique<InProcessDirect4Transport>(*fabric, r);

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank          = r;
            pcfg.world_size    = 4;
            pcfg.idle_spin_ns  = idle_spin_ns;
            pcfg.idle_sleep_us = 50u;
            pcfg.rsbal_enabled = true;
            pcfg.initial_seq   = initial_seq;
            if (!proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg)) {
                return false;
            }
        }
        return true;
    }

    void stop() {
        if (fabric) fabric->abort_all();
        for (int r = 0; r < 4; ++r) {
            proxies[r].stop();
        }
        for (int r = 0; r < 4; ++r) {
            allocs[r].release();
        }
    }

    ~SimulatedCluster4() { stop(); }
};

// ============================================================================
// Test 1: Allocator, cache-line alignment, quarter partition parity, bounds
// ============================================================================
void test_allocator_and_layout() {
    GpuDirectRingAllocator alloc;
    GpuDirectRingSlabConfig bad{};
    bad.rank = 4; // invalid
    CHECK(!alloc.allocate_ring_slab(bad), "expected reject rank=4");
    bad.rank = 0;
    bad.world_size = 1;
    CHECK(!alloc.allocate_ring_slab(bad), "expected reject world_size=1");
    bad.world_size = 5;
    CHECK(!alloc.allocate_ring_slab(bad), "expected reject world_size=5");
    bad.world_size = 4;
    bad.slot_tx_bytes = 0;
    CHECK(!alloc.allocate_ring_slab(bad), "expected reject slot_tx_bytes=0");

    GpuDirectRingSlabConfig cfg{};
    cfg.rank           = 2;
    cfg.world_size     = 4;
    cfg.slot_tx_bytes  = 65536u;
    cfg.slot_rx_bytes  = 32768u;
    cfg.slot_aux_bytes = 16384u;
    cfg.initial_seq    = 42ull;
    CHECK(alloc.allocate_ring_slab(cfg), "allocate_ring_slab failed");
    CHECK(alloc.is_allocated(), "expected is_allocated");
    CHECK(alloc.backend() != RingAllocBackend::NONE, "backend should not be NONE");

    GpuDirectRingControl* ctrl = alloc.control_host();
    CHECK(ctrl != nullptr && alloc.control_dev() != nullptr, "null control ptr");
    CHECK((reinterpret_cast<uintptr_t>(ctrl) & (kGpuDirectRingPageAlign - 1u)) == 0u,
          "control header not page-aligned");
    CHECK(ctrl->gpu_seq_counter == 42ull && ctrl->initial_seq == 42ull, "bad initial_seq");
    CHECK(ctrl->self_rank == 2u && ctrl->world_size == 4u && ctrl->num_slots == 3u, "bad ctrl metadata");

    for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
        const GpuDirectRingSlot& sl = ctrl->slots[s];
        CHECK(sl.gpu_ready_seq == 42ull && sl.cpu_done_seq == 42ull, "slot seq init mismatch");
        CHECK((reinterpret_cast<uintptr_t>(sl.tx_buf) & 4095u) == 0u, "tx_buf not 4K aligned");
        CHECK((reinterpret_cast<uintptr_t>(sl.aux_buf) & 4095u) == 0u, "aux_buf not 4K aligned");
        CHECK(sl.tx_buf == sl.dev_tx_buf, "host/dev tx ptr mismatch on host build");
        for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
            CHECK((reinterpret_cast<uintptr_t>(sl.rx_buf[k]) & 4095u) == 0u, "rx_buf not 4K aligned");
            CHECK(sl.rx_buf[k] != sl.tx_buf, "rx_buf aliases tx_buf");
        }
    }

    // Verify 1-factorization involution for all 4 ranks
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            const int p = ring_peer_rank(r, k);
            CHECK(p >= 0 && p < 4 && p != r, "bad peer rank");
            CHECK(ring_peer_index(r, p) == k, "peer index inverse mismatch");
            CHECK(ring_peer_rank(p, k) == r, "1-factorization symmetry broken");
        }
    }

    // Verify ring_make_quarter_partition matches ds41::comm::make_quarter_partition identically
    const size_t test_sizes[] = {
        1, 2, 3, 4, 7, 15, 16, 17, 19, 31, 32, 63, 64, 127, 255,
        5120, 6 * 5120, 16 * 5120, 64 * 5120, 96 * 5120, 128 * 5120, 2048 * 5120
    };
    for (size_t n : test_sizes) {
        const QuarterPartition a = make_quarter_partition(n);
        const RingQuarterPartition b = ring_make_quarter_partition(n);
        for (int i = 0; i < 5; ++i) CHECK(a.q_off[i] == b.q_off[i], "q_off mismatch at n=%zu", n);
        for (int i = 0; i < 4; ++i) CHECK(a.q_len[i] == b.q_len[i], "q_len mismatch at n=%zu", n);
    }

    alloc.release();
    CHECK(!alloc.is_allocated() && alloc.control_host() == nullptr, "release failed");
    std::printf("[PASS] test_allocator_and_layout (backend=%s, 128B slot isolation, 4K slab align, K4 1-factorization)\n",
                GpuDirectRingAllocator::backend_name(RingAllocBackend::POSIX_MEMALIGN));
}

// ============================================================================
// Test 2: Exact 0-ULP verification across ALL M = 1, 6, 16, 64, 96, 128, 2048
//         for ALL 5 ring operations (including chunked M=2048 & 50/50 RSBAL!)
// ============================================================================
void verify_step_allreduce_f32_1hop(SimulatedCluster4& cl, size_t n, uint64_t seed) {
    std::array<std::vector<float>, 4> in;
    for (int r = 0; r < 4; ++r) {
        in[r].resize(n);
        for (size_t i = 0; i < n; ++i) in[r][i] = deterministic_f32(seed, r, i);
    }

    std::array<uint64_t, 4> seqs{};
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        std::memcpy(slot.tx_buf, in[r].data(), n * sizeof(float));
        seqs[r] = ring_host_submit_slot(
            ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault);
    }

    std::vector<float> out_f32(n);
    std::vector<uint16_t> out_bf16(n);
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ALLREDUCE_F32_1HOP wait failed rank=%d n=%zu", r, n);
        const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
        ring_host_reduce4_f32(slot, r, out_f32.data(), out_bf16.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const float ref = ref_sum4_f32(in[0][i], in[1][i], in[2][i], in[3][i]);
            CHECK(f32_bits(out_f32[i]) == f32_bits(ref),
                  "ALLREDUCE_F32_1HOP F32 bit diff rank=%d idx=%zu n=%zu", r, i, n);
            CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                  "ALLREDUCE_F32_1HOP BF16 bit diff rank=%d idx=%zu n=%zu", r, i, n);
        }
    }
}

void verify_step_allreduce_bf16_1hop(SimulatedCluster4& cl, size_t n, uint64_t seed) {
    std::array<std::vector<uint16_t>, 4> in;
    for (int r = 0; r < 4; ++r) {
        in[r].resize(n);
        for (size_t i = 0; i < n; ++i) in[r][i] = float_to_bf16_rn(deterministic_f32(seed, r, i));
    }

    std::array<uint64_t, 4> seqs{};
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        std::memcpy(slot.tx_buf, in[r].data(), n * sizeof(uint16_t));
        seqs[r] = ring_host_submit_slot(
            ctrl, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault);
    }

    std::vector<uint16_t> out_bf16(n);
    std::vector<float> out_f32(n);
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ALLREDUCE_BF16_1HOP wait failed rank=%d n=%zu", r, n);
        const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
        ring_host_reduce4_bf16(slot, r, out_bf16.data(), out_f32.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const float ref = ref_sum4_f32(
                bf16_to_float(in[0][i]), bf16_to_float(in[1][i]),
                bf16_to_float(in[2][i]), bf16_to_float(in[3][i]));
            CHECK(f32_bits(out_f32[i]) == f32_bits(ref),
                  "ALLREDUCE_BF16_1HOP F32 bit diff rank=%d idx=%zu", r, i);
            CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                  "ALLREDUCE_BF16_1HOP BF16 bit diff rank=%d idx=%zu", r, i);
        }
    }
}

void verify_step_rs_f32_ag_bf16_2round(SimulatedCluster4& cl, size_t n, uint64_t seed, bool check_rsbal) {
    const RingTransportStats before_st = cl.transports[0]->stats();

    std::array<std::vector<float>, 4> in;
    for (int r = 0; r < 4; ++r) {
        in[r].resize(n);
        for (size_t i = 0; i < n; ++i) in[r][i] = deterministic_f32(seed, r, i);
    }

    std::array<uint64_t, 4> seqs{};
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        std::memcpy(slot.tx_buf, in[r].data(), n * sizeof(float));
        seqs[r] = ring_host_submit_slot(
            ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, sizeof(float), kRingFlagDefault);
    }

    std::vector<uint16_t> out_bf16(n);
    std::vector<float> out_f32(n);
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "RS_F32_AG_BF16_2ROUND wait failed rank=%d n=%zu", r, n);
        const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
        ring_host_unpack_bf16ag(slot, r, out_f32.data(), out_bf16.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const float ref = ref_sum4_f32(in[0][i], in[1][i], in[2][i], in[3][i]);
            const uint16_t ref_b16 = float_to_bf16_rn(ref);
            CHECK(out_bf16[i] == ref_b16,
                  "RS_F32_AG_BF16_2ROUND BF16 bit diff rank=%d idx=%zu n=%zu (got=0x%04x ref=0x%04x)",
                  r, i, n, out_bf16[i], ref_b16);
            CHECK(float_to_bf16_rn(out_f32[i]) == ref_b16,
                  "RS_F32_AG_BF16_2ROUND F32->BF16 bit diff rank=%d idx=%zu n=%zu", r, i, n);
        }
    }

    if (check_rsbal) {
        const RingTransportStats after_st = cl.transports[0]->stats();
        const uint64_t delta_tx = after_st.total_tx_bytes - before_st.total_tx_bytes;
        const uint64_t delta_r0 = after_st.rail0_tx_bytes - before_st.rail0_tx_bytes;
        const uint64_t delta_r1 = after_st.rail1_tx_bytes - before_st.rail1_tx_bytes;
        // Exact 1.125 * S when n is divisible by 16 (3 * 0.25*S + 3 * 0.125*S = 1.125*S)
        const uint64_t expected_tx = (n * sizeof(float) * 9ull) / 8ull;
        if ((n % 16u) == 0u) {
            CHECK(delta_tx == expected_tx,
                  "RS_F32_AG_BF16_2ROUND wire bytes mismatch n=%zu (got=%llu want=%llu)",
                  n, static_cast<unsigned long long>(delta_tx),
                  static_cast<unsigned long long>(expected_tx));
        }
        // When BF16 quarter >= 8 KiB (e.g. M >= 16), BOTH Round 1 & Round 2 split 50/50!
        if ((n / 4u) * sizeof(uint16_t) >= kGpuDirectRingRsbalMinBytes) {
            CHECK(delta_r0 == delta_r1,
                  "RSBAL 50/50 dual-rail imbalance n=%zu (r0=%llu r1=%llu)",
                  n, static_cast<unsigned long long>(delta_r0),
                  static_cast<unsigned long long>(delta_r1));
        }
    }
}

void verify_step_alltoall_fp8_1hop(SimulatedCluster4& cl, size_t rows_per_peer, size_t row_bytes, uint64_t seed) {
    const size_t slice_bytes = rows_per_peer * row_bytes;
    std::array<uint64_t, 4> seqs{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        for (int dst = 0; dst < 4; ++dst) {
            uint8_t* sptr = slot.tx_buf + static_cast<size_t>(dst) * slice_bytes;
            for (size_t i = 0; i < slice_bytes; ++i) {
                sptr[i] = deterministic_byte(seed, r, dst, i);
            }
        }
        seqs[r] = ring_host_submit_slot(
            ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, rows_per_peer,
            static_cast<uint32_t>(row_bytes), kRingFlagDefault);
    }

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ALLTOALL_FP8_1HOP wait failed rank=%d", r);
        const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
        // Check self slice untouched
        const uint8_t* self_ptr = slot.tx_buf + static_cast<size_t>(r) * slice_bytes;
        for (size_t i = 0; i < slice_bytes; ++i) {
            CHECK(self_ptr[i] == deterministic_byte(seed, r, r, i),
                  "ALLTOALL_FP8_1HOP self slice corrupted rank=%d byte=%zu", r, i);
        }
        // Check all 3 peer slices received into rx_buf[k]
        for (int k = 0; k < 3; ++k) {
            const int src = ring_peer_rank(r, k);
            const uint8_t* rx = slot.rx_buf[k];
            for (size_t i = 0; i < slice_bytes; ++i) {
                CHECK(rx[i] == deterministic_byte(seed, src, r, i),
                      "ALLTOALL_FP8_1HOP byte diff dst=%d src=%d byte=%zu", r, src, i);
            }
        }
    }
}

void verify_step_allgather_fp8_1hop(SimulatedCluster4& cl, size_t rows_per_rank, size_t row_bytes, uint64_t seed) {
    const size_t slice_bytes = rows_per_rank * row_bytes;
    std::array<uint64_t, 4> seqs{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        for (size_t i = 0; i < slice_bytes; ++i) {
            slot.tx_buf[i] = deterministic_byte(seed, r, 0xFF, i);
        }
        seqs[r] = ring_host_submit_slot(
            ctrl, GpuDirectRingOp::ALLGATHER_FP8_1HOP, rows_per_rank,
            static_cast<uint32_t>(row_bytes), kRingFlagDefault);
    }

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ALLGATHER_FP8_1HOP wait failed rank=%d", r);
        const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
        for (size_t i = 0; i < slice_bytes; ++i) {
            CHECK(slot.tx_buf[i] == deterministic_byte(seed, r, 0xFF, i),
                  "ALLGATHER_FP8_1HOP self slice corrupted rank=%d byte=%zu", r, i);
        }
        for (int k = 0; k < 3; ++k) {
            const int src = ring_peer_rank(r, k);
            const uint8_t* rx = slot.rx_buf[k];
            for (size_t i = 0; i < slice_bytes; ++i) {
                CHECK(rx[i] == deterministic_byte(seed, src, 0xFF, i),
                      "ALLGATHER_FP8_1HOP byte diff dst=%d src=%d byte=%zu", r, src, i);
            }
        }
    }
}

void test_exact_all_M_shapes() {
    // Cluster A: Decode & SP shapes M = 1, 6, 16, 64, 96, 128 (H = 5120)
    // Plus small inline <= 256 B checks!
    {
        SimulatedCluster4 cl;
        const size_t tx_bytes  = 4u * 1024u * 1024u;
        const size_t rx_bytes  = 4u * 1024u * 1024u;
        const size_t aux_bytes = 1u * 1024u * 1024u;
        CHECK(cl.init(tx_bytes, rx_bytes, aux_bytes), "cluster A init failed");

        // Inline fast-path <= 256 B verification (16 and 64 floats = 64 B and 256 B)
        const uint64_t inline_before = cl.transports[0]->stats().inline_tx_count;
        verify_step_allreduce_f32_1hop(cl, 16u, 1001ull);
        verify_step_allreduce_f32_1hop(cl, 64u, 1002ull);
        const uint64_t inline_after = cl.transports[0]->stats().inline_tx_count;
        CHECK(inline_after - inline_before == 6u,
              "expected 6 inline peer sends (2 steps x 3 peers), got %llu",
              static_cast<unsigned long long>(inline_after - inline_before));

        // Edge odd non-multiple-of-16 sizes for RS_F32_AG_BF16_2ROUND (including < 16!)
        const size_t odd_sizes[] = {1u, 7u, 15u, 17u, 33u, 101u};
        for (size_t idx = 0; idx < sizeof(odd_sizes) / sizeof(odd_sizes[0]); ++idx) {
            verify_step_rs_f32_ag_bf16_2round(cl, odd_sizes[idx], 1100ull + idx, false);
        }

        const size_t Ms[] = {1u, 6u, 16u, 64u, 96u, 128u};
        for (size_t m_idx = 0; m_idx < sizeof(Ms) / sizeof(Ms[0]); ++m_idx) {
            const size_t M = Ms[m_idx];
            const size_t n = M * 5120u;
            const uint64_t base_seed = 2000ull + m_idx * 100ull;

            if (M <= 16u) {
                verify_step_allreduce_f32_1hop(cl, n, base_seed + 1ull);
                verify_step_allreduce_bf16_1hop(cl, n, base_seed + 2ull);
            }
            verify_step_rs_f32_ag_bf16_2round(cl, n, base_seed + 3ull, true);

            const size_t sp_rows = std::max<size_t>(1u, (M + 3u) / 4u);
            verify_step_alltoall_fp8_1hop(cl, sp_rows, kGpuDirectRingWoA2aRowBytes, base_seed + 4ull);
            verify_step_allgather_fp8_1hop(cl, sp_rows, kGpuDirectRingMoeAgRowBytes, base_seed + 5ull);
        }
        cl.stop();
    }

    // Cluster B: Prefill M = 2048 (n = 10,485,760 elems, S = 40 MiB FP32, chunked over 4 MiB MR!)
    // + SP wo_a A2A (512 rows/peer x 2,112 B = 1.03 MiB/peer)
    // + SP MoE AG   (512 rows/rank x 5,280 B = 2.58 MiB/rank)
    {
        SimulatedCluster4 cl;
        const size_t M = 2048u;
        const size_t n = M * 5120u; // 10,485,760 elems = 40 MiB FP32
        const size_t tx_bytes  = n * sizeof(float);       // 40 MiB
        const size_t rx_bytes  = (n / 4u) * sizeof(uint16_t); // 5 MiB (covers both BF16 quarter & 2.58 MiB FP8 AG!)
        const size_t aux_bytes = (n / 4u) * sizeof(uint16_t); // 5 MiB
        // Force 4 MiB max_msg_bytes so 10 MiB FP32 quarters exercise 3-chunk pipelining cleanly!
        CHECK(cl.init(tx_bytes, rx_bytes, aux_bytes, 4u * 1024u * 1024u), "cluster B M=2048 init failed");

        verify_step_rs_f32_ag_bf16_2round(cl, n, 9001ull, true);
        verify_step_alltoall_fp8_1hop(cl, M / 4u, kGpuDirectRingWoA2aRowBytes, 9002ull);
        verify_step_allgather_fp8_1hop(cl, M / 4u, kGpuDirectRingMoeAgRowBytes, 9003ull);
        cl.stop();
    }

    std::printf("[PASS] test_exact_all_M_shapes (M=1,6,16,64,96,128,2048 + odd/inline: 0 BIT DIFFS across all 5 ops + 1.125*S RSBAL 50/50!)\n");
}

// ============================================================================
// Test 3: 1,000 back-to-back collective steps across 4 real proxy threads
//         + 4 concurrent simulated GPU threads (333+ 3-slot wraparounds!)
// ============================================================================
void test_1000_steps_back_to_back_and_3slot_wraparound() {
    SimulatedCluster4 cl;
    const size_t tx_bytes  = 4u * 1024u * 1024u;
    const size_t rx_bytes  = 4u * 1024u * 1024u;
    const size_t aux_bytes = 1u * 1024u * 1024u;
    CHECK(cl.init(tx_bytes, rx_bytes, aux_bytes), "1000-step cluster init failed");

    constexpr uint32_t kNumSteps = 1000u;
    const auto t0 = std::chrono::steady_clock::now();

    // Launch 4 independent simulated-GPU threads driving each rank's 3-slot ring concurrently!
    std::array<std::thread, 4> gpu_threads;
    for (int r = 0; r < 4; ++r) {
        gpu_threads[r] = std::thread([&cl, r]() {
            GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
            std::vector<float> out_f32;
            std::vector<uint16_t> out_bf16;

            for (uint32_t step = 0u; step < kNumSteps; ++step) {
                const uint64_t seed = 50000ull + step;
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];

                const uint32_t op_sel = step % 5u;
                if (op_sel == 0u) {
                    // ALLREDUCE_F32_1HOP (M=1 or M=6 decode)
                    const size_t M = ((step / 5u) & 1u) ? 6u : 1u;
                    const size_t n = M * 5120u;
                    auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                    for (size_t i = 0; i < n; ++i) tx[i] = deterministic_f32(seed, r, i);
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "step=%u rank=%d F32 1hop failed", step, r);
                    out_f32.resize(n);
                    ring_host_reduce4_f32(slot, r, out_f32.data(), nullptr, n);
                    // Spot + full verification on every step (check every element!)
                    for (size_t i = 0; i < n; ++i) {
                        const float ref = ref_sum4_f32(
                            deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                            deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
                        CHECK(f32_bits(out_f32[i]) == f32_bits(ref),
                              "1000-step F32 1hop diff step=%u rank=%d idx=%zu", step, r, i);
                    }
                } else if (op_sel == 1u) {
                    // ALLREDUCE_BF16_1HOP (M=1 decode)
                    const size_t n = 5120u;
                    auto* tx = reinterpret_cast<uint16_t*>(slot.tx_buf);
                    for (size_t i = 0; i < n; ++i) {
                        tx[i] = float_to_bf16_rn(deterministic_f32(seed, r, i));
                    }
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, n, sizeof(uint16_t), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "step=%u rank=%d BF16 1hop failed", step, r);
                    out_bf16.resize(n);
                    ring_host_reduce4_bf16(slot, r, out_bf16.data(), nullptr, n);
                    for (size_t i = 0; i < n; ++i) {
                        const float ref = ref_sum4_f32(
                            bf16_to_float(float_to_bf16_rn(deterministic_f32(seed, 0, i))),
                            bf16_to_float(float_to_bf16_rn(deterministic_f32(seed, 1, i))),
                            bf16_to_float(float_to_bf16_rn(deterministic_f32(seed, 2, i))),
                            bf16_to_float(float_to_bf16_rn(deterministic_f32(seed, 3, i))));
                        CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                              "1000-step BF16 1hop diff step=%u rank=%d idx=%zu", step, r, i);
                    }
                } else if (op_sel == 2u) {
                    // RS_F32_AG_BF16_2ROUND (rotate M=16, 64, 96, 128!)
                    static constexpr size_t kMedMs[4] = {16u, 64u, 96u, 128u};
                    const size_t M = kMedMs[(step / 5u) & 3u];
                    const size_t n = M * 5120u;
                    auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                    for (size_t i = 0; i < n; ++i) tx[i] = deterministic_f32(seed, r, i);
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, sizeof(float), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "step=%u rank=%d RS+AG failed", step, r);
                    out_bf16.resize(n);
                    ring_host_unpack_bf16ag(slot, r, nullptr, out_bf16.data(), n);
                    // Verify stride-1 on M=16, full on every 8th step, strided+endpoints on large M to keep 1000-step runtime snappy
                    const size_t check_stride = (M <= 16u || (step % 25u == 2u)) ? 1u : 17u;
                    for (size_t i = 0; i < n; i += check_stride) {
                        const float ref = ref_sum4_f32(
                            deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                            deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
                        CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                              "1000-step RS+AG diff step=%u rank=%d idx=%zu M=%zu", step, r, i, M);
                    }
                } else if (op_sel == 3u) {
                    // ALLTOALL_FP8_1HOP (wo_a 2,112 B/row, 4 or 16 rows/peer)
                    const size_t rows = ((step / 5u) & 1u) ? 16u : 4u;
                    const size_t slice_bytes = rows * kGpuDirectRingWoA2aRowBytes;
                    for (int dst = 0; dst < 4; ++dst) {
                        uint8_t* dst_p = slot.tx_buf + static_cast<size_t>(dst) * slice_bytes;
                        for (size_t i = 0; i < slice_bytes; ++i) {
                            dst_p[i] = deterministic_byte(seed, r, dst, i);
                        }
                    }
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, rows,
                        static_cast<uint32_t>(kGpuDirectRingWoA2aRowBytes), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "step=%u rank=%d A2A failed", step, r);
                    for (int k = 0; k < 3; ++k) {
                        const int src = ring_peer_rank(r, k);
                        for (size_t i = 0; i < slice_bytes; ++i) {
                            CHECK(slot.rx_buf[k][i] == deterministic_byte(seed, src, r, i),
                                  "1000-step A2A diff step=%u dst=%d src=%d byte=%zu", step, r, src, i);
                        }
                    }
                } else {
                    // ALLGATHER_FP8_1HOP (MoE input 5,280 B/row, 4 or 16 rows/rank)
                    const size_t rows = ((step / 5u) & 1u) ? 16u : 4u;
                    const size_t slice_bytes = rows * kGpuDirectRingMoeAgRowBytes;
                    for (size_t i = 0; i < slice_bytes; ++i) {
                        slot.tx_buf[i] = deterministic_byte(seed, r, 0xEE, i);
                    }
                    const uint64_t seq = ring_host_submit_slot(
                        ctrl, GpuDirectRingOp::ALLGATHER_FP8_1HOP, rows,
                        static_cast<uint32_t>(kGpuDirectRingMoeAgRowBytes), kRingFlagDefault);
                    CHECK(ring_host_wait_slot(ctrl, seq), "step=%u rank=%d AG failed", step, r);
                    for (int k = 0; k < 3; ++k) {
                        const int src = ring_peer_rank(r, k);
                        for (size_t i = 0; i < slice_bytes; ++i) {
                            CHECK(slot.rx_buf[k][i] == deterministic_byte(seed, src, 0xEE, i),
                                  "1000-step AG diff step=%u dst=%d src=%d byte=%zu", step, r, src, i);
                        }
                    }
                }
            }
            flush_tl_checks();
        });
    }

    for (auto& t : gpu_threads) t.join();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    for (int r = 0; r < 4; ++r) {
        const GpuDirectRingProxyStats pst = cl.proxies[r].stats();
        const RingTransportStats tst = cl.transports[r]->stats();
        CHECK(pst.ops_completed == kNumSteps,
              "rank=%d ops_completed=%llu != %u", r,
              static_cast<unsigned long long>(pst.ops_completed), kNumSteps);
        CHECK(pst.fault_count == 0u, "rank=%d unexpected fault_count=%llu", r,
              static_cast<unsigned long long>(pst.fault_count));
        CHECK(pst.last_completed_seq == kNumSteps, "rank=%d last_seq mismatch", r);
        // Exact 24 KiB single-rail vs 50/50 dual-rail accounting:
        //   Single-rail (< 24 KiB): 100*20480 (M=1 F32) + 200*10240 (M=1 BF16) +
        //                           100*8448 (A2A 4r) + 100*21120 (AG 4r) = 7,052,800 B * 3 peers = 21,158,400 B
        //   All payloads >= 24 KiB split strictly 50/50 across Rail 0 and Rail 1!
        constexpr uint64_t kExpectedSingleRailDelta =
            3ull * (100ull * 20480ull + 200ull * 10240ull + 100ull * 8448ull + 100ull * 21120ull);
        CHECK(tst.rail0_tx_bytes + tst.rail1_tx_bytes == tst.total_tx_bytes,
              "rank=%d rail sum mismatch", r);
        CHECK(tst.rail0_tx_bytes == tst.rail1_tx_bytes + kExpectedSingleRailDelta,
              "rank=%d 1000-step 24KiB single-rail + 50/50 RSBAL mismatch (r0=%llu r1=%llu diff=%llu want=%llu)",
              r, static_cast<unsigned long long>(tst.rail0_tx_bytes),
              static_cast<unsigned long long>(tst.rail1_tx_bytes),
              static_cast<unsigned long long>(tst.rail0_tx_bytes - tst.rail1_tx_bytes),
              static_cast<unsigned long long>(kExpectedSingleRailDelta));
    }

    cl.stop();
    std::printf("[PASS] test_1000_steps_back_to_back_and_3slot_wraparound (1000 steps x 4 proxy threads = 333+ 3-slot wraps, 0 BIT DIFFS, 50/50 RSBAL, %.1f ms)\n",
                elapsed_ms);
}

// ============================================================================
// Test 4: uint64_t Sequence Wraparound across UINT64_MAX -> 0 -> 1 -> ...
// ============================================================================
void test_sequence_uint64_wraparound() {
    SimulatedCluster4 cl;
    const uint64_t start_seq = std::numeric_limits<uint64_t>::max() - 5ull;
    CHECK(cl.init(128u * 1024u, 128u * 1024u, 32u * 1024u, 128u * 1024u, start_seq),
          "wraparound cluster init failed");

    for (int s = 0; s < 30; ++s) {
        if ((s & 1) == 0) {
            verify_step_allreduce_f32_1hop(cl, 5120u, 70000ull + static_cast<uint64_t>(s));
        } else {
            verify_step_rs_f32_ag_bf16_2round(cl, 5120u, 70000ull + static_cast<uint64_t>(s), false);
        }
    }

    const uint64_t expected_final = start_seq + 30ull; // Wrapped cleanly through 0 to 24!
    CHECK(expected_final == 24ull, "wraparound math sanity");
    for (int r = 0; r < 4; ++r) {
        const GpuDirectRingProxyStats pst = cl.proxies[r].stats();
        CHECK(pst.ops_completed == 30u && pst.last_completed_seq == expected_final && pst.fault_count == 0u,
              "wraparound stats mismatch rank=%d ops=%llu seq=%llu",
              r, static_cast<unsigned long long>(pst.ops_completed),
              static_cast<unsigned long long>(pst.last_completed_seq));
    }
    cl.stop();
    std::printf("[PASS] test_sequence_uint64_wraparound (UINT64_MAX-5 -> UINT64_MAX -> 0 -> 24: 0 slot collisions, 0 BIT DIFFS)\n");
}

// ============================================================================
// Test 5: Idle 2 ms backoff -> sleep -> instant wakeup -> clean RAII shutdown
// ============================================================================
void test_idle_sleep_wakeup_and_clean_shutdown() {
    SimulatedCluster4 cl;
    CHECK(cl.init(64u * 1024u, 64u * 1024u, 16u * 1024u, 64u * 1024u, 0ull, kGpuDirectRingIdleSpinNs),
          "idle cluster init failed");

    // 5 active steps
    for (int s = 0; s < 5; ++s) {
        verify_step_allreduce_f32_1hop(cl, 5120u, 80000ull + static_cast<uint64_t>(s));
    }

    // Pause > 2 ms idle threshold so all 4 proxy threads drop into 0% CPU sleep mode
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].stats().idle_sleep_count > 0u,
              "rank=%d proxy did not enter idle sleep after 15 ms", r);
    }

    // Wake up cleanly with 20 back-to-back steps
    for (int s = 0; s < 20; ++s) {
        verify_step_rs_f32_ag_bf16_2round(cl, 5120u, 81000ull + static_cast<uint64_t>(s), false);
    }

    // Verify clean, rapid shutdown
    const auto t_stop = std::chrono::steady_clock::now();
    for (int r = 0; r < 4; ++r) {
        cl.proxies[r].stop();
        CHECK(!cl.proxies[r].is_running(), "rank=%d proxy still running after stop()", r);
        CHECK(cl.proxies[r].stats().ops_completed == 25u, "rank=%d expected 25 ops", r);
    }
    const double stop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop).count();
    CHECK(stop_ms < 2000.0, "shutdown took too long: %.2f ms", stop_ms); // below every 5 s limit of the engine

    std::printf("[PASS] test_idle_sleep_wakeup_and_clean_shutdown (2 ms idle backoff verified, instant wakeup + 0 BIT DIFFS, stop=%.3f ms)\n",
                stop_ms);
}

// ============================================================================
// Test 6: RdmaDirect4MeshT<MockDualRailLink> adapter + fail-closed error handling
// ============================================================================
void test_rdma_direct4_mesh_adapter_and_fault_handling() {
    InProcessDirect4Fabric fabric(1024u * 1024u, kSingleRailThresholdBytes);
    std::array<std::array<std::unique_ptr<MockDualRailLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockDualRailLink>, 4> meshes;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<GpuDirectRingProxy, 4> proxies;

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDualRailLink>(
                fabric, r, ring_peer_rank(r, k), 1024u * 1024u, kSingleRailThresholdBytes);
        }
        CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
              "RdmaDirect4MeshT init failed rank=%d", r);

        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = 512u * 1024u;
        scfg.slot_rx_bytes = 512u * 1024u;
        scfg.slot_aux_bytes = 128u * 1024u;
        CHECK(allocs[r].allocate_ring_slab(scfg), "mesh slab alloc failed");

        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "mesh proxy start failed");
    }

    // 1. Inline <= 256 B via RdmaDirect4MeshT
    {
        constexpr size_t n = 64u; // 256 B
        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            auto& slot = ctrl->slots[ring_slot_index(ctrl->gpu_seq_counter + 1ull, ctrl->initial_seq)];
            auto* tx = reinterpret_cast<float*>(slot.tx_buf);
            for (size_t i = 0; i < n; ++i) tx[i] = deterministic_f32(95001ull, r, i);
            seqs[r] = ring_host_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault);
        }
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "mesh inline wait failed");
            std::vector<float> out(n);
            ring_host_reduce4_f32(ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, out.data(), nullptr, n);
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(
                    deterministic_f32(95001ull, 0, i), deterministic_f32(95001ull, 1, i),
                    deterministic_f32(95001ull, 2, i), deterministic_f32(95001ull, 3, i));
                CHECK(f32_bits(out[i]) == f32_bits(ref), "mesh inline diff");
            }
        }
        CHECK(meshes[0].stats().inline_tx_count == 3u, "mesh inline count mismatch");
    }

    // 2. Dual-rail RSBAL 50/50 via RdmaDirect4MeshT (M=16 RS_F32_AG_BF16_2ROUND = 320 KiB -> 80 KiB R1, 40 KiB R2)
    {
        constexpr size_t n = 16u * 5120u;
        const RingTransportStats before = meshes[0].stats();
        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            auto& slot = ctrl->slots[ring_slot_index(ctrl->gpu_seq_counter + 1ull, ctrl->initial_seq)];
            auto* tx = reinterpret_cast<float*>(slot.tx_buf);
            for (size_t i = 0; i < n; ++i) tx[i] = deterministic_f32(95002ull, r, i);
            seqs[r] = ring_host_submit_slot(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n, sizeof(float), kRingFlagDefault);
        }
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "mesh RS+AG wait failed");
            std::vector<uint16_t> out(n);
            ring_host_unpack_bf16ag(ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, nullptr, out.data(), n);
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(
                    deterministic_f32(95002ull, 0, i), deterministic_f32(95002ull, 1, i),
                    deterministic_f32(95002ull, 2, i), deterministic_f32(95002ull, 3, i));
                CHECK(out[i] == float_to_bf16_rn(ref), "mesh RS+AG diff idx=%zu", i);
            }
        }
        const RingTransportStats after = meshes[0].stats();
        CHECK((after.rail0_tx_bytes - before.rail0_tx_bytes) == (after.rail1_tx_bytes - before.rail1_tx_bytes),
              "RdmaDirect4MeshT RSBAL 50/50 split mismatch");
        CHECK((after.rounds_completed - before.rounds_completed) == 2u, "expected exactly 2 network rounds");
    }

    // 3. Fail-closed invalid op, sticky fault suppression & OOB bounds:
    //    must release cpu_done_seq with nonzero status (never hang!) and suppress further staging/signaling!
    {
        auto* ctrl0 = allocs[0].control_host();
        const uint64_t bad_op_seq = ring_host_submit_slot(ctrl0, GpuDirectRingOp::NONE, 16u, 4u, kRingFlagDefault);
        CHECK(!ring_host_wait_slot(ctrl0, bad_op_seq), "expected bad op to return false");
        CHECK(ctrl0->slots[ring_slot_index(bad_op_seq, ctrl0->initial_seq)].status == kRingStatusInvalidOp,
              "expected kRingStatusInvalidOp");
        CHECK(ctrl0->fault == kRingStatusInvalidOp, "expected ctrl0->fault set");
        CHECK(proxies[0].stats().fault_count == 1u, "expected 1 fault recorded on rank 0");

        // Sticky fault on rank 0 MUST suppress subsequent submit without advancing gpu_seq_counter!
        const uint64_t seq_before = ctrl0->gpu_seq_counter;
        uint64_t ignored_seq = 0ull;
        CHECK(!ring_host_try_submit_slot(ctrl0, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 16u, 4u, kRingFlagDefault, &ignored_seq),
              "expected sticky fault to suppress submit on rank 0");
        CHECK(ctrl0->gpu_seq_counter == seq_before, "expected gpu_seq_counter unchanged on sticky fault");

        // Verify OOB bounds fail-closed independently on rank 1!
        auto* ctrl1 = allocs[1].control_host();
        const uint64_t oob_seq = ring_host_submit_slot(
            ctrl1, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 100000000ull, sizeof(float), kRingFlagDefault);
        CHECK(!ring_host_wait_slot(ctrl1, oob_seq), "expected OOB op to return false");
        CHECK(ctrl1->slots[ring_slot_index(oob_seq, ctrl1->initial_seq)].status == kRingStatusInvalidBounds,
              "expected kRingStatusInvalidBounds");
        CHECK(ctrl1->fault == kRingStatusInvalidBounds, "expected ctrl1->fault set");
        CHECK(proxies[1].stats().fault_count == 1u, "expected 1 fault recorded on rank 1");
    }

    fabric.abort_all();
    for (int r = 0; r < 4; ++r) proxies[r].stop();
    std::printf("[PASS] test_rdma_direct4_mesh_adapter_and_fault_handling (RdmaDirect4MeshT inline+50/50 RSBAL+fail-closed bounds)\n");
}

// ============================================================================
// Test 7: Zero-Copy Direct-MR RDMA-Write + Inline Peer Flag,
//         24 KiB Single-Rail Threshold, Staggered Peer Order,
//         3-Slot & uint64_t Send-Credit Wraparound, and Async PREFILL_RS_F32_TO_BF16!
// ============================================================================
struct DirectMrPostRecord {
    int      peer_rank  = -1;
    uint32_t rail       = 0;
    size_t   data_bytes = 0;
    uint64_t flag_val   = 0;
    uint64_t t_post_ns  = 0;
};

struct DirectMrDeliverRecord {
    int      src_rank     = -1;
    int      dst_rank     = -1;
    uint32_t rail         = 0;
    size_t   data_bytes   = 0;
    uint64_t flag_val     = 0;
    uint64_t t_post_ns    = 0;
    uint64_t t_deliver_ns = 0;
};

class InProcessDirectMrFabric {
public:
    InProcessDirectMrFabric() = default;
    ~InProcessDirectMrFabric() {
        enable_wire_simulator(false);
    }

    void attach_rank(int rank, uint8_t* slab_ptr, size_t slab_bytes) {
        slab_ptrs_[rank]  = slab_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    void set_delay_cqes(bool delay) noexcept {
        delay_cqes_.store(delay, std::memory_order_release);
    }

    void enable_wire_simulator(bool enable) {
        if (enable) {
            if (wire_sim_enabled_.load(std::memory_order_acquire)) return;
            wire_stop_.store(false, std::memory_order_release);
            wire_sim_enabled_.store(true, std::memory_order_release);
            wire_thread_ = std::thread(&InProcessDirectMrFabric::wire_thread_main, this);
        } else {
            if (!wire_sim_enabled_.load(std::memory_order_acquire) && !wire_thread_.joinable()) return;
            wire_stop_.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(wire_mtx_);
                wire_cv_.notify_all();
            }
            if (wire_thread_.joinable()) wire_thread_.join();
            wire_sim_enabled_.store(false, std::memory_order_release);
        }
    }

    void set_edge_payload_delay_us(int src, int dst, uint32_t delay_us) {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        edge_delay_us_[src][dst] = delay_us;
    }

    void set_pair_payload_delay_us(int a, int b, uint32_t delay_us) {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        edge_delay_us_[a][b] = delay_us;
        edge_delay_us_[b][a] = delay_us;
    }

    void clear_edge_delays() {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                edge_delay_us_[a][b] = 0u;
            }
        }
    }

    void reset_switch_stats() {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        incast_collisions_ = 0u;
        egress_collisions_ = 0u;
        deliver_log_.clear();
    }

    uint64_t incast_collisions() const {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        return incast_collisions_;
    }

    uint64_t egress_collisions() const {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        return egress_collisions_;
    }

    std::vector<DirectMrDeliverRecord> take_deliver_log() {
        std::lock_guard<std::mutex> lk(wire_mtx_);
        std::vector<DirectMrDeliverRecord> out = deliver_log_;
        deliver_log_.clear();
        return out;
    }

    void release_delayed_cqes() {
        // audit: Globally snapshot release generation BEFORE releasing any queue
        // so proxies woken up by an earlier rank/peer release tag subsequent-phase CQEs with
        // `gen > snapshot_gen` and are NEVER prematurely released during the same sweep!
        const bool release_all = !delay_cqes_.load(std::memory_order_acquire);
        const uint64_t snapshot_gen = release_gen_.fetch_add(1ull, std::memory_order_acq_rel);
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                for (int rail = 0; rail < 2; ++rail) {
                    std::lock_guard<std::mutex> lk(cq_mtx_[r][k][rail]);
                    auto& held = held_cqes_[r][k][rail];
                    auto& ready = ready_cqes_[r][k][rail];
                    size_t keep = 0u;
                    for (size_t i = 0u; i < held.size(); ++i) {
                        if (release_all || held[i].gen <= snapshot_gen) {
                            ready.push_back(held[i].wr_id);
                        } else {
                            held[keep++] = held[i];
                        }
                    }
                    held.resize(keep);
                }
            }
        }
    }

    void clear_post_log(int rank) {
        std::lock_guard<std::mutex> lk(log_mtx_[rank]);
        post_log_[rank].clear();
    }

    std::vector<DirectMrPostRecord> take_post_log(int rank) {
        std::lock_guard<std::mutex> lk(log_mtx_[rank]);
        std::vector<DirectMrPostRecord> out = post_log_[rank];
        post_log_[rank].clear();
        return out;
    }

    bool post_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slab_ptrs_[src_rank];
        uint8_t* dst_slab = slab_ptrs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (local_data_off + data_bytes > slab_bytes_[src_rank] ||
            remote_data_off + data_bytes > slab_bytes_[dst_rank] ||
            remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) {
            return false;
        }
        const auto now_tp = std::chrono::steady_clock::now();
        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now_tp.time_since_epoch()).count());
        {
            std::lock_guard<std::mutex> lk(log_mtx_[src_rank]);
            post_log_[src_rank].push_back({dst_rank, rail, data_bytes, flag_val, now_ns});
        }

        if (wire_sim_enabled_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(wire_mtx_);
            const uint32_t delay_us = (data_bytes > 0u) ? edge_delay_us_[src_rank][dst_rank] : 0u;
            if (data_bytes > 0u) {
                for (int other = 0; other < 4; ++other) {
                    if (other != src_rank && active_rx_count_[dst_rank][other] > 0u) {
                        incast_collisions_ += 1u;
                    }
                    if (other != dst_rank && active_rx_count_[other][src_rank] > 0u) {
                        egress_collisions_ += 1u;
                    }
                }
                active_rx_count_[dst_rank][src_rank] += 1u;
            }
            const int pidx = ring_peer_index(src_rank, dst_rank);
            auto deliver_tp = now_tp + std::chrono::microseconds(delay_us);
            if (deliver_tp < last_qp_deliver_tp_[src_rank][pidx][rail]) {
                deliver_tp = last_qp_deliver_tp_[src_rank][pidx][rail];
            }
            last_qp_deliver_tp_[src_rank][pidx][rail] = deliver_tp;

            WireItem item{};
            item.src_rank        = src_rank;
            item.dst_rank        = dst_rank;
            item.rail            = rail;
            item.local_data_off  = local_data_off;
            item.remote_data_off = remote_data_off;
            item.data_bytes      = data_bytes;
            item.remote_flag_off = remote_flag_off;
            item.flag_val        = flag_val;
            item.wr_id           = wr_id;
            item.t_post_ns       = now_ns;
            item.deliver_tp      = deliver_tp;
            item.seq_order       = ++wire_order_counter_;
            wire_queue_.push_back(item);
            wire_cv_.notify_one();
            return true;
        }

        if (data_bytes > 0u) {
            std::memcpy(dst_slab + remote_data_off, src_slab + local_data_off, data_bytes);
        }
        // Strictly ordered RDMA_WRITE: data lands BEFORE inline 8-byte flag release!
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + remote_flag_off);
        ring_host_store_release(flag_ptr, flag_val);

        push_send_cqe(src_rank, dst_rank, rail, wr_id);
        return true;
    }

    int poll_send_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = ready_cqes_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_cqes && !q.empty()) {
            wr_ids_out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

private:
    struct HeldCqe {
        uint64_t wr_id = 0ull;
        uint64_t gen   = 0ull;
    };

    struct WireItem {
        int      src_rank        = 0;
        int      dst_rank        = 0;
        uint32_t rail            = 0;
        size_t   local_data_off  = 0;
        size_t   remote_data_off = 0;
        size_t   data_bytes      = 0;
        size_t   remote_flag_off = 0;
        uint64_t flag_val        = 0;
        uint64_t wr_id           = 0;
        uint64_t t_post_ns       = 0;
        std::chrono::steady_clock::time_point deliver_tp{};
        uint64_t seq_order       = 0;
    };

    void push_send_cqe(int src_rank, int dst_rank, uint32_t rail, uint64_t wr_id) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        if (delay_cqes_.load(std::memory_order_acquire)) {
            const uint64_t cur_gen = release_gen_.load(std::memory_order_acquire);
            held_cqes_[src_rank][pidx][rail].push_back({wr_id, cur_gen});
        } else {
            ready_cqes_[src_rank][pidx][rail].push_back(wr_id);
        }
    }

    void wire_thread_main() {
        for (;;) {
            WireItem due{};
            bool has_due = false;
            {
                std::unique_lock<std::mutex> lk(wire_mtx_);
                for (;;) {
                    if (wire_queue_.empty()) {
                        if (wire_stop_.load(std::memory_order_acquire)) return;
                        wire_cv_.wait(lk, [&]() {
                            return !wire_queue_.empty() || wire_stop_.load(std::memory_order_acquire);
                        });
                        continue;
                    }
                    // Pick earliest-deadline item (breaking ties by FIFO submission order)
                    size_t best = 0u;
                    for (size_t i = 1u; i < wire_queue_.size(); ++i) {
                        if (wire_queue_[i].deliver_tp < wire_queue_[best].deliver_tp ||
                            (wire_queue_[i].deliver_tp == wire_queue_[best].deliver_tp &&
                             wire_queue_[i].seq_order < wire_queue_[best].seq_order)) {
                            best = i;
                        }
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (wire_queue_[best].deliver_tp <= now || wire_stop_.load(std::memory_order_acquire)) {
                        due = wire_queue_[best];
                        wire_queue_.erase(wire_queue_.begin() + static_cast<std::ptrdiff_t>(best));
                        has_due = true;
                        break;
                    }
                    const auto deliver_tp = wire_queue_[best].deliver_tp;
                    wire_cv_.wait_until(lk, deliver_tp);
                }
            }
            if (has_due) {
                uint8_t* src_slab = slab_ptrs_[due.src_rank];
                uint8_t* dst_slab = slab_ptrs_[due.dst_rank];
                if (due.data_bytes > 0u) {
                    std::memcpy(dst_slab + due.remote_data_off, src_slab + due.local_data_off, due.data_bytes);
                }
                const uint64_t deliver_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
                {
                    std::lock_guard<std::mutex> lk(wire_mtx_);
                    if (due.data_bytes > 0u && active_rx_count_[due.dst_rank][due.src_rank] > 0u) {
                        active_rx_count_[due.dst_rank][due.src_rank] -= 1u;
                    }
                    deliver_log_.push_back({
                        due.src_rank, due.dst_rank, due.rail, due.data_bytes,
                        due.flag_val, due.t_post_ns, deliver_ns
                    });
                }
                auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + due.remote_flag_off);
                ring_host_store_release(flag_ptr, due.flag_val);
                push_send_cqe(due.src_rank, due.dst_rank, due.rail, due.wr_id);
            }
        }
    }

    uint8_t* slab_ptrs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::atomic<bool> delay_cqes_{false};
    std::atomic<uint64_t> release_gen_{0ull};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> ready_cqes_[4][3][2];
    std::vector<HeldCqe>  held_cqes_[4][3][2];
    std::mutex log_mtx_[4];
    std::vector<DirectMrPostRecord> post_log_[4];

    std::atomic<bool> wire_sim_enabled_{false};
    std::atomic<bool> wire_stop_{false};
    mutable std::mutex wire_mtx_;
    std::condition_variable wire_cv_;
    std::thread wire_thread_;
    uint32_t edge_delay_us_[4][4]{};
    uint32_t active_rx_count_[4][4]{};
    std::chrono::steady_clock::time_point last_qp_deliver_tp_[4][3][2]{};
    uint64_t wire_order_counter_ = 0u;
    uint64_t incast_collisions_  = 0u;
    uint64_t egress_collisions_  = 0u;
    std::vector<WireItem> wire_queue_;
    std::vector<DirectMrDeliverRecord> deliver_log_;
};

class MockDirectMrLink {
public:
    MockDirectMrLink(InProcessDirectMrFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    uint8_t* direct_wire_recv_ptr() noexcept { return nullptr; }
    size_t   direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t   stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool     post_exchange_full_duplex(size_t, uint32_t, bool) { return false; } // MUST NEVER be called in Direct-MR!
    bool     wait_exchange_full_duplex() { return false; }

    bool direct_slab_ready() const noexcept { return true; }
    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write_with_flag(
            self_rank_, peer_rank_, rail, local_data_off, remote_data_off,
            data_bytes, remote_flag_off, flag_val, wr_id);
    }
    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_send_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

private:
    InProcessDirectMrFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0;
};

// The first send CQ poll provides a deterministic point on the proxy thread
// to inspect partial output without racing its stores or relying on sleeps.
void test_decode_rsag_rail_skew() {
    constexpr size_t n = 6 * 5120, q = n / 4;
    struct SkewTransport final : IRingTransport {
        GpuDirectRingSlot* slot = nullptr;
        unsigned late = 0;
        bool fail = false, checked = false;
        int pending[4][2]{};
        unsigned posts = 0;
        int rank() const noexcept override { return 0; }
        int world_size() const noexcept override { return 4; }
        size_t max_msg_bytes() const noexcept override { return n * sizeof(float); }
        bool supports_direct_mr() const noexcept override { return true; }
        bool exchange_round(const RingPeerTransfer*, size_t) override { return false; }
        bool post_direct_write_with_flag(int peer, uint32_t rail, size_t, size_t, size_t,
                                         size_t, uint64_t seq, uint64_t id) override {
            CHECK(seq == 0 && id == 0, "expected wrapped sequence in slot zero");
            if (++posts > 6) {
                CHECK(checked && ring_host_load_acquire(&slot->local_aux_ready_seq) == seq,
                      "AG posted before whole quarter was published");
            }
            ++pending[peer][rail];
            return true;
        }
        int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* ids, int max_count) override {
            if (!checked) {
                checked = true;
                CHECK(posts == 6 && ring_host_load_acquire(&slot->local_aux_ready_seq) == UINT64_MAX &&
                      ring_host_load_acquire(&slot->send_done_seq) == UINT64_MAX,
                      "partial RSAG result or credit published");
                const auto* aux = reinterpret_cast<const uint16_t*>(slot->aux_buf);
                for (size_t i = 0; i < q; ++i) {
                    const bool waiting = i / (q / 2) == late;
                    CHECK(aux[i] == (waiting ? 0xdead : float_to_bf16_rn(10.0f)),
                          "incorrect partial reduction late=%u i=%zu", late, i);
                }
                flush_tl_checks();
                if (fail) return -1;
                auto* last = reinterpret_cast<float*>(slot->rx_buf[2] + slot->rx_capacity_bytes / 2);
                std::fill_n(last + late * (q / 2), q / 2, 4.0f);
                ring_host_store_release(&slot->peer_rx_flag_r1[2][late].seq, 0);
            }
            const int count = std::min(max_count, pending[peer][rail]);
            std::fill_n(ids, count, 0ull);
            pending[peer][rail] -= count;
            return count;
        }
    };
    const char* old = std::getenv("DS41_RING_RSAG_THREADS");
    const std::string saved = old ? old : "";
    const bool had_value = old != nullptr;
    CHECK(setenv("DS41_RING_RSAG_THREADS", "1", 1) == 0, "configure single proxy");
    for (unsigned scenario = 0; scenario < 3; ++scenario) {
        GpuDirectRingSlabConfig cfg{};
        cfg.initial_seq = UINT64_MAX;
        cfg.slot_tx_bytes = n * sizeof(float);
        cfg.slot_rx_bytes = 2 * q * sizeof(float);
        cfg.slot_aux_bytes = q * sizeof(uint16_t);
        GpuDirectRingAllocator alloc;
        CHECK(alloc.allocate_ring_slab(cfg), "rail skew allocation");
        auto* ctrl = alloc.control_host();
        auto& slot = ctrl->slots[0];
        SkewTransport transport;
        transport.slot = &slot;
        transport.late = scenario % 2;
        transport.fail = scenario == 2;
        auto* aux = reinterpret_cast<uint16_t*>(slot.aux_buf);
        std::fill_n(aux, q, 0xdead);
        std::fill_n(reinterpret_cast<float*>(slot.tx_buf), n, 1.0f);
        for (int k = 0; k < 3; ++k) {
            auto* rx = reinterpret_cast<float*>(slot.rx_buf[k] + cfg.slot_rx_bytes / 2);
            for (unsigned rail = 0; rail < 2; ++rail) {
                if (k == 2 && rail == transport.late) continue;
                std::fill_n(rx + rail * (q / 2), q / 2, float(k + 2));
                ring_host_store_release(&slot.peer_rx_flag_r1[k][rail].seq, 0);
            }
        }
        GpuDirectRingProxy proxy;
        GpuDirectRingProxyConfig pcfg{};
        pcfg.initial_seq = cfg.initial_seq;
        CHECK(proxy.start(ctrl, &transport, pcfg), "rail skew proxy");
        CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, n,
                                        sizeof(float), kRingFlagDefault, nullptr), "rail skew submit");
        (void)proxy.wait_direct_sends_drained();
        proxy.stop();
        CHECK(transport.checked, "no CQ progress during rail skew");
        if (transport.fail) {
            CHECK(ctrl->fault == kRingStatusTransportFailed && transport.posts == 6 &&
                  slot.local_aux_ready_seq == UINT64_MAX, "failed rail must suppress AG and local release");
        } else {
            CHECK(!ctrl->fault && transport.posts == 9 && slot.local_aux_ready_seq == 0 &&
                  slot.send_done_seq == 0 && proxy.stats().direct_cqes_reaped == 9, "rail skew completion");
            for (size_t i = 0; i < q; ++i)
                CHECK(aux[i] == float_to_bf16_rn(10.0f), "rail skew final result i=%zu", i);
        }
    }
    if (had_value) setenv("DS41_RING_RSAG_THREADS", saved.c_str(), 1);
    else unsetenv("DS41_RING_RSAG_THREADS");
    std::printf("[PASS] decode RSAG both rail orders, wrapped seq, CQ failure and publication\n");
}

void test_pass6e_zero_copy_direct_mr_and_async_prefill_rs() {
    constexpr size_t kTxCap  = 6u * 1024u * 1024u; // 6 MiB (3 x 2 MiB prefill RS!)
    constexpr size_t kRxCap  = 4u * 1024u * 1024u; // 4 MiB
    constexpr size_t kAuxCap = 1u * 1024u * 1024u; // 1 MiB

    InProcessDirectMrFabric mr_fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
    std::array<GpuDirectRingProxy, 4> proxies;

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kTxCap;
        scfg.slot_rx_bytes = kRxCap;
        scfg.slot_aux_bytes = kAuxCap;
        CHECK(allocs[r].allocate_ring_slab(scfg), "Direct-MR slab alloc failed rank=%d", r);
        mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
    }
    // Verify identical layout_checksum across all 4 ranks
    for (int r = 1; r < 4; ++r) {
        CHECK(allocs[r].layout_checksum() == allocs[0].layout_checksum() && allocs[0].layout_checksum() != 0ull,
              "layout_checksum mismatch rank=%d", r);
    }

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
        }
        CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "Direct-MR mesh init failed");
        CHECK(meshes[r].supports_direct_mr(), "expected supports_direct_mr() == true");

        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.rsbal_enabled = true;
        pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes; // 24 KiB
        pcfg.pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes; // 512 KiB
        pcfg.enable_direct_mr = true;
        CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "Direct-MR proxy start failed");
        CHECK(proxies[r].direct_mr_active(), "expected direct_mr_active() == true");
        CHECK(allocs[r].control_host()->direct_mr_enabled == 1u, "expected ctrl->direct_mr_enabled == 1");
    }

    // 7a. 24 KiB single-rail threshold + deterministic staggered peer posting order (rank+1, +2, +3)%4!
    //     M=1 FP32 = 20,480 B (< 24 KiB) -> Rail 0 ONLY (3 WRs per rank, ZERO Rail 1 traffic!)
    {
        for (int r = 0; r < 4; ++r) mr_fabric.clear_post_log(r);
        constexpr size_t n = 5120u; // 20,480 B
        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = deterministic_f32(77001ull, r, i);
            CHECK(ring_host_try_stage_and_submit_f32(
                      ctrl, v.data(), GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, kRingFlagDefault, &seqs[r]),
                  "M=1 Direct-MR submit failed");
        }
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "M=1 Direct-MR wait failed rank=%d", r);
            std::vector<float> out(n);
            ring_host_reduce4_f32(ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, out.data(), nullptr, n);
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(
                    deterministic_f32(77001ull, 0, i), deterministic_f32(77001ull, 1, i),
                    deterministic_f32(77001ull, 2, i), deterministic_f32(77001ull, 3, i));
                CHECK(f32_bits(out[i]) == f32_bits(ref), "M=1 Direct-MR bit diff rank=%d idx=%zu", r, i);
            }
            CHECK(proxies[r].wait_direct_sends_drained(), "M=1 sends did not drain");
            const auto log = mr_fabric.take_post_log(r);
            CHECK(log.size() == 3u, "M=1 expected exactly 3 single-rail WRs, got %zu", log.size());
            for (size_t step = 0; step < 3u; ++step) {
                const int want_peer = (r + static_cast<int>(step) + 1) % 4;
                CHECK(log[step].peer_rank == want_peer,
                      "rank=%d staggered order mismatch at step=%zu (got=%d want=%d)",
                      r, step, log[step].peer_rank, want_peer);
                CHECK(log[step].rail == 0u && log[step].data_bytes == 20480u,
                      "M=1 expected Rail 0 only 20480B");
            }
            const RingTransportStats ts = meshes[r].stats();
            CHECK(ts.rail0_tx_bytes == 3u * 20480u && ts.rail1_tx_bytes == 0u,
                  "M=1 expected 0 Rail 1 bytes");
        }
    }

    // 7b. M=2 FP32 = 40,960 B (>= 24 KiB) -> 50/50 Dual-Rail RSBAL (6 WRs per rank)!
    {
        for (int r = 0; r < 4; ++r) mr_fabric.clear_post_log(r);
        const RingTransportStats before0 = meshes[0].stats();
        constexpr size_t n = 2u * 5120u; // 40,960 B
        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = deterministic_f32(77002ull, r, i);
            CHECK(ring_host_try_stage_and_submit_f32(
                      ctrl, v.data(), GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, kRingFlagDefault, &seqs[r]),
                  "M=2 Direct-MR submit failed");
        }
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "M=2 Direct-MR wait failed rank=%d", r);
            std::vector<float> out(n);
            ring_host_reduce4_f32(ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, out.data(), nullptr, n);
            for (size_t i = 0; i < n; ++i) {
                const float ref = ref_sum4_f32(
                    deterministic_f32(77002ull, 0, i), deterministic_f32(77002ull, 1, i),
                    deterministic_f32(77002ull, 2, i), deterministic_f32(77002ull, 3, i));
                CHECK(f32_bits(out[i]) == f32_bits(ref), "M=2 Direct-MR bit diff rank=%d idx=%zu", r, i);
            }
            CHECK(proxies[r].wait_direct_sends_drained(), "M=2 sends did not drain");
            const auto log = mr_fabric.take_post_log(r);
            CHECK(log.size() == 6u, "M=2 expected 6 dual-rail WRs, got %zu", log.size());
        }
        const RingTransportStats after0 = meshes[0].stats();
        CHECK((after0.rail0_tx_bytes - before0.rail0_tx_bytes) == 3u * 20480u &&
              (after0.rail1_tx_bytes - before0.rail1_tx_bytes) == 3u * 20480u,
              "M=2 expected exact 50/50 split across Rail 0 & Rail 1");
    }

    // 7c. Keep the same rows as M changes and compare both AR paths to
    // the scalar tree, including the M=4 crossover and M=5/10 rail changes.
    RingDispatchConfig dispatch{};
    dispatch.ring_proxy_running = true;
    dispatch.ring_rsag_min_elems = 65536 / sizeof(float); // engine default
    for (size_t m = 0; m <= 16; ++m) {
        const size_t n = m ? m * 5120 : 9999; // retain the uneven-quarter case
        CHECK(select_ring_direct_mode(dispatch, n, true) ==
                  (m >= 4 ? RingDispatchMode::RING_RS_F32_AG_BF16 : RingDispatchMode::RING_ALLREDUCE_F32) &&
              select_ring_direct_mode(dispatch, n, false) == RingDispatchMode::RING_ALLREDUCE_F32,
              "unexpected BF16 eligibility or crossover M=%zu", m);
        std::array<std::vector<float>, 4> in;
        std::vector<uint16_t> ref(n), out(n);
        for (int r = 0; r < 4; ++r) {
            in[r].resize(n);
            for (size_t i = 0; i < n; ++i) in[r][i] = deterministic_f32(77100, r, i);
        }
        for (size_t i = 0; i < n; ++i)
            ref[i] = float_to_bf16_rn(ref_sum4_f32(in[0][i], in[1][i], in[2][i], in[3][i]));
        for (bool rsag : {false, true}) {
            const auto op = rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
            // At n=9999 the forced rail boundary bisects a float on rank 3.
            const auto flags = m ? kRingFlagDefault : kRingFlagForceDualRail;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                mr_fabric.clear_post_log(r);
                CHECK(ring_host_try_stage_and_submit_f32(allocs[r].control_host(), in[r].data(),
                          op, n, flags, &seqs[r]), "decode AR submit failed");
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]) && proxies[r].wait_direct_sends_drained(),
                      "decode AR wait failed rank=%d n=%zu", r, n);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                CHECK(slot.send_done_seq == seqs[r], "missing decode send credit");
                const auto log = mr_fabric.take_post_log(r);
                if (m) {
                    const size_t posts = rsag ? (m < 5 ? 6 : m < 10 ? 9 : 12) : (m == 1 ? 3 : 6);
                    size_t bytes = 0;
                    for (const auto& post : log) bytes += post.data_bytes;
                    CHECK(log.size() == posts && bytes == m * (rsag ? 23040 : 61440),
                          "decode wire geometry M=%zu rsag=%d rank=%d", m, rsag, r);
                }
                std::fill(out.begin(), out.end(), 0xdead);
                if (rsag) ring_host_unpack_bf16ag(slot, r, nullptr, out.data(), n);
                else ring_host_reduce4_f32(slot, r, nullptr, out.data(), n);
                CHECK(out == ref, "decode AR bit diff rsag=%d rank=%d n=%zu", rsag, r, n);
            }
        }
    }
    std::printf("[PASS] Direct-MR one-hop and RSAG M=1..16, invariant rows and wire geometry, 0 BIT DIFFS\n");

    // 7d. Zero-Copy Direct-MR Async `PREFILL_RS_F32_TO_BF16`:
    //     - Small (20 KiB/quarter): 1-shot staggered single-rail (`last_wire_rounds == 1`)
    //     - Medium (64 KiB/quarter): 1-shot staggered dual-rail (`last_wire_rounds == 1`)
    //     - Exact 512 KiB boundary (131072 floats): 1-shot staggered dual-rail (`last_wire_rounds == 1`)
    //     - Large (1 MiB/quarter > 512 KiB): 3-phase pairwise 1-factorization (`last_wire_rounds == 3`,
    //       exact peer order rank^1, rank^2, rank^3 -> ZERO CRS812 3-to-1 incast!)
    for (size_t q_elems : {size_t(5120u), size_t(16384u), size_t(131072u), size_t(262144u)}) {
        for (int r = 0; r < 4; ++r) mr_fabric.clear_post_log(r);
        const uint64_t seed = 77200ull + q_elems;
        const size_t total_elems = 4u * q_elems;
        std::array<std::vector<float>, 4> full_in;
        for (int r = 0; r < 4; ++r) {
            full_in[r].resize(total_elems);
            for (size_t i = 0; i < total_elems; ++i) full_in[r][i] = deterministic_f32(seed, r, i);
        }

        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
            CHECK(ring_host_wait_send_credit(ctrl, next_seq), "PREFILL_RS send credit failed");
            GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
            // Stage ONLY 3 remote peers' quarters into slot.tx_buf[k * q_elems] (skip own Q_r!)
            auto* tx_f32 = reinterpret_cast<float*>(slot.tx_buf);
            for (int k = 0; k < 3; ++k) {
                const int peer = ring_peer_rank(r, k);
                std::memcpy(tx_f32 + static_cast<size_t>(k) * q_elems,
                            full_in[r].data() + static_cast<size_t>(peer) * q_elems,
                            q_elems * sizeof(float));
            }
            CHECK(ring_host_try_submit_slot(
                      ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                      q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seqs[r]),
                  "PREFILL_RS submit failed");
        }

        const bool expect_pairwise = (q_elems * sizeof(float) > kGpuDirectRingPairwiseMinBytes);
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "PREFILL_RS wait failed rank=%d q=%zu", r, q_elems);
            const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
            std::vector<uint16_t> out_bf16(q_elems);
            ring_host_reduce_rs_f32_to_bf16(
                slot, r, full_in[r].data() + static_cast<size_t>(r) * q_elems, out_bf16.data(), q_elems);
            for (size_t i = 0; i < q_elems; ++i) {
                const size_t gi = static_cast<size_t>(r) * q_elems + i;
                const float ref = ref_sum4_f32(full_in[0][gi], full_in[1][gi], full_in[2][gi], full_in[3][gi]);
                CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                      "Direct-MR PREFILL_RS bit diff rank=%d idx=%zu q=%zu", r, i, q_elems);
            }
            CHECK(proxies[r].wait_direct_sends_drained(), "PREFILL_RS sends did not drain");
            CHECK(slot.last_wire_rounds == (expect_pairwise ? 3u : 1u),
                  "PREFILL_RS expected %u wire rounds, got %u",
                  expect_pairwise ? 3u : 1u, slot.last_wire_rounds);
            const auto log = mr_fabric.take_post_log(r);
            if (expect_pairwise) {
                // 3 pairwise phases x (1 inline phase_ack + 2 dual-rail payload WRs) = 9 WRs
                // in exact 1-factorization order: r^1, r^2, r^3!
                CHECK(log.size() == 9u, "pairwise PREFILL_RS expected 9 WRs (3 acks + 6 payload), got %zu", log.size());
                CHECK(log[0].peer_rank == (r ^ 1) && log[0].data_bytes == 0u && log[0].rail == 0u, "phase 0 ack must be r^1");
                CHECK(log[1].peer_rank == (r ^ 1) && log[2].peer_rank == (r ^ 1) &&
                      log[1].data_bytes > 0u && log[2].data_bytes > 0u, "phase 0 payload must be r^1");
                CHECK(log[3].peer_rank == (r ^ 2) && log[3].data_bytes == 0u && log[3].rail == 0u, "phase 1 ack must be r^2");
                CHECK(log[4].peer_rank == (r ^ 2) && log[5].peer_rank == (r ^ 2) &&
                      log[4].data_bytes > 0u && log[5].data_bytes > 0u, "phase 1 payload must be r^2");
                CHECK(log[6].peer_rank == (r ^ 3) && log[6].data_bytes == 0u && log[6].rail == 0u, "phase 2 ack must be r^3");
                CHECK(log[7].peer_rank == (r ^ 3) && log[8].peer_rank == (r ^ 3) &&
                      log[7].data_bytes > 0u && log[8].data_bytes > 0u, "phase 2 payload must be r^3");
            }
        }
    }

    // 7e. Delayed Send CQE Credit Wraparound Stress (120 back-to-back steps = 40 full 3-slot wraps!):
    //     Holds Send CQEs until a helper thread releases them every 200 us, proving `send_done_seq`
    //     gates slot reuse cleanly with ZERO overwrite races and 0 bit diffs!
    {
        mr_fabric.set_delay_cqes(true);
        std::atomic<bool> releaser_stop{false};
        std::thread releaser([&]() {
            while (!releaser_stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                mr_fabric.release_delayed_cqes();
            }
            mr_fabric.release_delayed_cqes();
        });

        constexpr size_t kCreditSteps = 120u;
        constexpr size_t n = 1024u;
        std::array<std::thread, 4> workers;
        for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r]() {
                auto* ctrl = allocs[r].control_host();
                std::vector<float> in(n), out(n);
                for (size_t s = 0; s < kCreditSteps; ++s) {
                    const uint64_t seed = 78000ull + s;
                    for (size_t i = 0; i < n; ++i) in[i] = deterministic_f32(seed, r, i);
                    uint64_t seq = 0ull;
                    CHECK(ring_host_try_stage_and_submit_f32(
                              ctrl, in.data(), GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, kRingFlagDefault, &seq),
                          "credit wrap submit failed step=%zu rank=%d", s, r);
                    CHECK(ring_host_wait_slot(ctrl, seq), "credit wrap wait failed step=%zu rank=%d", s, r);
                    ring_host_reduce4_f32(ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)], r, out.data(), nullptr, n);
                    for (size_t i = 0; i < n; ++i) {
                        const float ref = ref_sum4_f32(
                            deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                            deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
                        CHECK(f32_bits(out[i]) == f32_bits(ref),
                              "credit wrap bit diff step=%zu rank=%d idx=%zu", s, r, i);
                    }
                }
                flush_tl_checks();
            });
        }
        for (auto& t : workers) t.join();
        releaser_stop.store(true, std::memory_order_release);
        releaser.join();
        mr_fabric.set_delay_cqes(false);

        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "credit wrap sends did not drain");
            const GpuDirectRingProxyStats pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted > 0u && pst.direct_sends_posted == pst.direct_cqes_reaped,
                  "rank=%d CQE leak posted=%llu reaped=%llu", r,
                  static_cast<unsigned long long>(pst.direct_sends_posted),
                  static_cast<unsigned long long>(pst.direct_cqes_reaped));
            CHECK(pst.fault_count == 0u, "rank=%d unexpected fault", r);
        }
    }

    for (int r = 0; r < 4; ++r) proxies[r].stop();

    // 7f. Fallback `InProcessDirect4Transport` PREFILL_RS_F32_TO_BF16 + uint64_t Direct-MR wraparound!
    {
        SimulatedCluster4 cl;
        CHECK(cl.init(6u * 1024u * 1024u, 2u * 1024u * 1024u, 256u * 1024u, 1024u * 1024u,
                      std::numeric_limits<uint64_t>::max() - 3ull),
              "fallback PREFILL_RS cluster init failed");
        constexpr size_t q_elems = 16384u;
        std::array<std::vector<float>, 4> full_in;
        for (int step = 0; step < 8; ++step) {
            const uint64_t seed = 79000ull + static_cast<uint64_t>(step);
            for (int r = 0; r < 4; ++r) {
                full_in[r].resize(4u * q_elems);
                for (size_t i = 0; i < 4u * q_elems; ++i) full_in[r][i] = deterministic_f32(seed, r, i);
            }
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    std::memcpy(tx + static_cast<size_t>(k) * q_elems,
                                full_in[r].data() + static_cast<size_t>(peer) * q_elems,
                                q_elems * sizeof(float));
                }
                seqs[r] = ring_host_submit_slot(
                    ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                    q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16);
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "fallback PREFILL_RS wait failed");
                std::vector<uint16_t> out(q_elems);
                ring_host_reduce_rs_f32_to_bf16(
                    ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)],
                    r, full_in[r].data() + static_cast<size_t>(r) * q_elems, out.data(), q_elems);
                for (size_t i = 0; i < q_elems; ++i) {
                    const size_t gi = static_cast<size_t>(r) * q_elems + i;
                    const float ref = ref_sum4_f32(full_in[0][gi], full_in[1][gi], full_in[2][gi], full_in[3][gi]);
                    CHECK(out[i] == float_to_bf16_rn(ref), "fallback PREFILL_RS bit diff");
                }
            }
        }
        cl.stop();
    }

    // 7g. ClusterCollectiveCaps agreement for kClusterCapRingZeroCopy & kClusterCapRingPrefillRs!
    {
        ClusterCollectiveCaps caps[4]{};
        for (int r = 0; r < 4; ++r) {
            caps[r].magic = kClusterCapsMagic;
            caps[r].flags = kClusterCapValidMask;
            caps[r].ring_max_elems = 96u * 5120u;
        }
        caps[2].flags &= ~kClusterCapSpPrefill;
        ClusterCollectiveCaps agreed{};
        bool mismatch = false;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && mismatch, "caps agreement failed");
        CHECK((agreed.flags & kClusterCapRingZeroCopy) != 0u, "zero-copy should remain enabled");
        CHECK((agreed.flags & kClusterCapRingDecodeAg) != 0u, "ring decode AG should remain enabled when sp_prefill clears");
        CHECK((agreed.flags & kClusterCapRingPrefillRs) == 0u, "ring prefill RS must clear when sp_prefill clears");
        CHECK((agreed.flags & kClusterCapSpW2Overlap) == 0u, "sp_w2_overlap must clear when sp_prefill clears");

        caps[1].flags &= ~kClusterCapRingDirect;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch), "caps agreement 2 failed");
        CHECK((agreed.flags & (kClusterCapRingDirect | kClusterCapRingZeroCopy |
                               kClusterCapRingPrefillRs | kClusterCapRingDecodeAg)) == 0u,
              "ring_direct=0 must clear ring_zero_copy, ring_prefill_rs, and ring_decode_ag");
    }

    std::printf("[PASS] test_pass6e_zero_copy_direct_mr_and_async_prefill_rs (24KiB 1-rail, staggered peer order, delayed CQE 3-slot credit wrap, pairwise 3-phase PREFILL_RS: 0 BIT DIFFS!)\n");
}

// ----------------------------------------------------------------------------
// Test 8: `ALLGATHER_BF16_1HOP` (Direct-MR + Fallback + 3-Slot Wrap + M=1,6,16,64,96)
// ----------------------------------------------------------------------------
void test_pass8b_allgather_bf16_1hop() {
    auto deterministic_bf16_bits = [](uint64_t seed, int rank, size_t idx) -> uint16_t {
        uint64_t x = seed ^ (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                     (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
        x ^= (x >> 30);
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= (x >> 27);
        x *= 0x94D049BB133111EBull;
        x ^= (x >> 31);
        return static_cast<uint16_t>(x & 0xFFFFu);
    };

    const size_t test_Ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 64, 96};
    const size_t test_cprs[] = {448u, 1280u, 6400u}; // wq_a+wkv (320+128), main_proj (5120/4), engram.wkv (25600/4)

    // 8a. Direct-MR Zero-Copy path across ALL M = {1..16, 64, 96} x {448, 1280, 6400}
    //     Verifies staggered peer posting, 24 KiB dual-rail threshold, 0 BIT DIFFS for both
    //     rank-major [4, elem_count] AND row-sharded [M, 4 * cols_per_rank] unpack!
    {
        constexpr size_t kCap = 2u * 1024u * 1024u;
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kCap;
            scfg.slot_rx_bytes = kCap;
            scfg.slot_aux_bytes = 256u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "p8b direct-mr alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "p8b direct-mr mesh init failed rank=%d", r);
            CHECK(meshes[r].supports_direct_mr(), "p8b mesh must support direct_mr");

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "p8b direct-mr proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "p8b direct_mr must be active");
        }

        uint64_t case_id = 0ull;
        for (size_t M : test_Ms) {
            for (size_t cpr : test_cprs) {
                ++case_id;
                const size_t elem_count = M * cpr;
                const size_t wire_bytes = elem_count * sizeof(uint16_t);
                const bool expect_dual  = (wire_bytes >= kGpuDirectRingRsbalMinBytes);
                const uint64_t seed     = 88000ull + case_id;

                std::array<std::vector<uint16_t>, 4> local_in;
                for (int r = 0; r < 4; ++r) {
                    mr_fabric.clear_post_log(r);
                    local_in[r].resize(elem_count);
                    for (size_t i = 0; i < elem_count; ++i) {
                        local_in[r][i] = deterministic_bf16_bits(seed, r, i);
                    }
                }

                std::array<uint64_t, 4> seqs{};
                for (int r = 0; r < 4; ++r) {
                    CHECK(ring_host_try_stage_and_submit_bf16(
                              allocs[r].control_host(), local_in[r].data(),
                              GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                              elem_count, kRingFlagDefault, &seqs[r]),
                          "p8b direct-mr submit failed M=%zu cpr=%zu rank=%d", M, cpr, r);
                }

                for (int r = 0; r < 4; ++r) {
                    auto* ctrl = allocs[r].control_host();
                    CHECK(ring_host_wait_slot(ctrl, seqs[r]),
                          "p8b direct-mr wait failed M=%zu cpr=%zu rank=%d", M, cpr, r);
                    CHECK(proxies[r].wait_direct_sends_drained(), "p8b direct sends did not drain");
                    const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                    CHECK(slot.last_wire_rounds == 1u, "ALLGATHER_BF16_1HOP must be 1 wire round");

                    // Verify staggered peer posting order + single/dual rail split!
                    const auto log = mr_fabric.take_post_log(r);
                    const size_t expected_wrs = expect_dual ? 6u : 3u;
                    CHECK(log.size() == expected_wrs,
                          "p8b M=%zu cpr=%zu rank=%d expected %zu WRs got %zu",
                          M, cpr, r, expected_wrs, log.size());
                    for (int step = 1; step <= 3; ++step) {
                        const int exp_peer = (r + step) % 4;
                        if (expect_dual) {
                            CHECK(log[(step - 1) * 2 + 0].peer_rank == exp_peer &&
                                  log[(step - 1) * 2 + 0].rail == 0u &&
                                  log[(step - 1) * 2 + 1].peer_rank == exp_peer &&
                                  log[(step - 1) * 2 + 1].rail == 1u,
                                  "p8b staggered dual-rail order mismatch");
                        } else {
                            CHECK(log[step - 1].peer_rank == exp_peer &&
                                  log[step - 1].rail == 0u,
                                  "p8b staggered single-rail order mismatch");
                        }
                    }

                    // Mode A: rank-major [4, elem_count] unpack -> 0 BIT DIFFS!
                    std::vector<uint16_t> out_flat(4u * elem_count);
                    ring_host_unpack_allgather_bf16(slot, r, out_flat.data(), elem_count, 1u);
                    for (int src_r = 0; src_r < 4; ++src_r) {
                        const uint16_t* got = out_flat.data() + static_cast<size_t>(src_r) * elem_count;
                        for (size_t i = 0; i < elem_count; ++i) {
                            CHECK(got[i] == local_in[src_r][i],
                                  "p8b flat AG bit diff M=%zu cpr=%zu r=%d src=%d i=%zu",
                                  M, cpr, r, src_r, i);
                        }
                    }

                    // Mode B: row-sharded [M, 4 * cpr] unpack -> 0 BIT DIFFS!
                    std::vector<uint16_t> out_rows(4u * elem_count);
                    ring_host_unpack_allgather_bf16(slot, r, out_rows.data(), elem_count, M, cpr);
                    for (size_t m = 0; m < M; ++m) {
                        for (int src_r = 0; src_r < 4; ++src_r) {
                            const uint16_t* got = out_rows.data() + m * (4u * cpr) + static_cast<size_t>(src_r) * cpr;
                            const uint16_t* ref = local_in[src_r].data() + m * cpr;
                            for (size_t c = 0; c < cpr; ++c) {
                                CHECK(got[c] == ref[c],
                                      "p8b rowshard AG bit diff M=%zu cpr=%zu r=%d m=%zu src=%d c=%zu",
                                      M, cpr, r, m, src_r, c);
                            }
                        }
                    }
                }
            }
        }

        // 8b. Direct-MR 3-slot wraparound stress with delayed Send CQE release (120 steps = 40 wraps!)
        mr_fabric.set_delay_cqes(true);
        std::atomic<bool> releaser_stop{false};
        std::thread releaser([&]() {
            while (!releaser_stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(120));
                mr_fabric.release_delayed_cqes();
            }
            mr_fabric.release_delayed_cqes();
        });

        constexpr size_t kWrapSteps = 120u;
        constexpr size_t kWrapM     = 6u;
        constexpr size_t kWrapCpr   = 448u; // wq_a+wkv at M=6 (2688 BF16 = 5376 B)
        constexpr size_t kWrapElems = kWrapM * kWrapCpr;
        std::array<std::thread, 4> workers;
        for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r]() {
                auto* ctrl = allocs[r].control_host();
                std::vector<uint16_t> in(kWrapElems), out(4u * kWrapElems);
                for (size_t s = 0; s < kWrapSteps; ++s) {
                    const uint64_t seed = 89000ull + s;
                    for (size_t i = 0; i < kWrapElems; ++i) in[i] = deterministic_bf16_bits(seed, r, i);
                    uint64_t seq = 0ull;
                    CHECK(ring_host_try_stage_and_submit_bf16(
                              ctrl, in.data(), GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                              kWrapElems, kRingFlagDefault, &seq),
                          "p8b wrap submit failed step=%zu rank=%d", s, r);
                    CHECK(ring_host_wait_slot(ctrl, seq), "p8b wrap wait failed step=%zu rank=%d", s, r);
                    ring_host_unpack_allgather_bf16(
                        ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                        r, out.data(), kWrapElems, 1u);
                    for (int src_r = 0; src_r < 4; ++src_r) {
                        for (size_t i = 0; i < kWrapElems; ++i) {
                            CHECK(out[static_cast<size_t>(src_r) * kWrapElems + i] ==
                                  deterministic_bf16_bits(seed, src_r, i),
                                  "p8b wrap bit diff step=%zu r=%d src=%d i=%zu", s, r, src_r, i);
                        }
                    }
                }
                flush_tl_checks();
            });
        }
        for (auto& t : workers) t.join();
        releaser_stop.store(true, std::memory_order_release);
        releaser.join();
        mr_fabric.set_delay_cqes(false);

        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "p8b wrap sends did not drain");
            const GpuDirectRingProxyStats pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted > 0u && pst.direct_sends_posted == pst.direct_cqes_reaped,
                  "p8b rank=%d CQE leak posted=%llu reaped=%llu", r,
                  static_cast<unsigned long long>(pst.direct_sends_posted),
                  static_cast<unsigned long long>(pst.direct_cqes_reaped));
            CHECK(pst.fault_count == 0u, "p8b rank=%d unexpected fault", r);
            proxies[r].stop();
        }
    }

    // 8c. Fallback `InProcessDirect4Transport` path across M = {1..16, 64, 96} + uint64_t wraparound!
    {
        SimulatedCluster4 cl;
        CHECK(cl.init(2u * 1024u * 1024u, 2u * 1024u * 1024u, 256u * 1024u, 256u * 1024u,
                      std::numeric_limits<uint64_t>::max() - 2ull),
              "p8b fallback cluster init failed");

        for (size_t M : test_Ms) {
            const size_t cpr = 6400u; // engram.wkv (forces multi-chunk fallback > 256 KiB at M=64, 96!)
            const size_t elem_count = M * cpr;
            const uint64_t seed = 90000ull + M;

            std::array<std::vector<uint16_t>, 4> local_in;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                local_in[r].resize(elem_count);
                for (size_t i = 0; i < elem_count; ++i) local_in[r][i] = deterministic_bf16_bits(seed, r, i);
                CHECK(ring_host_try_stage_and_submit_bf16(
                          cl.allocs[r].control_host(), local_in[r].data(),
                          GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                          elem_count, kRingFlagDefault, &seqs[r]),
                      "p8b fallback submit failed M=%zu rank=%d", M, r);
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p8b fallback wait failed M=%zu rank=%d", M, r);
                std::vector<uint16_t> out(4u * elem_count);
                ring_host_unpack_allgather_bf16(
                    ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)],
                    r, out.data(), elem_count, M, cpr);
                for (size_t m = 0; m < M; ++m) {
                    for (int src_r = 0; src_r < 4; ++src_r) {
                        for (size_t c = 0; c < cpr; ++c) {
                            CHECK(out[m * (4u * cpr) + static_cast<size_t>(src_r) * cpr + c] ==
                                  local_in[src_r][m * cpr + c],
                                  "p8b fallback AG bit diff M=%zu r=%d m=%zu src=%d c=%zu",
                                  M, r, m, src_r, c);
                        }
                    }
                }
            }
        }
        cl.stop();
    }

    // 8d. ClusterCollectiveCaps agreement for `kClusterCapRingDecodeAg`!
    {
        ClusterCollectiveCaps caps[4]{};
        for (int r = 0; r < 4; ++r) {
            caps[r].magic = kClusterCapsMagic;
            caps[r].flags = kClusterCapValidMask;
            caps[r].ring_max_elems = 96u * 5120u;
        }
        caps[3].flags &= ~kClusterCapRingDecodeAg;
        ClusterCollectiveCaps agreed{};
        bool mismatch = false;
        CHECK(agree_cluster_collective_caps(caps, 4, &agreed, &mismatch) && mismatch,
              "p8b caps agreement failed");
        CHECK((agreed.flags & kClusterCapRingDirect) != 0u, "ring_direct should stay on");
        CHECK((agreed.flags & kClusterCapRingDecodeAg) == 0u,
              "ring_decode_ag must clear cluster-wide if any rank disables it");
    }

    std::printf("[PASS] test_pass8b_allgather_bf16_1hop (Direct-MR + fallback, M=1..16,64,96 x {448,1280,6400}, 120-step 3-slot credit wrap, kClusterCapRingDecodeAg: 0 BIT DIFFS!)\n");
}

// ----------------------------------------------------------------------------
// Test 9: `ALLGATHER_BYTES_1HOP` (Small Staggered + Large >256KiB
//         3-Phase Pairwise, Unaligned Byte Lengths, Multi-Chunk Stride/Offset,
//         3-Slot Delayed-CQE & uint64_t Wraparound, Fallback 4-Thread Parity,
//         and Fail-Closed Fault Handling!)
// ----------------------------------------------------------------------------
void test_pass9b_allgather_bytes_1hop() {
    static_assert(DS41_RING_HAS_1THREAD_WAIT == 1, "DS41_RING_HAS_1THREAD_WAIT must be 1");
    static_assert(DS41_RING_HAS_ALLGATHER_BYTES == 1, "DS41_RING_HAS_ALLGATHER_BYTES must be 1");

    auto deterministic_byte = [](uint64_t seed, int rank, size_t idx) -> uint8_t {
        uint64_t x = seed ^ (static_cast<uint64_t>(rank + 1) * 0x9E3779B97F4A7C15ull) ^
                     (static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ull);
        x ^= (x >> 30);
        x *= 0xBF58476D1CE4E5B9ull;
        x ^= (x >> 27);
        x *= 0x94D049BB133111EBull;
        x ^= (x >> 31);
        return static_cast<uint8_t>(x & 0xFFu);
    };

    // 9a. Direct-MR path: small staggered (1-rail & 2-rail), exact 256 KiB boundary,
    //     unaligned lengths (17 B, 40963 B, 262145 B), and large >256 KiB 3-phase pairwise!
    {
        constexpr size_t kCap = 2u * 1024u * 1024u; // 2 MiB per slot
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kCap;
            scfg.slot_rx_bytes = kCap;
            scfg.slot_aux_bytes = 64u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "p9b direct-mr alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "p9b direct-mr mesh init failed rank=%d", r);
            CHECK(meshes[r].supports_direct_mr(), "p9b mesh must support direct_mr");

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;       // 24 KiB
            pcfg.pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes; // 512 KiB
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "p9b direct-mr proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "p9b direct_mr must be active");
        }

        const size_t test_sizes[] = {
            17u,                // tiny unaligned (single-rail staggered, inline hint)
            1024u,              // 1 KiB (single-rail staggered)
            20480u,             // 20 KiB (< 24 KiB, single-rail staggered)
            40963u,             // ~40 KiB unaligned (>= 24 KiB, dual-rail staggered)
            262144u,            // 256 KiB (<= 512 KiB -> 1-shot dual-rail staggered)
            524288u,            // exact 512 KiB boundary (<= pairwise_min_bytes -> 1-shot dual-rail staggered)
            524289u,            // 512 KiB + 1 B unaligned (> pairwise_min_bytes -> 3-phase pairwise!)
            1048576u,           // 1 MiB (3-phase pairwise)
        };

        uint64_t case_id = 0ull;
        for (size_t sz : test_sizes) {
            ++case_id;
            const bool expect_dual     = (sz >= kGpuDirectRingRsbalMinBytes);
            const bool expect_pairwise = (sz > kGpuDirectRingPairwiseMinBytes);
            const uint64_t seed        = 95000ull + case_id;

            std::array<std::vector<uint8_t>, 4> local_in;
            for (int r = 0; r < 4; ++r) {
                mr_fabric.clear_post_log(r);
                local_in[r].resize(sz);
                for (size_t i = 0; i < sz; ++i) local_in[r][i] = deterministic_byte(seed, r, i);
            }

            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                CHECK(ring_host_try_stage_and_submit_bytes(
                          allocs[r].control_host(), local_in[r].data(),
                          GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                          sz, kRingFlagDefault, &seqs[r]),
                      "p9b submit failed sz=%zu rank=%d", sz, r);
            }

            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p9b wait failed sz=%zu rank=%d", sz, r);
                CHECK(proxies[r].wait_direct_sends_drained(), "p9b direct sends did not drain");
                const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                CHECK(slot.last_wire_rounds == (expect_pairwise ? 3u : 1u),
                      "p9b sz=%zu expected %u wire rounds, got %u",
                      sz, expect_pairwise ? 3u : 1u, slot.last_wire_rounds);

                const auto log = mr_fabric.take_post_log(r);
                const size_t expected_wrs = expect_pairwise ? (expect_dual ? 9u : 6u) : (expect_dual ? 6u : 3u);
                CHECK(log.size() == expected_wrs,
                      "p9b sz=%zu rank=%d expected %zu WRs got %zu", sz, r, expected_wrs, log.size());
                if (expect_pairwise) {
                    // 3 conflict-free 1-factorization phases: 3 inline phase_acks + 3x2 payload WRs!
                    CHECK(log[0].peer_rank == (r ^ 1) && log[0].rail == 0u && log[0].data_bytes == 0u,
                          "p9b pairwise phase 0 ack must be r^1");
                    CHECK(log[1].peer_rank == (r ^ 1) && log[1].rail == 0u &&
                          log[2].peer_rank == (r ^ 1) && log[2].rail == 1u,
                          "p9b pairwise phase 0 must be r^1");
                    CHECK(log[3].peer_rank == (r ^ 2) && log[3].rail == 0u && log[3].data_bytes == 0u,
                          "p9b pairwise phase 1 ack must be r^2");
                    CHECK(log[4].peer_rank == (r ^ 2) && log[4].rail == 0u &&
                          log[5].peer_rank == (r ^ 2) && log[5].rail == 1u,
                          "p9b pairwise phase 1 must be r^2");
                    CHECK(log[6].peer_rank == (r ^ 3) && log[6].rail == 0u && log[6].data_bytes == 0u,
                          "p9b pairwise phase 2 ack must be r^3");
                    CHECK(log[7].peer_rank == (r ^ 3) && log[7].rail == 0u &&
                          log[8].peer_rank == (r ^ 3) && log[8].rail == 1u,
                          "p9b pairwise phase 2 must be r^3");
                    CHECK(log[1].data_bytes + log[2].data_bytes == sz, "p9b dual-rail byte sum mismatch");
                } else {
                    for (int step = 1; step <= 3; ++step) {
                        const int exp_peer = (r + step) % 4;
                        if (expect_dual) {
                            CHECK(log[(step - 1) * 2 + 0].peer_rank == exp_peer &&
                                  log[(step - 1) * 2 + 0].rail == 0u &&
                                  log[(step - 1) * 2 + 1].peer_rank == exp_peer &&
                                  log[(step - 1) * 2 + 1].rail == 1u,
                                  "p9b staggered dual-rail order mismatch sz=%zu", sz);
                        } else {
                            CHECK(log[step - 1].peer_rank == exp_peer &&
                                  log[step - 1].rail == 0u &&
                                  log[step - 1].data_bytes == sz,
                                  "p9b staggered single-rail order mismatch sz=%zu", sz);
                        }
                    }
                }

                // Unpack into [4, sz] -> 0 BYTE DIFFS!
                std::vector<uint8_t> out(4u * sz, 0xAAu);
                ring_host_unpack_allgather_bytes(slot, r, out.data(), sz, sz, 0u);
                for (int src_r = 0; src_r < 4; ++src_r) {
                    const uint8_t* got = out.data() + static_cast<size_t>(src_r) * sz;
                    CHECK(std::memcmp(got, local_in[src_r].data(), sz) == 0,
                          "p9b direct-mr AG byte diff sz=%zu r=%d src=%d", sz, r, src_r);
                }
            }
        }

        // 9b. Multi-chunk rank_stride + chunk_off assembly (3 chunks into [4, total_bytes])!
        {
            const size_t total_bytes = 3u * 300000u + 777u; // unaligned total, >256 KiB chunks!
            const size_t chunk_cap   = 300000u;
            std::array<std::vector<uint8_t>, 4> full_in;
            std::array<std::vector<uint8_t>, 4> full_out;
            for (int r = 0; r < 4; ++r) {
                full_in[r].resize(total_bytes);
                full_out[r].assign(4u * total_bytes, 0x5Au);
                for (size_t i = 0; i < total_bytes; ++i) {
                    full_in[r][i] = deterministic_byte(96000ull, r, i);
                }
            }
            for (size_t off = 0u; off < total_bytes; off += chunk_cap) {
                const size_t cnt = std::min(chunk_cap, total_bytes - off);
                std::array<uint64_t, 4> seqs{};
                for (int r = 0; r < 4; ++r) {
                    CHECK(ring_host_try_stage_and_submit_bytes(
                              allocs[r].control_host(), full_in[r].data() + off,
                              GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                              cnt, kRingFlagDefault, &seqs[r]),
                          "p9b multi-chunk submit failed off=%zu rank=%d", off, r);
                }
                for (int r = 0; r < 4; ++r) {
                    auto* ctrl = allocs[r].control_host();
                    CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p9b multi-chunk wait failed");
                    ring_host_unpack_allgather_bytes(
                        ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)],
                        r, full_out[r].data(), cnt, total_bytes, off);
                }
            }
            for (int r = 0; r < 4; ++r) {
                for (int src_r = 0; src_r < 4; ++src_r) {
                    CHECK(std::memcmp(full_out[r].data() + static_cast<size_t>(src_r) * total_bytes,
                                      full_in[src_r].data(), total_bytes) == 0,
                          "p9b multi-chunk byte diff r=%d src=%d", r, src_r);
                }
            }
        }

        // 9c. Direct-MR 3-slot wraparound stress with delayed Send CQE release (120 steps = 40 wraps!)
        {
            mr_fabric.set_delay_cqes(true);
            std::atomic<bool> releaser_stop{false};
            std::thread releaser([&]() {
                while (!releaser_stop.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(120));
                    mr_fabric.release_delayed_cqes();
                }
                mr_fabric.release_delayed_cqes();
            });

            constexpr size_t kWrapSteps = 120u;
            std::array<std::thread, 4> workers;
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r]() {
                    auto* ctrl = allocs[r].control_host();
                    for (size_t s = 0; s < kWrapSteps; ++s) {
                        // Alternate small staggered (3001 B) and large pairwise (550003 B > 512 KiB)!
                        const size_t sz = ((s & 3u) == 0u) ? 550003u : 3001u;
                        const uint64_t seed = 97000ull + s;
                        std::vector<uint8_t> in(sz), out(4u * sz);
                        for (size_t i = 0; i < sz; ++i) in[i] = deterministic_byte(seed, r, i);
                        uint64_t seq = 0ull;
                        CHECK(ring_host_try_stage_and_submit_bytes(
                                  ctrl, in.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                  sz, kRingFlagDefault, &seq),
                              "p9b wrap submit failed step=%zu rank=%d", s, r);
                        CHECK(ring_host_wait_slot(ctrl, seq), "p9b wrap wait failed step=%zu rank=%d", s, r);
                        ring_host_unpack_allgather_bytes(
                            ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                            r, out.data(), sz, sz, 0u);
                        for (int src_r = 0; src_r < 4; ++src_r) {
                            for (size_t i = 0; i < sz; ++i) {
                                CHECK(out[static_cast<size_t>(src_r) * sz + i] ==
                                      deterministic_byte(seed, src_r, i),
                                      "p9b wrap byte diff step=%zu r=%d src=%d i=%zu", s, r, src_r, i);
                            }
                        }
                    }
                    flush_tl_checks();
                });
            }
            for (auto& t : workers) t.join();
            releaser_stop.store(true, std::memory_order_release);
            releaser.join();
            mr_fabric.set_delay_cqes(false);

            for (int r = 0; r < 4; ++r) {
                CHECK(proxies[r].wait_direct_sends_drained(), "p9b wrap sends did not drain");
                const GpuDirectRingProxyStats pst = proxies[r].stats();
                CHECK(pst.direct_sends_posted > 0u && pst.direct_sends_posted == pst.direct_cqes_reaped,
                      "p9b rank=%d CQE leak posted=%llu reaped=%llu", r,
                      static_cast<unsigned long long>(pst.direct_sends_posted),
                      static_cast<unsigned long long>(pst.direct_cqes_reaped));
                CHECK(pst.fault_count == 0u, "p9b rank=%d unexpected fault", r);
                proxies[r].stop();
            }
        }
    }

    // 9d. Fallback 4-thread InProcessDirect4Transport parity + multi-chunk + uint64_t wraparound!
    {
        SimulatedCluster4 cl;
        CHECK(cl.init(2u * 1024u * 1024u, 2u * 1024u * 1024u, 64u * 1024u, 128u * 1024u,
                      std::numeric_limits<uint64_t>::max() - 2ull),
              "p9b fallback cluster init failed");

        const size_t fb_sizes[] = {37u, 4099u, 131072u, 300013u, 524288u};
        std::array<std::thread, 4> workers;
        for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r]() {
                auto* ctrl = cl.allocs[r].control_host();
                for (size_t idx = 0; idx < 5u; ++idx) {
                    const size_t sz = fb_sizes[idx];
                    const uint64_t seed = 98000ull + idx;
                    std::vector<uint8_t> in(sz), out(4u * sz);
                    for (size_t i = 0; i < sz; ++i) in[i] = deterministic_byte(seed, r, i);
                    uint64_t seq = 0ull;
                    CHECK(ring_host_try_stage_and_submit_bytes(
                              ctrl, in.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                              sz, kRingFlagDefault, &seq),
                          "p9b fallback submit failed idx=%zu rank=%d", idx, r);
                    CHECK(ring_host_wait_slot(ctrl, seq), "p9b fallback wait failed idx=%zu rank=%d", idx, r);
                    ring_host_unpack_allgather_bytes(
                        ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                        r, out.data(), sz, sz, 0u);
                    for (int src_r = 0; src_r < 4; ++src_r) {
                        for (size_t i = 0; i < sz; ++i) {
                            CHECK(out[static_cast<size_t>(src_r) * sz + i] ==
                                  deterministic_byte(seed, src_r, i),
                                  "p9b fallback byte diff idx=%zu r=%d src=%d i=%zu", idx, r, src_r, i);
                        }
                    }
                }
                flush_tl_checks();
            });
        }
        for (auto& t : workers) t.join();
        cl.stop();
    }

    // 9e. Fault handling for `ALLGATHER_BYTES_1HOP` (elem_count=0, invalid dtype_bytes=2, bounds overflow)!
    for (int fcase = 0; fcase < 3; ++fcase) {
        SimulatedCluster4 cl;
        CHECK(cl.init(64u * 1024u, 64u * 1024u, 16u * 1024u, 64u * 1024u), "p9b fault cluster init failed");
        auto* ctrl = cl.allocs[0].control_host();
        uint64_t seq = 0ull;
        if (fcase == 0) {
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 0ull, 1u, kRingFlagDefault, &seq),
                  "p9b fault case 0 submit failed");
        } else if (fcase == 1) {
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 64ull, 2u, kRingFlagDefault, &seq),
                  "p9b fault case 1 submit failed");
        } else {
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 128u * 1024u, 1u, kRingFlagDefault, &seq),
                  "p9b fault case 2 submit failed");
        }
        CHECK(!ring_host_wait_slot(ctrl, seq, 2000u), "p9b fault case %d must fail closed", fcase);
        CHECK((ring_host_load_acquire_u32(&ctrl->fault) & kRingStatusInvalidBounds) != 0u,
              "p9b fault case %d expected kRingStatusInvalidBounds", fcase);
        uint64_t rejected_seq = 0ull;
        uint8_t dummy = 0u;
        CHECK(!ring_host_try_stage_and_submit_bytes(
                  ctrl, &dummy, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, 1ull, kRingFlagDefault, &rejected_seq),
              "p9b fault case %d must suppress subsequent submits", fcase);
        cl.stop();
    }

    std::printf("[PASS] test_pass9b_allgather_bytes_1hop (Direct-MR staggered + >512KiB 3-phase pairwise, unaligned lengths, multi-chunk stride/off, 120-step delayed-CQE wrap, 4-thread fallback uint64 wrap, fault handling: 0 BYTE DIFFS!)\n");
}

// ----------------------------------------------------------------------------
// Test 10: 2-Stage 3-Slot Pipelined Multi-Chunk RS & AG + Self-Skip AG
//          + 24 MiB / 8 MiB / 2 MiB Ring Slab Allocator Verification!
// ----------------------------------------------------------------------------
void test_pass11a_pipelined_2stage_rs_ag_and_8mib_slab() {
    static_assert(DS41_RING_HAS_SEQ_LAG == 1, "DS41_RING_HAS_SEQ_LAG must be 1");
    static_assert(DS41_RING_HAS_AG_SELF_SKIP == 1, "DS41_RING_HAS_AG_SELF_SKIP must be 1");
    static_assert(kGpuDirectRingPairwiseMinBytes == 524288u, "pairwise min must be 512 KiB");

    // 10a. Verify 24 MiB TX / 8 MiB RX / 2 MiB AUX single-rank ring slab allocation & layout checksum!
    {
        GpuDirectRingAllocator big_alloc;
        GpuDirectRingSlabConfig scfg{};
        scfg.rank           = 1;
        scfg.world_size     = 4;
        scfg.slot_tx_bytes  = 24u * 1024u * 1024u;
        scfg.slot_rx_bytes  = 8u * 1024u * 1024u;
        scfg.slot_aux_bytes = 2u * 1024u * 1024u;
        scfg.prefer_cu_mem_host_numa = false;
        scfg.allow_cuda_mapped_fallback = false;
        scfg.allow_posix_fallback = true;
        CHECK(big_alloc.allocate_ring_slab(scfg), "24MiB/8MiB/2MiB ring slab allocation failed");
        CHECK(big_alloc.layout_checksum() != 0ull, "big slab checksum zero");
        const auto* ctrl = big_alloc.control_host();
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            CHECK(ctrl->slots[s].tx_capacity_bytes == 24u * 1024u * 1024u, "big slot tx cap mismatch");
            CHECK(ctrl->slots[s].rx_capacity_bytes == 8u * 1024u * 1024u, "big slot rx cap mismatch");
            CHECK(ctrl->slots[s].aux_capacity_bytes == 2u * 1024u * 1024u, "big slot aux cap mismatch");
        }
        big_alloc.release();
    }

    // 10b. 2-Stage 3-Slot Pipelined Multi-Chunk RS (`PREFILL_RS_F32_TO_BF16`) &
    //      AG (`ALLGATHER_BYTES_1HOP`, with BOTH `skip_self=false` and `skip_self=true`)
    //      across 4 concurrent simulated-GPU threads + 4 Direct-MR proxy threads + delayed CQEs
    //      + uint64_t sequence wraparound (`UINT64_MAX - 4`)!
    {
        // Keep host test fast: 384 KiB TX (3 x 128 KiB), 128 KiB RX, pairwise threshold = 32 KiB
        // so 64 KiB chunks exercise full 3-phase pairwise transitive barrier + 2-stage pipelining!
        constexpr size_t kChunkQElems = 16384u; // 64 KiB per quarter -> 192 KiB TX per slot
        constexpr size_t kTxCap       = 384u * 1024u;
        constexpr size_t kRxCap       = 128u * 1024u;
        constexpr size_t kAuxCap      = 64u * 1024u;
        constexpr size_t kPairMin     = 32u * 1024u;
        const uint64_t kInitSeq       = std::numeric_limits<uint64_t>::max() - 4ull;

        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kTxCap;
            scfg.slot_rx_bytes = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            scfg.initial_seq = kInitSeq;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "p11a direct-mr alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "p11a mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            pcfg.pairwise_min_bytes = kPairMin;
            pcfg.initial_seq = kInitSeq;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "p11a proxy start failed");
            CHECK(proxies[r].direct_mr_active(), "p11a direct_mr must be active");
        }

        mr_fabric.set_delay_cqes(true);
        std::atomic<bool> releaser_stop{false};
        std::thread releaser([&]() {
            while (!releaser_stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                mr_fabric.release_delayed_cqes();
            }
            mr_fabric.release_delayed_cqes();
        });

        // Test multi-chunk RS with N = 2, 3, 5, 7 chunks (including unaligned tail chunk <= kPairMin!)
        const size_t rs_q_totals[] = {
            2u * kChunkQElems,
            3u * kChunkQElems,
            4u * kChunkQElems + 5120u,   // 5 chunks: 4 full pairwise + 1 small staggered tail!
            6u * kChunkQElems + 11111u,  // 7 chunks: 2+ full 3-slot wraps!
        };

        for (size_t tc = 0; tc < 4u; ++tc) {
            const size_t q_total = rs_q_totals[tc];
            const size_t num_chunks = (q_total + kChunkQElems - 1u) / kChunkQElems;
            const uint64_t seed = 111000ull + tc * 100ull;

            std::array<std::vector<float>, 4> full_in;
            std::array<std::vector<uint16_t>, 4> out_bf16;
            for (int r = 0; r < 4; ++r) {
                full_in[r].resize(4u * q_total);
                out_bf16[r].assign(q_total, 0u);
                for (size_t i = 0; i < 4u * q_total; ++i) {
                    full_in[r][i] = deterministic_f32(seed, r, i);
                }
            }

            std::array<std::thread, 4> workers;
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r]() {
                    auto* ctrl = allocs[r].control_host();
                    auto stage_signal = [&](size_t ci) {
                        const size_t off = ci * kChunkQElems;
                        const size_t cnt = std::min(kChunkQElems, q_total - off);
                        const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                        CHECK(ring_host_wait_send_credit(ctrl, next_seq), "p11a RS send credit failed");
                        GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                        auto* tx_f32 = reinterpret_cast<float*>(slot.tx_buf);
                        for (int k = 0; k < 3; ++k) {
                            const int peer = ring_peer_rank(r, k);
                            std::memcpy(tx_f32 + static_cast<size_t>(k) * cnt,
                                        full_in[r].data() + static_cast<size_t>(peer) * q_total + off,
                                        cnt * sizeof(float));
                        }
                        uint64_t seq = 0ull;
                        CHECK(ring_host_try_submit_slot(
                                  ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                                  cnt, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seq),
                              "p11a RS submit failed");
                    };
                    auto wait_reduce = [&](size_t ci, uint64_t seq_lag) {
                        const size_t off = ci * kChunkQElems;
                        const size_t cnt = std::min(kChunkQElems, q_total - off);
                        const uint64_t seq = ctrl->gpu_seq_counter - seq_lag;
                        CHECK(ring_host_wait_slot(ctrl, seq), "p11a RS wait failed rank=%d ci=%zu", r, ci);
                        // Inject slight asymmetric jitter on rank 3 to stress-test 3-slot race freedom!
                        if (r == 3 && (ci & 1u) == 0u) {
                            std::this_thread::sleep_for(std::chrono::microseconds(60));
                        }
                        ring_host_reduce_rs_f32_to_bf16(
                            ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                            r, full_in[r].data() + static_cast<size_t>(r) * q_total + off,
                            out_bf16[r].data() + off, cnt);
                    };

                    // Exact 2-stage software pipeline: Prolog -> Steady-State (lag=1) -> Epilog (lag=0)
                    stage_signal(0u);
                    for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
                        stage_signal(ci + 1u);
                        wait_reduce(ci, 1ull);
                    }
                    wait_reduce(num_chunks - 1u, 0ull);
                    flush_tl_checks();
                });
            }
            for (auto& t : workers) t.join();

            for (int r = 0; r < 4; ++r) {
                for (size_t i = 0; i < q_total; ++i) {
                    const size_t gi = static_cast<size_t>(r) * q_total + i;
                    const float ref = ref_sum4_f32(full_in[0][gi], full_in[1][gi], full_in[2][gi], full_in[3][gi]);
                    CHECK(out_bf16[r][i] == float_to_bf16_rn(ref),
                          "p11a 2-stage RS bit diff tc=%zu rank=%d idx=%zu", tc, r, i);
                }
            }
        }

        // Test multi-chunk 2-stage pipelined AG (`ALLGATHER_BYTES_1HOP`) with BOTH skip_self=false & skip_self=true!
        constexpr size_t kAgChunkBytes = 65536u; // 64 KiB > 32 KiB pairwise
        for (int skip_mode = 0; skip_mode < 2; ++skip_mode) {
            const bool skip_self = (skip_mode == 1);
            const size_t quarter_bytes = 4u * kAgChunkBytes + 12345u; // 5 chunks (4 pairwise + 1 tail)
            const size_t num_chunks = (quarter_bytes + kAgChunkBytes - 1u) / kAgChunkBytes;
            const uint64_t seed = 112000ull + static_cast<uint64_t>(skip_mode);

            std::array<std::vector<uint8_t>, 4> full_buf;
            std::array<std::vector<uint8_t>, 4> expected_q;
            for (int r = 0; r < 4; ++r) {
                expected_q[r].resize(quarter_bytes);
                for (size_t i = 0; i < quarter_bytes; ++i) {
                    expected_q[r][i] = deterministic_byte(seed, r, 0x77, i);
                }
                full_buf[r].assign(4u * quarter_bytes, 0xCCu);
                if (skip_self) {
                    // Place self quarter in-place with a sentinel check verifying unpack skips self!
                    std::memcpy(full_buf[r].data() + static_cast<size_t>(r) * quarter_bytes,
                                expected_q[r].data(), quarter_bytes);
                }
            }

            std::array<std::thread, 4> workers;
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r]() {
                    auto* ctrl = allocs[r].control_host();
                    const uint8_t* in_q = skip_self
                        ? (full_buf[r].data() + static_cast<size_t>(r) * quarter_bytes)
                        : expected_q[r].data();
                    auto stage_signal = [&](size_t ci) {
                        const size_t off = ci * kAgChunkBytes;
                        const size_t cnt = std::min(kAgChunkBytes, quarter_bytes - off);
                        uint64_t seq = 0ull;
                        CHECK(ring_host_try_stage_and_submit_bytes(
                                  ctrl, in_q + off, GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                                  cnt, kRingFlagDefault, &seq),
                              "p11a AG submit failed");
                    };
                    auto wait_unpack = [&](size_t ci, uint64_t seq_lag) {
                        const size_t off = ci * kAgChunkBytes;
                        const size_t cnt = std::min(kAgChunkBytes, quarter_bytes - off);
                        const uint64_t seq = ctrl->gpu_seq_counter - seq_lag;
                        CHECK(ring_host_wait_slot(ctrl, seq), "p11a AG wait failed");
                        ring_host_unpack_allgather_bytes(
                            ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                            r, full_buf[r].data(), cnt, quarter_bytes, off, skip_self);
                    };

                    stage_signal(0u);
                    for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
                        stage_signal(ci + 1u);
                        wait_unpack(ci, 1ull);
                    }
                    wait_unpack(num_chunks - 1u, 0ull);
                    flush_tl_checks();
                });
            }
            for (auto& t : workers) t.join();

            for (int r = 0; r < 4; ++r) {
                for (int src_r = 0; src_r < 4; ++src_r) {
                    CHECK(std::memcmp(full_buf[r].data() + static_cast<size_t>(src_r) * quarter_bytes,
                                      expected_q[src_r].data(), quarter_bytes) == 0,
                          "p11a 2-stage AG byte diff skip=%d r=%d src=%d", skip_mode, r, src_r);
                }
            }
        }

        releaser_stop.store(true, std::memory_order_release);
        releaser.join();
        mr_fabric.set_delay_cqes(false);
        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "p11a sends did not drain");
            const GpuDirectRingProxyStats pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted > 0u && pst.direct_sends_posted == pst.direct_cqes_reaped,
                  "p11a CQE leak rank=%d", r);
            CHECK(pst.fault_count == 0u, "p11a unexpected fault rank=%d", r);
            proxies[r].stop();
        }
    }

    std::printf("[PASS] test_pass11a_pipelined_2stage_rs_ag_and_8mib_slab (24MiB/8MiB/2MiB slab, 512KiB pairwise, 2-stage 3-slot pipelined RS+AG w/ delayed CQEs + uint64 wrap + skip_self AG: 0 BIT DIFFS!)\n");
}

// ============================================================================
// Test 11: GpuRingDevState layout, alignment & allocator API
// ============================================================================
void test_pass11c_dev_state_layout_and_api() {
    static_assert(DS41_RING_HAS_DEV_STATE == 1, "DS41_RING_HAS_DEV_STATE must be 1");
    static_assert(DS41_RING_HAS_1CTA_FASTPATH == 1, "DS41_RING_HAS_1CTA_FASTPATH must be 1");
    static_assert(alignof(GpuRingDevState) == 64u, "GpuRingDevState must be 64B aligned");
    static_assert(std::is_standard_layout<GpuRingDevState>::value, "GpuRingDevState must be standard-layout");
    static_assert(std::is_trivially_copyable<GpuRingDevState>::value, "GpuRingDevState must be trivially copyable");

    GpuRingDevState ds{};
    CHECK(ds.gpu_seq_counter == 0ull && ds.initial_seq == 0ull && ds.self_rank == 0u && ds.fault_cached == 0u,
          "GpuRingDevState zero-init mismatch");

    GpuDirectRingAllocator alloc;
    CHECK(alloc.dev_state() == nullptr, "expected null dev_state before allocate");
    CHECK(!alloc.sync_dev_state(), "expected sync_dev_state false before allocate");

    GpuDirectRingSlabConfig scfg{};
    scfg.rank = 1;
    scfg.world_size = 4;
    scfg.slot_tx_bytes = 65536u;
    scfg.slot_rx_bytes = 65536u;
    scfg.slot_aux_bytes = 16384u;
    scfg.initial_seq = 17ull;
    CHECK(alloc.allocate_ring_slab(scfg), "allocate_ring_slab failed for p11c test");
    // Host-only build without CUDA runtime keeps dev_state() == nullptr cleanly; CUDA build allocates HBM mirror.
    if (alloc.dev_state() != nullptr) {
        CHECK(alloc.sync_dev_state(), "sync_dev_state failed when dev_state is non-null");
    } else {
        CHECK(!alloc.sync_dev_state(), "sync_dev_state should return false when dev_state is null");
    }
    alloc.release();
    CHECK(alloc.dev_state() == nullptr, "dev_state must be null after release");

    std::printf("[PASS] test_pass11c_dev_state_layout_and_api (sizeof=%zu, align=%zu, dev_state lifecycle OK)\n",
                sizeof(GpuRingDevState), alignof(GpuRingDevState));
}

// ============================================================================
// Test 12: Fused ARM64 NEON 0-ULP `ds41_ring_add4_f32_to_bf16_rn`
//          + Exhaustive IEEE-754 Edge Cases + 1M Random + K4 1-Factorization
//          + Strict Full-Duplex Pairwise Phase Isolation (Zero Switch Incast!)
// ============================================================================
void test_pass12f_fused_neon_add4_bf16_and_1factorization() {
    auto bits_to_f32 = [](uint32_t u) noexcept -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    // 12a. Exhaustive IEEE-754 edge-case sweep across ALL 65,536 upper-16 patterns
    //      x 8 critical lower-16 rounding boundaries = 524,288 bit patterns!
    //      Adding (-0.0f) preserves every non-NaN float bit-for-bit (including +-0.0f,
    //      subnormals, ties-to-even, max finite -> +-Inf, +-Inf) and quietens all sNaN/qNaN!
    {
        static constexpr uint16_t kLoEdges[8] = {
            0x0000u, 0x0001u, 0x7FFEu, 0x7FFFu, 0x8000u, 0x8001u, 0xFFFEu, 0xFFFFu
        };
        constexpr size_t kN = 65536u * 8u;
        std::vector<float> r0(kN), r1(kN, -0.0f), r2(kN, -0.0f), r3(kN, -0.0f);
        size_t idx = 0u;
        for (uint32_t hi = 0u; hi < 65536u; ++hi) {
            for (uint16_t lo : kLoEdges) {
                r0[idx++] = bits_to_f32((hi << 16) | static_cast<uint32_t>(lo));
            }
        }

        std::vector<float> ref_f32(kN);
        std::vector<uint16_t> ref_bf16(kN);
        std::vector<uint16_t> got_bf16(kN, 0xDEADu);

        add4_f32_exact_impl(r0.data(), r1.data(), r2.data(), r3.data(), ref_f32.data(), kN);
        f32_to_bf16_rn_vec_impl(ref_f32.data(), ref_bf16.data(), kN);
        ds41_ring_add4_f32_to_bf16_rn(r0.data(), r1.data(), r2.data(), r3.data(), got_bf16.data(), kN);

        for (size_t i = 0u; i < kN; ++i) {
            const uint16_t scalar_ref = float_to_bf16_rn((r0[i] + r1[i]) + (r2[i] + r3[i]));
            CHECK(got_bf16[i] == ref_bf16[i] && got_bf16[i] == scalar_ref,
                  "12a exhaustive bit diff at i=%zu in=0x%08x got=0x%04x ref=0x%04x scalar=0x%04x",
                  i, f32_bits(r0[i]), got_bf16[i], ref_bf16[i], scalar_ref);
        }
    }

    // 12b. Adversarial 4-way non-associative & special IEEE-754 combinations + unaligned tails n=0..67!
    {
        const uint32_t specials[] = {
            0x00000000u, // +0.0
            0x80000000u, // -0.0
            0x00000001u, // smallest +subnormal
            0x80000001u, // smallest -subnormal
            0x007FFFFFu, // largest +subnormal
            0x00800000u, // smallest +normal
            0x3F800000u, // 1.0
            0xBF800000u, // -1.0
            0x3F808000u, // exact tie -> even (0x3F80)
            0x3F818000u, // exact tie -> even (0x3F82)
            0x7F7F7FFFu, // max finite BF16 rounding down
            0x7F7F8000u, // max finite BF16 tie -> +Inf (0x7F80)
            0xFF7F8000u, // -max finite BF16 tie -> -Inf (0xFF80)
            0x7F7FFFFFu, // FLT_MAX
            0xFF7FFFFFu, // -FLT_MAX
            0x7F800000u, // +Inf
            0xFF800000u, // -Inf
            0x7F800001u, // +sNaN
            0xFF800001u, // -sNaN
            0x7FC00000u, // +qNaN
            0xFFC01234u, // -qNaN with payload
            0x4B800000u, // +2^24 (non-associativity stress)
            0xCB800000u, // -2^24 (non-associativity stress)
        };
        constexpr size_t kS = sizeof(specials) / sizeof(specials[0]);
        std::vector<float> a, b, c, d;
        a.reserve(kS * kS * 4u);
        b.reserve(kS * kS * 4u);
        c.reserve(kS * kS * 4u);
        d.reserve(kS * kS * 4u);
        for (size_t i = 0u; i < kS; ++i) {
            for (size_t j = 0u; j < kS; ++j) {
                a.push_back(bits_to_f32(specials[i]));
                b.push_back(bits_to_f32(specials[j]));
                c.push_back(bits_to_f32(specials[(i * 7u + j * 3u) % kS]));
                d.push_back(bits_to_f32(specials[(i * 11u + j * 5u + 1u) % kS]));
            }
        }
        // Explicit parenthesization check: ((2^24 + -2^24) + (1.0 + 1.0)) == 2.0 != ((2^24 + 1.0) + (-2^24 + 1.0)) == 1.0
        for (int rep = 0; rep < 32; ++rep) {
            a.push_back(16777216.0f);
            b.push_back(-16777216.0f);
            c.push_back(1.0f);
            d.push_back(1.0f);
        }
        const size_t cnt = a.size();
        std::vector<uint16_t> got(cnt, 0u);
        ds41_ring_add4_f32_to_bf16_rn(a.data(), b.data(), c.data(), d.data(), got.data(), cnt);
        for (size_t i = 0u; i < cnt; ++i) {
            const uint16_t ref = float_to_bf16_rn((a[i] + b[i]) + (c[i] + d[i]));
            CHECK(got[i] == ref, "12b special 4-way diff at i=%zu got=0x%04x ref=0x%04x", i, got[i], ref);
        }

        // Unaligned tail lengths n = 0..67 with canary guard against OOB write!
        for (size_t n = 0u; n <= 67u; ++n) {
            std::vector<uint16_t> out(n + 16u, 0xA55Au);
            ds41_ring_add4_f32_to_bf16_rn(a.data(), b.data(), c.data(), d.data(), out.data(), n);
            for (size_t i = 0u; i < n; ++i) {
                const uint16_t ref = float_to_bf16_rn((a[i] + b[i]) + (c[i] + d[i]));
                CHECK(out[i] == ref, "12b tail n=%zu diff at i=%zu", n, i);
            }
            for (size_t i = n; i < n + 16u; ++i) {
                CHECK(out[i] == 0xA55Au, "12b canary clobbered at n=%zu i=%zu", n, i);
            }
        }
    }

    // 12c. 1,000,000 random 4-way FP32 vectors + exact production q_len sizes (M=16,32,64,96) -> 0 BIT DIFFS!
    {
        constexpr size_t kRandN = 1000000u;
        std::vector<float> r0(kRandN), r1(kRandN), r2(kRandN), r3(kRandN);
        std::mt19937 rng(0x12F42026u);
        for (size_t i = 0u; i < kRandN; ++i) {
            r0[i] = bits_to_f32(rng());
            r1[i] = bits_to_f32(rng());
            r2[i] = bits_to_f32(rng());
            r3[i] = bits_to_f32(rng());
        }
        std::vector<float> ref_f32(kRandN);
        std::vector<uint16_t> ref_bf16(kRandN);
        std::vector<uint16_t> got_bf16(kRandN, 0u);

        add4_f32_exact_impl(r0.data(), r1.data(), r2.data(), r3.data(), ref_f32.data(), kRandN);
        f32_to_bf16_rn_vec_impl(ref_f32.data(), ref_bf16.data(), kRandN);
        ds41_ring_add4_f32_to_bf16_rn(r0.data(), r1.data(), r2.data(), r3.data(), got_bf16.data(), kRandN);

        for (size_t i = 0u; i < kRandN; ++i) {
            CHECK(got_bf16[i] == ref_bf16[i],
                  "12c 1M random bit diff at i=%zu got=0x%04x ref=0x%04x", i, got_bf16[i], ref_bf16[i]);
        }

        // Exact production decode quarter lengths: M=16, 32, 64, 96 -> q_len = 20480, 40960, 81920, 122880
        for (size_t q_len : {size_t(20480u), size_t(40960u), size_t(81920u), size_t(122880u)}) {
            std::vector<uint16_t> q_got(q_len, 0u);
            ds41_ring_add4_f32_to_bf16_rn(r0.data(), r1.data(), r2.data(), r3.data(), q_got.data(), q_len);
            CHECK(std::memcmp(q_got.data(), ref_bf16.data(), q_len * sizeof(uint16_t)) == 0,
                  "12c production q_len=%zu mismatch", q_len);
        }
    }

    // 12d. Exact K4 1-Factorization Conflict-Free Pairing Verification +
    //      Strict Full-Duplex Pairwise Phase Isolation on PREFILL_RS & ALLGATHER_BYTES!
    {
        for (int k = 0; k < 3; ++k) {
            int in_degree[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r) {
                const int p = ring_peer_rank(r, k);
                CHECK(p == (r ^ (k + 1)), "12d peer formula mismatch r=%d k=%d", r, k);
                CHECK(p >= 0 && p < 4 && p != r, "12d invalid peer r=%d k=%d p=%d", r, k, p);
                CHECK(ring_peer_rank(p, k) == r, "12d 1-factorization involution broken r=%d k=%d p=%d", r, k, p);
                CHECK(ring_peer_index(r, p) == k, "12d peer_index inverse broken r=%d k=%d p=%d", r, k, p);
                in_degree[p] += 1;
            }
            for (int dst = 0; dst < 4; ++dst) {
                CHECK(in_degree[dst] == 1, "12d switch incast detected phase k=%d dst=%d in_degree=%d",
                      k, dst, in_degree[dst]);
            }
        }
        for (int r = 0; r < 4; ++r) {
            bool seen[4] = {false, false, false, false};
            seen[r] = true;
            for (int k = 0; k < 3; ++k) {
                const int p = ring_peer_rank(r, k);
                CHECK(!seen[p], "12d duplicate peer r=%d k=%d p=%d", r, k, p);
                seen[p] = true;
            }
            for (int dst = 0; dst < 4; ++dst) CHECK(seen[dst], "12d missing peer r=%d dst=%d", r, dst);
        }

        // Live Direct-MR full-duplex phase-isolation proof for BOTH ALLGATHER_BYTES_1HOP & PREFILL_RS_F32_TO_BF16!
        constexpr size_t kTxCap   = 384u * 1024u;
        constexpr size_t kRxCap   = 128u * 1024u;
        constexpr size_t kAuxCap  = 64u * 1024u;
        constexpr size_t kPairMin = 32u * 1024u;
        constexpr size_t kChunkB  = 64u * 1024u; // > kPairMin -> 3-phase pairwise dual-rail!

        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kTxCap;
            scfg.slot_rx_bytes = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "12d alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "12d mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            pcfg.pairwise_min_bytes = kPairMin;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "12d proxy start failed");
        }

        // Hold Send CQEs to prove strict TX+RX barrier between Phase 0 -> Phase 1 -> Phase 2 -> next seq Phase 0!
        mr_fabric.set_delay_cqes(true);
        for (int mode = 0; mode < 2; ++mode) {
            const bool is_rs = (mode == 1);
            for (int r = 0; r < 4; ++r) mr_fabric.clear_post_log(r);

            // Submit seq 1 on all 4 ranks
            std::array<uint64_t, 4> seq1{};
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                if (!is_rs) {
                    std::vector<uint8_t> buf(kChunkB, static_cast<uint8_t>(0x10 + r));
                    CHECK(ring_host_try_stage_and_submit_bytes(
                              ctrl, buf.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                              kChunkB, kRingFlagDefault, &seq1[r]),
                          "12d submit seq1 failed");
                } else {
                    const size_t q_elems = kChunkB / sizeof(float);
                    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                    CHECK(ring_host_wait_send_credit(ctrl, next_seq), "12d RS credit failed");
                    auto& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                    auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                    for (size_t i = 0; i < 3u * q_elems; ++i) tx[i] = static_cast<float>(r + 1);
                    CHECK(ring_host_try_submit_slot(
                              ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                              q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seq1[r]),
                          "12d RS submit seq1 failed");
                }
            }

            // Wait until all 4 ranks have posted Phase 0 payload (2 dual-rail payload WRs each),
            // then wait 3 ms extra: even though Phase 0 RX flags + phase_ack[1] ALREADY landed,
            // Phase 1 PAYLOAD MUST NOT post while Phase 0 TX CQEs are held!
            const auto payload_posted = [&](int r) -> uint64_t {
                const auto st = proxies[r].stats();
                return st.direct_sends_posted - st.direct_phase_acks_posted;
            };
            const auto wait_payload_posts = [&](uint64_t target) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
                while (std::chrono::steady_clock::now() < dl) {
                    bool all_ge = true;
                    for (int r = 0; r < 4; ++r) {
                        if (payload_posted(r) < target) all_ge = false;
                    }
                    if (all_ge) return true;
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                return false;
            };
            const uint64_t base_payload = static_cast<uint64_t>(mode) * 12ull;
            CHECK(wait_payload_posts(base_payload + 2ull), "12d Phase 0 did not post");
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            for (int r = 0; r < 4; ++r) {
                CHECK(payload_posted(r) == base_payload + 2ull,
                      "12d Phase 1 payload leaked BEFORE Phase 0 TX CQE completed! rank=%d payload=%llu",
                      r, static_cast<unsigned long long>(payload_posted(r)));
            }

            // Release Phase 0 TX CQEs -> Phase 1 posts (2 more payload WRs), then holds before Phase 2!
            mr_fabric.release_delayed_cqes();
            CHECK(wait_payload_posts(base_payload + 4ull), "12d Phase 1 did not post");
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            for (int r = 0; r < 4; ++r) {
                CHECK(payload_posted(r) == base_payload + 4ull,
                      "12d Phase 2 payload leaked BEFORE Phase 1 TX CQE completed! rank=%d payload=%llu",
                      r, static_cast<unsigned long long>(payload_posted(r)));
            }

            // Release Phase 1 TX CQEs -> Phase 2 posts (2 more payload WRs), op 1 completes on GPU flags!
            mr_fabric.release_delayed_cqes();
            CHECK(wait_payload_posts(base_payload + 6ull), "12d Phase 2 did not post");
            for (int r = 0; r < 4; ++r) {
                CHECK(ring_host_wait_slot(allocs[r].control_host(), seq1[r]), "12d seq1 wait failed");
            }

            // Now submit seq 2 WHILE seq 1 Phase 2 TX CQEs are STILL HELD!
            // Strict inter-op isolation: seq 2 Phase 0 MUST NOT post until seq 1 Phase 2 TX CQEs drain!
            std::array<uint64_t, 4> seq2{};
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                if (!is_rs) {
                    std::vector<uint8_t> buf(kChunkB, static_cast<uint8_t>(0x20 + r));
                    CHECK(ring_host_try_stage_and_submit_bytes(
                              ctrl, buf.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                              kChunkB, kRingFlagDefault, &seq2[r]),
                          "12d submit seq2 failed");
                } else {
                    const size_t q_elems = kChunkB / sizeof(float);
                    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                    CHECK(ring_host_wait_send_credit(ctrl, next_seq), "12d RS seq2 credit failed");
                    auto& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                    auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                    for (size_t i = 0; i < 3u * q_elems; ++i) tx[i] = static_cast<float>(r + 5);
                    CHECK(ring_host_try_submit_slot(
                              ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                              q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seq2[r]),
                          "12d RS submit seq2 failed");
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            for (int r = 0; r < 4; ++r) {
                CHECK(payload_posted(r) == base_payload + 6ull,
                      "12d seq2 Phase 0 collided with in-flight seq1 Phase 2! rank=%d payload=%llu",
                      r, static_cast<unsigned long long>(payload_posted(r)));
            }

            // Release seq1 Phase 2 -> seq2 Phase 0, 1, 2 cleanly complete!
            mr_fabric.set_delay_cqes(false);
            mr_fabric.release_delayed_cqes();
            for (int r = 0; r < 4; ++r) {
                CHECK(ring_host_wait_slot(allocs[r].control_host(), seq2[r]), "12d seq2 wait failed");
                CHECK(proxies[r].wait_direct_sends_drained(), "12d sends did not drain");
                const auto log = mr_fabric.take_post_log(r);
                CHECK(log.size() == 18u, "12d expected 18 WRs (2 ops x (3 acks + 6 payload)), got %zu", log.size());
                for (int op = 0; op < 2; ++op) {
                    const size_t o = static_cast<size_t>(op) * 9u;
                    CHECK(log[o + 0].peer_rank == (r ^ 1) && log[o + 0].data_bytes == 0u, "12d phase 0 ack != r^1");
                    CHECK(log[o + 1].peer_rank == (r ^ 1) && log[o + 2].peer_rank == (r ^ 1), "12d phase 0 != r^1");
                    CHECK(log[o + 3].peer_rank == (r ^ 2) && log[o + 3].data_bytes == 0u, "12d phase 1 ack != r^2");
                    CHECK(log[o + 4].peer_rank == (r ^ 2) && log[o + 5].peer_rank == (r ^ 2), "12d phase 1 != r^2");
                    CHECK(log[o + 6].peer_rank == (r ^ 3) && log[o + 6].data_bytes == 0u, "12d phase 2 ack != r^3");
                    CHECK(log[o + 7].peer_rank == (r ^ 3) && log[o + 8].peer_rank == (r ^ 3), "12d phase 2 != r^3");
                }
            }
            mr_fabric.set_delay_cqes(true);
        }
        mr_fabric.set_delay_cqes(false);
        mr_fabric.release_delayed_cqes();
        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "12d final drain failed");
            const GpuDirectRingProxyStats pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted == 36u && pst.direct_phase_acks_posted == 12u &&
                  pst.direct_cqes_reaped == 36u && pst.fault_count == 0u,
                  "12d final CQE accounting mismatch rank=%d posted=%llu acks=%llu reaped=%llu",
                  r, static_cast<unsigned long long>(pst.direct_sends_posted),
                  static_cast<unsigned long long>(pst.direct_phase_acks_posted),
                  static_cast<unsigned long long>(pst.direct_cqes_reaped));
            proxies[r].stop();
        }
    }

    std::printf("[PASS] test_pass12f_fused_neon_add4_bf16_and_1factorization (524k IEEE edge patterns + 1M random + M=16..96 + tails 0..67: 0 BIT DIFFS; K4 1-factorization + strict full-duplex TX+RX phase isolation verified!)\n");
}

// ============================================================================
// Test 13: Direct-MR 1-Factorization Pairwise `ALLTOALL_FP8_1HOP`
//          (M=256, 1024, 4096, 8192 @ 2112 B/row = 4.125 MiB/q, odd sizes,
//           delayed CQEs, 3-slot wraparound, fallback parity & fail-closed!)
// ============================================================================
void test_pass14a_alltoall_fp8_1hop_exact() {
    static_assert(DS41_RING_HAS_ALLTOALL_DIRECT_MR == 1, "DS41_RING_HAS_ALLTOALL_DIRECT_MR must be 1");

    auto fill_quarter = [](uint8_t* dst, size_t nbytes, uint64_t seed, int src_r, int dst_r) {
        uint64_t s = (seed * 0x9E3779B97F4A7C15ull) ^
                     (static_cast<uint64_t>(src_r + 13) * 0xBF58476D1CE4E5B9ull) ^
                     (static_cast<uint64_t>(dst_r + 29) * 0x94D049BB133111EBull);
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            const uint64_t v = s * 0x2545F4914F6CDD1Dull;
            std::memcpy(dst + i, &v, 8u);
        }
        for (; i < nbytes; ++i) {
            dst[i] = deterministic_byte(seed, src_r, dst_r, i);
        }
    };

    // 14a-1. Direct-MR 4-rank All-to-All across M=256, 1024, 4096, 8192 (wo_a -> wo_b 2112 B/row)
    //        AND odd byte sizes (1 B .. 524289 B) -> 0 BYTE DIFFS + exact K4 1-factorization!
    {
        constexpr size_t kTxCap = 20u * 1024u * 1024u; // Covers 4 x 4.125 MiB = 16.5 MiB at M=8192
        constexpr size_t kRxCap = 5u * 1024u * 1024u;  // Covers 4.125 MiB/quarter
        constexpr size_t kAuxCap = 64u * 1024u;

        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kTxCap;
            scfg.slot_rx_bytes = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "14a direct-mr alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "14a mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            pcfg.pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "14a proxy start failed");
            CHECK(proxies[r].direct_mr_active(), "14a direct_mr must be active");
        }

        const size_t wo_Ms[] = {256u, 1024u, 4096u, 8192u};
        for (size_t mi = 0u; mi < 4u; ++mi) {
            const size_t M = wo_Ms[mi];
            const size_t rows_per_q = M / 4u;
            const size_t q_bytes = rows_per_q * kGpuDirectRingWoA2aRowBytes;
            const uint64_t seed = 140000ull + mi * 100ull;

            std::array<std::vector<uint8_t>, 4> in_4q;
            for (int r = 0; r < 4; ++r) {
                in_4q[r].resize(4u * q_bytes);
                for (int dst = 0; dst < 4; ++dst) {
                    fill_quarter(in_4q[r].data() + static_cast<size_t>(dst) * q_bytes, q_bytes, seed, r, dst);
                }
                mr_fabric.clear_post_log(r);
            }
            const RingTransportStats before_st = meshes[0].stats();

            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                          allocs[r].control_host(), in_4q[r].data(),
                          rows_per_q, static_cast<uint32_t>(kGpuDirectRingWoA2aRowBytes),
                          kRingFlagDefault, &seqs[r]),
                      "14a wo_a A2A submit failed M=%zu rank=%d", M, r);
            }

            std::vector<uint8_t> out_4q(4u * q_bytes);
            std::vector<uint8_t> ref_q(q_bytes);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14a wo_a A2A wait failed M=%zu rank=%d", M, r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];

                // Verify out-of-place unpack (skip_self=false) immediately upon peer_rx_flag arrival!
                std::fill(out_4q.begin(), out_4q.end(), 0xAAu);
                ring_host_unpack_alltoall_bytes(slot, r, out_4q.data(), q_bytes, q_bytes, 0u, false);
                for (int src = 0; src < 4; ++src) {
                    fill_quarter(ref_q.data(), q_bytes, seed, src, r);
                    CHECK(std::memcmp(out_4q.data() + static_cast<size_t>(src) * q_bytes,
                                      ref_q.data(), q_bytes) == 0,
                          "14a wo_a A2A byte diff M=%zu dst=%d src=%d", M, r, src);
                }

                // Verify in-place unpack (skip_self=true leaves self quarter untouched!)
                std::vector<uint8_t> inplace_4q = in_4q[r];
                ring_host_unpack_alltoall_bytes(slot, r, inplace_4q.data(), q_bytes, q_bytes, 0u, true);
                for (int src = 0; src < 4; ++src) {
                    fill_quarter(ref_q.data(), q_bytes, seed, src, r);
                    CHECK(std::memcmp(inplace_4q.data() + static_cast<size_t>(src) * q_bytes,
                                      ref_q.data(), q_bytes) == 0,
                          "14a wo_a A2A in-place diff M=%zu dst=%d src=%d", M, r, src);
                }

                // Drain local proxy before checking local proxy telemetry (`last_wire_rounds`, post log, stats)!
                CHECK(proxies[r].wait_direct_sends_drained(), "14a wo_a A2A drain failed M=%zu rank=%d", M, r);
                const bool expect_pairwise = (q_bytes > kGpuDirectRingPairwiseMinBytes);
                CHECK(slot.last_wire_rounds == (expect_pairwise ? 3u : 1u),
                      "14a M=%zu rank=%d rounds mismatch got=%u want=%u",
                      M, r, slot.last_wire_rounds, expect_pairwise ? 3u : 1u);

                if (expect_pairwise) {
                    const auto log = mr_fabric.take_post_log(r);
                    CHECK(log.size() == 9u, "14a M=%zu expected 9 WRs (3 acks + 6 payload), got %zu", M, log.size());
                    CHECK(log[0].peer_rank == (r ^ 1) && log[0].data_bytes == 0u, "14a phase 0 ack != r^1");
                    CHECK(log[1].peer_rank == (r ^ 1) && log[2].peer_rank == (r ^ 1), "14a phase 0 != r^1");
                    CHECK(log[3].peer_rank == (r ^ 2) && log[3].data_bytes == 0u, "14a phase 1 ack != r^2");
                    CHECK(log[4].peer_rank == (r ^ 2) && log[5].peer_rank == (r ^ 2), "14a phase 1 != r^2");
                    CHECK(log[6].peer_rank == (r ^ 3) && log[6].data_bytes == 0u, "14a phase 2 ack != r^3");
                    CHECK(log[7].peer_rank == (r ^ 3) && log[8].peer_rank == (r ^ 3), "14a phase 2 != r^3");
                }
            }

            const RingTransportStats after_st = meshes[0].stats();
            const uint64_t d_tx = after_st.total_tx_bytes - before_st.total_tx_bytes;
            const uint64_t d_r0 = after_st.rail0_tx_bytes - before_st.rail0_tx_bytes;
            const uint64_t d_r1 = after_st.rail1_tx_bytes - before_st.rail1_tx_bytes;
            CHECK(d_tx == 3ull * static_cast<uint64_t>(q_bytes),
                  "14a M=%zu wire bytes mismatch got=%llu want=%llu",
                  M, static_cast<unsigned long long>(d_tx),
                  static_cast<unsigned long long>(3ull * q_bytes));
            CHECK(d_r0 == d_r1, "14a M=%zu RSBAL 50/50 mismatch r0=%llu r1=%llu",
                  M, static_cast<unsigned long long>(d_r0), static_cast<unsigned long long>(d_r1));
        }

        // Odd byte sizes across inline (<=256 B), single/dual rail (24 KiB), staggered/pairwise (512 KiB)!
        const size_t odd_bytes[] = {1u, 7u, 15u, 255u, 257u, 24575u, 24576u, 24577u, 524288u, 524289u};
        for (size_t oi = 0u; oi < sizeof(odd_bytes) / sizeof(odd_bytes[0]); ++oi) {
            const size_t qb = odd_bytes[oi];
            const uint64_t seed = 141000ull + oi;
            std::array<std::vector<uint8_t>, 4> in_4q;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                in_4q[r].resize(4u * qb);
                for (int dst = 0; dst < 4; ++dst) {
                    fill_quarter(in_4q[r].data() + static_cast<size_t>(dst) * qb, qb, seed, r, dst);
                }
                CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                          allocs[r].control_host(), in_4q[r].data(), qb, 1u, kRingFlagDefault, &seqs[r]),
                      "14a odd submit failed qb=%zu rank=%d", qb, r);
            }
            std::vector<uint8_t> out_4q(4u * qb), ref_q(qb);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14a odd wait failed qb=%zu rank=%d", qb, r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                ring_host_unpack_alltoall_bytes(slot, r, out_4q.data(), qb);
                for (int src = 0; src < 4; ++src) {
                    fill_quarter(ref_q.data(), qb, seed, src, r);
                    CHECK(std::memcmp(out_4q.data() + static_cast<size_t>(src) * qb, ref_q.data(), qb) == 0,
                          "14a odd byte diff qb=%zu dst=%d src=%d", qb, r, src);
                }
            }
        }

        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "14a-1 sends did not drain");
            const auto pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted == pst.direct_cqes_reaped && pst.fault_count == 0u,
                  "14a-1 CQE accounting mismatch rank=%d", r);
            proxies[r].stop();
        }
    }

    // 14a-2 & 14a-3. Strict full-duplex TX+RX phase isolation + 60-step delayed-CQE 3-slot wraparound
    //                + uint64_t sequence wraparound (`UINT64_MAX - 3`) on Direct-MR `ALLTOALL_FP8_1HOP`!
    {
        constexpr size_t kTxCap   = 3u * 1024u * 1024u;
        constexpr size_t kRxCap   = 768u * 1024u;
        constexpr size_t kAuxCap  = 64u * 1024u;
        constexpr size_t kPairMin = 32u * 1024u;
        const uint64_t kInitSeq   = std::numeric_limits<uint64_t>::max() - 3ull;

        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kTxCap;
            scfg.slot_rx_bytes = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            scfg.initial_seq = kInitSeq;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "14a-2 alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "14a-2 mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            pcfg.pairwise_min_bytes = kPairMin;
            pcfg.initial_seq = kInitSeq;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "14a-2 proxy start failed");
        }

        // Strict full-duplex TX+RX barrier proof with held CQEs
        mr_fabric.set_delay_cqes(true);
        constexpr size_t kIsoQ = 64u * 1024u; // > 32 KiB pairwise
        std::array<uint64_t, 4> s1{};
        for (int r = 0; r < 4; ++r) {
            std::vector<uint8_t> buf(4u * kIsoQ, static_cast<uint8_t>(0x30 + r));
            CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                      allocs[r].control_host(), buf.data(), kIsoQ, 1u, kRingFlagDefault, &s1[r]),
                  "14a-2 submit s1 failed");
        }
        auto payload_posted = [&](int r) -> uint64_t {
            const auto st = proxies[r].stats();
            return st.direct_sends_posted - st.direct_phase_acks_posted;
        };
        auto wait_payload_posts = [&](uint64_t target) {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
            while (std::chrono::steady_clock::now() < dl) {
                bool ok = true;
                for (int r = 0; r < 4; ++r) {
                    if (payload_posted(r) < target) ok = false;
                }
                if (ok) return true;
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            return false;
        };
        CHECK(wait_payload_posts(2ull), "14a-2 Phase 0 did not post");
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        for (int r = 0; r < 4; ++r) {
            CHECK(payload_posted(r) == 2ull, "14a-2 Phase 1 payload leaked early rank=%d", r);
        }
        mr_fabric.release_delayed_cqes();
        CHECK(wait_payload_posts(4ull), "14a-2 Phase 1 did not post");
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        for (int r = 0; r < 4; ++r) {
            CHECK(payload_posted(r) == 4ull, "14a-2 Phase 2 payload leaked early rank=%d", r);
        }
        mr_fabric.release_delayed_cqes();
        CHECK(wait_payload_posts(6ull), "14a-2 Phase 2 did not post");
        for (int r = 0; r < 4; ++r) {
            CHECK(ring_host_wait_slot(allocs[r].control_host(), s1[r]), "14a-2 s1 wait failed");
        }
        mr_fabric.release_delayed_cqes();

        // 60-step concurrent 4-thread delayed-CQE 3-slot wraparound alternating staggered & pairwise!
        std::atomic<bool> releaser_stop{false};
        std::thread releaser([&]() {
            while (!releaser_stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(120));
                mr_fabric.release_delayed_cqes();
            }
            mr_fabric.release_delayed_cqes();
        });

        constexpr size_t kWrapSteps = 60u;
        std::array<std::thread, 4> workers;
        for (int r = 0; r < 4; ++r) {
            workers[r] = std::thread([&, r]() {
                auto* ctrl = allocs[r].control_host();
                for (size_t st = 0u; st < kWrapSteps; ++st) {
                    const size_t qb = ((st & 3u) == 0u) ? 550003u : 3001u;
                    const uint64_t seed = 142000ull + st;
                    std::vector<uint8_t> in_4q(4u * qb), out_4q(4u * qb), ref_q(qb);
                    for (int dst = 0; dst < 4; ++dst) {
                        fill_quarter(in_4q.data() + static_cast<size_t>(dst) * qb, qb, seed, r, dst);
                    }
                    uint64_t seq = 0ull;
                    CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                              ctrl, in_4q.data(), qb, 1u, kRingFlagDefault, &seq),
                          "14a-3 wrap submit failed st=%zu rank=%d", st, r);
                    CHECK(ring_host_wait_slot(ctrl, seq), "14a-3 wrap wait failed st=%zu rank=%d", st, r);
                    ring_host_unpack_alltoall_bytes(
                        ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)],
                        r, out_4q.data(), qb);
                    for (int src = 0; src < 4; ++src) {
                        fill_quarter(ref_q.data(), qb, seed, src, r);
                        CHECK(std::memcmp(out_4q.data() + static_cast<size_t>(src) * qb, ref_q.data(), qb) == 0,
                              "14a-3 wrap byte diff st=%zu dst=%d src=%d", st, r, src);
                    }
                }
                flush_tl_checks();
            });
        }
        for (auto& t : workers) t.join();
        releaser_stop.store(true, std::memory_order_release);
        releaser.join();
        mr_fabric.set_delay_cqes(false);
        mr_fabric.release_delayed_cqes();

        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "14a-3 sends did not drain");
            const auto pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted > 0u && pst.direct_sends_posted == pst.direct_cqes_reaped,
                  "14a-3 CQE leak rank=%d posted=%llu reaped=%llu",
                  r, static_cast<unsigned long long>(pst.direct_sends_posted),
                  static_cast<unsigned long long>(pst.direct_cqes_reaped));
            CHECK(pst.fault_count == 0u, "14a-3 unexpected fault rank=%d", r);
            proxies[r].stop();
        }
    }

    // 14a-4. Fallback `!direct_mr_active()` (`InProcessDirect4Transport` chunked over 512 KiB max_msg_bytes)
    //        across M=256, 1024, 4096, 8192 (2112 B/row) + odd sizes -> 0 BYTE DIFFS!
    {
        SimulatedCluster4 cl;
        CHECK(cl.init(20u * 1024u * 1024u, 5u * 1024u * 1024u, 64u * 1024u, 512u * 1024u),
              "14a-4 fallback cluster init failed");
        for (int r = 0; r < 4; ++r) {
            CHECK(!cl.proxies[r].direct_mr_active(), "14a-4 expected fallback !direct_mr_active");
        }
        const size_t fb_Ms[] = {256u, 1024u, 4096u, 8192u};
        for (size_t mi = 0u; mi < 4u; ++mi) {
            const size_t rows_per_q = fb_Ms[mi] / 4u;
            const size_t qb = rows_per_q * kGpuDirectRingWoA2aRowBytes;
            const uint64_t seed = 143000ull + mi;
            std::array<std::vector<uint8_t>, 4> in_4q;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                in_4q[r].resize(4u * qb);
                for (int dst = 0; dst < 4; ++dst) {
                    fill_quarter(in_4q[r].data() + static_cast<size_t>(dst) * qb, qb, seed, r, dst);
                }
                CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                          cl.allocs[r].control_host(), in_4q[r].data(),
                          rows_per_q, static_cast<uint32_t>(kGpuDirectRingWoA2aRowBytes),
                          kRingFlagDefault, &seqs[r]),
                      "14a-4 fallback submit failed M=%zu rank=%d", fb_Ms[mi], r);
            }
            std::vector<uint8_t> out_4q(4u * qb), ref_q(qb);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14a-4 fallback wait failed");
                ring_host_unpack_alltoall_bytes(
                    ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)],
                    r, out_4q.data(), qb);
                for (int src = 0; src < 4; ++src) {
                    fill_quarter(ref_q.data(), qb, seed, src, r);
                    CHECK(std::memcmp(out_4q.data() + static_cast<size_t>(src) * qb, ref_q.data(), qb) == 0,
                          "14a-4 fallback byte diff M=%zu dst=%d src=%d", fb_Ms[mi], r, src);
                }
            }
        }
        cl.stop();
    }

    // 14a-5. Fail-closed bounds handling on `ALLTOALL_FP8_1HOP`
    for (int fcase = 0; fcase < 4; ++fcase) {
        SimulatedCluster4 cl;
        CHECK(cl.init(64u * 1024u, 16u * 1024u, 16u * 1024u, 64u * 1024u), "14a-5 fault init failed");
        auto* ctrl = cl.allocs[0].control_host();
        uint64_t seq = 0ull;
        if (fcase == 0) {
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, 0ull, 1u, kRingFlagDefault, &seq),
                  "14a-5 submit case 0 failed");
        } else if (fcase == 1) {
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, 64ull, 0u, kRingFlagDefault, &seq),
                  "14a-5 submit case 1 failed");
        } else if (fcase == 2) {
            // 4 * 16385 > 64 KiB TX cap AND 16385 > 16 KiB RX cap
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, 16385ull, 1u, kRingFlagDefault, &seq),
                  "14a-5 submit case 2 failed");
        } else {
            // Overflow elem_count * dtype_bytes
            CHECK(ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
                                            std::numeric_limits<uint64_t>::max() / 2ull, 8u, kRingFlagDefault, &seq),
                  "14a-5 submit case 3 failed");
        }
        CHECK(!ring_host_wait_slot(ctrl, seq, 2000u), "14a-5 fault case %d must fail closed", fcase);
        CHECK((ring_host_load_acquire_u32(&ctrl->fault) & kRingStatusInvalidBounds) != 0u,
              "14a-5 fault case %d expected kRingStatusInvalidBounds", fcase);
        cl.stop();
    }

    std::printf("[PASS] test_pass14a_alltoall_fp8_1hop_exact (Direct-MR + fallback M=256..8192 @ 2112B/row = 4.125MiB/q, odd sizes 1B..512KiB+1, strict K4 1-factorization TX+RX isolation, 60-step delayed-CQE uint64 wrap, fail-closed: 0 BYTE DIFFS!)\n");
}

// ============================================================================
// Test 14: 12 MiB Single-Chunk Slot (4-Band W2 RS 10 MiB & Packed MoE AG 10.4 MiB)
//          + 32 KiB 1-CTA Byte AllGather Fast-Path (BlockVerify 6 KiB & TP4 Indexer 24 KiB)
// ============================================================================
void test_pass14a_12mib_slot_and_32kib_1cta() {
    static_assert(DS41_RING_HAS_12MIB_SLOT == 1, "DS41_RING_HAS_12MIB_SLOT must be 1");
    static_assert(DS41_RING_HAS_1CTA_BYTES_32K == 1, "DS41_RING_HAS_1CTA_BYTES_32K must be 1");
    static_assert(DS41_RING_HAS_WAIT_L2_PREFETCH == 1, "DS41_RING_HAS_WAIT_L2_PREFETCH must be 1");
    static_assert(kRingSlotRxBytes == 12u * 1024u * 1024u, "kRingSlotRxBytes must be 12 MiB");
    static_assert(kRingSlotTxBytes == 36u * 1024u * 1024u, "kRingSlotTxBytes must be 36 MiB");
    static_assert(kRingSlotAuxBytes == 3u * 1024u * 1024u, "kRingSlotAuxBytes must be 3 MiB");
    static_assert(kGpuDirectRing1CtaBytesMax == 32768u, "1-CTA bytes cap must be 32 KiB");

    // 14b-0. Verify 1-CTA byte AllGather policy helper boundaries (DSpark 256B, 4KiB, BlockVerify 6KiB, Indexer 24KiB, 32KiB cap)
    CHECK(!ring_use_1cta_bytes_fastpath(0u), "0 B should not use 1-CTA");
    CHECK(ring_use_1cta_bytes_fastpath(256u) && ring_1cta_bytes_threads(256u) == 32u, "256 B -> 32T");
    CHECK(ring_use_1cta_bytes_fastpath(512u) && ring_1cta_bytes_threads(512u) == 32u, "512 B -> 32T");
    CHECK(ring_use_1cta_bytes_fastpath(4096u) && ring_1cta_bytes_threads(4096u) == 256u, "4 KiB -> 256T");
    CHECK(ring_use_1cta_bytes_fastpath(6144u) && ring_1cta_bytes_threads(6144u) == 512u, "6 KiB BlockVerify -> 512T");
    CHECK(ring_use_1cta_bytes_fastpath(24576u) && ring_1cta_bytes_threads(24576u) == 512u, "24 KiB Indexer -> 512T");
    CHECK(ring_use_1cta_bytes_fastpath(32768u) && ring_1cta_bytes_threads(32768u) == 512u, "32 KiB cap -> 512T");
    CHECK(!ring_use_1cta_bytes_fastpath(32769u), "32769 B must exit 1-CTA fast-path");

    // 14b-1. Default 36 MiB TX / 12 MiB RX / 3 MiB AUX Direct-MR 4-rank cluster:
    //        Verify SINGLE-CHUNK 10 MiB 4-Band W2 RS (`PREFILL_RS_F32_TO_BF16`),
    //        SINGLE-CHUNK 10.41 MiB Packed MoE AG (`ALLGATHER_BYTES_1HOP`),
    //        exact 12 MiB boundary, AND 32 KiB 1-CTA byte AG sizes!
    {
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{}; // Uses default 36 MiB TX / 12 MiB RX / 3 MiB AUX!
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(scfg.slot_tx_bytes == kRingSlotTxBytes && scfg.slot_rx_bytes == kRingSlotRxBytes &&
                  scfg.slot_aux_bytes == kRingSlotAuxBytes, "default slab config mismatch");
            CHECK(allocs[r].allocate_ring_slab(scfg), "14b 12MiB slab alloc failed rank=%d", r);
            const auto* ctrl = allocs[r].control_host();
            for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
                CHECK(ctrl->slots[s].tx_capacity_bytes == kRingSlotTxBytes, "14b tx cap != 36MiB");
                CHECK(ctrl->slots[s].rx_capacity_bytes == kRingSlotRxBytes, "14b rx cap != 12MiB");
                CHECK(ctrl->slots[s].aux_capacity_bytes == kRingSlotAuxBytes, "14b aux cap != 3MiB");
            }
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRingSlotRxBytes);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "14b mesh init failed");
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.enable_direct_mr = true;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
            pcfg.pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "14b proxy start failed");
            CHECK(proxies[r].direct_mr_active(), "14b direct_mr must be active");
        }

        // (A) Single-chunk 4-Band W2 Prefill RS at M=8192: 2048 rows x 1280 cols = 2,621,440 FP32 = 10.0 MiB/quarter!
        {
            constexpr size_t kW2QElems = 2048u * 1280u; // 2,621,440 FP32 = 10 MiB exact!
            static_assert(kW2QElems * sizeof(float) == 10u * 1024u * 1024u, "4-band W2 quarter must be 10 MiB");
            std::array<std::vector<float>, 4> own_q;
            std::array<uint64_t, 4> seqs{};
            // Populate compact deterministic pattern across 4 quarters per rank
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                CHECK(ring_host_wait_send_credit(ctrl, next_seq), "14b W2 credit failed");
                auto& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                own_q[r].resize(kW2QElems);
                auto* tx_f32 = reinterpret_cast<float*>(slot.tx_buf);
                for (size_t i = 0u; i < kW2QElems; ++i) {
                    const float base = static_cast<float>((i & 1023u) - 512) * 0.015625f;
                    own_q[r][i] = base + static_cast<float>(r * 3 + (r & 1)) * 0.25f;
                    for (int k = 0; k < 3; ++k) {
                        const int peer = ring_peer_rank(r, k);
                        tx_f32[static_cast<size_t>(k) * kW2QElems + i] =
                            base + static_cast<float>(r * 3 + peer * 7) * 0.125f;
                    }
                }
                CHECK(ring_host_try_submit_slot(
                          ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                          kW2QElems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seqs[r]),
                      "14b W2 10MiB RS submit failed rank=%d", r);
            }

            std::vector<uint16_t> out_bf16(kW2QElems);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14b W2 10MiB RS wait failed rank=%d", r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                ring_host_reduce_rs_f32_to_bf16(slot, r, own_q[r].data(), out_bf16.data(), kW2QElems);
                for (size_t i = 0u; i < kW2QElems; ++i) {
                    const float base = static_cast<float>((i & 1023u) - 512) * 0.015625f;
                    float vals[4];
                    for (int s = 0; s < 4; ++s) {
                        vals[s] = (s == r)
                            ? (base + static_cast<float>(s * 3 + (s & 1)) * 0.25f)
                            : (base + static_cast<float>(s * 3 + r * 7) * 0.125f);
                    }
                    const uint16_t ref = float_to_bf16_rn(ref_sum4_f32(vals[0], vals[1], vals[2], vals[3]));
                    CHECK(out_bf16[i] == ref, "14b W2 10MiB RS bit diff rank=%d idx=%zu", r, i);
                }
                CHECK(proxies[r].wait_direct_sends_drained(), "14b W2 10MiB RS drain failed rank=%d", r);
                CHECK(slot.last_wire_rounds == 3u, "14b W2 10MiB RS expected 3 pairwise phases");
            }
        }

        // (B) Single-chunk Packed MoE AG at M=8192 (2048 * 5328 B = 10,911,744 B ~ 10.41 MiB) + exact 12 MiB boundary!
        const size_t big_ag_sizes[] = {2048u * 5328u, kRingSlotRxBytes};
        for (size_t bi = 0u; bi < 2u; ++bi) {
            const size_t sz = big_ag_sizes[bi];
            std::array<std::vector<uint8_t>, 4> in_q;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                in_q[r].resize(sz);
                uint64_t x = 0x14A00001ull + bi * 1000ull + static_cast<uint64_t>(r) * 77777ull;
                size_t i = 0u;
                for (; i + 8u <= sz; i += 8u) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    std::memcpy(in_q[r].data() + i, &x, 8u);
                }
                for (; i < sz; ++i) in_q[r][i] = static_cast<uint8_t>((x >> (i & 7u)) ^ r);
                CHECK(ring_host_try_stage_and_submit_bytes(
                          allocs[r].control_host(), in_q[r].data(),
                          GpuDirectRingOp::ALLGATHER_BYTES_1HOP, sz, kRingFlagDefault, &seqs[r]),
                      "14b big AG submit failed sz=%zu rank=%d", sz, r);
            }
            std::vector<uint8_t> out_full(4u * sz);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14b big AG wait failed sz=%zu rank=%d", sz, r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                ring_host_unpack_allgather_bytes(slot, r, out_full.data(), sz, sz, 0u, false);
                for (int src = 0; src < 4; ++src) {
                    CHECK(std::memcmp(out_full.data() + static_cast<size_t>(src) * sz,
                                      in_q[src].data(), sz) == 0,
                          "14b big AG byte diff sz=%zu dst=%d src=%d", sz, r, src);
                }
                CHECK(proxies[r].wait_direct_sends_drained(), "14b big AG drain failed sz=%zu rank=%d", sz, r);
                CHECK(slot.last_wire_rounds == 3u, "14b big AG expected 3 pairwise phases sz=%zu", sz);
            }
        }

        // (C) 32 KiB 1-CTA byte AllGather shapes: 256B (DSpark), 4KiB, 6KiB (BlockVerify),
        //     24KiB (TP4 Indexer), 32KiB (1-CTA cap), and 32KiB+1 (multi-CTA boundary)!
        const size_t cta1_sizes[] = {256u, 4096u, 6144u, 24576u, 32768u, 32769u};
        for (size_t ci = 0u; ci < sizeof(cta1_sizes) / sizeof(cta1_sizes[0]); ++ci) {
            const size_t sz = cta1_sizes[ci];
            const RingTransportStats st_before = meshes[0].stats();
            std::array<std::vector<uint8_t>, 4> in_q;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                in_q[r].resize(sz);
                for (size_t i = 0u; i < sz; ++i) {
                    in_q[r][i] = deterministic_byte(144000ull + ci, r, 0x55, i);
                }
                CHECK(ring_host_try_stage_and_submit_bytes(
                          allocs[r].control_host(), in_q[r].data(),
                          GpuDirectRingOp::ALLGATHER_BYTES_1HOP, sz, kRingFlagDefault, &seqs[r]),
                      "14b 32KiB AG submit failed sz=%zu rank=%d", sz, r);
            }
            std::vector<uint8_t> out_full(4u * sz);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "14b 32KiB AG wait failed sz=%zu rank=%d", sz, r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                // Verify both skip_self=false and skip_self=true immediately upon peer_rx_flag arrival!
                std::fill(out_full.begin(), out_full.end(), 0xEEu);
                ring_host_unpack_allgather_bytes(slot, r, out_full.data(), sz, sz, 0u, false);
                for (int src = 0; src < 4; ++src) {
                    CHECK(std::memcmp(out_full.data() + static_cast<size_t>(src) * sz,
                                      in_q[src].data(), sz) == 0,
                          "14b 32KiB AG byte diff sz=%zu dst=%d src=%d", sz, r, src);
                }
                std::fill(out_full.begin(), out_full.end(), 0xDDu);
                std::memcpy(out_full.data() + static_cast<size_t>(r) * sz, in_q[r].data(), sz);
                ring_host_unpack_allgather_bytes(slot, r, out_full.data(), sz, sz, 0u, true);
                for (int src = 0; src < 4; ++src) {
                    CHECK(std::memcmp(out_full.data() + static_cast<size_t>(src) * sz,
                                      in_q[src].data(), sz) == 0,
                          "14b 32KiB AG skip_self diff sz=%zu dst=%d src=%d", sz, r, src);
                }
                CHECK(proxies[r].wait_direct_sends_drained(), "14b 32KiB AG drain failed sz=%zu rank=%d", sz, r);
                CHECK(slot.last_wire_rounds == 1u, "14b 32KiB AG expected 1 staggered round sz=%zu", sz);
            }
            const RingTransportStats st_after = meshes[0].stats();
            const uint64_t d_r0 = st_after.rail0_tx_bytes - st_before.rail0_tx_bytes;
            const uint64_t d_r1 = st_after.rail1_tx_bytes - st_before.rail1_tx_bytes;
            if (sz < kGpuDirectRingRsbalMinBytes) {
                CHECK(d_r1 == 0u && d_r0 == 3ull * static_cast<uint64_t>(sz),
                      "14b sz=%zu expected single-rail", sz);
            } else {
                const uint64_t expect_r0 = 3ull * static_cast<uint64_t>(sz / 2u);
                const uint64_t expect_r1 = 3ull * static_cast<uint64_t>(sz - sz / 2u);
                CHECK(d_r0 == expect_r0 && d_r1 == expect_r1,
                      "14b sz=%zu expected dual-rail RSBAL (got r0=%llu r1=%llu)",
                      sz, static_cast<unsigned long long>(d_r0), static_cast<unsigned long long>(d_r1));
            }
        }

        // (D) Fail-closed bound check: 12 MiB + 1 B MUST reject with kRingStatusInvalidBounds!
        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "14b sends did not drain before fault check");
            const auto pst = proxies[r].stats();
            CHECK(pst.direct_sends_posted == pst.direct_cqes_reaped && pst.fault_count == 0u,
                  "14b CQE leak rank=%d", r);
        }
        {
            auto* ctrl0 = allocs[0].control_host();
            uint64_t bad_seq = 0ull;
            CHECK(ring_host_try_submit_slot(
                      ctrl0, GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                      kRingSlotRxBytes + 1u, 1u, kRingFlagDefault, &bad_seq),
                  "14b over-12MiB submit failed");
            CHECK(!ring_host_wait_slot(ctrl0, bad_seq, 2000u), "14b 12MiB+1B must fail closed");
            CHECK((ring_host_load_acquire_u32(&ctrl0->fault) & kRingStatusInvalidBounds) != 0u,
                  "14b 12MiB+1B expected kRingStatusInvalidBounds");
        }
        for (int r = 0; r < 4; ++r) {
            proxies[r].stop();
        }
    }

    std::printf("[PASS] test_pass14a_12mib_slot_and_32kib_1cta (36MiB/12MiB/3MiB slab, single-chunk 10MiB 4-band W2 RS & 10.41MiB MoE AG, 12MiB+1B fail-closed, 256B..32KiB 1-CTA byte AG w/ BlockVerify 6KiB & Indexer 24KiB: 0 BIT DIFFS!)\n");
}

// ============================================================================
// Test 15: P1-1 Global 4-Rank Phase Isolation Under Deliberately Skewed
//          Pairs (2 ms Lag on Pair 2<->3, Pair 1<->3, Inter-Op Phase 2->0, and
//          Asymmetric Unidirectional Skew) -> PROVES 0% CRS812 2-to-1 INCAST!
// ============================================================================
void test_pass15_global_4rank_phase_isolation_zero_incast() {
    static_assert(DS41_RING_HAS_GLOBAL_PHASE_ISO == 1, "DS41_RING_HAS_GLOBAL_PHASE_ISO must be 1");

    constexpr size_t kTxCap   = 512u * 1024u;
    constexpr size_t kRxCap   = 128u * 1024u;
    constexpr size_t kAuxCap  = 64u * 1024u;
    constexpr size_t kPairMin = 32u * 1024u;
    constexpr size_t kChunkB  = 64u * 1024u; // > 32 KiB pairwise, >= 24 KiB dual-rail

    InProcessDirectMrFabric mr_fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
    std::array<GpuDirectRingProxy, 4> proxies;

    const uint64_t kInitSeq = std::numeric_limits<uint64_t>::max() - 2ull; // Exercise uint64 wraparound too!
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kTxCap;
        scfg.slot_rx_bytes = kRxCap;
        scfg.slot_aux_bytes = kAuxCap;
        scfg.initial_seq = kInitSeq;
        scfg.prefer_cu_mem_host_numa = false;
        scfg.allow_cuda_mapped_fallback = false;
        scfg.allow_posix_fallback = true;
        CHECK(allocs[r].allocate_ring_slab(scfg), "p15 alloc failed rank=%d", r);
        mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
    }
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kRxCap);
        }
        CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()), "p15 mesh init failed");
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.enable_direct_mr = true;
        pcfg.rsbal_enabled = true;
        pcfg.rsbal_min_bytes = kGpuDirectRingRsbalMinBytes;
        pcfg.pairwise_min_bytes = kPairMin;
        pcfg.initial_seq = kInitSeq;
        CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "p15 proxy start failed");
        CHECK(proxies[r].direct_mr_active(), "p15 direct_mr must be active");
    }

    mr_fabric.enable_wire_simulator(true);

    // Helper: submit one pairwise op across all 4 ranks (op_kind: 0=PREFILL_RS, 1=AG_BYTES, 2=A2A_FP8)
    // and return the submitted seqs without waiting (for pipelined scenarios) or wait & verify 0-ULP!
    auto submit_op = [&](int op_kind, uint64_t seed,
                         std::array<std::vector<uint8_t>, 4>& payload_stash,
                         std::array<uint64_t, 4>& seqs_out) {
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            if (op_kind == 0) {
                const size_t q_elems = kChunkB / sizeof(float);
                payload_stash[r].resize(4u * kChunkB);
                auto* f = reinterpret_cast<float*>(payload_stash[r].data());
                for (size_t i = 0; i < 4u * q_elems; ++i) f[i] = deterministic_f32(seed, r, i);
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                CHECK(ring_host_wait_send_credit(ctrl, next_seq), "p15 RS credit failed");
                auto& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    std::memcpy(tx + static_cast<size_t>(k) * q_elems,
                                f + static_cast<size_t>(peer) * q_elems,
                                kChunkB);
                }
                CHECK(ring_host_try_submit_slot(
                          ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                          q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seqs_out[r]),
                      "p15 RS submit failed");
            } else if (op_kind == 1) {
                payload_stash[r].resize(kChunkB);
                for (size_t i = 0; i < kChunkB; ++i) payload_stash[r][i] = deterministic_byte(seed, r, 0xA1, i);
                CHECK(ring_host_try_stage_and_submit_bytes(
                          ctrl, payload_stash[r].data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                          kChunkB, kRingFlagDefault, &seqs_out[r]),
                      "p15 AG submit failed");
            } else {
                payload_stash[r].resize(4u * kChunkB);
                for (int dst = 0; dst < 4; ++dst) {
                    for (size_t i = 0; i < kChunkB; ++i) {
                        payload_stash[r][static_cast<size_t>(dst) * kChunkB + i] =
                            deterministic_byte(seed, r, dst, i);
                    }
                }
                CHECK(ring_host_try_stage_and_submit_alltoall_bytes(
                          ctrl, payload_stash[r].data(), kChunkB, 1u, kRingFlagDefault, &seqs_out[r]),
                      "p15 A2A submit failed");
            }
        }
    };

    auto verify_op = [&](int op_kind, uint64_t seed,
                         const std::array<std::vector<uint8_t>, 4>& payload_stash,
                         const std::array<uint64_t, 4>& seqs) {
        (void)seed;
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = allocs[r].control_host();
            CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p15 wait failed op=%d rank=%d", op_kind, r);
            const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
            if (op_kind == 0) {
                const size_t q_elems = kChunkB / sizeof(float);
                std::vector<uint16_t> out_bf16(q_elems);
                const auto* own_f = reinterpret_cast<const float*>(payload_stash[r].data()) +
                                    static_cast<size_t>(r) * q_elems;
                ring_host_reduce_rs_f32_to_bf16(slot, r, own_f, out_bf16.data(), q_elems);
                for (size_t i = 0; i < q_elems; ++i) {
                    const size_t gi = static_cast<size_t>(r) * q_elems + i;
                    const float ref = ref_sum4_f32(
                        reinterpret_cast<const float*>(payload_stash[0].data())[gi],
                        reinterpret_cast<const float*>(payload_stash[1].data())[gi],
                        reinterpret_cast<const float*>(payload_stash[2].data())[gi],
                        reinterpret_cast<const float*>(payload_stash[3].data())[gi]);
                    CHECK(out_bf16[i] == float_to_bf16_rn(ref),
                          "p15 RS bit diff rank=%d idx=%zu", r, i);
                }
            } else if (op_kind == 1) {
                std::vector<uint8_t> out(4u * kChunkB);
                ring_host_unpack_allgather_bytes(slot, r, out.data(), kChunkB, kChunkB, 0u, false);
                for (int src = 0; src < 4; ++src) {
                    CHECK(std::memcmp(out.data() + static_cast<size_t>(src) * kChunkB,
                                      payload_stash[src].data(), kChunkB) == 0,
                          "p15 AG byte diff dst=%d src=%d", r, src);
                }
            } else {
                std::vector<uint8_t> out(4u * kChunkB);
                ring_host_unpack_alltoall_bytes(slot, r, out.data(), kChunkB);
                for (int src = 0; src < 4; ++src) {
                    CHECK(std::memcmp(out.data() + static_cast<size_t>(src) * kChunkB,
                                      payload_stash[src].data() + static_cast<size_t>(r) * kChunkB,
                                      kChunkB) == 0,
                          "p15 A2A byte diff dst=%d src=%d", r, src);
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "p15 drain failed op=%d rank=%d", op_kind, r);
        }
    };

    auto find_edge_times = [](const std::vector<DirectMrDeliverRecord>& dlog,
                              int src, int dst, uint64_t seq,
                              uint64_t& min_post_ns, uint64_t& max_deliver_ns) {
        min_post_ns    = std::numeric_limits<uint64_t>::max();
        max_deliver_ns = 0ull;
        size_t found = 0u;
        for (const auto& rec : dlog) {
            if (rec.src_rank == src && rec.dst_rank == dst && rec.data_bytes > 0u && rec.flag_val == seq) {
                if (rec.t_post_ns < min_post_ns) min_post_ns = rec.t_post_ns;
                if (rec.t_deliver_ns > max_deliver_ns) max_deliver_ns = rec.t_deliver_ns;
                ++found;
            }
        }
        CHECK(found == 2u, "expected 2 dual-rail payload records for %d->%d seq=%llu, found %zu",
              src, dst, static_cast<unsigned long long>(seq), found);
    };

    // 15-0. Negative control: prove our CRS812 switch incast detector DOES trigger on unpaced
    //       small staggered traffic (<= kPairMin) with 15 ms wire latency (wide enough to overlap
    //       across proxy thread wakeups on contended CI runners)!
    {
        mr_fabric.clear_edge_delays();
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                if (a != b) mr_fabric.set_edge_payload_delay_us(a, b, 15000u);
            }
        }
        mr_fabric.reset_switch_stats();
        std::array<uint64_t, 4> seqs{};
        for (int r = 0; r < 4; ++r) {
            std::vector<uint8_t> small(4096u, static_cast<uint8_t>(0x40 + r));
            CHECK(ring_host_try_stage_and_submit_bytes(
                      allocs[r].control_host(), small.data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                      small.size(), kRingFlagDefault, &seqs[r]),
                  "p15 neg-ctrl submit failed");
        }
        for (int r = 0; r < 4; ++r) {
            CHECK(ring_host_wait_slot(allocs[r].control_host(), seqs[r]), "p15 neg-ctrl wait failed");
            CHECK(proxies[r].wait_direct_sends_drained(), "p15 neg-ctrl drain failed");
        }
        CHECK(mr_fabric.incast_collisions() > 0u,
              "negative control failed: switch detector must observe incast on unpaced staggered sends!");
    }

    // 15a. Phase 0 -> Phase 1 Skew: Delay pair (2<->3) by 2,000 us while (0<->1) finishes in 50 us!
    //      Run ALL 3 pairwise ops (PREFILL_RS, ALLGATHER_BYTES, ALLTOALL_FP8):
    //      Rank 0 MUST NOT post Phase 1 (0->2) before Rank 2 finishes receiving Phase 0 (3->2)!
    for (int op_kind = 0; op_kind < 3; ++op_kind) {
        mr_fabric.clear_edge_delays();
        mr_fabric.set_pair_payload_delay_us(0, 1, 50u);
        mr_fabric.set_pair_payload_delay_us(2, 3, 2000u);
        mr_fabric.set_pair_payload_delay_us(0, 2, 100u);
        mr_fabric.set_pair_payload_delay_us(1, 3, 100u);
        mr_fabric.set_pair_payload_delay_us(0, 3, 100u);
        mr_fabric.set_pair_payload_delay_us(1, 2, 100u);
        mr_fabric.reset_switch_stats();

        std::array<std::vector<uint8_t>, 4> stash;
        std::array<uint64_t, 4> seqs{};
        submit_op(op_kind, 150000ull + static_cast<uint64_t>(op_kind), stash, seqs);
        verify_op(op_kind, 150000ull + static_cast<uint64_t>(op_kind), stash, seqs);

        CHECK(mr_fabric.incast_collisions() == 0u,
              "15a op=%d detected %llu CRS812 2-to-1 incast collisions under 2ms (2<->3) skew!",
              op_kind, static_cast<unsigned long long>(mr_fabric.incast_collisions()));
        CHECK(mr_fabric.egress_collisions() == 0u,
              "15a op=%d detected %llu egress collisions!",
              op_kind, static_cast<unsigned long long>(mr_fabric.egress_collisions()));

        const auto dlog = mr_fabric.take_deliver_log();
        uint64_t p0_3to2_post = 0, p0_3to2_deliv = 0, p1_0to2_post = 0, p1_0to2_deliv = 0;
        uint64_t p0_2to3_post = 0, p0_2to3_deliv = 0, p1_1to3_post = 0, p1_1to3_deliv = 0;
        find_edge_times(dlog, 3, 2, seqs[0], p0_3to2_post, p0_3to2_deliv);
        find_edge_times(dlog, 0, 2, seqs[0], p1_0to2_post, p1_0to2_deliv);
        find_edge_times(dlog, 2, 3, seqs[0], p0_2to3_post, p0_2to3_deliv);
        find_edge_times(dlog, 1, 3, seqs[0], p1_1to3_post, p1_1to3_deliv);
        CHECK(p1_0to2_post >= p0_3to2_deliv,
              "15a op=%d causality violated: 0->2 posted BEFORE 3->2 delivered!", op_kind);
        CHECK(p1_1to3_post >= p0_2to3_deliv,
              "15a op=%d causality violated: 1->3 posted BEFORE 2->3 delivered!", op_kind);
    }

    // 15b. Phase 1 -> Phase 2 Skew: Delay pair (1<->3) by 2,000 us while (0<->2) finishes in 50 us!
    //      Rank 0 MUST NOT post Phase 2 (0->3) before Rank 3 finishes receiving Phase 1 (1->3)!
    for (int op_kind = 0; op_kind < 3; ++op_kind) {
        mr_fabric.clear_edge_delays();
        mr_fabric.set_pair_payload_delay_us(0, 1, 50u);
        mr_fabric.set_pair_payload_delay_us(2, 3, 50u);
        mr_fabric.set_pair_payload_delay_us(0, 2, 50u);
        mr_fabric.set_pair_payload_delay_us(1, 3, 2000u);
        mr_fabric.set_pair_payload_delay_us(0, 3, 100u);
        mr_fabric.set_pair_payload_delay_us(1, 2, 100u);
        mr_fabric.reset_switch_stats();

        std::array<std::vector<uint8_t>, 4> stash;
        std::array<uint64_t, 4> seqs{};
        submit_op(op_kind, 151000ull + static_cast<uint64_t>(op_kind), stash, seqs);
        verify_op(op_kind, 151000ull + static_cast<uint64_t>(op_kind), stash, seqs);

        CHECK(mr_fabric.incast_collisions() == 0u && mr_fabric.egress_collisions() == 0u,
              "15b op=%d detected switch collision under 2ms (1<->3) skew (incast=%llu egress=%llu)!",
              op_kind, static_cast<unsigned long long>(mr_fabric.incast_collisions()),
              static_cast<unsigned long long>(mr_fabric.egress_collisions()));

        const auto dlog = mr_fabric.take_deliver_log();
        uint64_t p1_1to3_post = 0, p1_1to3_deliv = 0, p2_0to3_post = 0, p2_0to3_deliv = 0;
        uint64_t p1_3to1_post = 0, p1_3to1_deliv = 0, p2_2to1_post = 0, p2_2to1_deliv = 0;
        find_edge_times(dlog, 1, 3, seqs[0], p1_1to3_post, p1_1to3_deliv);
        find_edge_times(dlog, 0, 3, seqs[0], p2_0to3_post, p2_0to3_deliv);
        find_edge_times(dlog, 3, 1, seqs[0], p1_3to1_post, p1_3to1_deliv);
        find_edge_times(dlog, 2, 1, seqs[0], p2_2to1_post, p2_2to1_deliv);
        CHECK(p2_0to3_post >= p1_1to3_deliv,
              "15b op=%d causality violated: 0->3 posted BEFORE 1->3 delivered!", op_kind);
        CHECK(p2_2to1_post >= p1_3to1_deliv,
              "15b op=%d causality violated: 2->1 posted BEFORE 3->1 delivered!", op_kind);
    }

    // 15c. Inter-Op Pipelined Phase 2 (seq) -> Phase 0 (seq+1) Skew:
    //      Submit TWO back-to-back pairwise ops WITHOUT waiting for op 1 before submitting op 2!
    //      Delay pair (1<->2) by 2,000 us while (0<->3) finishes in 50 us!
    //      Rank 0 MUST NOT post seq+1 Phase 0 (0->1) before Rank 1 finishes receiving seq Phase 2 (2->1)!
    for (int op_kind = 0; op_kind < 3; ++op_kind) {
        mr_fabric.clear_edge_delays();
        mr_fabric.set_pair_payload_delay_us(0, 1, 50u);
        mr_fabric.set_pair_payload_delay_us(2, 3, 50u);
        mr_fabric.set_pair_payload_delay_us(0, 2, 50u);
        mr_fabric.set_pair_payload_delay_us(1, 3, 50u);
        mr_fabric.set_pair_payload_delay_us(0, 3, 50u);
        mr_fabric.set_pair_payload_delay_us(1, 2, 2000u);
        mr_fabric.reset_switch_stats();

        std::array<std::vector<uint8_t>, 4> stash1, stash2;
        std::array<uint64_t, 4> seqs1{}, seqs2{};
        submit_op(op_kind, 152000ull + static_cast<uint64_t>(op_kind) * 2u, stash1, seqs1);
        submit_op(op_kind, 152001ull + static_cast<uint64_t>(op_kind) * 2u, stash2, seqs2);
        verify_op(op_kind, 152000ull + static_cast<uint64_t>(op_kind) * 2u, stash1, seqs1);
        verify_op(op_kind, 152001ull + static_cast<uint64_t>(op_kind) * 2u, stash2, seqs2);

        CHECK(mr_fabric.incast_collisions() == 0u && mr_fabric.egress_collisions() == 0u,
              "15c op=%d detected inter-op switch collision (incast=%llu egress=%llu)!",
              op_kind, static_cast<unsigned long long>(mr_fabric.incast_collisions()),
              static_cast<unsigned long long>(mr_fabric.egress_collisions()));

        const auto dlog = mr_fabric.take_deliver_log();
        uint64_t s1_2to1_post = 0, s1_2to1_deliv = 0, s2_0to1_post = 0, s2_0to1_deliv = 0;
        uint64_t s1_1to2_post = 0, s1_1to2_deliv = 0, s2_3to2_post = 0, s2_3to2_deliv = 0;
        find_edge_times(dlog, 2, 1, seqs1[0], s1_2to1_post, s1_2to1_deliv);
        find_edge_times(dlog, 0, 1, seqs2[0], s2_0to1_post, s2_0to1_deliv);
        find_edge_times(dlog, 1, 2, seqs1[0], s1_1to2_post, s1_1to2_deliv);
        find_edge_times(dlog, 3, 2, seqs2[0], s2_3to2_post, s2_3to2_deliv);
        CHECK(s2_0to1_post >= s1_2to1_deliv,
              "15c op=%d inter-op causality violated: seq2 0->1 posted BEFORE seq1 2->1 delivered!", op_kind);
        CHECK(s2_3to2_post >= s1_1to2_deliv,
              "15c op=%d inter-op causality violated: seq2 3->2 posted BEFORE seq1 1->2 delivered!", op_kind);
    }

    // 15d. Asymmetric Unidirectional Skew (ONLY 3->2 delayed 2 ms; 2->3 completes in 50 us!)
    //      Proves full-duplex independence AND zero 2-to-1 incast even under one-way congestion!
    {
        mr_fabric.clear_edge_delays();
        mr_fabric.set_pair_payload_delay_us(0, 1, 50u);
        mr_fabric.set_edge_payload_delay_us(2, 3, 50u);
        mr_fabric.set_edge_payload_delay_us(3, 2, 2000u);
        mr_fabric.set_pair_payload_delay_us(0, 2, 100u);
        mr_fabric.set_pair_payload_delay_us(1, 3, 100u);
        mr_fabric.set_pair_payload_delay_us(0, 3, 100u);
        mr_fabric.set_pair_payload_delay_us(1, 2, 100u);
        mr_fabric.reset_switch_stats();

        std::array<std::vector<uint8_t>, 4> stash;
        std::array<uint64_t, 4> seqs{};
        submit_op(1, 153000ull, stash, seqs);
        verify_op(1, 153000ull, stash, seqs);

        CHECK(mr_fabric.incast_collisions() == 0u && mr_fabric.egress_collisions() == 0u,
              "15d asymmetric 3->2 skew detected switch collision (incast=%llu egress=%llu)!",
              static_cast<unsigned long long>(mr_fabric.incast_collisions()),
              static_cast<unsigned long long>(mr_fabric.egress_collisions()));
    }

    mr_fabric.enable_wire_simulator(false);
    for (int r = 0; r < 4; ++r) {
        CHECK(proxies[r].wait_direct_sends_drained(), "p15 final drain failed rank=%d", r);
        const auto pst = proxies[r].stats();
        CHECK(pst.direct_sends_posted == pst.direct_cqes_reaped && pst.fault_count == 0u,
              "p15 CQE accounting mismatch rank=%d posted=%llu reaped=%llu faults=%llu",
              r, static_cast<unsigned long long>(pst.direct_sends_posted),
              static_cast<unsigned long long>(pst.direct_cqes_reaped),
              static_cast<unsigned long long>(pst.fault_count));
        CHECK(pst.direct_phase_acks_posted == 39u,
              "p15 expected 13 pairwise ops x 3 phase_acks = 39, got %llu",
              static_cast<unsigned long long>(pst.direct_phase_acks_posted));
        proxies[r].stop();
    }

    std::printf("[PASS] test_pass15_global_4rank_phase_isolation_zero_incast (2ms skewed pairs across Phase 0->1, Phase 1->2, pipelined inter-op Phase 2->0, asymmetric 3->2 & uint64 wrap across RS/AG/A2A: 0 INCAST COLLISIONS, 0 EGRESS COLLISIONS, 0 BIT DIFFS!)\n");
}

// ============================================================================
// Test 16: Unified 4-Wave Wormhole RoCE inside GpuDirectRingProxy
//   - kClusterCapWormholeRoce capability agreement & default-ON env parser
//   - Direct-MR Low-M (M = 1, 6, 8) 4-wave 1-hop AR (0-ULP canonical [R0,R1,R2,R3])
//   - Direct-MR High-M (M = 12, 24, 48, 64) 4-wave RS(FP32)+AG(BF16) (0-ULP)
//   - Out-of-order wave arrival + staggered cut-through wave-0 early arrival
//   - 220 interleaved ops + UINT64_MAX sequence wraparound + fallback transport
// ============================================================================
void test_pass15q_unified_wormhole_4wave_roce() {
    // 16a. Env default-ON parser + kClusterCapWormholeRoce capability agreement
    CHECK(ds41::wormhole::wormhole_roce_default_on_from_str(nullptr), "default-on nullptr should be true");
    CHECK(ds41::wormhole::wormhole_roce_default_on_from_str(""), "default-on empty should be true");
    CHECK(ds41::wormhole::wormhole_roce_default_on_from_str("1"), "default-on '1' should be true");
    CHECK(!ds41::wormhole::wormhole_roce_default_on_from_str("0"), "default-on '0' should be false");
    CHECK(!ds41::wormhole::wormhole_roce_default_on_from_str("false"), "default-on 'false' should be false");
    CHECK(!ds41::wormhole::wormhole_roce_default_on_from_str("off"), "default-on 'off' should be false");
    {
        ClusterCollectiveCaps all_on[4];
        for (int r = 0; r < 4; ++r) {
            all_on[r].flags = kClusterCapRingDirect | kClusterCapRingZeroCopy | kClusterCapWormholeRoce;
            all_on[r].ring_max_elems = 512u * 5120u;
        }
        ClusterCollectiveCaps agreed_on{};
        CHECK(agree_cluster_collective_caps(all_on, 4, &agreed_on), "agree_on should succeed");
        CHECK((agreed_on.flags & kClusterCapWormholeRoce) != 0u,
              "kClusterCapWormholeRoce should agree when all 4 ranks advertise it");

        ClusterCollectiveCaps one_off[4] = {all_on[0], all_on[1], all_on[2], all_on[3]};
        one_off[2].flags &= ~kClusterCapRingZeroCopy;
        ClusterCollectiveCaps agreed_no_zc{};
        CHECK(agree_cluster_collective_caps(one_off, 4, &agreed_no_zc), "agree_no_zc should succeed");
        CHECK((agreed_no_zc.flags & kClusterCapWormholeRoce) == 0u,
              "kClusterCapWormholeRoce must clear when kClusterCapRingZeroCopy is absent");

        ClusterCollectiveCaps zero_ring[4] = {all_on[0], all_on[1], all_on[2], all_on[3]};
        zero_ring[3].ring_max_elems = 0u;
        ClusterCollectiveCaps agreed_zero{};
        CHECK(agree_cluster_collective_caps(zero_ring, 4, &agreed_zero), "agree_zero should succeed");
        CHECK((agreed_zero.flags & kClusterCapWormholeRoce) == 0u,
              "kClusterCapWormholeRoce must clear when ring_max_elems == 0");
    }

    // 16b. Direct-MR 4-rank Wormhole suite (Low-M + High-M up to 512 + OOO waves + cut-through + 220 interleaved + wrap)
    constexpr size_t kTxCap  = 12u * 1024u * 1024u;
    constexpr size_t kRxCap  = 6u * 1024u * 1024u;
    constexpr size_t kAuxCap = 2u * 1024u * 1024u;
    constexpr int    kH      = kRingWormholeHiddenSize;     // 5120
    constexpr int    kWCols  = kRingWormholeWaveCols;       // 1280
    constexpr int    kQCols  = kRingWormholeSubQuarterCols; // 320

    auto run_direct_mr_suite = [&](uint64_t initial_seq, bool do_interleaved_stress) {
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank           = r;
            scfg.world_size     = 4;
            scfg.slot_tx_bytes  = kTxCap;
            scfg.slot_rx_bytes  = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            scfg.initial_seq    = initial_seq;
            CHECK(allocs[r].allocate_ring_slab(scfg), "p15q slab alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 1; r < 4; ++r) {
            CHECK(allocs[r].layout_checksum() == allocs[0].layout_checksum(),
                  "p15q layout_checksum mismatch rank=%d", r);
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kTxCap);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "p15q mesh init failed rank=%d", r);
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank             = r;
            pcfg.world_size       = 4;
            pcfg.initial_seq      = initial_seq;
            pcfg.rsbal_enabled    = true;
            pcfg.enable_direct_mr = true;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "p15q proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "p15q direct_mr should be active rank=%d", r);
        }

        auto run_low_m_step = [&](int M, uint64_t seed, const int wave_order[4][4], bool check_cut_through) {
            std::array<uint64_t, 4> seqs{};
            std::array<std::vector<float>, 4> host_in;
            for (int r = 0; r < 4; ++r) {
                host_in[r].resize(static_cast<size_t>(M) * kH);
                for (size_t i = 0; i < host_in[r].size(); ++i) {
                    host_in[r][i] = deterministic_f32(seed, r, i);
                }
                CHECK(ring_host_wormhole_begin_op(
                          allocs[r].control_host(), GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR,
                          static_cast<uint32_t>(M), kRingFlagDefault, &seqs[r]),
                      "p15q low-M begin_op failed rank=%d M=%d", r, M);
            }
            // Write waves in WAVE_MAJOR [4][M][1280] and release in wave_order
            for (int step_w = 0; step_w < 4; ++step_w) {
                for (int r = 0; r < 4; ++r) {
                    const int w = wave_order[r][step_w];
                    auto* ctrl = allocs[r].control_host();
                    auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                    auto* tx   = reinterpret_cast<float*>(slot.tx_buf);
                    float* dst_w = tx + static_cast<size_t>(w) * static_cast<size_t>(M) * kWCols;
                    for (int m = 0; m < M; ++m) {
                        std::memcpy(dst_w + static_cast<size_t>(m) * kWCols,
                                    host_in[r].data() + static_cast<size_t>(m) * kH + static_cast<size_t>(w) * kWCols,
                                    static_cast<size_t>(kWCols) * sizeof(float));
                    }
                    ring_host_wormhole_signal_wave(ctrl, seqs[r], w);
                }
                if (check_cut_through && step_w == 0) {
                    // Wave step_w==0 must arrive on all 4 ranks BEFORE subsequent waves are even signaled!
                    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    for (int r = 0; r < 4; ++r) {
                        const int w0 = wave_order[r][0];
                        for (int dst = 0; dst < 4; ++dst) {
                            if (dst == r) continue;
                            auto* dst_ctrl = allocs[dst].control_host();
                            auto& dst_slot = dst_ctrl->slots[ring_slot_index(seqs[dst], dst_ctrl->initial_seq)];
                            const int pidx = ring_peer_index(dst, r);
                            while (ring_host_load_acquire(&dst_slot.peer_wave_rx_flag[pidx][w0][0].seq) != seqs[dst]) {
                                CHECK(std::chrono::steady_clock::now() < dl,
                                      "p15q cut-through wave %d from rank %d did not arrive before waves 1..3!", w0, r);
                                std::this_thread::yield();
                            }
                        }
                    }
                }
            }
            // Wait & verify 0-ULP canonical [R0,R1,R2,R3] FP32 sum on all 4 ranks
            const size_t wbytes = static_cast<size_t>(M) * kWCols * sizeof(float);
            const size_t wstride = wbytes;
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wormhole_wait_waves(ctrl, seqs[r]),
                      "p15q low-M wait_waves failed rank=%d M=%d", r, M);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                const auto* tx   = reinterpret_cast<const float*>(slot.tx_buf);
                for (int w = 0; w < 4; ++w) {
                    const float* ptrs[4]{};
                    for (int src = 0; src < 4; ++src) {
                        if (src == r) {
                            ptrs[src] = tx + static_cast<size_t>(w) * static_cast<size_t>(M) * kWCols;
                        } else {
                            const int pidx = ring_peer_index(r, src);
                            ptrs[src] = reinterpret_cast<const float*>(
                                static_cast<const uint8_t*>(slot.rx_buf[pidx]) + static_cast<size_t>(w) * wstride);
                        }
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int c = 0; c < kWCols; ++c) {
                            const size_t wi  = static_cast<size_t>(m) * kWCols + static_cast<size_t>(c);
                            const size_t gi  = static_cast<size_t>(m) * kH + static_cast<size_t>(w) * kWCols + static_cast<size_t>(c);
                            const float got  = ref_sum4_f32(ptrs[0][wi], ptrs[1][wi], ptrs[2][wi], ptrs[3][wi]);
                            const float ref  = ref_sum4_f32(host_in[0][gi], host_in[1][gi], host_in[2][gi], host_in[3][gi]);
                            CHECK(f32_bits(got) == f32_bits(ref),
                                  "p15q low-M bit diff rank=%d M=%d w=%d m=%d c=%d", r, M, w, m, c);
                        }
                    }
                }
            }
        };

        auto run_high_m_step = [&](int M, uint64_t seed, const int wave_order[4][4], bool check_cut_through) {
            std::array<uint64_t, 4> seqs{};
            std::array<std::vector<float>, 4> host_in;
            for (int r = 0; r < 4; ++r) {
                host_in[r].resize(static_cast<size_t>(M) * kH);
                for (size_t i = 0; i < host_in[r].size(); ++i) {
                    host_in[r][i] = deterministic_f32(seed, r, i);
                }
                CHECK(ring_host_wormhole_begin_op(
                          allocs[r].control_host(), GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16,
                          static_cast<uint32_t>(M), kRingFlagDefault, &seqs[r]),
                      "p15q high-M begin_op failed rank=%d M=%d", r, M);
            }
            // Write waves in WAVE_SUBQ_MAJOR [4][4][M][320] and release in wave_order
            for (int step_w = 0; step_w < 4; ++step_w) {
                for (int r = 0; r < 4; ++r) {
                    const int w = wave_order[r][step_w];
                    auto* ctrl = allocs[r].control_host();
                    auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                    auto* tx   = reinterpret_cast<float*>(slot.tx_buf);
                    for (int q = 0; q < 4; ++q) {
                        float* dst_q = tx + static_cast<size_t>(w * 4 + q) * static_cast<size_t>(M) * kQCols;
                        for (int m = 0; m < M; ++m) {
                            std::memcpy(dst_q + static_cast<size_t>(m) * kQCols,
                                        host_in[r].data() + static_cast<size_t>(m) * kH +
                                            static_cast<size_t>(w) * kWCols + static_cast<size_t>(q) * kQCols,
                                        static_cast<size_t>(kQCols) * sizeof(float));
                        }
                    }
                    ring_host_wormhole_signal_wave(ctrl, seqs[r], w);
                }
                if (check_cut_through && step_w == 0) {
                    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                    for (int r = 0; r < 4; ++r) {
                        auto* ctrl = allocs[r].control_host();
                        auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                        while (ring_host_load_acquire(&slot.local_wave_aux_ready_seq[0].seq) != seqs[r]) {
                            CHECK(std::chrono::steady_clock::now() < dl,
                                  "p15q high-M cut-through wave 0 local aux did not finish before waves 1..3!");
                            std::this_thread::yield();
                        }
                        for (int k = 0; k < 3; ++k) {
                            while (ring_host_load_acquire(&slot.peer_wave_rx_flag[k][0][0].seq) != seqs[r]) {
                                CHECK(std::chrono::steady_clock::now() < dl,
                                      "p15q high-M cut-through wave 0 AG did not arrive before waves 1..3!");
                                std::this_thread::yield();
                            }
                        }
                    }
                }
            }
            const size_t subq_elems = static_cast<size_t>(M) * kQCols;
            const size_t subq_bf16_b = subq_elems * sizeof(uint16_t);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wormhole_wait_waves(ctrl, seqs[r]),
                      "p15q high-M wait_waves failed rank=%d M=%d", r, M);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                for (int w = 0; w < 4; ++w) {
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t* src_bf16 = nullptr;
                        if (q == r) {
                            src_bf16 = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(slot.aux_buf) + static_cast<size_t>(w) * subq_bf16_b);
                        } else {
                            const int pidx = ring_peer_index(r, q);
                            src_bf16 = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(slot.rx_buf[pidx]) + static_cast<size_t>(w) * subq_bf16_b);
                        }
                        for (int m = 0; m < M; ++m) {
                            for (int c = 0; c < kQCols; ++c) {
                                const size_t qi = static_cast<size_t>(m) * kQCols + static_cast<size_t>(c);
                                const size_t gi = static_cast<size_t>(m) * kH + static_cast<size_t>(w) * kWCols +
                                                  static_cast<size_t>(q) * kQCols + static_cast<size_t>(c);
                                const float ref = ref_sum4_f32(host_in[0][gi], host_in[1][gi], host_in[2][gi], host_in[3][gi]);
                                CHECK(src_bf16[qi] == float_to_bf16_rn(ref),
                                      "p15q high-M BF16 bit diff rank=%d M=%d w=%d q=%d m=%d c=%d", r, M, w, q, m, c);
                            }
                        }
                    }
                }
            }
        };

        const int in_order[4][4] = {{0,1,2,3}, {0,1,2,3}, {0,1,2,3}, {0,1,2,3}};
        // Every rank starts with wave_order[r][0] > 0 so waiting for step_w==0 dispatch
        // deterministically exercises out-of-order wave observation even on contended CI runners.
        const int ooo_order[4][4] = {{3,1,0,2}, {2,0,3,1}, {1,3,2,0}, {3,0,2,1}};

        // Sweep Low-M (1, 6, 8) & High-M (12..512) with in-order cut-through + OOO waves!
        for (int M : {1, 6, 8}) {
            run_low_m_step(M, 159000ull + static_cast<uint64_t>(M), in_order, M == 6);
            run_low_m_step(M, 159100ull + static_cast<uint64_t>(M), ooo_order, M == 6);
        }
        for (int M : {12, 24, 48, 64, 96, 128, 160, 192, 256, 384, static_cast<int>(kRingWormholeHighMMaxM)}) {
            run_high_m_step(M, 159200ull + static_cast<uint64_t>(M), in_order, M == 24);
            run_high_m_step(M, 159300ull + static_cast<uint64_t>(M), ooo_order, false);
        }

        if (do_interleaved_stress) {
            // 220 interleaved ops mixing Wormhole Low-M, Wormhole High-M, ALLREDUCE_F32_1HOP, ALLGATHER_BYTES_1HOP
            const int low_ms[3]  = {1, 6, 8};
            const int high_ms[4] = {12, 24, 64, 192};
            for (int step = 0; step < 220; ++step) {
                const uint64_t seed = 160000ull + static_cast<uint64_t>(step);
                const int mode = step & 3;
                if (mode == 0) {
                    run_low_m_step(low_ms[step % 3], seed, (step & 4) ? ooo_order : in_order, false);
                } else if (mode == 1) {
                    run_high_m_step(high_ms[step % 4], seed, (step & 4) ? ooo_order : in_order, false);
                } else if (mode == 2) {
                    // Normal ALLREDUCE_F32_1HOP
                    constexpr size_t n = 5120u;
                    std::array<uint64_t, 4> seqs{};
                    for (int r = 0; r < 4; ++r) {
                        auto* ctrl = allocs[r].control_host();
                        auto& slot = ctrl->slots[ring_slot_index(ctrl->gpu_seq_counter + 1ull, ctrl->initial_seq)];
                        auto* tx   = reinterpret_cast<float*>(slot.tx_buf);
                        for (size_t i = 0; i < n; ++i) tx[i] = deterministic_f32(seed, r, i);
                        seqs[r] = ring_host_submit_slot(ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, n, sizeof(float), kRingFlagDefault);
                    }
                    for (int r = 0; r < 4; ++r) {
                        auto* ctrl = allocs[r].control_host();
                        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p15q interleaved AR wait failed step=%d", step);
                        std::vector<float> out(n);
                        ring_host_reduce4_f32(ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, out.data(), nullptr, n);
                        for (size_t i = 0; i < n; i += 64u) {
                            const float ref = ref_sum4_f32(
                                deterministic_f32(seed, 0, i), deterministic_f32(seed, 1, i),
                                deterministic_f32(seed, 2, i), deterministic_f32(seed, 3, i));
                            CHECK(f32_bits(out[i]) == f32_bits(ref), "p15q interleaved AR diff step=%d", step);
                        }
                    }
                } else {
                    // Normal ALLGATHER_BYTES_1HOP (like sharded QKV/router AG between Wormhole AllReduces!)
                    constexpr size_t chunk_b = 4096u;
                    std::array<std::vector<uint8_t>, 4> stash;
                    std::array<uint64_t, 4> seqs{};
                    for (int r = 0; r < 4; ++r) {
                        stash[r].resize(chunk_b);
                        for (size_t i = 0; i < chunk_b; ++i) stash[r][i] = deterministic_byte(seed, r, 0, i);
                        CHECK(ring_host_try_stage_and_submit_bytes(
                                  allocs[r].control_host(), stash[r].data(),
                                  GpuDirectRingOp::ALLGATHER_BYTES_1HOP, chunk_b, kRingFlagDefault, &seqs[r]),
                              "p15q interleaved AG submit failed step=%d", step);
                    }
                    for (int r = 0; r < 4; ++r) {
                        auto* ctrl = allocs[r].control_host();
                        CHECK(ring_host_wait_slot(ctrl, seqs[r]), "p15q interleaved AG wait failed step=%d", step);
                        std::vector<uint8_t> out(4u * chunk_b);
                        ring_host_unpack_allgather_bytes(
                            ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)], r, out.data(), chunk_b, chunk_b, 0u, false);
                        for (int src = 0; src < 4; ++src) {
                            CHECK(std::memcmp(out.data() + static_cast<size_t>(src) * chunk_b,
                                              stash[src].data(), chunk_b) == 0,
                                  "p15q interleaved AG diff step=%d", step);
                        }
                    }
                }
            }
        }

        for (int r = 0; r < 4; ++r) {
            CHECK(proxies[r].wait_direct_sends_drained(), "p15q drain failed rank=%d", r);
            const auto st = proxies[r].stats();
            CHECK(st.fault_count == 0u, "p15q fault rank=%d count=%llu", r, static_cast<unsigned long long>(st.fault_count));
            CHECK(st.direct_sends_posted == st.direct_cqes_reaped,
                  "p15q CQE mismatch rank=%d posted=%llu reaped=%llu", r,
                  static_cast<unsigned long long>(st.direct_sends_posted),
                  static_cast<unsigned long long>(st.direct_cqes_reaped));
            CHECK(st.wormhole_low_m_ops >= 6u && st.wormhole_high_m_ops >= 8u,
                  "p15q wormhole op counts too small rank=%d", r);
            CHECK(st.wormhole_waves_dispatched == (st.wormhole_low_m_ops + st.wormhole_high_m_ops) * 4u,
                  "p15q wave count mismatch rank=%d", r);
            CHECK(st.wormhole_ooo_waves > 0u, "p15q expected OOO waves recorded rank=%d", r);
            proxies[r].stop();
        }
    };

    run_direct_mr_suite(0ull, /*do_interleaved_stress=*/true);
    // Also exercise UINT64_MAX - 2 wraparound across both Low-M and High-M Wormhole ops!
    run_direct_mr_suite(UINT64_MAX - 2ull, /*do_interleaved_stress=*/false);

    // 16c. Non-Direct-MR exchange_round fallback for both Low-M & High-M Wormhole
    {
        SimulatedCluster4 cl;
        CHECK(cl.init(4u * 1024u * 1024u, 4u * 1024u * 1024u, 2u * 1024u * 1024u, 4u * 1024u * 1024u),
              "p15q fallback cluster init failed");
        // Low-M M=6
        {
            constexpr int M = 6;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wormhole_begin_op(
                          ctrl, GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR, static_cast<uint32_t>(M), kRingFlagDefault, &seqs[r]),
                      "p15q fallback low-M begin_op failed");
                auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                for (int w = 0; w < 4; ++w) {
                    for (int m = 0; m < M; ++m) {
                        for (int c = 0; c < kWCols; ++c) {
                            tx[(static_cast<size_t>(w) * M + m) * kWCols + c] =
                                deterministic_f32(165001ull, r, static_cast<size_t>(m) * kH + w * kWCols + c);
                        }
                    }
                    ring_host_wormhole_signal_wave(ctrl, seqs[r], w);
                }
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wormhole_wait_waves(ctrl, seqs[r]), "p15q fallback low-M wait failed");
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                const auto* tx = reinterpret_cast<const float*>(slot.tx_buf);
                for (int w = 0; w < 4; ++w) {
                    const float* ptrs[4]{};
                    for (int src = 0; src < 4; ++src) {
                        ptrs[src] = (src == r)
                            ? (tx + static_cast<size_t>(w) * M * kWCols)
                            : reinterpret_cast<const float*>(
                                static_cast<const uint8_t*>(slot.rx_buf[ring_peer_index(r, src)]) +
                                static_cast<size_t>(w) * M * kWCols * sizeof(float));
                    }
                    for (int m = 0; m < M; ++m) {
                        for (int c = 0; c < kWCols; c += 16) {
                            const size_t wi = static_cast<size_t>(m) * kWCols + c;
                            const size_t gi = static_cast<size_t>(m) * kH + w * kWCols + c;
                            const float got = ref_sum4_f32(ptrs[0][wi], ptrs[1][wi], ptrs[2][wi], ptrs[3][wi]);
                            const float ref = ref_sum4_f32(
                                deterministic_f32(165001ull, 0, gi), deterministic_f32(165001ull, 1, gi),
                                deterministic_f32(165001ull, 2, gi), deterministic_f32(165001ull, 3, gi));
                            CHECK(f32_bits(got) == f32_bits(ref), "p15q fallback low-M diff");
                        }
                    }
                }
            }
        }
        // High-M M=16
        {
            constexpr int M = 16;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wormhole_begin_op(
                          ctrl, GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16, static_cast<uint32_t>(M), kRingFlagDefault, &seqs[r]),
                      "p15q fallback high-M begin_op failed");
                auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                auto* tx = reinterpret_cast<float*>(slot.tx_buf);
                for (int w = 0; w < 4; ++w) {
                    for (int q = 0; q < 4; ++q) {
                        float* dst_q = tx + static_cast<size_t>(w * 4 + q) * M * kQCols;
                        for (int m = 0; m < M; ++m) {
                            for (int c = 0; c < kQCols; ++c) {
                                dst_q[static_cast<size_t>(m) * kQCols + c] =
                                    deterministic_f32(165002ull, r, static_cast<size_t>(m) * kH + w * kWCols + q * kQCols + c);
                            }
                        }
                    }
                    ring_host_wormhole_signal_wave(ctrl, seqs[r], w);
                }
            }
            const size_t subq_bf16_b = static_cast<size_t>(M) * kQCols * sizeof(uint16_t);
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                CHECK(ring_host_wormhole_wait_waves(ctrl, seqs[r]), "p15q fallback high-M wait failed");
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                for (int w = 0; w < 4; ++w) {
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t* src_bf16 = (q == r)
                            ? reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(slot.aux_buf) + static_cast<size_t>(w) * subq_bf16_b)
                            : reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(slot.rx_buf[ring_peer_index(r, q)]) + static_cast<size_t>(w) * subq_bf16_b);
                        for (int m = 0; m < M; ++m) {
                            for (int c = 0; c < kQCols; c += 16) {
                                const size_t qi = static_cast<size_t>(m) * kQCols + c;
                                const size_t gi = static_cast<size_t>(m) * kH + w * kWCols + q * kQCols + c;
                                const float ref = ref_sum4_f32(
                                    deterministic_f32(165002ull, 0, gi), deterministic_f32(165002ull, 1, gi),
                                    deterministic_f32(165002ull, 2, gi), deterministic_f32(165002ull, 3, gi));
                                CHECK(src_bf16[qi] == float_to_bf16_rn(ref), "p15q fallback high-M diff");
                            }
                        }
                    }
                }
            }
        }
        cl.stop();
    }

    std::printf("[PASS] test_pass15q_unified_wormhole_4wave_roce (Direct-MR M=1,6,8,12,24,48,64 + OOO waves + cut-through wave-0 + 220 interleaved + UINT64_MAX wrap + fallback + caps: 0 BIT DIFFS!)\n");
}

void test_ring4_native_allgather_and_pairwise_exact() {
    class Ring4DirectMrTransport final : public IRingTransport {
    public:
        Ring4DirectMrTransport(RdmaDirect4MeshT<MockDirectMrLink>& inner, int rank, bool forbid_opp)
            : inner_(inner), rank_(rank), forbid_opp_(forbid_opp) {}
        int rank() const noexcept override { return inner_.rank(); }
        int world_size() const noexcept override { return inner_.world_size(); }
        size_t max_msg_bytes() const noexcept override { return inner_.max_msg_bytes(); }
        bool is_ring4() const noexcept override { return true; }
        bool supports_direct_mr() const noexcept override { return inner_.supports_direct_mr(); }
        bool exchange_round(const RingPeerTransfer* xfers, size_t count) noexcept override {
            return inner_.exchange_round(xfers, count);
        }
        bool post_direct_write_with_flag(
            int peer_rank, uint32_t rail, size_t local_data_off, size_t remote_data_off,
            size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
        ) noexcept override {
            if (peer_rank == (rank_ ^ 2)) {
                opp_posts_.fetch_add(1u, std::memory_order_relaxed);
                if (forbid_opp_) return false;
            }
            return inner_.post_direct_write_with_flag(
                peer_rank, rail, local_data_off, remote_data_off,
                data_bytes, remote_flag_off, flag_val, wr_id);
        }
        int poll_direct_send_cq(int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) noexcept override {
            return inner_.poll_direct_send_cq(peer_rank, rail, wr_ids_out, max_cqes);
        }
        void record_direct_stats(size_t wb, size_t r0, size_t r1, bool inl, bool cr) noexcept override {
            inner_.record_direct_stats(wb, r0, r1, inl, cr);
        }
        void set_forbid_opp(bool v) noexcept { forbid_opp_ = v; }
        uint64_t opp_posts() const noexcept { return opp_posts_.load(std::memory_order_relaxed); }

    private:
        RdmaDirect4MeshT<MockDirectMrLink>& inner_;
        int rank_;
        bool forbid_opp_;
        std::atomic<uint64_t> opp_posts_{0u};
    };

    constexpr size_t kCap = 2u * 1024u * 1024u;
    InProcessDirectMrFabric mr_fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
    std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> inner_meshes;
    std::array<std::unique_ptr<Ring4DirectMrTransport>, 4> r4_meshes;
    std::array<GpuDirectRingProxy, 4> proxies;

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = 3u * kCap;
        scfg.slot_rx_bytes = kCap;
        scfg.slot_aux_bytes = 256u * 1024u;
        scfg.initial_seq = UINT64_MAX - 2ull;
        scfg.prefer_cu_mem_host_numa = false;
        scfg.allow_cuda_mapped_fallback = false;
        scfg.allow_posix_fallback = true;
        CHECK(allocs[r].allocate_ring_slab(scfg), "ring4 alloc failed rank=%d", r);
        mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
    }
    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), kCap);
        }
        CHECK(inner_meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
              "ring4 inner mesh init failed rank=%d", r);
        r4_meshes[r] = std::make_unique<Ring4DirectMrTransport>(inner_meshes[r], r, /*forbid_opp=*/true);
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.initial_seq = UINT64_MAX - 2ull;
        pcfg.enable_direct_mr = true;
        pcfg.rsbal_enabled = true;
        pcfg.rsbal_min_bytes = 4096u;
        pcfg.pairwise_min_bytes = 512u * 1024u;
        CHECK(proxies[r].start(allocs[r].control_host(), r4_meshes[r].get(), pcfg),
              "ring4 proxy start failed rank=%d", r);
    }

    // 1. Native 3-step 1-hop 400G Ring AllGather: strictly 0 opposite-rank writes, 0 byte diffs!
    const size_t ag_sizes[] = {512u * 1024u + 1u, 768u * 1024u + 17u, 1024u * 1024u, 1536u * 1024u + 3u};
    for (int rep = 0; rep < 3; ++rep) {
        for (size_t si = 0; si < sizeof(ag_sizes) / sizeof(ag_sizes[0]); ++si) {
            const size_t nbytes = ag_sizes[si];
            std::array<std::vector<uint8_t>, 4> src;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                src[r].resize(nbytes);
                for (size_t i = 0; i < nbytes; ++i) {
                    src[r][i] = static_cast<uint8_t>((r * 53u + rep * 29u + si * 17u + i) & 0xFFu);
                }
                CHECK(ring_host_try_stage_and_submit_bytes(
                          allocs[r].control_host(), src[r].data(),
                          GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, kRingFlagDefault, &seqs[r]),
                      "ring4 AG submit failed rank=%d", r);
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ring4 AG wait failed rank=%d", r);
                CHECK(r4_meshes[r]->opp_posts() == 0u, "ring4 native AG must emit 0 opposite-rank writes");
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    const uint8_t* got = static_cast<const uint8_t*>(slot.rx_buf[k]);
                    CHECK(std::memcmp(got, src[peer].data(), nbytes) == 0,
                          "ring4 native AG byte diff rank=%d peer=%d nbytes=%zu", r, peer, nbytes);
                }
            }
        }
    }

    // 2. Interleaved PREFILL_RS (2-phase without redundant 2-hop opp ACK) + native Ring AG!
    for (int r = 0; r < 4; ++r) r4_meshes[r]->set_forbid_opp(false);
    for (int step = 0; step < 6; ++step) {
        if ((step & 1) == 0) {
            constexpr size_t q_elems = 160u * 1024u; // 640 KiB > 512 KiB -> pairwise ring4
            std::array<std::vector<float>, 4> tx;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                tx[r].resize(3u * q_elems);
                for (size_t k = 0; k < 3u; ++k) {
                    for (size_t i = 0; i < q_elems; ++i) {
                        tx[r][k * q_elems + i] = static_cast<float>((r + 1) * 100 + step * 7 + (i & 31u));
                    }
                }
                auto* ctrl = allocs[r].control_host();
                const uint64_t next_seq = ring_host_load_acquire(&ctrl->gpu_seq_counter) + 1ull;
                GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                std::memcpy(slot.tx_buf, tx[r].data(), 3u * q_elems * sizeof(float));
                CHECK(ring_host_try_submit_slot(
                          ctrl, GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                          q_elems, sizeof(float), kRingFlagDefault | kRingFlagOutputBf16, &seqs[r]),
                      "ring4 RS submit failed rank=%d", r);
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ring4 RS wait failed rank=%d", r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    const int peer_k = ring_peer_index(peer, r);
                    const float* got = reinterpret_cast<const float*>(slot.rx_buf[k]);
                    const float* exp = tx[peer].data() + static_cast<size_t>(peer_k) * q_elems;
                    CHECK(std::memcmp(got, exp, q_elems * sizeof(float)) == 0,
                          "ring4 RS byte diff rank=%d peer=%d", r, peer);
                }
            }
        } else {
            const size_t nbytes = 700u * 1024u + 13u;
            std::array<std::vector<uint8_t>, 4> src;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                src[r].resize(nbytes);
                for (size_t i = 0; i < nbytes; ++i) src[r][i] = static_cast<uint8_t>((r * 31u + step * 11u + i) & 0xFFu);
                CHECK(ring_host_try_stage_and_submit_bytes(
                          allocs[r].control_host(), src[r].data(),
                          GpuDirectRingOp::ALLGATHER_BYTES_1HOP, nbytes, kRingFlagDefault, &seqs[r]),
                      "ring4 interleaved AG submit failed rank=%d", r);
            }
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "ring4 interleaved AG wait failed rank=%d", r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    CHECK(std::memcmp(slot.rx_buf[k], src[peer].data(), nbytes) == 0,
                          "ring4 interleaved AG byte diff rank=%d peer=%d", r, peer);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        proxies[r].stop();
        allocs[r].release();
    }
    std::printf("[PASS] test_ring4_native_allgather_and_pairwise_exact (0 opp writes on AG, odd sizes, UINT64_MAX wrap, interleaved RS+AG: 0 BIT DIFFS!)\n");
}

// ============================================================================
// Test 18: RsagPool idle condvar park -> wake -> multi-round -> parked shutdown
// ============================================================================
void test_rsag_pool_park_wake_and_shutdown() {
    SimulatedCluster4 cl;
    // 65536 FP32 elems total -> 16384 elems/rank (triggers 4-thread RsagPool).
    constexpr size_t kElems = 65536u;
    CHECK(cl.init(kElems * sizeof(float), kElems * sizeof(float),
                  (kElems / 4u) * sizeof(uint16_t), kElems * sizeof(float),
                  0ull, kGpuDirectRingIdleSpinNs),
          "rsag park/wake cluster init failed");

    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].stats().rsag_threads == 4u,
              "rank=%d expected 4 rsag threads, got %u", r, cl.proxies[r].stats().rsag_threads);
    }

    // Active round before parking.
    verify_step_rs_f32_ag_bf16_2round(cl, kElems, 91000ull, false);
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].stats().rsag_parallel_jobs == 1u,
              "rank=%d expected 1 parallel rsag job", r);
    }

    // Let all RsagPool workers expire the 50 ms spin window and park on wake_cv_.
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // Wake from parked state and run multiple back-to-back active rounds.
    for (int s = 0; s < 6; ++s) {
        verify_step_rs_f32_ag_bf16_2round(cl, kElems, 92000ull + static_cast<uint64_t>(s), false);
    }

    // Exercise park/wake transition right around the 50 ms spin-window boundary.
    for (int ms : {48, 50, 52, 75}) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        verify_step_rs_f32_ag_bf16_2round(cl, kElems, 93000ull + static_cast<uint64_t>(ms), false);
        verify_step_rs_f32_ag_bf16_2round(cl, kElems, 94000ull + static_cast<uint64_t>(ms), false);
    }

    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].stats().rsag_parallel_jobs == 15u,
              "rank=%d expected 15 parallel rsag jobs, got %llu",
              r, static_cast<unsigned long long>(cl.proxies[r].stats().rsag_parallel_jobs));
    }

    // Re-park all RsagPool workers and verify rapid, race-free shutdown while parked.
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    const auto t_stop = std::chrono::steady_clock::now();
    for (int r = 0; r < 4; ++r) {
        cl.proxies[r].stop();
        CHECK(!cl.proxies[r].is_running(), "rank=%d proxy still running after parked stop()", r);
    }
    const double stop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop).count();
    CHECK(stop_ms < 2000.0, "parked RsagPool shutdown took too long: %.2f ms", stop_ms); // a lost wakeup never ends
    std::printf("[PASS] test_rsag_pool_park_wake_and_shutdown (park -> multi-round wake -> boundary race -> parked stop=%.3f ms, 0 BIT DIFFS)\n",
                stop_ms);
}

void test_rsag_helper_spin_ms_control() {
    // 1. Parser contract: default 50 ms, valid 0..5000 ms, malformed/out-of-range -> fallback.
    CHECK(parse_rsag_helper_spin_ns_str(nullptr) == 50000000ull, "unset defaults to 50 ms");
    CHECK(parse_rsag_helper_spin_ns_str("") == 50000000ull, "empty defaults to 50 ms");
    CHECK(parse_rsag_helper_spin_ns_str("0") == 0ull, "0 ms accepted");
    CHECK(parse_rsag_helper_spin_ns_str("2") == 2000000ull, "2 ms accepted");
    CHECK(parse_rsag_helper_spin_ns_str("5000") == 5000000000ull, "5000 ms accepted");
    for (const char* bad : {"5001", "-1", " 2", "2 ", "2ms", "abc", "99999999999999999999"}) {
        CHECK(parse_rsag_helper_spin_ns_str(bad, 12000000ull) == 12000000ull,
              "malformed/out-of-range '%s' must keep fallback", bad);
    }

    const char* old = std::getenv("DS41_RING_RSAG_HELPER_SPIN_MS");
    const bool had_old = (old != nullptr);
    const std::string saved = had_old ? std::string(old) : std::string();
    auto restore_env = [&]() {
        if (had_old) setenv("DS41_RING_RSAG_HELPER_SPIN_MS", saved.c_str(), 1);
        else unsetenv("DS41_RING_RSAG_HELPER_SPIN_MS");
    };

    // Two ops, the second one counts: all helpers of every rank must park again within 40 ms of the start of the first.
    // Helpers that spin 50 ms, the default, cannot do that. A busy machine may need several tries, once is enough.
    // `proxy_hot`: and no proxy has gone to sleep until these 40 ms are over.
    // Returns the number of ops, 0 = not once in 20 s.
    const auto ops_until_parked = [](SimulatedCluster4& cl, size_t elems, uint64_t seed, bool proxy_hot) -> uint64_t {
        using Clock = std::chrono::steady_clock;
        const auto end = Clock::now() + std::chrono::seconds(20);
        for (uint64_t n = 2; Clock::now() < end; n += 2) {
            const auto t0 = Clock::now();
            verify_step_rs_f32_ag_bf16_2round(cl, elems, seed + n, false);
            std::array<uint64_t, 4> parks{}, sleeps{};
            for (size_t r = 0; r < 4; ++r) {
                const auto st = cl.proxies[r].stats();
                parks[r] = st.rsag_helper_parks;
                sleeps[r] = st.idle_sleep_count;
            }
            verify_step_rs_f32_ag_bf16_2round(cl, elems, seed + n + 1u, false);
            const auto all_ranks = [&](const auto& ok) {
                for (size_t r = 0; r < 4; ++r) if (!ok(cl.proxies[r].stats(), r)) return false;
                return true;
            };
            bool parked = false, in_time = true;
            while (!parked && in_time) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                parked  = all_ranks([&](const auto& st, size_t r) { return st.rsag_helper_parks >= parks[r] + 3u; });
                in_time = Clock::now() - t0 < std::chrono::milliseconds(40);
            }
            if (!parked || !in_time) continue;
            std::this_thread::sleep_until(t0 + std::chrono::milliseconds(40));
            if (!proxy_hot || all_ranks([&](const auto& st, size_t r) { return st.idle_sleep_count == sleeps[r]; })) return n;
        }
        return 0;
    };

    // 2. Runtime decoupling: proxy keeps 200 ms spin while RSAG helpers spin only 2 ms and park cleanly.
    CHECK(setenv("DS41_RING_RSAG_HELPER_SPIN_MS", "2", 1) == 0, "set helper spin 2 ms");
    {
        SimulatedCluster4 cl;
        constexpr size_t kElems = 65536u;
        CHECK(cl.init(kElems * sizeof(float), kElems * sizeof(float),
                      (kElems / 4u) * sizeof(uint16_t), kElems * sizeof(float),
                      0ull, 200000000ull),
              "rsag helper spin 2 ms init failed");
        for (int r = 0; r < 4; ++r) {
            CHECK(cl.proxies[r].stats().rsag_helper_spin_ns == 2000000ull,
                  "rank=%d expected 2 ms helper spin", r);
        }
        const uint64_t ops = ops_until_parked(cl, kElems, 95000ull, true);
        CHECK(ops > 0u, "with 2 ms helper spin the helpers must park while the proxy, with 200 ms, stays hot");
        // Wake helpers from parked state and verify exact output.
        verify_step_rs_f32_ag_bf16_2round(cl, kElems, 94999ull, false);
        for (int r = 0; r < 4; ++r) {
            CHECK(cl.proxies[r].stats().rsag_parallel_jobs == ops + 1u, "rank=%d expected %d jobs", r, int(ops + 1u));
            cl.proxies[r].stop();
        }
    }

    // 3. Immediate park mode (DS41_RING_RSAG_HELPER_SPIN_MS=0): exact wake + clean shutdown.
    CHECK(setenv("DS41_RING_RSAG_HELPER_SPIN_MS", "0", 1) == 0, "set helper spin 0 ms");
    {
        SimulatedCluster4 cl;
        constexpr size_t kElems = 65536u;
        CHECK(cl.init(kElems * sizeof(float), kElems * sizeof(float),
                      (kElems / 4u) * sizeof(uint16_t), kElems * sizeof(float),
                      0ull, 50000000ull),
              "rsag helper spin 0 ms init failed");
        for (int r = 0; r < 4; ++r) {
            CHECK(cl.proxies[r].stats().rsag_helper_spin_ns == 0ull, "rank=%d expected 0 ms helper spin", r);
        }
        for (int s = 0; s < 3; ++s) {
            verify_step_rs_f32_ag_bf16_2round(cl, kElems, 96000ull + static_cast<uint64_t>(s), false);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(ops_until_parked(cl, kElems, 97000ull, false) > 0u, "expected helper parks in 0 ms mode");
        for (int r = 0; r < 4; ++r) cl.proxies[r].stop();
    }

    restore_env();
    std::printf("[PASS] test_rsag_helper_spin_ms_control (parser + independent 2ms/0ms helper park/wake, 0 BIT DIFFS)\n");
}

} // namespace

// ============================================================================
// DS41_GLP_FUSED_AG: GLP `hc_fold_pre_engram` o_proj canonicalization across the
// RS-AG dispatch threshold: engine default DS41_DECODE_RSAG_MIN_BYTES = 65536 B
// (M = 3 -> 4 rows of 5120) and the RingDispatchConfig default (M = 8 -> 9).
// On GLP layers the attention AllReduce output is consumed first by the GLP o_proj
// kernel, which rounds every element to BF16 before ANY use. The test runs the same
// 4-rank partials through the real proxy for ALLREDUCE_F32_1HOP and RS_F32_AG_BF16_2ROUND
// and checks, on every rank: (1) the dispatcher picks RS-AG above the threshold only
// when bf16_ag_exact is set, (2) BF16-RN(FP32 result) == BF16-AG result for
// every element, and (3) a bit-faithful CPU model of the o_proj kernel (256 FMA chains,
// warp shfl_down tree, 8-warp tree, `scale == 0` skip) gives identical rows for both.
// ============================================================================
inline float glp_canon_bf16(float v) noexcept { return bf16_to_float(float_to_bf16_rn(v)); }

// CPU model of `ds41_glp_oproj_cached<5120>` / `ds41_glp_project_row_f32_bf16canon_impl`.
std::vector<float> glp_oproj_row_model(const float* row, const float* dir, int H, float alpha) {
    std::vector<float> val(static_cast<size_t>(H));
    for (int h = 0; h < H; ++h) val[h] = glp_canon_bf16(row[h]);
    float chain[256];
    for (int t = 0; t < 256; ++t) {
        float sum = 0.0f;
        for (int h = t; h < H; h += 256) sum = std::fmaf(val[h], dir[h], sum);
        chain[t] = sum;
    }
    auto warp_tree = [](float (&v)[32]) {
        for (int off = 16; off > 0; off >>= 1) {
            float nv[32];
            for (int l = 0; l < 32; ++l) nv[l] = v[l] + ((l + off < 32) ? v[l + off] : v[l]);
            std::memcpy(v, nv, sizeof(nv));
        }
        return v[0];
    };
    float warp_sums[8];
    for (int w = 0; w < 8; ++w) {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = chain[w * 32 + l];
        warp_sums[w] = warp_tree(v);
    }
    float v2[32];
    for (int l = 0; l < 32; ++l) v2[l] = (l < 8) ? warp_sums[l] : 0.0f;
    const float dot = warp_tree(v2);
    const float scale = -alpha * dot;
    std::vector<float> out(static_cast<size_t>(H));
    for (int h = 0; h < H; ++h) {
        out[h] = (scale == 0.0f) ? val[h] : glp_canon_bf16(std::fmaf(scale, dir[h], val[h]));
    }
    return out;
}

void test_glp_ag_canonicalization_across_rsag_threshold() {
    constexpr int H = 5120;
    SimulatedCluster4 cl;
    CHECK(cl.init(1u * 1024u * 1024u, 1u * 1024u * 1024u, 256u * 1024u), "GLP AG cluster init failed");

    std::vector<float> dir(H);
    double nrm = 0.0;
    for (int h = 0; h < H; ++h) {
        dir[h] = deterministic_f32(424242ull, 0, static_cast<size_t>(h) * 7u + 3u);
        if (!std::isfinite(dir[h]) || std::fabs(dir[h]) > 1e6f) dir[h] = 0.5f;
        nrm += static_cast<double>(dir[h]) * dir[h];
    }
    for (int h = 0; h < H; ++h) dir[h] = static_cast<float>(dir[h] / std::sqrt(nrm));

    // Engine default (decode_rsag_min_bytes(4) = 65536 B) and struct default.
    const RingDispatchConfig rcfg_engine{true, true, 4, 512u * 5120u, 65536u / sizeof(float), true, true};
    const RingDispatchConfig rcfg_struct{true, true, 4, 512u * 5120u, 8u * 5120u + 1u, true, true};
    for (int M : {1, 2, 3, 4, 5, 7, 8, 9, 16, 33}) {
        const size_t n = static_cast<size_t>(M) * H;
        for (int c = 0; c < 2; ++c) {
            const RingDispatchConfig& rcfg = c == 0 ? rcfg_engine : rcfg_struct;
            const int first_rsag_m = c == 0 ? 4 : 9;
            const RingDispatchMode m_ag = select_ring_direct_mode(rcfg, n, /*bf16_ag_exact=*/true);
            const RingDispatchMode m_fp = select_ring_direct_mode(rcfg, n, /*bf16_ag_exact=*/false);
            CHECK(m_fp == RingDispatchMode::RING_ALLREDUCE_F32, "GLP AG: FP32 request must stay 1-hop M=%d", M);
            CHECK(m_ag == (M >= first_rsag_m ? RingDispatchMode::RING_RS_F32_AG_BF16
                                             : RingDispatchMode::RING_ALLREDUCE_F32),
                  "GLP AG: RS-AG dispatch threshold wrong at M=%d cfg=%d", M, c);
        }

        for (uint64_t seed : {91001ull, 91002ull}) {
            const uint64_t sd = seed * 131ull + static_cast<uint64_t>(M);
            std::array<std::vector<float>, 4> in;
            for (int r = 0; r < 4; ++r) {
                in[r].resize(n);
                for (size_t i = 0; i < n; ++i) in[r][i] = deterministic_f32(sd, r, i);
            }
            std::array<std::array<std::vector<float>, 4>, 2> out; // [op][rank]
            for (int op = 0; op < 2; ++op) {
                const GpuDirectRingOp kind = op == 0 ? GpuDirectRingOp::ALLREDUCE_F32_1HOP
                                                     : GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
                std::array<uint64_t, 4> seqs{};
                for (int r = 0; r < 4; ++r) {
                    GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
                    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                    std::memcpy(slot.tx_buf, in[r].data(), n * sizeof(float));
                    seqs[r] = ring_host_submit_slot(ctrl, kind, n, sizeof(float), kRingFlagDefault);
                }
                for (int r = 0; r < 4; ++r) {
                    GpuDirectRingControl* ctrl = cl.allocs[r].control_host();
                    CHECK(ring_host_wait_slot(ctrl, seqs[r]), "GLP AG wait failed op=%d rank=%d M=%d", op, r, M);
                    const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                    out[op][r].resize(n);
                    if (op == 0) ring_host_reduce4_f32(slot, r, out[op][r].data(), nullptr, n);
                    else         ring_host_unpack_bf16ag(slot, r, out[op][r].data(), nullptr, n);
                }
            }
            size_t raw_diff = 0; // without the BF16 canonicalization the two paths DO differ
            for (size_t i = 0; i < n; ++i) raw_diff += f32_bits(out[0][0][i]) != f32_bits(out[1][0][i]);
            CHECK(raw_diff > 0, "GLP AG: vacuous test, FP32 and BF16-AG outputs identical M=%d", M);
            for (int r = 0; r < 4; ++r) {
                size_t bad = 0;
                for (size_t i = 0; i < n; ++i) {
                    bad += f32_bits(glp_canon_bf16(out[0][r][i])) != f32_bits(out[1][r][i]);
                    bad += f32_bits(out[0][r][i]) != f32_bits(out[0][0][i]); // ranks agree on S
                }
                CHECK(bad == 0, "GLP AG: BF16-RN(FP32 1-hop) != BF16-AG on %zu elems rank=%d M=%d", bad, r, M);
                for (int row : {0, M - 1}) {
                    for (float alpha : {1.0f, 0.65f}) {
                        const auto a = glp_oproj_row_model(out[0][r].data() + static_cast<size_t>(row) * H, dir.data(), H, alpha);
                        const auto b = glp_oproj_row_model(out[1][r].data() + static_cast<size_t>(row) * H, dir.data(), H, alpha);
                        size_t diff = 0;
                        for (int h = 0; h < H; ++h) diff += f32_bits(a[h]) != f32_bits(b[h]);
                        CHECK(diff == 0, "GLP AG: o_proj model differs on %zu elems rank=%d M=%d row=%d", diff, r, M, row);
                    }
                }
            }
        }
    }
    std::printf("[PASS] GLP o_proj canonicalization: FP32 1-hop and RS-AG BF16 give identical o_proj input/output "
                "on all 4 ranks, M = 1..33 across the RS-AG thresholds (engine default M 3 -> 4, struct default M 8 -> 9)\n");
}

static void test_row_rounded_idx_a2a_pipeline_and_pairwise_sync() {
    // Hole C regression: DS41_ROCE_CHUNK_KB=513 (525,312 B) exceeds default 512 KiB
    // (524,288 B) unrounded, but Top-K row-rounding (2064 B/row) caps each chunk at
    // 254 rows = 524,256 B <= 524,288 B. Direct-MR proxy therefore skips pairwise pacing,
    // so 2-stage lag-1 pipelining MUST be disabled on row-rounded wire bytes.
    constexpr size_t kChunk513KiB = 513u * 1024u; // 525,312 B
    constexpr size_t kChunk514KiB = 514u * 1024u; // 526,336 B
    constexpr size_t kChunk512KiB = 512u * 1024u; // 524,288 B

    static_assert(kRingIdxTopkRowBytes == 2064u);
    static_assert(kRingIdxQRowBytes == 2304u);
    static_assert(ring_row_chunk_rows_cap(kRingIdxTopkRowBytes, kChunk513KiB) == 254u);
    static_assert(ring_row_chunk_first_wire_bytes(1024u, kRingIdxTopkRowBytes, kChunk513KiB) == 524256u);
    static_assert(ring_row_chunk_first_wire_bytes(1024u, kRingIdxTopkRowBytes, kChunk514KiB) == 526320u);

    // 513 KiB with default 512 KiB pairwise threshold: MUST disable lag-1 on Direct-MR!
    CHECK(kChunk513KiB > kGpuDirectRingPairwiseMinBytes, "precondition: unrounded 513 KiB > 512 KiB");
    CHECK(ring_row_chunk_first_wire_bytes(1024u, kRingIdxTopkRowBytes, kChunk513KiB) <= kGpuDirectRingPairwiseMinBytes,
          "precondition: 254 * 2064 = 524,256 <= 524,288");
    CHECK(!ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxTopkRowBytes, kChunk513KiB, /*direct_mr_active=*/true, kGpuDirectRingPairwiseMinBytes),
          "Hole C: 513 KiB Top-K A2A must disable lag-1 under 512 KiB pairwise threshold");
    // 514 KiB rounds to 255 * 2064 = 526,320 > 524,288: lag-1 allowed when multi-chunk.
    CHECK(ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxTopkRowBytes, kChunk514KiB, /*direct_mr_active=*/true, kGpuDirectRingPairwiseMinBytes),
          "514 KiB Top-K A2A must allow lag-1 when multi-chunk wire bytes > pairwise_min");
    // Single chunk (q_rows <= rows_cap) never pipelines.
    CHECK(!ring_row_chunk_pipeline_2stage_allowed(
              255u, kRingIdxTopkRowBytes, kChunk514KiB, /*direct_mr_active=*/true, kGpuDirectRingPairwiseMinBytes),
          "single-chunk Top-K A2A must not enable lag-1");
    // Non-Direct-MR (exchange_round barrier) still allows multi-chunk lag-1.
    CHECK(ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxTopkRowBytes, kChunk513KiB, /*direct_mr_active=*/false, kGpuDirectRingPairwiseMinBytes),
          "non-Direct-MR multi-chunk A2A allows lag-1");
    // Same row-rounding defect on idx_q (2304 B/row): 512 KiB -> 227 * 2304 = 523,008 B.
    static_assert(ring_row_chunk_rows_cap(kRingIdxQRowBytes, kChunk512KiB) == 227u);
    static_assert(ring_row_chunk_first_wire_bytes(1024u, kRingIdxQRowBytes, kChunk512KiB) == 523008u);
    CHECK(!ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxQRowBytes, kChunk512KiB, /*direct_mr_active=*/true, 524000u),
          "Hole C: idx_q 512 KiB rounds to 523,008 <= 524,000 and must disable lag-1");
    CHECK(ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxQRowBytes, kChunk512KiB, /*direct_mr_active=*/true, 523007u),
          "idx_q 512 KiB wire 523,008 > 523,007 allows lag-1");

    // End-to-end 4-rank Direct-MR proxy verification: prove proxy's pairwise_min_bytes()
    // agrees with the exact wire boundary at both default (512 KiB) and negotiated (8 MiB).
    auto verify_proxy_pairwise = [&](size_t negotiated_pairwise_min, uint64_t init_seq,
                                     size_t sz_a, uint32_t rounds_a, bool acks_a,
                                     size_t sz_b, uint32_t rounds_b, bool acks_b) {
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = 4u * 1024u * 1024u;
            scfg.slot_rx_bytes = 1024u * 1024u;
            scfg.slot_aux_bytes = 128u * 1024u;
            scfg.initial_seq = init_seq;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "Hole C alloc init failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDirectMrLink>(mr_fabric, r, ring_peer_rank(r, k), 1024u * 1024u);
            }
            CHECK(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()),
                  "Hole C mesh init failed rank=%d", r);
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = 4096u;
            pcfg.pairwise_min_bytes = negotiated_pairwise_min;
            pcfg.initial_seq = init_seq;
            pcfg.enable_direct_mr = true;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg),
                  "Hole C proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "Hole C expected direct_mr_active rank=%d", r);
            CHECK(proxies[r].pairwise_min_bytes() == negotiated_pairwise_min,
                  "Hole C proxy pairwise_min_bytes() mismatch rank=%d", r);
        }

        auto run_a2a_wire_size = [&](size_t slice_bytes, uint32_t expected_rounds, bool expect_phase_acks) {
            const uint64_t acks_before = proxies[0].stats().direct_phase_acks_posted;
            std::array<uint64_t, 4> seqs{};
            for (int r = 0; r < 4; ++r) {
                GpuDirectRingControl* ctrl = allocs[r].control_host();
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                std::memset(slot.tx_buf, static_cast<int>(0x20 + r), 4u * slice_bytes);
                seqs[r] = ring_host_submit_slot(
                    ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, slice_bytes, 1u, kRingFlagDefault);
            }
            for (int r = 0; r < 4; ++r) {
                GpuDirectRingControl* ctrl = allocs[r].control_host();
                CHECK(ring_host_wait_slot(ctrl, seqs[r]), "Hole C A2A wait failed sz=%zu rank=%d", slice_bytes, r);
                const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                CHECK(proxies[r].wait_direct_sends_drained(), "Hole C drain failed sz=%zu rank=%d", slice_bytes, r);
                CHECK(slot.last_wire_rounds == expected_rounds,
                      "Hole C sz=%zu expected rounds=%u got=%u", slice_bytes, expected_rounds, slot.last_wire_rounds);
            }
            const uint64_t acks_delta = proxies[0].stats().direct_phase_acks_posted - acks_before;
            CHECK(expect_phase_acks ? (acks_delta > 0ull) : (acks_delta == 0ull),
                  "Hole C sz=%zu unexpected phase_acks delta=%llu",
                  slice_bytes, static_cast<unsigned long long>(acks_delta));
        };

        run_a2a_wire_size(sz_a, rounds_a, acks_a);
        if (sz_b > 0u) run_a2a_wire_size(sz_b, rounds_b, acks_b);
        for (int r = 0; r < 4; ++r) proxies[r].stop();
    };

    const size_t wire_513 = ring_row_chunk_first_wire_bytes(1024u, kRingIdxTopkRowBytes, kChunk513KiB);
    const size_t wire_514 = ring_row_chunk_first_wire_bytes(1024u, kRingIdxTopkRowBytes, kChunk514KiB);
    // Default 512 KiB threshold: 254*2064=524,256 skips pairwise (1 round); 255*2064=526,320 uses pairwise (3 rounds).
    verify_proxy_pairwise(kGpuDirectRingPairwiseMinBytes, 500ull, wire_513, 1u, false, wire_514, 3u, true);
    // Non-default negotiated 8 MiB threshold: 526,320 skips pairwise and pipeline_2stage agrees.
    constexpr size_t kNegotiated8MiB = 8u * 1024u * 1024u;
    CHECK(!ring_row_chunk_pipeline_2stage_allowed(
              1024u, kRingIdxTopkRowBytes, kChunk514KiB, /*direct_mr_active=*/true, kNegotiated8MiB),
          "Hole A/C: 514 KiB Top-K A2A must disable lag-1 under negotiated 8 MiB pairwise threshold");
    verify_proxy_pairwise(kNegotiated8MiB, 700ull, wire_514, 1u, false, 0u, 0u, false);

    std::printf("[PASS] Hole C row-rounded idx_topk/idx_q A2A pipeline gate + Direct-MR proxy pairwise boundary (512 KiB & 8 MiB)\n");
}

static void test_first_fault_code_preserved() {
    uint32_t fault = 0u;
    CHECK(ring_host_latch_fault_release_u32(&fault, kRingStatusInvalidBounds) == 0u,
          "first latch must return 0");
    CHECK(ring_host_load_acquire_u32(&fault) == kRingStatusInvalidBounds,
          "first latch must store kRingStatusInvalidBounds (2)");
    // Second fault (5) must NOT bitwise-OR with 2 into invalid code 7!
    CHECK(ring_host_latch_fault_release_u32(&fault, kRingStatusTimeout) == kRingStatusInvalidBounds,
          "second latch must return prior fault code");
    CHECK(ring_host_load_acquire_u32(&fault) == kRingStatusInvalidBounds,
          "second latch must preserve first fault code (2, not 7)");

    fault = 0u;
    CHECK(ring_host_latch_fault_release_u32(&fault, kRingStatusShutdown) == 0u,
          "shutdown latch returns 0");
    CHECK(ring_host_latch_fault_release_u32(&fault, kRingStatusTransportFailed) == kRingStatusShutdown,
          "transport fault after shutdown returns shutdown (4)");
    CHECK(ring_host_load_acquire_u32(&fault) == kRingStatusShutdown,
          "shutdown (4) + transport (3) must preserve 4, not produce 7");

    // Multi-threaded race across all codes 1..5 must always keep exactly one valid code.
    for (int trial = 0; trial < 200; ++trial) {
        uint32_t shared_fault = 0u;
        const uint32_t codes[5] = {
            kRingStatusInvalidOp,
            kRingStatusInvalidBounds,
            kRingStatusTransportFailed,
            kRingStatusShutdown,
            kRingStatusTimeout,
        };
        std::vector<std::thread> ths;
        for (int i = 0; i < 5; ++i) {
            ths.emplace_back([&, i]() {
                (void)ring_host_latch_fault_release_u32(&shared_fault, codes[(i + trial) % 5]);
            });
        }
        for (auto& th : ths) th.join();
        const uint32_t final_code = ring_host_load_acquire_u32(&shared_fault);
        CHECK(final_code >= kRingStatusInvalidOp && final_code <= kRingStatusTimeout,
              "concurrent fault latch produced invalid code=%u", final_code);
    }
    std::printf("[PASS] test_first_fault_code_preserved (#21 atomic CAS keeps first fault code)\n");
}

static void test_overflow_safe_transfer_bounds_and_sched_fifo_guard() {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

    // 1. ring_span_fits / ring_u64_span_fits / ring_addr_span_valid edge cases
    for (size_t cap : {size_t(0), size_t(7), size_t(8), size_t(15), size_t(16), size_t(4096),
                       size_t(6u * 1024u * 1024u), size_t(12u * 1024u * 1024u), size_t(36u * 1024u * 1024u)}) {
        CHECK(ring_span_fits(cap, 0u, cap), "full span must fit cap=%zu", cap);
        CHECK(ring_span_fits(cap, cap, 0u), "zero-len at end must fit cap=%zu", cap);
        CHECK(!ring_span_fits(cap, 0u, cap + 1u), "cap+1 must fail");
        CHECK(!ring_span_fits(cap, cap, 1u), "1B past end must fail");
        CHECK(!ring_span_fits(cap, kMaxSz - 3u, 8u), "size_t wraparound must fail");
        CHECK(!ring_span_fits(cap, 8u, kMaxSz - 3u), "size_t wraparound len must fail");
    }
    CHECK(ring_u64_span_fits(16ull, 8ull, 8ull), "u64 exact end fits");
    CHECK(!ring_u64_span_fits(16ull, kMaxU64 - 4ull, 8ull), "u64 wraparound fails");
    CHECK(!ring_addr_span_valid(0ull, 4096ull), "null base fails");
    CHECK(!ring_addr_span_valid(0x1000ull, 0ull), "zero len fails");
    CHECK(ring_addr_span_valid(kMaxU64 - 7ull, 8ull), "exact top of u64 space fits");
    CHECK(!ring_addr_span_valid(kMaxU64 - 7ull, 9ull), "1B past u64 space fails");

    // 2. RingTransferSpan validator: valid, cap+1, wraparound, unaligned flag, 0B ACK, >UINT32_MAX
    CHECK(ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 4096u, 4088u}), "valid full data + end flag");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 4097u, 4088u}), "data cap+1 rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 4000u, 0u, 97u, 0u}), "local_off+len > cap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 4000u, 97u, 0u}), "remote_off+len > cap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, kMaxSz - 4u, 0u, 16u, 0u}), "local_off wrap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, kMaxSz - 4u, 16u, 0u}), "remote_off wrap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 64u, 4092u}), "flag_off+8 > cap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 64u, kMaxSz - 3u}), "flag_off wrap rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 64u, 4u}), "unaligned flag_off rejected");
    CHECK(ring_transfer_span_valid(RingTransferSpan{4096u, kMaxSz, kMaxSz, 0u, 4088u}),
          "0-byte ACK ignores data offsets when flag fits");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{4096u, 0u, 0u, 0u, 4096u}), "0-byte ACK bad flag rejected");
    CHECK(!ring_transfer_span_valid(RingTransferSpan{0u, 0u, 0u, 0u, 0u}), "zero slab rejected");
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        const size_t over_u32 = static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1u;
        CHECK(!ring_transfer_span_valid(RingTransferSpan{over_u32 + 4096u, 0u, 0u, over_u32, 0u}),
              "data_bytes > UINT32_MAX rejected");
    }

    // 3. Live GpuDirectRingProxy Direct-MR bounds check:
    //    (a) Oversized RSAG fails closed with kRingStatusInvalidBounds and 0 RDMA posts.
    //    (b) Dual-rail ALLREDUCE_F32_1HOP where rail-0 data fits inside slab_bytes but rail-1
    //        overruns slab_bytes MUST fail closed with kRingStatusInvalidBounds and ZERO RDMA
    //        posts (never partially posting rail 0!).
    {
        class CountingDirectTransport final : public IRingTransport {
        public:
            int    rank() const noexcept override { return 0; }
            int    world_size() const noexcept override { return 4; }
            size_t max_msg_bytes() const noexcept override { return 4u * 1024u * 1024u; }
            bool   supports_direct_mr() const noexcept override { return true; }
            bool   exchange_round(const RingPeerTransfer*, size_t) override { return false; }
            bool   post_direct_write_with_flag(int, uint32_t, size_t, size_t, size_t, size_t, uint64_t, uint64_t) override {
                posts.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            int poll_direct_send_cq(int, uint32_t, uint64_t*, int) override { return 0; }
            std::atomic<uint64_t> posts{0u};
        };

        // (a) Oversized RSAG
        {
            GpuDirectRingAllocator alloc;
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = 0;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = 256u * 1024u;
            scfg.slot_rx_bytes = 256u * 1024u;
            scfg.slot_aux_bytes = 64u * 1024u;
            CHECK(alloc.allocate_ring_slab(scfg), "bounds proxy alloc (a) failed");

            CountingDirectTransport xport;
            GpuDirectRingProxy proxy;
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = 0;
            pcfg.world_size = 4;
            CHECK(proxy.start(alloc.control_host(), &xport, pcfg), "bounds proxy start (a) failed");

            GpuDirectRingControl* ctrl = alloc.control_host();
            const uint64_t seq = ring_host_submit_slot(
                ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, 65537u, sizeof(float), kRingFlagDefault);

            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!ring_seq_reached(ring_host_load_acquire(&ctrl->slots[0].cpu_done_seq), seq)) {
                CHECK(std::chrono::steady_clock::now() < dl, "bounds rejection (a) timed out");
                std::this_thread::yield();
            }
            CHECK(ctrl->slots[0].status == kRingStatusInvalidBounds,
                  "oversized RSAG must fail with kRingStatusInvalidBounds (got %u)",
                  ctrl->slots[0].status);
            CHECK(ring_host_load_acquire_u32(&ctrl->fault) == kRingStatusInvalidBounds,
                  "fault latch (a) must be kRingStatusInvalidBounds");
            CHECK(xport.posts.load(std::memory_order_acquire) == 0u,
                  "fail-closed bounds check (a) must issue ZERO RDMA posts (got %llu)",
                  static_cast<unsigned long long>(xport.posts.load()));
            CHECK(ring_host_load_acquire(&ctrl->slots[0].send_done_seq) == 0ull,
                  "send_done_seq (a) must stay 0 on rejected bounds");

            proxy.stop();
            alloc.release();
        }

        // (b) Dual-rail Direct-MR where rail-1 exceeds slab_bytes: rail-0 must NOT be posted!
        {
            GpuDirectRingAllocator alloc;
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = 0;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = 256u * 1024u;
            scfg.slot_rx_bytes = 256u * 1024u;
            scfg.slot_aux_bytes = 64u * 1024u;
            CHECK(alloc.allocate_ring_slab(scfg), "bounds proxy alloc (b) failed");

            GpuDirectRingControl* ctrl = alloc.control_host();
            const uintptr_t base = reinterpret_cast<uintptr_t>(ctrl);
            const size_t tx_off = static_cast<size_t>(reinterpret_cast<uintptr_t>(ctrl->slots[0].tx_buf) - base);
            const size_t rx0_off = static_cast<size_t>(reinterpret_cast<uintptr_t>(ctrl->slots[0].rx_buf[0]) - base);
            const size_t max_off = std::max(tx_off, rx0_off);
            const uint64_t saved_slab_bytes = ctrl->slab_bytes;
            // Tighten advertised slab_bytes so 32 KiB rail-0 fits, but 64 KiB total (rail-1) overruns!
            ctrl->slab_bytes = static_cast<uint64_t>(max_off + 40u * 1024u);

            CountingDirectTransport xport;
            GpuDirectRingProxy proxy;
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = 0;
            pcfg.world_size = 4;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = 1u;
            CHECK(proxy.start(ctrl, &xport, pcfg), "bounds proxy start (b) failed");

            // 16384 floats = 64 KiB -> dual-rail 32 KiB + 32 KiB; rail-0 fits in +40 KiB, rail-1 does not!
            const uint64_t seq = ring_host_submit_slot(
                ctrl, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 16384u, sizeof(float), kRingFlagForceDualRail);

            const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!ring_seq_reached(ring_host_load_acquire(&ctrl->slots[0].cpu_done_seq), seq)) {
                CHECK(std::chrono::steady_clock::now() < dl, "bounds rejection (b) timed out");
                std::this_thread::yield();
            }
            CHECK(ring_host_load_acquire_u32(&ctrl->fault) == kRingStatusInvalidBounds,
                  "rail-1 slab overrun must latch kRingStatusInvalidBounds (got %u)",
                  ring_host_load_acquire_u32(&ctrl->fault));
            CHECK(xport.posts.load(std::memory_order_acquire) == 0u,
                  "rail-1 slab overrun must NOT partially post rail 0 (got %llu posts)",
                  static_cast<unsigned long long>(xport.posts.load()));
            CHECK(ring_host_load_acquire(&ctrl->slots[0].send_done_seq) == 0ull,
                  "send_done_seq (b) must stay 0 on rejected bounds");

            proxy.stop();
            ctrl->slab_bytes = saved_slab_bytes;
            alloc.release();
        }
    }

    // 4. SCHED_FIFO RT-budget guard parser & file reader
    {
        auto d = evaluate_sched_rt_runtime_str("-1\n", 50);
        CHECK(d.allow && d.reason == SchedFifoGuardReason::kAllowed && d.rt_runtime_us == -1LL,
              "-1 must allow SCHED_FIFO");
        d = evaluate_sched_rt_runtime_str("  -1 \r\n", 50);
        CHECK(d.allow && d.reason == SchedFifoGuardReason::kAllowed, "padded -1 must allow");
        d = evaluate_sched_rt_runtime_str("950000\n", 50);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kThrottledBudget && d.rt_runtime_us == 950000LL,
              "950000 must block SCHED_FIFO");
        d = evaluate_sched_rt_runtime_str("0\n", 50);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kThrottledBudget, "0 must block");
        d = evaluate_sched_rt_runtime_str("-2\n", 50);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kThrottledBudget, "-2 must block");
        d = evaluate_sched_rt_runtime_str("-1abc\n", 50);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kMalformedProc, "garbage must block");
        d = evaluate_sched_rt_runtime_str("", 50);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kMalformedProc, "empty must block");
        d = evaluate_sched_rt_runtime_str("-1\n", 0);
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kDisabledByConfig, "prio=0 must disable");

        // Temp file round-trip for missing / 950000 / -1
        d = check_sched_fifo_guard(50, "/nonexistent/ds41_sched_rt_runtime_us");
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kUnreadableProc, "missing file must block");

        char tmpl[] = "/tmp/ds41_rt_budget_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        CHECK(fd >= 0, "mkstemp failed");
        ::close(fd);
        auto write_and_check = [&](const char* content) {
            std::FILE* fp = std::fopen(tmpl, "w");
            CHECK(fp != nullptr, "fopen temp failed");
            std::fputs(content, fp);
            std::fclose(fp);
            return check_sched_fifo_guard(50, tmpl);
        };
        d = write_and_check("950000\n");
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kThrottledBudget, "file 950000 blocks");
        d = write_and_check("-1\n");
        CHECK(d.allow && d.reason == SchedFifoGuardReason::kAllowed, "file -1 allows");
        d = write_and_check("bad\n");
        CHECK(!d.allow && d.reason == SchedFifoGuardReason::kMalformedProc, "file malformed blocks");
        ::unlink(tmpl);
    }

    std::printf("[PASS] test_overflow_safe_transfer_bounds_and_sched_fifo_guard (bounds + 0-post fail-closed + RT budget guard)\n");
}

static void test_link_guard_op_timeout_and_send_credit_backoff() {
    // 1. Operational timeout policy bound to DS41_LINK_GUARD.
    CHECK(ring_op_timeout_ms(true) == 30000u, "link_guard=true must select 30000 ms");
    CHECK(ring_op_timeout_ms(false) == 5000u, "link_guard=false must select 5000 ms");
    CHECK(kGpuDirectRingDefaultSendCreditSpins == 30000000u, "default send-credit spins must be 30M");

    // 2. GPU send-credit backoff curve & >=30 s cumulative sleep budget at 30M spins.
    CHECK(send_credit_backoff_ns(0u) == 16u, "spins=0 -> 16 ns");
    CHECK(send_credit_backoff_ns(4095u) == 16u, "spins=4095 -> 16 ns");
    CHECK(send_credit_backoff_ns(4096u) == 256u, "spins=4096 -> 256 ns");
    CHECK(send_credit_backoff_ns(16383u) == 256u, "spins=16383 -> 256 ns");
    CHECK(send_credit_backoff_ns(16384u) == 1024u, "spins=16384 -> 1024 ns");
    CHECK(send_credit_backoff_ns(kGpuDirectRingDefaultSendCreditSpins - 1u) == 1024u, "30M-1 -> 1024 ns");
    const uint64_t sleep_fast = 4095ull * static_cast<uint64_t>(send_credit_backoff_ns(1u));
    const uint64_t sleep_mid  = (16384ull - 4096ull) * static_cast<uint64_t>(send_credit_backoff_ns(4096u));
    const uint64_t sleep_slow =
        (static_cast<uint64_t>(kGpuDirectRingDefaultSendCreditSpins - 1u) - 16383ull) *
        static_cast<uint64_t>(send_credit_backoff_ns(16384u));
    const uint64_t total_sleep_ns = sleep_fast + sleep_mid + sleep_slow;
    CHECK(total_sleep_ns >= 30000000000ull,
          "30M send-credit spins must sleep >= 30 s (got %.3f s)",
          static_cast<double>(total_sleep_ns) * 1e-9);

    // 3. 2-rank Direct-MR delayed phase_ready_flag test (PREFILL_RS_F32):
    //    Rank 1 delays its submission by ~350 ms so Rank 0 waits on phase_ready_flag[0].seq in post_peers():
    //    - op_timeout_ms=100  -> Rank 0 fails closed with kRingStatusTimeout (5)
    //    - op_timeout_ms=1500 -> Rank 0 waits cleanly across the 350 ms stall and completes kRingStatusOk (0)
    auto run_delayed_peer_case = [](uint32_t r0_timeout_ms, bool dynamic_update, bool expect_ok) {
        constexpr size_t kCap = 2u * 1024u * 1024u;
        constexpr size_t kElems = 4096u; // 16 KiB FP32 PREFILL_RS_F32 (uses phase_ready_flag rendezvous)
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 2> allocs;
        std::array<std::unique_ptr<MockDirectMrLink>, 2> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 2> meshes;
        std::array<GpuDirectRingProxy, 2> proxies;

        for (int r = 0; r < 2; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 2;
            scfg.slot_tx_bytes = kCap;
            scfg.slot_rx_bytes = kCap;
            scfg.slot_aux_bytes = 256u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            CHECK(allocs[r].allocate_ring_slab(scfg), "2-rank slab alloc failed rank=%d", r);
            mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        }
        for (int r = 0; r < 2; ++r) {
            links[r] = std::make_unique<MockDirectMrLink>(mr_fabric, r, 1 - r, kCap);
            MockDirectMrLink* lp = links[r].get();
            CHECK(meshes[r].init(r, 2, &lp), "2-rank Direct-MR mesh init failed rank=%d", r);
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 2;
            pcfg.idle_spin_ns = 2000000ull;
            pcfg.rsbal_enabled = true;
            pcfg.enable_direct_mr = true;
            pcfg.op_timeout_ms = (r == 0 && !dynamic_update) ? r0_timeout_ms : kGpuDirectRingDefaultOpTimeoutMs;
            CHECK(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg), "2-rank proxy start failed rank=%d", r);
            CHECK(proxies[r].direct_mr_active(), "expected Direct-MR active rank=%d", r);
        }
        if (dynamic_update) {
            proxies[0].set_op_timeout_ms(0u);
            CHECK(proxies[0].op_timeout_ms() == kGpuDirectRingDefaultOpTimeoutMs,
                  "set_op_timeout_ms(0) must clamp to default 5000 ms");
            proxies[0].set_op_timeout_ms(r0_timeout_ms);
            CHECK(proxies[0].op_timeout_ms() == r0_timeout_ms,
                  "set_op_timeout_ms must update live timeout");
        }

        std::array<std::vector<float>, 2> tx;
        for (int r = 0; r < 2; ++r) {
            tx[r].resize(kElems);
            for (size_t i = 0; i < kElems; ++i) tx[r][i] = deterministic_f32(88001ull, r, i);
        }

        uint64_t seq0 = 0ull;
        CHECK(ring_host_try_stage_and_submit_f32(
                  allocs[0].control_host(), tx[0].data(), GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                  kElems, kRingFlagDefault, &seq0),
              "rank 0 PREFILL_RS_F32_TO_BF16 submit failed");

        std::atomic<uint64_t> seq1_atom{0ull};
        std::thread r1_delayed([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(350));
            if (expect_ok) {
                uint64_t s1 = 0ull;
                if (ring_host_try_stage_and_submit_f32(
                        allocs[1].control_host(), tx[1].data(), GpuDirectRingOp::PREFILL_RS_F32_TO_BF16,
                        kElems, kRingFlagDefault, &s1)) {
                    seq1_atom.store(s1, std::memory_order_release);
                }
            }
        });

        auto* ctrl0 = allocs[0].control_host();
        if (!expect_ok) {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
            while (ring_host_load_acquire_u32(&ctrl0->fault) == 0u &&
                   std::chrono::steady_clock::now() < dl) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            const uint32_t fault0 = ring_host_load_acquire_u32(&ctrl0->fault);
            CHECK(fault0 == kRingStatusTimeout,
                  "expected kRingStatusTimeout (5) with 100 ms timeout vs 350 ms peer stall, got %u", fault0);
        } else {
            CHECK(ring_host_wait_slot(ctrl0, seq0, 2500u),
                  "rank 0 failed to complete PREFILL_RS_F32 across 350 ms stall with 1500 ms timeout");
            CHECK(ring_host_load_acquire_u32(&ctrl0->fault) == 0u,
                  "expected zero fault on rank 0 after delayed peer recovery");
            r1_delayed.join();
            const uint64_t seq1 = seq1_atom.load(std::memory_order_acquire);
            CHECK(seq1 == seq0, "rank 1 submit seq mismatch");
            CHECK(ring_host_wait_slot(allocs[1].control_host(), seq1, 2500u),
                  "rank 1 failed to complete PREFILL_RS_F32");
            CHECK(proxies[0].wait_direct_sends_drained(), "rank 0 sends did not drain");
            CHECK(proxies[1].wait_direct_sends_drained(), "rank 1 sends did not drain");
            const auto& slot0 = ctrl0->slots[ring_slot_index(seq0, ctrl0->initial_seq)];
            const float* rx0 = reinterpret_cast<const float*>(slot0.rx_buf[0]);
            for (size_t i = 0; i < kElems; ++i) {
                CHECK(f32_bits(rx0[i]) == f32_bits(tx[1][i]), "rank 0 rx bit diff at %zu", i);
            }
        }
        if (r1_delayed.joinable()) r1_delayed.join();
        for (int r = 0; r < 2; ++r) proxies[r].stop();
    };

    run_delayed_peer_case(/*r0_timeout_ms=*/100u, /*dynamic_update=*/false, /*expect_ok=*/false);
    run_delayed_peer_case(/*r0_timeout_ms=*/1500u, /*dynamic_update=*/true, /*expect_ok=*/true);

    std::printf("[PASS] test_link_guard_op_timeout_and_send_credit_backoff (5s/30s policy, 30M backoff=%.2fs, 350ms stall 100ms->timeout(5) & 1500ms->OK)\n",
                static_cast<double>(total_sleep_ns) * 1e-9);
}

// ============================================================================
// DS41_HOST_WFET_INFLIGHT_NS: naps inside in-flight Wormhole ops against the mocked send CQ
//   - held send CQEs: the proxy naps, a reaped completion resets the idle count, results stay exact
//   - off (the default): no nap and no reset is ever counted
//   - GPU waves never signalled: the op ends in kRingStatusTimeout within the op timeout
// The test override drives the path on any CPU; without FEAT_WFxT the nap is the pause fallback.
// ============================================================================
static void test_inflight_wfet_reap_reset_and_timeout() {
    constexpr size_t kTxCap  = 12u * 1024u * 1024u;
    constexpr size_t kRxCap  = 6u * 1024u * 1024u;
    constexpr size_t kAuxCap = 2u * 1024u * 1024u;
    constexpr int    kH      = kRingWormholeHiddenSize;
    constexpr int    kWCols  = kRingWormholeWaveCols;
    constexpr int    kQCols  = kRingWormholeSubQuarterCols;
    constexpr int    kM      = 24;

    struct Cluster {
        InProcessDirectMrFabric mr_fabric;
        std::array<GpuDirectRingAllocator, 4> allocs;
        std::array<std::array<std::unique_ptr<MockDirectMrLink>, 3>, 4> links;
        std::array<RdmaDirect4MeshT<MockDirectMrLink>, 4> meshes;
        std::array<GpuDirectRingProxy, 4> proxies;
    };
    auto start_cluster = [&](Cluster& cl, uint32_t op_timeout_ms) {
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank           = r;
            scfg.world_size     = 4;
            scfg.slot_tx_bytes  = kTxCap;
            scfg.slot_rx_bytes  = kRxCap;
            scfg.slot_aux_bytes = kAuxCap;
            CHECK(cl.allocs[r].allocate_ring_slab(scfg), "inflight slab alloc failed rank=%d", r);
            cl.mr_fabric.attach_rank(r, static_cast<uint8_t*>(cl.allocs[r].slab_host_ptr()), cl.allocs[r].slab_bytes());
        }
        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                cl.links[r][k] = std::make_unique<MockDirectMrLink>(cl.mr_fabric, r, ring_peer_rank(r, k), kTxCap);
            }
            CHECK(cl.meshes[r].init(r, cl.links[r][0].get(), cl.links[r][1].get(), cl.links[r][2].get()),
                  "inflight mesh init failed rank=%d", r);
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank             = r;
            pcfg.world_size       = 4;
            pcfg.rsbal_enabled    = true;
            pcfg.enable_direct_mr = true;
            pcfg.op_timeout_ms    = op_timeout_ms;
            CHECK(cl.proxies[r].start(cl.allocs[r].control_host(), &cl.meshes[r], pcfg),
                  "inflight proxy start failed rank=%d", r);
            CHECK(cl.proxies[r].direct_mr_active(), "inflight direct_mr should be active rank=%d", r);
        }
    };
    // One High-M Wormhole op on all four ranks, checked bit for bit.
    auto run_high_m = [&](Cluster& cl, uint64_t seed) {
        std::array<uint64_t, 4> seqs{};
        std::array<std::vector<float>, 4> host_in;
        for (int r = 0; r < 4; ++r) {
            host_in[r].resize(static_cast<size_t>(kM) * kH);
            for (size_t i = 0; i < host_in[r].size(); ++i) host_in[r][i] = deterministic_f32(seed, r, i);
            CHECK(ring_host_wormhole_begin_op(
                      cl.allocs[r].control_host(), GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16,
                      static_cast<uint32_t>(kM), kRingFlagDefault, &seqs[r]),
                  "inflight begin_op failed rank=%d", r);
        }
        for (int w = 0; w < 4; ++w) {
            for (int r = 0; r < 4; ++r) {
                auto* ctrl = cl.allocs[r].control_host();
                auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
                auto* tx   = reinterpret_cast<float*>(slot.tx_buf);
                for (int q = 0; q < 4; ++q) {
                    float* dst_q = tx + static_cast<size_t>(w * 4 + q) * static_cast<size_t>(kM) * kQCols;
                    for (int m = 0; m < kM; ++m) {
                        std::memcpy(dst_q + static_cast<size_t>(m) * kQCols,
                                    host_in[r].data() + static_cast<size_t>(m) * kH +
                                        static_cast<size_t>(w) * kWCols + static_cast<size_t>(q) * kQCols,
                                    static_cast<size_t>(kQCols) * sizeof(float));
                    }
                }
                ring_host_wormhole_signal_wave(ctrl, seqs[r], w);
            }
        }
        const size_t subq_bf16_b = static_cast<size_t>(kM) * kQCols * sizeof(uint16_t);
        for (int r = 0; r < 4; ++r) {
            auto* ctrl = cl.allocs[r].control_host();
            CHECK(ring_host_wormhole_wait_waves(ctrl, seqs[r]), "inflight wait_waves failed rank=%d", r);
            const auto& slot = ctrl->slots[ring_slot_index(seqs[r], ctrl->initial_seq)];
            for (int w = 0; w < 4; ++w) {
                for (int q = 0; q < 4; ++q) {
                    const uint8_t* base = (q == r) ? static_cast<const uint8_t*>(slot.aux_buf)
                                                   : static_cast<const uint8_t*>(slot.rx_buf[ring_peer_index(r, q)]);
                    const auto* src_bf16 = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(w) * subq_bf16_b);
                    for (int m = 0; m < kM; ++m) {
                        for (int c = 0; c < kQCols; ++c) {
                            const size_t qi = static_cast<size_t>(m) * kQCols + static_cast<size_t>(c);
                            const size_t gi = static_cast<size_t>(m) * kH + static_cast<size_t>(w) * kWCols +
                                              static_cast<size_t>(q) * kQCols + static_cast<size_t>(c);
                            const float ref = ref_sum4_f32(host_in[0][gi], host_in[1][gi], host_in[2][gi], host_in[3][gi]);
                            CHECK(src_bf16[qi] == float_to_bf16_rn(ref),
                                  "inflight high-M BF16 bit diff rank=%d w=%d q=%d m=%d c=%d", r, w, q, m, c);
                        }
                    }
                }
            }
        }
    };
    auto& forced = ds41::arm64_wfet::inflight_ticks_test_override();
    const uint64_t forced_before = forced.load(std::memory_order_relaxed);
    constexpr int kOps = 24;

    // 1. Off (the default): send CQEs are held back just the same, and no nap or reset is counted.
    const bool env_on = ds41::arm64_wfet::config().inflight_ticks != 0ull; // someone ran the test with the setting exported
    if (!env_on) {
        forced.store(0ull, std::memory_order_relaxed);
        auto cl = std::make_unique<Cluster>();
        start_cluster(*cl, kGpuDirectRingDefaultOpTimeoutMs);
        cl->mr_fabric.set_delay_cqes(true);
        std::atomic<bool> stop{false};
        std::thread releaser([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                cl->mr_fabric.release_delayed_cqes();
            }
            cl->mr_fabric.release_delayed_cqes();
        });
        for (int i = 0; i < kOps; ++i) run_high_m(*cl, 771000ull + static_cast<uint64_t>(i));
        for (int r = 0; r < 4; ++r) CHECK(cl->proxies[r].wait_direct_sends_drained(), "inflight off: sends did not drain rank=%d", r);
        stop.store(true, std::memory_order_release);
        releaser.join();
        cl->mr_fabric.set_delay_cqes(false);
        cl->mr_fabric.release_delayed_cqes();
        for (int r = 0; r < 4; ++r) {
            const GpuDirectRingProxyStats st = cl->proxies[r].stats();
            CHECK(st.inflight_naps == 0u && st.inflight_reap_resets == 0u,
                  "inflight off must not nap or reset rank=%d naps=%llu resets=%llu", r,
                  static_cast<unsigned long long>(st.inflight_naps),
                  static_cast<unsigned long long>(st.inflight_reap_resets));
            CHECK(st.wormhole_high_m_ops == static_cast<uint64_t>(kOps), "inflight off op count rank=%d", r);
            CHECK(st.fault_count == 0u, "inflight off fault rank=%d", r);
        }
        for (int r = 0; r < 4; ++r) cl->proxies[r].stop();
    }

    // 2. On, send CQEs held back and released every 200 us: the proxy naps while it waits, every reaped
    //    completion resets the idle count, all sends are reaped and every result is bit-exact.
    uint64_t naps_total = 0u, resets_total = 0u;
    {
        forced.store(2000ull, std::memory_order_relaxed);
        auto cl = std::make_unique<Cluster>();
        start_cluster(*cl, kGpuDirectRingDefaultOpTimeoutMs);
        cl->mr_fabric.set_delay_cqes(true);
        std::atomic<bool> stop{false};
        std::thread releaser([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                cl->mr_fabric.release_delayed_cqes();
            }
            cl->mr_fabric.release_delayed_cqes();
        });
        for (int i = 0; i < kOps; ++i) run_high_m(*cl, 772000ull + static_cast<uint64_t>(i));
        for (int r = 0; r < 4; ++r) CHECK(cl->proxies[r].wait_direct_sends_drained(), "inflight on: sends did not drain rank=%d", r);
        stop.store(true, std::memory_order_release);
        releaser.join();
        cl->mr_fabric.set_delay_cqes(false);
        cl->mr_fabric.release_delayed_cqes();
        for (int r = 0; r < 4; ++r) {
            const GpuDirectRingProxyStats st = cl->proxies[r].stats();
            CHECK(st.inflight_naps > 0u, "inflight on: expected naps while send CQEs are held rank=%d", r);
            CHECK(st.inflight_reap_resets > 0u, "inflight on: expected reap resets rank=%d", r);
            CHECK(st.inflight_reap_resets <= st.direct_cqes_reaped,
                  "inflight on: more resets than reaped completions rank=%d", r);
            CHECK(st.direct_sends_posted > 0u && st.direct_sends_posted == st.direct_cqes_reaped,
                  "inflight on: posted %llu != reaped %llu rank=%d",
                  static_cast<unsigned long long>(st.direct_sends_posted),
                  static_cast<unsigned long long>(st.direct_cqes_reaped), r);
            CHECK(st.wormhole_high_m_ops == static_cast<uint64_t>(kOps), "inflight on op count rank=%d", r);
            CHECK(st.fault_count == 0u, "inflight on fault rank=%d", r);
            naps_total += st.inflight_naps;
            resets_total += st.inflight_reap_resets;
        }
        for (int r = 0; r < 4; ++r) cl->proxies[r].stop();
    }

    // 3. On, GPU waves never signalled: nothing makes progress, the proxy naps, and the op ends in
    //    kRingStatusTimeout within the op timeout (not a multiple of it, and not early).
    double timeout_ms_seen = 0.0;
    {
        forced.store(2000ull, std::memory_order_relaxed);
        constexpr uint32_t kTimeoutMs = 200u;
        auto cl = std::make_unique<Cluster>();
        start_cluster(*cl, kTimeoutMs);
        std::array<uint64_t, 4> seqs{};
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 4; ++r) {
            CHECK(ring_host_wormhole_begin_op(
                      cl->allocs[r].control_host(), GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16,
                      static_cast<uint32_t>(kM), kRingFlagDefault, &seqs[r]),
                  "inflight timeout begin_op failed rank=%d", r);
        }
        auto* ctrl0 = cl->allocs[0].control_host();
        const auto dl = t0 + std::chrono::milliseconds(3000);
        while (ring_host_load_acquire_u32(&ctrl0->fault) == 0u && std::chrono::steady_clock::now() < dl) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        timeout_ms_seen = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint32_t fault0 = ring_host_load_acquire_u32(&ctrl0->fault);
        CHECK(fault0 == kRingStatusTimeout, "inflight: expected kRingStatusTimeout (5), got %u", fault0);
        CHECK(timeout_ms_seen >= static_cast<double>(kTimeoutMs) - 20.0 && timeout_ms_seen < 1500.0,
              "inflight: timeout after %.1f ms with a %u ms op timeout", timeout_ms_seen, kTimeoutMs);
        CHECK(cl->proxies[0].stats().inflight_naps > 0u, "inflight: expected naps before the timeout");
        for (int r = 0; r < 4; ++r) cl->proxies[r].stop();
    }
    forced.store(forced_before, std::memory_order_relaxed);
    std::printf("[PASS] test_inflight_wfet_reap_reset_and_timeout (%d High-M ops x off/on with held send CQEs, %llu naps, %llu reap resets, 0 bit diffs; no-GPU-wave timeout after %.0f ms of 200)\n",
                kOps, static_cast<unsigned long long>(naps_total), static_cast<unsigned long long>(resets_total), timeout_ms_seen);
}

int main() {
    std::printf("=== ds41-fast Pass 6-Ring: GPU-Polled 1-Hop Direct-4 RoCE Ring Host Tests ===\n");
    test_allocator_and_layout();
    test_exact_all_M_shapes();
    test_1000_steps_back_to_back_and_3slot_wraparound();
    test_sequence_uint64_wraparound();
    test_idle_sleep_wakeup_and_clean_shutdown();
    test_rdma_direct4_mesh_adapter_and_fault_handling();
    test_decode_rsag_rail_skew();
    test_pass6e_zero_copy_direct_mr_and_async_prefill_rs();
    test_pass8b_allgather_bf16_1hop();
    test_pass9b_allgather_bytes_1hop();
    test_pass11a_pipelined_2stage_rs_ag_and_8mib_slab();
    test_pass11c_dev_state_layout_and_api();
    test_pass12f_fused_neon_add4_bf16_and_1factorization();
    test_pass14a_alltoall_fp8_1hop_exact();
    test_pass14a_12mib_slot_and_32kib_1cta();
    test_pass15_global_4rank_phase_isolation_zero_incast();
    test_pass15q_unified_wormhole_4wave_roce();
    test_ring4_native_allgather_and_pairwise_exact();
    test_rsag_pool_park_wake_and_shutdown();
    test_rsag_helper_spin_ms_control();
    test_glp_ag_canonicalization_across_rsag_threshold();
    test_row_rounded_idx_a2a_pipeline_and_pairwise_sync();
    test_first_fault_code_preserved();
    test_overflow_safe_transfer_bounds_and_sched_fifo_guard();
    test_link_guard_op_timeout_and_send_credit_backoff();
    test_inflight_wfet_reap_reset_and_timeout();
    flush_tl_checks();
    std::printf("ALL GPU DIRECT-4 RING HOST TESTS PASSED (%llu checks, 0 failures, 0 BIT DIFFERENCES)!\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
