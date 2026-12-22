#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace ds41::wormhole;
using namespace ds41::comm;

std::atomic<uint64_t> g_checks{0};

#define CHECK(cond, ...)                                                          \
    do {                                                                          \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                        \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);           \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float deterministic_f32(uint64_t seed, int rank, size_t idx) noexcept {
    uint64_t x = (seed * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(rank + 1) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(idx + 1) * 0x94D049BB133111EBull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;

    const uint32_t mode = static_cast<uint32_t>(idx & 15u);
    if (mode == 0u) {
        // Exact BF16 tie-to-even midpoint values
        const int32_t s = (x & 1u) ? 1 : -1;
        return static_cast<float>(s) * (1.0f + static_cast<float>((x >> 1) & 127u) * 0.00390625f);
    }
    const double norm = static_cast<double>(static_cast<int64_t>(x >> 11) - (1LL << 52)) /
                        static_cast<double>(1LL << 52);
    const float scale = (mode == 1u) ? 64.0f : ((mode == 2u) ? 1e-4f : 4.0f);
    return static_cast<float>(norm) * scale;
}

inline float ref_canonical_sum4(float r0, float r1, float r2, float r3) noexcept {
    return (r0 + r1) + (r2 + r3);
}

// ============================================================================
// Multi-Threaded Direct-MR 4-Rank Loopback Fabric (`IRingTransport`)
//   Copies bytes directly between coherent rank slabs + atomic release inline
//   flag + Send CQE generation + per-pair byte symmetry accounting.
// ============================================================================
class DirectMrLoopbackFabric {
public:
    void register_rank_slab(int rank, void* base, size_t bytes) noexcept {
        slab_base_[rank]  = reinterpret_cast<uint8_t*>(base);
        slab_bytes_[rank] = bytes;
    }

    bool post_write_with_flag(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_base = slab_base_[src_rank];
        uint8_t* dst_base = slab_base_[dst_rank];
        if (!src_base || !dst_base) return false;
        if (local_off + data_bytes > slab_bytes_[src_rank] ||
            remote_off + data_bytes > slab_bytes_[dst_rank] ||
            remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) {
            return false;
        }

        if (data_bytes > 0u) {
            std::memcpy(dst_base + remote_off, src_base + local_off, data_bytes);
        }
        std::atomic_thread_fence(std::memory_order_release);
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_base + remote_flag_off);
        ring_host_store_release(flag_ptr, flag_val);

        tx_bytes_matrix_[src_rank][dst_rank].fetch_add(data_bytes, std::memory_order_relaxed);
        tx_writes_matrix_[src_rank][dst_rank].fetch_add(1u, std::memory_order_relaxed);

        const int pidx = ring_peer_index(src_rank, dst_rank);
        {
            std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
            cq_[src_rank][pidx][rail].push_back(wr_id);
        }
        return true;
    }

    int poll_send_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || src_rank == dst_rank || rail >= 2u) {
            return -1;
        }
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        int n = 0;
        while (n < max_cqes && !cq_[src_rank][pidx][rail].empty()) {
            wr_ids_out[n++] = cq_[src_rank][pidx][rail].front();
            cq_[src_rank][pidx][rail].pop_front();
        }
        return n;
    }

    uint64_t tx_bytes(int src, int dst) const noexcept {
        return tx_bytes_matrix_[src][dst].load(std::memory_order_relaxed);
    }
    uint64_t tx_writes(int src, int dst) const noexcept {
        return tx_writes_matrix_[src][dst].load(std::memory_order_relaxed);
    }
    void reset_counters() noexcept {
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                tx_bytes_matrix_[i][j].store(0u, std::memory_order_relaxed);
                tx_writes_matrix_[i][j].store(0u, std::memory_order_relaxed);
            }
        }
    }

private:
    uint8_t* slab_base_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::mutex cq_mtx_[4][3][2];
    std::deque<uint64_t> cq_[4][3][2];
    std::atomic<uint64_t> tx_bytes_matrix_[4][4]{};
    std::atomic<uint64_t> tx_writes_matrix_[4][4]{};
};

class DirectMrLoopbackTransport final : public IRingTransport {
public:
    DirectMrLoopbackTransport(DirectMrLoopbackFabric& fab, int rank)
        : fab_(fab), rank_(rank) {}

    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 4u * 1024u * 1024u; }

    bool exchange_round(const RingPeerTransfer*, size_t) override { return false; }

    bool supports_direct_mr() const noexcept override { return true; }

    bool post_direct_write_with_flag(
        int peer_rank, uint32_t rail,
        size_t local_data_off, size_t remote_data_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) override {
        return fab_.post_write_with_flag(
            rank_, peer_rank, rail, local_data_off, remote_data_off,
            data_bytes, remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) override {
        return fab_.poll_send_cq(rank_, peer_rank, rail, wr_ids_out, max_cqes);
    }

    void record_direct_stats(
        size_t wire_bytes, size_t r0_bytes, size_t r1_bytes, bool inline_hit, bool new_round
    ) noexcept override {
        if (new_round) stats_.rounds_completed += 1u;
        stats_.exchanges_completed += 1u;
        stats_.total_tx_bytes      += wire_bytes;
        stats_.rail0_tx_bytes      += r0_bytes;
        stats_.rail1_tx_bytes      += r1_bytes;
        if (inline_hit) stats_.inline_tx_count += 1u;
    }

    RingTransportStats stats() const noexcept override { return stats_; }

private:
    DirectMrLoopbackFabric& fab_;
    int                     rank_ = 0;
    RingTransportStats      stats_{};
};

// Simple barrier-based fallback `IRingTransport` (no Direct-MR) to test fallback path too
class FallbackExchangeFabric {
public:
    bool exchange_round(int rank, const RingPeerTransfer* xfers, size_t count) {
        std::unique_lock<std::mutex> lk(mtx_);
        const uint64_t gen = gen_;
        for (size_t i = 0; i < count; ++i) {
            pending_[rank][xfers[i].peer_rank] = xfers[i];
        }
        arrived_ += 1;
        if (arrived_ == 4) {
            for (int r = 0; r < 4; ++r) {
                for (int p = 0; p < 4; ++p) {
                    if (r == p) continue;
                    const RingPeerTransfer& tx = pending_[r][p];
                    const RingPeerTransfer& rx = pending_[p][r];
                    if (tx.tx_bytes != rx.rx_bytes || tx.seq != rx.seq) {
                        ok_ = false;
                    } else if (tx.tx_bytes > 0u) {
                        std::memcpy(rx.rx_ptr, tx.tx_ptr, tx.tx_bytes);
                    }
                }
            }
            arrived_ = 0;
            gen_ += 1;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&]() { return gen_ != gen; });
        }
        return ok_;
    }

private:
    std::mutex              mtx_;
    std::condition_variable cv_;
    RingPeerTransfer        pending_[4][4]{};
    int                     arrived_ = 0;
    uint64_t                gen_     = 0;
    bool                    ok_      = true;
};

class FallbackExchangeTransport final : public IRingTransport {
public:
    FallbackExchangeTransport(FallbackExchangeFabric& fab, int rank) : fab_(fab), rank_(rank) {}
    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 4u * 1024u * 1024u; }
    bool   supports_direct_mr() const noexcept override { return false; }
    bool   exchange_round(const RingPeerTransfer* xfers, size_t count) override {
        return fab_.exchange_round(rank_, xfers, count);
    }
private:
    FallbackExchangeFabric& fab_;
    int                     rank_ = 0;
};

struct WormholeSimCluster4 {
    DirectMrLoopbackFabric fab;
    std::array<WormholeSlabAllocator, 4> allocs;
    std::array<std::unique_ptr<DirectMrLoopbackTransport>, 4> transports;
    std::array<WormholeRoceProxy, 4> proxies;

    bool init(uint64_t initial_seq = 0ull, size_t tx_bytes = 2u * 1024u * 1024u, size_t rx_bytes = 2u * 1024u * 1024u) {
        for (int r = 0; r < 4; ++r) {
            WormholeSlabConfig scfg{};
            scfg.rank               = r;
            scfg.world_size         = 4;
            scfg.slot_tx_bytes      = tx_bytes;
            scfg.slot_rx_bytes      = rx_bytes;
            scfg.slot_aux_bytes     = 1u * 1024u * 1024u;
            scfg.initial_seq        = initial_seq;
            scfg.prefer_cuda_mapped = false;
            if (!allocs[r].allocate(scfg)) return false;
            fab.register_rank_slab(r, allocs[r].slab_host_ptr(), allocs[r].slab_bytes());
        }
        // Verify identical layout checksums across all 4 ranks!
        const uint64_t cksum0 = allocs[0].control_host()->layout_checksum;
        for (int r = 1; r < 4; ++r) {
            if (allocs[r].control_host()->layout_checksum != cksum0) return false;
        }
        for (int r = 0; r < 4; ++r) {
            transports[r] = std::make_unique<DirectMrLoopbackTransport>(fab, r);
            WormholeProxyConfig pcfg{};
            pcfg.rank          = r;
            pcfg.world_size    = 4;
            pcfg.initial_seq   = initial_seq;
            pcfg.rsbal_enabled = true;
            if (!proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg)) {
                return false;
            }
        }
        return true;
    }

    void stop() {
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        for (int r = 0; r < 4; ++r) allocs[r].release();
    }

    ~WormholeSimCluster4() { stop(); }
};

// ============================================================================
// Test 1: Env gate, Mode Selection, Bijective Wave/Sub-Quarter Layout, NEON Sum
// ============================================================================
void test_geometry_and_env_gate() {
    CHECK(!wormhole_roce_enabled_from_str(nullptr), "nullptr should disable");
    CHECK(!wormhole_roce_enabled_from_str(""), "empty should disable");
    CHECK(!wormhole_roce_enabled_from_str("0"), "0 should disable");
    CHECK(!wormhole_roce_enabled_from_str("false"), "false should disable");
    CHECK(wormhole_roce_enabled_from_str("1"), "1 should enable");
    CHECK(wormhole_roce_enabled_from_str("true"), "true should enable");
    CHECK(wormhole_roce_enabled_from_str("YES"), "YES should enable");

    CHECK(select_wormhole_mode(1, 5120, true, false) == WormholeMode::DISABLED, "disabled gate");
    CHECK(select_wormhole_mode(6, 4096, true, true) == WormholeMode::DISABLED, "H!=5120 disabled");
    CHECK(select_wormhole_mode(1, 5120, true, true) == WormholeMode::LOW_M_1HOP_AR, "M=1 low-M");
    CHECK(select_wormhole_mode(6, 5120, true, true) == WormholeMode::LOW_M_1HOP_AR, "M=6 low-M");
    CHECK(select_wormhole_mode(8, 5120, true, true) == WormholeMode::LOW_M_1HOP_AR, "M=8 low-M");
    CHECK(select_wormhole_mode(9, 5120, true, true) == WormholeMode::HIGH_M_RS_F32_AG_BF16, "M=9 high-M");
    CHECK(select_wormhole_mode(64, 5120, true, true) == WormholeMode::HIGH_M_RS_F32_AG_BF16, "M=64 high-M");
    CHECK(select_wormhole_mode(64, 5120, false, true) == WormholeMode::LOW_M_1HOP_AR, "!bf16_ag_exact stays 1-hop");

    // Verify Low-M wave bytes stay strictly below 64 KiB crossover for M <= 8
    for (int M = 1; M <= kWormholeLowMMaxM; ++M) {
        CHECK(wormhole_wave_bytes_low_m(M) < 65536u, "M=%d wave_bytes=%zu >= 64 KiB", M, wormhole_wave_bytes_low_m(M));
    }

    // Verify exact bijection on [0, M * 5120) for BOTH WAVE_MAJOR and WAVE_SUBQ_MAJOR
    for (int M : {1, 6, 8, 12, 24, 64, 96, 128, 160, kWormholeHighMMaxM}) {
        const size_t total = static_cast<size_t>(M) * kWormholeHiddenSize;
        std::vector<uint8_t> seen_lo(total, 0u), seen_hi(total, 0u);
        for (int tok = 0; tok < M; ++tok) {
            for (int col = 0; col < kWormholeHiddenSize; ++col) {
                const size_t i_lo = wormhole_tx_index_low_m(M, tok, col);
                const size_t i_hi = wormhole_tx_index_high_m(M, tok, col);
                CHECK(i_lo < total && seen_lo[i_lo] == 0u, "Low-M bijection broken at M=%d tok=%d col=%d", M, tok, col);
                CHECK(i_hi < total && seen_hi[i_hi] == 0u, "High-M bijection broken at M=%d tok=%d col=%d", M, tok, col);
                seen_lo[i_lo] = 1u;
                seen_hi[i_hi] = 1u;
                // Verify 4-float & 8-bf16 alignment preservation
                if ((col & 3) == 0) {
                    CHECK((i_lo & 3u) == 0u && (i_hi & 3u) == 0u, "4-elem alignment broken");
                }
                if ((col & 7) == 0) {
                    CHECK((i_lo & 7u) == 0u && (i_hi & 7u) == 0u, "8-elem alignment broken");
                }
            }
        }
    }

    // Verify NEON/scalar `wormhole_add4_f32_to_bf16_rn` bit-exactness across adversarial values
    constexpr size_t kN = 1031;
    std::array<std::vector<float>, 4> r;
    for (int k = 0; k < 4; ++k) {
        r[k].resize(kN);
        for (size_t i = 0; i < kN; ++i) r[k][i] = deterministic_f32(12345ull, k, i);
    }
    // Inject special IEEE-754 edge cases: +-0, +-inf, NaN, exact BF16 tie-to-even, subnormal
    r[0][0] = 0.0f; r[1][0] = -0.0f; r[2][0] = 0.0f; r[3][0] = -0.0f;
    r[0][1] = std::numeric_limits<float>::infinity(); r[1][1] = 1.0f; r[2][1] = 2.0f; r[3][1] = 3.0f;
    r[0][2] = std::numeric_limits<float>::quiet_NaN(); r[1][2] = 0.0f; r[2][2] = 0.0f; r[3][2] = 0.0f;
    r[0][3] = 1.0f; r[1][3] = 1.0f / 256.0f; r[2][3] = 0.0f; r[3][3] = 0.0f; // tie-to-even
    r[0][4] = 1e-40f; r[1][4] = 1e-40f; r[2][4] = 0.0f; r[3][4] = 0.0f;      // subnormal

    std::vector<uint16_t> got(kN, 0u);
    wormhole_add4_f32_to_bf16_rn(r[0].data(), r[1].data(), r[2].data(), r[3].data(), got.data(), kN);
    for (size_t i = 0; i < kN; ++i) {
        const uint16_t exp = float_to_bf16_rn(ref_canonical_sum4(r[0][i], r[1][i], r[2][i], r[3][i]));
        CHECK(got[i] == exp, "wormhole_add4_f32_to_bf16_rn mismatch at i=%zu: got=0x%04x exp=0x%04x", i, got[i], exp);
    }

    std::printf("[PASS] test_geometry_and_env_gate (env gate, mode select, 16B bijection, 0-ULP NEON/scalar sum)\n");
}

// ============================================================================
// Helper: Run ONE 4-rank Wormhole op with configurable per-rank wave arrival
//   order (in-order or adversarial out-of-order!) and verify 0 / N bit diffs!
// ============================================================================
void run_and_verify_op(
    WormholeSimCluster4& cl,
    int M,
    uint64_t seed,
    bool out_of_order_waves,
    bool check_symmetry = false
) {
    const WormholeMode mode = select_wormhole_mode(M, kWormholeHiddenSize, true, true);
    const size_t total = static_cast<size_t>(M) * kWormholeHiddenSize;

    // Generate deterministic row-major [M, 5120] partial outputs per rank
    std::array<std::vector<float>, 4> row_in;
    for (int r = 0; r < 4; ++r) {
        row_in[r].resize(total);
        for (size_t i = 0; i < total; ++i) {
            row_in[r][i] = deterministic_f32(seed, r, i);
        }
    }

    // Exact reference canonical ((r0+r1)+(r2+r3))
    std::vector<float> ref_f32(total);
    std::vector<uint16_t> ref_bf16(total);
    for (size_t i = 0; i < total; ++i) {
        ref_f32[i]  = ref_canonical_sum4(row_in[0][i], row_in[1][i], row_in[2][i], row_in[3][i]);
        ref_bf16[i] = float_to_bf16_rn(ref_f32[i]);
    }

    // Per-rank wave firing order (distinct permutations across all 4 ranks when out_of_order!)
    static constexpr int kOopOrders[4][4] = {
        {3, 1, 0, 2},
        {2, 3, 1, 0},
        {1, 0, 3, 2},
        {0, 3, 2, 1}
    };
    static constexpr int kInOrder[4] = {0, 1, 2, 3};

    if (check_symmetry) {
        cl.fab.reset_counters();
    }

    std::array<uint64_t, 4> seqs{};
    std::array<std::vector<float>, 4> out_f32;
    std::array<std::vector<uint16_t>, 4> out_bf16;
    for (int r = 0; r < 4; ++r) {
        out_f32[r].resize(total, 0.0f);
        out_bf16[r].resize(total, 0u);
    }

    // Launch 4 concurrent rank producer+consumer threads (simulating 4 independent Sparks!)
    std::array<std::thread, 4> rank_threads;
    for (int r = 0; r < 4; ++r) {
        rank_threads[r] = std::thread([&, r]() {
            WormholeControl* ctrl = cl.allocs[r].control_host();
            uint64_t seq = 0ull;
            CHECK(wormhole_host_begin_op(ctrl, mode, static_cast<uint32_t>(M), &seq),
                  "rank %d begin_op failed", r);
            seqs[r] = seq;

            const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
            WormholeSlot& slot = ctrl->slots[sidx];
            auto* tx_f32 = reinterpret_cast<float*>(slot.tx_buf);

            const int* order = out_of_order_waves ? kOopOrders[(r + static_cast<int>(seed)) & 3] : kInOrder;

            // Write each wave directly into dev_tx_buf in canonical layout, then ring its wave doorbell!
            for (int step = 0; step < kWormholeNumWaves; ++step) {
                const int w = order[step];
                const int col0 = w * kWormholeWaveCols;
                for (int tok = 0; tok < M; ++tok) {
                    for (int c_in_w = 0; c_in_w < kWormholeWaveCols; ++c_in_w) {
                        const int col = col0 + c_in_w;
                        const float val = row_in[r][static_cast<size_t>(tok) * kWormholeHiddenSize + static_cast<size_t>(col)];
                        const size_t dst_i = (mode == WormholeMode::LOW_M_1HOP_AR)
                            ? wormhole_tx_index_low_m(M, tok, col)
                            : wormhole_tx_index_high_m(M, tok, col);
                        tx_f32[dst_i] = val;
                    }
                }
                if (out_of_order_waves && ((r + step) & 1)) {
                    std::this_thread::yield();
                }
                wormhole_host_signal_wave(ctrl, seq, w);
            }

            CHECK(wormhole_host_wait_waves(ctrl, seq), "rank %d wait_waves failed (M=%d, seed=%llu)",
                  r, M, static_cast<unsigned long long>(seed));

            if (mode == WormholeMode::LOW_M_1HOP_AR) {
                wormhole_host_reduce_low_m(ctrl, seq, out_f32[r].data(), out_bf16[r].data());
            } else {
                wormhole_host_unpack_high_m_bf16(ctrl, seq, out_bf16[r].data());
            }
        });
    }
    for (int r = 0; r < 4; ++r) rank_threads[r].join();

    // Verify 0 / N bit diffs across ALL 4 ranks!
    for (int r = 0; r < 4; ++r) {
        size_t f32_diffs = 0u, bf16_diffs = 0u;
        for (size_t i = 0; i < total; ++i) {
            if (mode == WormholeMode::LOW_M_1HOP_AR) {
                if (f32_bits(out_f32[r][i]) != f32_bits(ref_f32[i])) ++f32_diffs;
            }
            if (out_bf16[r][i] != ref_bf16[i]) ++bf16_diffs;
        }
        CHECK(f32_diffs == 0u, "rank %d M=%d Low-M FP32 diffs=%zu / %zu", r, M, f32_diffs, total);
        CHECK(bf16_diffs == 0u, "rank %d M=%d BF16 diffs=%zu / %zu", r, M, bf16_diffs, total);
    }

    // Verify perfect all-to-all wire symmetry (zero 3-to-1 RX incast!)
    if (check_symmetry) {
        const uint64_t expected_per_pair = (mode == WormholeMode::LOW_M_1HOP_AR)
            ? (4ull * wormhole_wave_bytes_low_m(M))
            : (4ull * (wormhole_subq_f32_bytes(M) + wormhole_subq_bf16_bytes(M)));
        for (int src = 0; src < 4; ++src) {
            for (int dst = 0; dst < 4; ++dst) {
                if (src == dst) continue;
                CHECK(cl.fab.tx_bytes(src, dst) == expected_per_pair,
                      "Asymmetric wire traffic (%d->%d): got=%llu exp=%llu (M=%d)",
                      src, dst, static_cast<unsigned long long>(cl.fab.tx_bytes(src, dst)),
                      static_cast<unsigned long long>(expected_per_pair), M);
            }
        }
    }
}

// ============================================================================
// Test 2: Low-M (1-Hop AR per wave) M = 1, 6, 8 (in-order & out-of-order!)
// ============================================================================
void test_low_m_1hop_loopback() {
    WormholeSimCluster4 cl;
    CHECK(cl.init(0ull), "cluster init failed");

    for (int M : {1, 6, 8}) {
        run_and_verify_op(cl, M, 100ull + static_cast<uint64_t>(M), /*ooo=*/false, /*sym=*/true);
        run_and_verify_op(cl, M, 200ull + static_cast<uint64_t>(M), /*ooo=*/true,  /*sym=*/true);
    }

    uint64_t ooo_seen = 0u;
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].fault_count() == 0u, "rank %d faulted", r);
        CHECK(cl.proxies[r].low_m_ops() == 6u, "rank %d low_m_ops=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].low_m_ops()));
        CHECK(cl.proxies[r].waves_dispatched() == 24u, "rank %d waves=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].waves_dispatched()));
        ooo_seen += cl.proxies[r].out_of_order_waves();
    }
    CHECK(ooo_seen > 0u, "expected out-of-order waves to be observed");
    std::printf("[PASS] test_low_m_1hop_loopback (M=1,6,8 in-order+OOO, 0/N FP32+BF16 bit diffs, 100%% symmetric wire, ooo_waves=%llu)\n",
                static_cast<unsigned long long>(ooo_seen));
}

// ============================================================================
// Test 3: High-M (320-col symmetric RS_F32_AG_BF16) M = 12..192
// ============================================================================
void test_high_m_rsag_loopback() {
    WormholeSimCluster4 cl;
    // M=192 fills 3.75 MiB of a TX slot (the simulated default is 2 MiB).
    CHECK(cl.init(0ull, 4u * 1024u * 1024u, 4u * 1024u * 1024u), "cluster init failed");

    const std::array<int, 8> ms{12, 24, 48, 64, 96, 128, 160, kWormholeHighMMaxM};
    for (int M : ms) {
        run_and_verify_op(cl, M, 300ull + static_cast<uint64_t>(M), /*ooo=*/false, /*sym=*/true);
        run_and_verify_op(cl, M, 400ull + static_cast<uint64_t>(M), /*ooo=*/true,  /*sym=*/true);
    }

    uint64_t ooo_seen = 0u;
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].fault_count() == 0u, "rank %d faulted", r);
        CHECK(cl.proxies[r].high_m_ops() == 2u * ms.size(), "rank %d high_m_ops=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].high_m_ops()));
        CHECK(cl.proxies[r].waves_dispatched() == 8u * ms.size(), "rank %d waves=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].waves_dispatched()));
        ooo_seen += cl.proxies[r].out_of_order_waves();
    }
    CHECK(ooo_seen > 0u, "expected out-of-order waves in High-M");
    std::printf("[PASS] test_high_m_rsag_loopback (M=12..192 in-order+OOO, 0/N BF16 bit diffs, 0%% 3-to-1 incast, ooo_waves=%llu)\n",
                static_cast<unsigned long long>(ooo_seen));
}

// ============================================================================
// Test 4: 200 Sequential Calls + 64-bit `UINT64_MAX -> 0` Seq Wraparound!
// ============================================================================
void test_200_calls_wraparound() {
    const uint64_t start_seq = std::numeric_limits<uint64_t>::max() - 5ull;
    WormholeSimCluster4 cl;
    CHECK(cl.init(start_seq), "cluster init failed for wraparound");

    static constexpr int kMs[] = {1, 6, 8, 12, 24, 48, 64, 6, 16, 8};
    for (int step = 0; step < 200; ++step) {
        const int M = kMs[step % 10];
        const bool ooo = ((step & 1) != 0);
        run_and_verify_op(cl, M, 1000ull + static_cast<uint64_t>(step), ooo, /*sym=*/false);
    }

    const uint64_t expected_final_seq = start_seq + 200ull; // Wrapped cleanly through UINT64_MAX -> 0 -> 194!
    for (int r = 0; r < 4; ++r) {
        CHECK(cl.proxies[r].fault_count() == 0u, "rank %d faulted in 200-call wraparound", r);
        CHECK(cl.proxies[r].ops_completed() == 200u, "rank %d ops=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].ops_completed()));
        CHECK(cl.proxies[r].waves_dispatched() == 800u, "rank %d waves=%llu",
              r, static_cast<unsigned long long>(cl.proxies[r].waves_dispatched()));
        CHECK(cl.proxies[r].last_completed_seq() == expected_final_seq,
              "rank %d final_seq=%llu exp=%llu", r,
              static_cast<unsigned long long>(cl.proxies[r].last_completed_seq()),
              static_cast<unsigned long long>(expected_final_seq));
    }

    std::printf("[PASS] test_200_calls_wraparound (200 mixed Low-M/High-M calls, UINT64_MAX->0 wraparound, 800 waves/rank, 0/N bit diffs)\n");
}

// ============================================================================
// Test 5: Non-Direct-MR Fallback `exchange_round` Path (Low-M & High-M)
// ============================================================================
void test_fallback_exchange_path() {
    FallbackExchangeFabric fab;
    std::array<WormholeSlabAllocator, 4> allocs;
    std::array<std::unique_ptr<FallbackExchangeTransport>, 4> transports;
    std::array<WormholeRoceProxy, 4> proxies;

    for (int r = 0; r < 4; ++r) {
        WormholeSlabConfig scfg{};
        scfg.rank               = r;
        scfg.world_size         = 4;
        scfg.slot_tx_bytes      = 2u * 1024u * 1024u;
        scfg.slot_rx_bytes      = 2u * 1024u * 1024u;
        scfg.slot_aux_bytes     = 1u * 1024u * 1024u;
        scfg.prefer_cuda_mapped = false;
        CHECK(allocs[r].allocate(scfg), "fallback alloc failed");
        transports[r] = std::make_unique<FallbackExchangeTransport>(fab, r);
        WormholeProxyConfig pcfg{};
        pcfg.rank = r;
        CHECK(proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg), "fallback proxy start failed");
        CHECK(!proxies[r].direct_mr_active(), "expected direct_mr_active == false");
    }

    for (int M : {6, 24}) {
        const WormholeMode mode = select_wormhole_mode(M, kWormholeHiddenSize, true, true);
        const size_t total = static_cast<size_t>(M) * kWormholeHiddenSize;
        std::array<std::vector<float>, 4> row_in;
        for (int r = 0; r < 4; ++r) {
            row_in[r].resize(total);
            for (size_t i = 0; i < total; ++i) row_in[r][i] = deterministic_f32(777ull + M, r, i);
        }
        std::array<std::vector<uint16_t>, 4> out_bf16;
        for (int r = 0; r < 4; ++r) out_bf16[r].resize(total);

        std::array<std::thread, 4> th;
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                WormholeControl* ctrl = allocs[r].control_host();
                uint64_t seq = 0ull;
                CHECK(wormhole_host_begin_op(ctrl, mode, static_cast<uint32_t>(M), &seq), "fallback begin_op failed");
                const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
                auto* tx_f32 = reinterpret_cast<float*>(ctrl->slots[sidx].tx_buf);
                for (int w = 0; w < 4; ++w) {
                    for (int tok = 0; tok < M; ++tok) {
                        for (int c = 0; c < kWormholeWaveCols; ++c) {
                            const int col = w * kWormholeWaveCols + c;
                            const float v = row_in[r][static_cast<size_t>(tok) * kWormholeHiddenSize + col];
                            const size_t di = (mode == WormholeMode::LOW_M_1HOP_AR)
                                ? wormhole_tx_index_low_m(M, tok, col)
                                : wormhole_tx_index_high_m(M, tok, col);
                            tx_f32[di] = v;
                        }
                    }
                    wormhole_host_signal_wave(ctrl, seq, w);
                }
                CHECK(wormhole_host_wait_waves(ctrl, seq), "fallback wait failed");
                if (mode == WormholeMode::LOW_M_1HOP_AR) {
                    wormhole_host_reduce_low_m(ctrl, seq, nullptr, out_bf16[r].data());
                } else {
                    wormhole_host_unpack_high_m_bf16(ctrl, seq, out_bf16[r].data());
                }
            });
        }
        for (int r = 0; r < 4; ++r) th[r].join();

        for (int r = 0; r < 4; ++r) {
            for (size_t i = 0; i < total; ++i) {
                const uint16_t exp = float_to_bf16_rn(
                    ref_canonical_sum4(row_in[0][i], row_in[1][i], row_in[2][i], row_in[3][i]));
                CHECK(out_bf16[r][i] == exp, "fallback mismatch rank=%d M=%d i=%zu", r, M, i);
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        proxies[r].stop();
        allocs[r].release();
    }
    std::printf("[PASS] test_fallback_exchange_path (M=6 Low-M + M=24 High-M fallback exchange_round, 0/N bit diffs)\n");
}

// ============================================================================
// Test 6: Audit P2 Regression — WR ID Sequence & Counter Validation
//   Verifies `wh_decode_wr_seq` and fail-closed poison when a completion returns
//   a mismatched sequence number or invalid slot.
// ============================================================================
class CorruptCqeTransport final : public ds41::comm::IRingTransport {
public:
    explicit CorruptCqeTransport(int rank, uint64_t bad_wr_id) noexcept
        : rank_(rank), bad_wr_id_(bad_wr_id) {}
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 4u * 1024u * 1024u; }
    bool supports_direct_mr() const noexcept override { return true; }
    bool exchange_round(const ds41::comm::RingPeerTransfer*, size_t) override { return false; }
    bool post_direct_write_with_flag(
        int, uint32_t, size_t, size_t, size_t, size_t, uint64_t, uint64_t
    ) override {
        posted_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    int poll_direct_send_cq(int, uint32_t, uint64_t* wr_ids_out, int max_cqes) override {
        if (max_cqes > 0 && !injected_.exchange(true, std::memory_order_acq_rel)) {
            wr_ids_out[0] = bad_wr_id_;
            return 1;
        }
        return 0;
    }
private:
    int rank_ = 0;
    uint64_t bad_wr_id_ = 0ull;
    std::atomic<uint64_t> posted_{0u};
    std::atomic<bool> injected_{false};
};

void test_cqe_seq_validation_fail_closed() {
    const uint64_t enc = ds41::wormhole::detail::wh_encode_wr_id(2u, 0x123456789ABCull);
    CHECK(ds41::wormhole::detail::wh_decode_wr_slot(enc) == 2u, "wh_decode_wr_slot mismatch");
    CHECK(ds41::wormhole::detail::wh_decode_wr_seq(enc) == 0x123456789ABCull, "wh_decode_wr_seq mismatch");

    WormholeSlabAllocator alloc;
    WormholeSlabConfig scfg{};
    scfg.rank = 0;
    scfg.slot_tx_bytes = 512u * 1024u;
    scfg.slot_rx_bytes = 512u * 1024u;
    scfg.slot_aux_bytes = 256u * 1024u;
    scfg.prefer_cuda_mapped = false;
    CHECK(alloc.allocate(scfg), "corrupt-cqe alloc failed");

    // Inject a CQE for slot 0 carrying wrong seq (999 instead of 1)
    CorruptCqeTransport xport(0, ds41::wormhole::detail::wh_encode_wr_id(0u, 999ull));
    WormholeRoceProxy proxy;
    WormholeProxyConfig pcfg{};
    pcfg.rank = 0;
    CHECK(proxy.start(alloc.control_host(), &xport, pcfg), "corrupt-cqe proxy start failed");

    uint64_t seq = 0ull;
    CHECK(wormhole_host_begin_op(alloc.control_host(), WormholeMode::LOW_M_1HOP_AR, 1u, &seq),
          "corrupt-cqe begin_op failed");
    for (int w = 0; w < 4; ++w) wormhole_host_signal_wave(alloc.control_host(), seq, w);

    // Wait for proxy to reap the corrupt CQE and poison ctrl->fault fail-closed!
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (ds41::comm::ring_host_load_acquire_u32(&alloc.control_host()->fault) == 0u) {
        CHECK(std::chrono::steady_clock::now() < dl, "corrupt CQE did not poison ctrl->fault!");
        std::this_thread::yield();
    }
    CHECK((ds41::comm::ring_host_load_acquire_u32(&alloc.control_host()->fault) &
           ds41::comm::kRingStatusTransportFailed) != 0u,
          "expected kRingStatusTransportFailed on corrupt CQE seq");
    CHECK(!wormhole_host_wait_waves(alloc.control_host(), seq),
          "wormhole_host_wait_waves must fail closed on poisoned fault");

    proxy.stop();
    alloc.release();
    std::printf("[PASS] test_cqe_seq_validation_fail_closed (audit P2: mismatched WR seq poisons fail-closed)\n");
}

} // namespace

int main() {
    test_geometry_and_env_gate();
    test_low_m_1hop_loopback();
    test_high_m_rsag_loopback();
    test_200_calls_wraparound();
    test_fallback_exchange_path();
    test_cqe_seq_validation_fail_closed();
    std::printf("ALL PASS (%llu checks, 0 bit diffs across Low-M & High-M Wormhole RoCE!)\n",
                static_cast<unsigned long long>(g_checks.load()));
    return 0;
}
