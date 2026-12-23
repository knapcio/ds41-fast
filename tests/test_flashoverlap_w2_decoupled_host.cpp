// tests/test_flashoverlap_w2_decoupled_host.cpp
// Host + ASan/UBSan + TSan verification for FlashOverlap Decoupled W2 TX (`DS41_W2_DECOUPLED_TX`):
//   1. Env parser default (`2`) and modes (`0` off, `1` early RX fence, `2` late RX fence).
//   2. P0.1 regression (`DS41_RING_CHUNK_BYTES=4194304`, Ma=9344 / Mb=7040 -> a_bands=0, b_bands=10):
//      transaction-wide `can_use_w2_decoupled_tx_split_ab` rejects mixed fallback-A / decoupled-B
//      and fails closed on out-of-range `ring_slots` (no silent coercion).
//   3. P0.2 regression (`DS41_ROCE_PAIRWISE_MIN_BYTES=8388608` and unset sentinel):
//      gates on actual cluster-negotiated `GpuDirectRingProxy::pairwise_min_bytes()`.
//   4. Non-tautological `verify_w2_decoupled_tx_schedule` proofs for Mode 1 (early RX fence),
//      Mode 2 (late RX fence before signal), tail-transition safety for non-pairwise `S_last+1`,
//      ring depths `{3, 4, 5, 8}`, and `UINT64_MAX` wraparound.
//   5. Live 4-rank concurrent 2-stream (`stream_` producer + `comm_stream_` consumer)
//      Direct-MR `PREFILL_RS_F32_TO_BF16` simulation over 20 Split-AB bands on BOTH
//      Switched K4 AND Switchless `ring4`, BOTH Mode 1 AND Mode 2, with:
//      - Delayed A8/A9/B7 consumption + immediate 64B NON-PAIRWISE subsequent collective `S_last+1`
//      - 0-ULP bit-exact FP32->BF16 parity against canonical `((r0+r1)+(r2+r3))`
//      - 0 TSan data races across 13 concurrent threads
//   6. Live transport fault injection:
//      - Transport send failure (`kRingStatusTransportFailed` preserved intact, not OR'd to 7,
//        immediate fail-closed doorbell suppression)
//      - Missing dual-rail completion (rail 0 arrives, rail 1 dropped -> timeout without false
//        readiness, sentinel output untouched, clean fail-closed shutdown)

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"

#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace ds41::comm;
using namespace ds41::prefill_p16b;
using namespace ds41::prefill_p24a;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

inline float deterministic_f32(uint64_t seed, int rank, size_t idx) noexcept {
    uint64_t x = (seed * 0x9E3779B97F4A7C15ull) ^
                 (static_cast<uint64_t>(rank + 1) * 0xBF58476D1CE4E5B9ull) ^
                 (static_cast<uint64_t>(idx + 1) * 0x94D049BB133111EBull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double norm = static_cast<double>(static_cast<int64_t>(x >> 11) - (1LL << 52)) /
                        static_cast<double>(1LL << 52);
    return static_cast<float>(norm) * 4.0f;
}

inline float ref_sum4_f32(float r0, float r1, float r2, float r3) noexcept {
    return (r0 + r1) + (r2 + r3);
}

// In-process Direct-MR fabric supporting Switched K4, Switchless `ring4`,
// transport failure injection, and missing-rail completion injection.
class DirectMrTestFabric {
public:
    DirectMrTestFabric() = default;
    ~DirectMrTestFabric() { stop(); }

    void register_slab(int rank, uint8_t* base, size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        slabs_[rank] = base;
        slab_bytes_[rank] = bytes;
    }

    void inject_fail_post(int src_rank, uint64_t flag_val) {
        std::lock_guard<std::mutex> lk(mu_);
        fail_post_active_ = true;
        fail_post_src_ = src_rank;
        fail_post_flag_val_ = flag_val;
    }

    void inject_drop_rail_flag(int dst_rank, uint32_t rail, uint64_t flag_val) {
        std::lock_guard<std::mutex> lk(mu_);
        drop_rail_active_ = true;
        drop_rail_dst_ = dst_rank;
        drop_rail_id_ = rail;
        drop_rail_flag_val_ = flag_val;
    }

    // Partial-post failure injection: on `src_rank` at `flag_val` (data writes only),
    // Rail 0 posts successfully with delayed DMA (`rail0_delay_ms`) verifying live TX
    // payload bytes remain uncorrupted, while Rail 1 fails immediately!
    void inject_partial_post_fail_rail1(
        int src_rank, uint64_t flag_val, int rail0_delay_ms,
        const std::vector<float>* expected_r0_payload
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        partial_post_active_ = true;
        partial_post_src_ = src_rank;
        partial_post_flag_val_ = flag_val;
        partial_post_delay_ms_ = rail0_delay_ms;
        partial_post_expected_ = expected_r0_payload;
        partial_post_r0_checked_.store(false, std::memory_order_release);
        partial_post_r0_corrupted_.store(false, std::memory_order_release);
    }

    bool partial_post_r0_checked() const noexcept { return partial_post_r0_checked_.load(std::memory_order_acquire); }
    bool partial_post_r0_corrupted() const noexcept { return partial_post_r0_corrupted_.load(std::memory_order_acquire); }

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) return;
        running_ = true;
        wire_thread_ = std::thread(&DirectMrTestFabric::wire_loop, this);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            running_ = false;
        }
        cv_.notify_all();
        if (wire_thread_.joinable()) wire_thread_.join();
        for (auto& t : delayed_dma_threads_) {
            if (t.joinable()) t.join();
        }
        delayed_dma_threads_.clear();
    }

    bool post_write(int src_rank, int dst_rank, uint32_t rail,
                    size_t local_off, size_t remote_off, size_t nbytes,
                    size_t flag_off, uint64_t flag_val, uint64_t wr_id) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 || rail >= 2u) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) return false;
        if (fail_post_active_ && src_rank == fail_post_src_ &&
            nbytes > 0u && flag_val == fail_post_flag_val_) {
            return false;
        }
        if (partial_post_active_ && src_rank == partial_post_src_ &&
            nbytes > 0u && flag_val == partial_post_flag_val_) {
            if (rail == 1u) {
                return false; // Rail 1 fails AFTER Rail 0 DMA is already in flight!
            }
            if (rail == 0u && !slabs_[src_rank]) return false;
            if (rail == 0u) {
                // Spawn delayed Rail-0 DMA reader that sleeps while producer races reserve_tx,
                // then reads the live TX buffer and checks every float matches expected payload!
                uint8_t* src_base = slabs_[src_rank];
                const int delay_ms = partial_post_delay_ms_;
                const std::vector<float>* exp_ptr = partial_post_expected_;
                delayed_dma_threads_.emplace_back([this, src_base, local_off, nbytes, delay_ms, exp_ptr, src_rank, dst_rank, wr_id]() {
                    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                    bool bad = false;
                    if (exp_ptr && nbytes == exp_ptr->size() * sizeof(float)) {
                        const float* live = reinterpret_cast<const float*>(src_base + local_off);
                        for (size_t i = 0; i < exp_ptr->size(); ++i) {
                            if (live[i] != (*exp_ptr)[i]) {
                                bad = true;
                                break;
                            }
                        }
                    }
                    if (bad) partial_post_r0_corrupted_.store(true, std::memory_order_release);
                    partial_post_r0_checked_.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> qlk(mu_);
                    cqs_[src_rank][ring_peer_index(src_rank, dst_rank)][0].push_back(wr_id);
                });
                return true;
            }
        }
        if (!slabs_[src_rank] || !slabs_[dst_rank]) return false;
        if (local_off + nbytes > slab_bytes_[src_rank]) return false;
        if (remote_off + nbytes > slab_bytes_[dst_rank]) return false;
        if (flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) return false;
        Wqe w{};
        w.src = src_rank; w.dst = dst_rank; w.rail = rail;
        w.local_off = local_off; w.remote_off = remote_off; w.nbytes = nbytes;
        w.flag_off = flag_off; w.flag_val = flag_val; w.wr_id = wr_id;
        w.drop_flag = drop_rail_active_ && (dst_rank == drop_rail_dst_) &&
                      (rail == drop_rail_id_) && (nbytes > 0u) && (flag_val == drop_rail_flag_val_);
        pending_.push_back(w);
        cv_.notify_one();
        return true;
    }

    int poll_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* out, int max_n) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& q = cqs_[src_rank][ring_peer_index(src_rank, dst_rank)][rail];
        int n = 0;
        while (n < max_n && !q.empty()) {
            out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

private:
    struct Wqe {
        int src, dst;
        uint32_t rail;
        size_t local_off, remote_off, nbytes, flag_off;
        uint64_t flag_val, wr_id;
        bool drop_flag = false;
    };

    void wire_loop() {
        for (;;) {
            std::vector<Wqe> batch;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !running_ || !pending_.empty(); });
                if (!running_ && pending_.empty()) return;
                batch.swap(pending_);
            }
            for (const auto& w : batch) {
                if (w.nbytes > 0u) {
                    std::memcpy(slabs_[w.dst] + w.remote_off, slabs_[w.src] + w.local_off, w.nbytes);
                }
                if (!w.drop_flag) {
                    auto* flag_ptr = reinterpret_cast<uint64_t*>(slabs_[w.dst] + w.flag_off);
                    ring_host_store_release(flag_ptr, w.flag_val);
                }
                std::lock_guard<std::mutex> lk(mu_);
                cqs_[w.src][ring_peer_index(w.src, w.dst)][w.rail].push_back(w.wr_id);
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    bool running_ = false;
    bool fail_post_active_ = false;
    int fail_post_src_ = -1;
    uint64_t fail_post_flag_val_ = 0ull;
    bool drop_rail_active_ = false;
    int drop_rail_dst_ = -1;
    uint32_t drop_rail_id_ = 0u;
    uint64_t drop_rail_flag_val_ = 0ull;
    bool partial_post_active_ = false;
    int partial_post_src_ = -1;
    uint64_t partial_post_flag_val_ = 0ull;
    int partial_post_delay_ms_ = 0;
    const std::vector<float>* partial_post_expected_ = nullptr;
    std::atomic<bool> partial_post_r0_checked_{false};
    std::atomic<bool> partial_post_r0_corrupted_{false};
    std::vector<std::thread> delayed_dma_threads_;
    std::thread wire_thread_;
    std::array<uint8_t*, 4> slabs_{};
    std::array<size_t, 4> slab_bytes_{};
    std::vector<Wqe> pending_;
    std::array<std::array<std::array<std::vector<uint64_t>, 2>, 3>, 4> cqs_;
};

class DirectMrTestTransport final : public IRingTransport {
public:
    DirectMrTestTransport(DirectMrTestFabric& fab, int rank, bool ring4, size_t max_msg)
        : fab_(fab), rank_(rank), ring4_(ring4), max_msg_(max_msg) {}
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return max_msg_; }
    bool is_ring4() const noexcept override { return ring4_; }
    bool supports_direct_mr() const noexcept override { return true; }
    bool exchange_round(const RingPeerTransfer*, size_t) noexcept override { return false; }
    bool post_direct_write_with_flag(
        int peer_rank, uint32_t rail, size_t local_data_off, size_t remote_data_off,
        size_t data_bytes, size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) noexcept override {
        return fab_.post_write(rank_, peer_rank, rail, local_data_off, remote_data_off,
                               data_bytes, remote_flag_off, flag_val, wr_id);
    }
    int poll_direct_send_cq(int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes) noexcept override {
        return fab_.poll_cq(rank_, peer_rank, rail, wr_ids_out, max_cqes);
    }

private:
    DirectMrTestFabric& fab_;
    int rank_ = 0;
    bool ring4_ = false;
    size_t max_msg_ = 0u;
};

struct HostStreamEvent {
    std::atomic<uint64_t> gen{0ull};
    void record(uint64_t target) noexcept { gen.store(target, std::memory_order_release); }
    void wait(uint64_t target) noexcept {
        while (gen.load(std::memory_order_acquire) < target) {
            std::this_thread::yield();
        }
    }
};

void test_env_and_policy_guards() {
    ::unsetenv("DS41_W2_DECOUPLED_TX");
    CHECK(env_w2_decoupled_tx_mode() == 2 && env_w2_decoupled_tx(), "default DS41_W2_DECOUPLED_TX must be 2");
    ::setenv("DS41_W2_DECOUPLED_TX", "1", 1);
    CHECK(env_w2_decoupled_tx_mode() == 1 && env_w2_decoupled_tx(), "DS41_W2_DECOUPLED_TX=1 must be mode 1");
    ::setenv("DS41_W2_DECOUPLED_TX", "2", 1);
    CHECK(env_w2_decoupled_tx_mode() == 2 && env_w2_decoupled_tx(), "DS41_W2_DECOUPLED_TX=2 must be mode 2");
    ::setenv("DS41_W2_DECOUPLED_TX", "7", 1);
    CHECK(env_w2_decoupled_tx_mode() == 2, "DS41_W2_DECOUPLED_TX>=2 must clamp to mode 2");
    ::setenv("DS41_W2_DECOUPLED_TX", "0", 1);
    CHECK(env_w2_decoupled_tx_mode() == 0 && !env_w2_decoupled_tx(), "DS41_W2_DECOUPLED_TX=0 must disable");
    ::setenv("DS41_W2_DECOUPLED_TX", "-3", 1);
    CHECK(env_w2_decoupled_tx_mode() == 0, "negative DS41_W2_DECOUPLED_TX must disable");
    ::unsetenv("DS41_W2_DECOUPLED_TX");

    // P0.1 Regression: Exact `DS41_RING_CHUNK_BYTES=4194304` (4 MiB) reproducer on w71 (Ma=9344, Mb=7040)
    //   Ma=9344 @ 10 bands -> q_bytes = 4,784,128 B (> 4 MiB -> wire_a.valid == false!)
    //   Mb=7040 @ 10 bands -> q_bytes = 3,604,480 B (<= 4 MiB -> wire_b.valid == true, 10 bands!)
    // Transaction-wide Split-AB gate MUST reject so NEITHER half decouples (no mixed fallback-A/decoupled-B)!
    {
        const auto wire_a = plan_w2_direct_mr_bands(9344, 5120, 4194304u, 0, 0, 10);
        const auto wire_b = plan_w2_direct_mr_bands(7040, 5120, 4194304u, 0, 0, 10);
        CHECK(!wire_a.valid && wire_a.num_bands == 0,
              "P0.1 reproducer must yield invalid A plan at 4 MiB (got valid=%d bands=%d)",
              wire_a.valid ? 1 : 0, wire_a.num_bands);
        CHECK(wire_b.valid && wire_b.num_bands == 10,
              "P0.1 reproducer must yield valid 10-band B plan at 4 MiB (got valid=%d bands=%d)",
              wire_b.valid ? 1 : 0, wire_b.num_bands);
        CHECK(!can_use_w2_decoupled_tx_split_ab(
                  1, false,
                  wire_a.valid, wire_a.num_bands, wire_a.q_elems * sizeof(float),
                  wire_b.valid, wire_b.num_bands, wire_b.q_elems * sizeof(float),
                  kGpuDirectRingPairwiseMinBytes, true, 3u),
              "P0.1 regression: mixed fallback-A / decoupled-B MUST be rejected!");
        CHECK(!can_use_w2_decoupled_tx_split_ab(
                  2, false,
                  true, 10, 4784128u,
                  false, 0, 0u,
                  kGpuDirectRingPairwiseMinBytes, true, 3u),
              "mixed decoupled-A / fallback-B MUST be rejected!");
    }

    // P0.2 Regression: Exact `DS41_ROCE_PAIRWISE_MIN_BYTES=8388608` (8 MiB) reproducer on w71 (12 MiB cap)
    {
        const auto wire_a = plan_w2_direct_mr_bands(9344, 5120, 12u * 1024u * 1024u, 0, 0, 10);
        const auto wire_b = plan_w2_direct_mr_bands(7040, 5120, 12u * 1024u * 1024u, 0, 0, 10);
        const size_t qb_a = wire_a.q_elems * sizeof(float); // 4,784,128 B
        const size_t qb_b = wire_b.q_elems * sizeof(float); // 3,604,480 B
        CHECK(wire_a.valid && wire_a.num_bands == 10 && qb_a == 4784128u, "unexpected A plan");
        CHECK(wire_b.valid && wire_b.num_bands == 10 && qb_b == 3604480u, "unexpected B plan");

        // Default 512 KiB negotiated threshold -> ELIGIBLE for Mode 1 and Mode 2!
        CHECK(can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                               kGpuDirectRingPairwiseMinBytes, true, 3u),
              "standard w71 @ 512 KiB threshold must pass Mode 1");
        CHECK(can_use_w2_decoupled_tx_split_ab(2, false, true, 10, qb_a, true, 10, qb_b,
                                               kGpuDirectRingPairwiseMinBytes, true, 5u),
              "standard w71 @ 512 KiB threshold must pass Mode 2 / 5-slot");

        // Negotiated 8 MiB threshold -> MUST REJECT (proxy takes unpaced non-pairwise path)!
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                                8388608u, true, 3u),
              "P0.2 regression: 8 MiB pairwise threshold MUST reject decoupled TX!");
        // Exact boundary `qb_b <= threshold` -> MUST REJECT!
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                                qb_b, true, 3u),
              "exact boundary q_bytes == pairwise_min_bytes must reject");
        // Strict `qb_b > threshold` -> MUST PASS!
        CHECK(can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                               qb_b - 1u, true, 3u),
              "q_bytes > pairwise_min_bytes must pass");
        // Unset sentinel (`SIZE_MAX`) -> MUST FAIL CLOSED!
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                                ~static_cast<size_t>(0), true, 3u),
              "unset pairwise threshold sentinel must fail closed");
        // Invalid `ring_slots` -> MUST FAIL CLOSED (no silent coercion to 3)!
        for (uint32_t bad_slots : {0u, 1u, 2u, 9u, 99u}) {
            CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                                    kGpuDirectRingPairwiseMinBytes, true, bad_slots),
                  "invalid ring_slots=%u must fail closed", bad_slots);
        }
        // `resw2=true`, `mode=0`, `has_hooks=false`, `<2` bands -> MUST REJECT!
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, true, true, 10, qb_a, true, 10, qb_b,
                                                kGpuDirectRingPairwiseMinBytes, true, 3u), "resw2 must reject");
        CHECK(!can_use_w2_decoupled_tx_split_ab(0, false, true, 10, qb_a, true, 10, qb_b,
                                                kGpuDirectRingPairwiseMinBytes, true, 3u), "mode=0 must reject");
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 10, qb_b,
                                                kGpuDirectRingPairwiseMinBytes, false, 3u), "no hooks must reject");
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 1, qb_a, true, 10, qb_b,
                                                kGpuDirectRingPairwiseMinBytes, true, 3u), "bands_a=1 must reject");
        CHECK(!can_use_w2_decoupled_tx_split_ab(1, false, true, 10, qb_a, true, 1, qb_b,
                                                kGpuDirectRingPairwiseMinBytes, true, 3u), "bands_b=1 must reject");
    }

    // Non-tautological schedule verifier across Mode 1 & Mode 2, slots={3,4,5,8}, wraparound, tail safety
    for (bool late_rx : {false, true}) {
        for (uint32_t slots : {3u, 4u, 5u, 8u}) {
            for (uint64_t init : {0ull, 7ull, std::numeric_limits<uint64_t>::max() - 5ull}) {
                CHECK(verify_w2_decoupled_tx_schedule(10, 10, slots, init, init, late_rx),
                      "schedule verify failed 10+10 slots=%u late=%d", slots, late_rx ? 1 : 0);
                CHECK(verify_w2_decoupled_tx_schedule(20, 20, slots, init, init + 13ull, late_rx),
                      "schedule verify failed 20+20 slots=%u late=%d", slots, late_rx ? 1 : 0);
                CHECK(verify_w2_decoupled_tx_schedule(5, 5, slots, init, init + 100ull, late_rx),
                      "schedule verify failed 5+5 slots=%u late=%d", slots, late_rx ? 1 : 0);
                CHECK(verify_w2_decoupled_tx_schedule(2, 2, slots, init, init, late_rx),
                      "schedule verify failed 2+2 (total<slots case) slots=%u late=%d", slots, late_rx ? 1 : 0);
            }
        }
    }
    CHECK(!verify_w2_decoupled_tx_schedule(1, 10, 3u, 0ull, 0ull, false), "bands_a=1 must reject");
    CHECK(!verify_w2_decoupled_tx_schedule(10, 1, 3u, 0ull, 0ull, true), "bands_b=1 must reject");
    CHECK(!verify_w2_decoupled_tx_schedule(10, 10, 2u, 0ull, 0ull, false), "slots=2 must reject");

    std::printf("[PASS] test_env_and_policy_guards (modes 0/1/2, P0.1 4MiB mixed repro, P0.2 8MiB pairwise repro, Mode1+2 schedules)\n");
}

void run_live_4rank_decoupled_w2(
    bool ring4,
    bool late_rx_fence,
    uint64_t initial_seq,
    bool stress_a8a9_and_nonpairwise_tail,
    int bands_a_arg = 10,
    int bands_b_arg = 10
) {
    constexpr size_t kQElemsA    = 1024u; // 4096 B (> pairwise_min_bytes=1024 B)
    constexpr size_t kQElemsB    = 768u;  // 3072 B (> pairwise_min_bytes=1024 B)
    constexpr size_t kTailBytes  = 64u;   // 64 B (<= pairwise_min_bytes=1024 B -> NON-PAIRWISE!)
    const int kBandsA     = bands_a_arg;
    const int kBandsB     = bands_b_arg;
    const int kTotalBands = kBandsA + kBandsB;
    constexpr size_t kSlotTx     = 64u * 1024u;
    constexpr size_t kSlotRx     = 32u * 1024u;
    constexpr size_t kSlotAux    = 16u * 1024u;

    DirectMrTestFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::unique_ptr<DirectMrTestTransport>, 4> transports;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<GpuRingDevState, 4> dev_states{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r; scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotTx; scfg.slot_rx_bytes = kSlotRx; scfg.slot_aux_bytes = kSlotAux;
        scfg.initial_seq = initial_seq;
        CHECK(allocs[r].allocate_ring_slab(scfg), "slab alloc failed r=%d", r);
        fabric.register_slab(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        transports[r] = std::make_unique<DirectMrTestTransport>(fabric, r, ring4, kSlotRx);

        GpuDirectRingControl* ctrl = allocs[r].control_host();
        dev_states[r] = GpuRingDevState{};
        dev_states[r].gpu_seq_counter   = initial_seq;
        dev_states[r].initial_seq       = initial_seq;
        dev_states[r].self_rank         = static_cast<uint32_t>(r);
        dev_states[r].direct_mr_enabled = 1u;
        dev_states[r].rsbal_enabled     = 1u;
        dev_states[r].rsbal_min_bytes   = 512u;
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            dev_states[r].tx_buf[s]  = ctrl->slots[s].tx_buf;
            dev_states[r].aux_buf[s] = ctrl->slots[s].aux_buf;
            for (uint32_t p = 0u; p < kGpuDirectRingPeers; ++p) {
                dev_states[r].rx_buf[s][p] = ctrl->slots[s].rx_buf[p];
            }
        }
    }
    fabric.start();

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r; pcfg.world_size = 4;
        pcfg.initial_seq = initial_seq;
        pcfg.rsbal_min_bytes = 512u;
        pcfg.pairwise_min_bytes = 1024u;
        CHECK(proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg),
              "proxy start failed r=%d ring4=%d", r, ring4 ? 1 : 0);
        CHECK(proxies[r].pairwise_min_bytes() == 1024u, "proxy pairwise_min_bytes accessor mismatch");
        CHECK(can_use_w2_decoupled_tx_split_ab(
                  late_rx_fence ? 2 : 1, false,
                  true, kBandsA, kQElemsA * sizeof(float),
                  true, kBandsB, kQElemsB * sizeof(float),
                  proxies[r].pairwise_min_bytes(), true, kGpuDirectRingSlots),
              "test geometry must pass Split-AB gate");
    }

    std::array<std::vector<std::vector<float>>, 4> local_q;
    std::array<std::vector<std::vector<uint16_t>>, 4> out_bf16;
    std::array<std::array<uint8_t, 4 * kTailBytes>, 4> tail_ag_out{};
    for (int r = 0; r < 4; ++r) {
        local_q[r].resize(kTotalBands);
        out_bf16[r].resize(kTotalBands);
        for (int gbd = 0; gbd < kTotalBands; ++gbd) {
            const size_t qe = (gbd < kBandsA) ? kQElemsA : kQElemsB;
            local_q[r][gbd].resize(qe, 0.0f);
            out_bf16[r][gbd].resize(qe, 0u);
        }
    }

    std::array<std::thread, 4> stream_threads;
    std::array<std::thread, 4> comm_threads;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_w2;      // sp_w2_ev_[bslot]
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_rx_free; // sp_w2_tx_ev_[bslot]
    std::array<HostStreamEvent, 4> ev_a_done, ev_b_done;

    const uint64_t seed_base = (ring4 ? 771001ull : 551001ull) + (late_rx_fence ? 33331ull : 0ull);

    for (int r = 0; r < 4; ++r) {
        stream_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kTotalBands; ++gbd) {
                const size_t qe = (gbd < kBandsA) ? kQElemsA : kQElemsB;
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t reuse_gen = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots));

                if (r == 2 && (gbd & 1) == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }

                // Mode 1 (Early RX fence): wait for `gbd - N` RX retirement BEFORE reserve_tx.
                if (!late_rx_fence && gbd >= static_cast<int>(kGpuDirectRingSlots)) {
                    ev_rx_free[r][bslot].wait(reuse_gen);
                }

                // `reserve_tx(desc=0)` on `stream_`: wait TX credit ONLY (`send_done_seq >= next_seq - N`)!
                const uint64_t next_seq = ds.gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                if (static_cast<uint64_t>(next_seq - ds.initial_seq) > static_cast<uint64_t>(kGpuDirectRingSlots)) {
                    const uint64_t req = next_seq - static_cast<uint64_t>(kGpuDirectRingSlots);
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), req)) {
                        CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault in reserve r=%d", r);
                        std::this_thread::yield();
                    }
                }
                ds.direct_tx_slot[0].tx_base    = reinterpret_cast<float*>(ds.tx_buf[sidx]);
                ds.direct_tx_slot[0].self_rank  = static_cast<uint32_t>(r);
                ds.direct_tx_slot[0].slot_idx   = sidx;
                ds.direct_tx_slot[0].ok         = 1u;
                ds.direct_tx_slot[0].target_seq = next_seq;

                // Produce W2 band `gbd` directly into `tx_buf[sidx]` + distinct `local_q[r][gbd]`.
                // In Mode 2, this runs CONCURRENTLY with `comm_stream_` reducing `rx_buf[sidx]`!
                const uint64_t band_seed = seed_base + static_cast<uint64_t>(gbd) * 97ull;
                float* tx_f32 = ds.direct_tx_slot[0].tx_base;
                for (int dst_r = 0; dst_r < 4; ++dst_r) {
                    float* dst_ptr = (dst_r == r)
                        ? local_q[r][gbd].data()
                        : (tx_f32 + static_cast<size_t>(ring_peer_index(r, dst_r)) * qe);
                    for (size_t i = 0; i < qe; ++i) {
                        dst_ptr[i] = deterministic_f32(band_seed, r, static_cast<size_t>(dst_r) * qe + i);
                    }
                }

                // Mode 2 (Late RX fence): wait for `gbd - N` RX retirement IMMEDIATELY BEFORE signal_tx!
                if (late_rx_fence && gbd >= static_cast<int>(kGpuDirectRingSlots)) {
                    ev_rx_free[r][bslot].wait(reuse_gen);
                }

                // Tail-transition fence on the final band (`gbd == total - 1`):
                // retire `total - N` BEFORE signaling `S_last`, protecting subsequent non-pairwise `S_last + 1`!
                if (gbd + 1 == kTotalBands && kTotalBands >= static_cast<int>(kGpuDirectRingSlots)) {
                    const int tail_gbd = kTotalBands - static_cast<int>(kGpuDirectRingSlots);
                    const uint32_t next_bslot = (bslot + 1u) % kGpuDirectRingSlots;
                    const uint64_t tail_gen = static_cast<uint64_t>(tail_gbd / static_cast<int>(kGpuDirectRingSlots)) + 1ull;
                    ev_rx_free[r][next_bslot].wait(tail_gen);
                }

                // `signal_tx_decoupled` checks sticky ctrl->fault before publishing doorbell!
                CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault before signal");
                CHECK(ring_tx_reservation_matches(ds.direct_tx_slot[0], next_seq, sidx), "tx match failed");
                ds.gpu_seq_counter  = next_seq;
                ds.slot_op[sidx]    = static_cast<uint32_t>(GpuDirectRingOp::PREFILL_RS_F32_TO_BF16);
                ds.slot_flags[sidx] = kRingFlagRsbalDualRail | kRingFlagInlineHint | kRingFlagOutputBf16;
                slot.op          = GpuDirectRingOp::PREFILL_RS_F32_TO_BF16;
                slot.flags       = ds.slot_flags[sidx];
                slot.elem_count  = qe;
                slot.dtype_bytes = sizeof(float);
                std::atomic_thread_fence(std::memory_order_release);
                ring_host_store_release(&slot.gpu_ready_seq, next_seq);
                ds.w2_decoupled_seq[bslot]   = next_seq;
                ds.w2_decoupled_tx_ok[bslot] = 1u;

                ev_w2[r][bslot].record(reuse_gen + 1ull);
            }
        });

        comm_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kTotalBands; ++gbd) {
                const size_t qe = (gbd < kBandsA) ? kQElemsA : kQElemsB;
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t gen   = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots)) + 1ull;

                ev_w2[r][bslot].wait(gen);

                // Deliberately stall C0's last 2 bands (seam!) and (on Rank 0) `total - 3` to stress delayed consumption & tail reuse!
                if (stress_a8a9_and_nonpairwise_tail) {
                    if (r == 0 && (gbd == kBandsA - 2 || gbd == kBandsA - 1 || gbd == kTotalBands - 3)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(600));
                    } else if (gbd == kBandsA - 2 || gbd == kBandsA - 1) {
                        std::this_thread::sleep_for(std::chrono::microseconds(150));
                    }
                } else if (gbd == kBandsA - 2 || gbd == kBandsA - 1 || (gbd % 5 == 0)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(150));
                }

                CHECK(ds.w2_decoupled_tx_ok[bslot] == 1u, "tx_ok must be 1");
                CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault in wait entry");
                const uint64_t seq = ds.w2_decoupled_seq[bslot];
                const uint32_t sidx = ring_slot_index(seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];

                for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), seq) ||
                           !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][1].seq), seq)) {
                        CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault in wait r=%d", r);
                        std::this_thread::yield();
                    }
                }
                ds.w2_decoupled_rx_ok[bslot] = 1u;

                const float* rp[4]{};
                rp[r] = local_q[r][gbd].data();
                for (int k = 0; k < 3; ++k) {
                    rp[ring_peer_rank(r, k)] = reinterpret_cast<const float*>(ds.rx_buf[sidx][k]);
                }
                for (size_t i = 0; i < qe; ++i) {
                    out_bf16[r][gbd][i] = float_to_bf16_rn(ref_sum4_f32(rp[0][i], rp[1][i], rp[2][i], rp[3][i]));
                }

                ev_rx_free[r][bslot].record(gen);
                if (gbd == kBandsA - 1) ev_a_done[r].record(1ull);
                if (gbd == kTotalBands - 1) ev_b_done[r].record(1ull);
            }

            // Immediately follow Split-AB W2 with a 64-byte NON-PAIRWISE ALLGATHER_BYTES_1HOP
            // (`64 B <= pairwise_min_bytes=1024 B`) on `comm_stream_`!
            // `seq = S_last + 1` reuses `sidx(B7)` — Ranks 1..3 finish early and fire RDMA writes
            // into Rank 0's `sidx(B7)` WITHOUT phase-ack, proving the tail-transition fence worked!
            if (stress_a8a9_and_nonpairwise_tail) {
                const uint64_t next_seq = ds.gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                const uint64_t req = next_seq - static_cast<uint64_t>(kGpuDirectRingSlots);
                while (!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), req)) {
                    CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault before tail AG");
                    std::this_thread::yield();
                }
                uint8_t* tx_u8 = static_cast<uint8_t*>(ds.tx_buf[sidx]);
                for (size_t i = 0; i < kTailBytes; ++i) {
                    tx_u8[i] = static_cast<uint8_t>((r * 53u + i * 7u + 19u) & 0xFFu);
                }
                ds.gpu_seq_counter  = next_seq;
                ds.slot_op[sidx]    = static_cast<uint32_t>(GpuDirectRingOp::ALLGATHER_BYTES_1HOP);
                ds.slot_flags[sidx] = kRingFlagInlineHint;
                slot.op             = GpuDirectRingOp::ALLGATHER_BYTES_1HOP;
                slot.flags          = kRingFlagInlineHint;
                slot.elem_count     = kTailBytes;
                slot.dtype_bytes    = 1u;
                std::atomic_thread_fence(std::memory_order_release);
                ring_host_store_release(&slot.gpu_ready_seq, next_seq);

                // Wait for all 3 peers (single-rail non-pairwise!)
                for (uint32_t k = 0u; k < kGpuDirectRingPeers; ++k) {
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), next_seq)) {
                        CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "unexpected fault in tail AG wait");
                        std::this_thread::yield();
                    }
                }
                std::memcpy(tail_ag_out[r].data() + static_cast<size_t>(r) * kTailBytes, tx_u8, kTailBytes);
                for (int k = 0; k < 3; ++k) {
                    const int peer = ring_peer_rank(r, k);
                    std::memcpy(tail_ag_out[r].data() + static_cast<size_t>(peer) * kTailBytes,
                                ds.rx_buf[sidx][k], kTailBytes);
                }
            }
        });
    }

    for (int r = 0; r < 4; ++r) {
        stream_threads[r].join();
        comm_threads[r].join();
        ev_a_done[r].wait(1ull);
        ev_b_done[r].wait(1ull);
    }

    uint64_t checked_elems = 0;
    for (int gbd = 0; gbd < kTotalBands; ++gbd) {
        const size_t qe = (gbd < kBandsA) ? kQElemsA : kQElemsB;
        const uint64_t band_seed = seed_base + static_cast<uint64_t>(gbd) * 97ull;
        for (int r = 0; r < 4; ++r) {
            for (size_t i = 0; i < qe; ++i) {
                const size_t gi = static_cast<size_t>(r) * qe + i;
                const uint16_t ref = float_to_bf16_rn(ref_sum4_f32(
                    deterministic_f32(band_seed, 0, gi),
                    deterministic_f32(band_seed, 1, gi),
                    deterministic_f32(band_seed, 2, gi),
                    deterministic_f32(band_seed, 3, gi)));
                CHECK(out_bf16[r][gbd][i] == ref,
                      "0-ULP mismatch ring4=%d late=%d gbd=%d r=%d i=%zu got=0x%04x ref=0x%04x",
                      ring4 ? 1 : 0, late_rx_fence ? 1 : 0, gbd, r, i, out_bf16[r][gbd][i], ref);
                ++checked_elems;
            }
        }
    }

    if (stress_a8a9_and_nonpairwise_tail) {
        for (int r = 0; r < 4; ++r) {
            for (int src = 0; src < 4; ++src) {
                for (size_t i = 0; i < kTailBytes; ++i) {
                    const uint8_t exp = static_cast<uint8_t>((src * 53u + i * 7u + 19u) & 0xFFu);
                    const uint8_t got = tail_ag_out[r][static_cast<size_t>(src) * kTailBytes + i];
                    CHECK(got == exp, "tail non-pairwise AG mismatch r=%d src=%d i=%zu got=%u exp=%u",
                          r, src, i, got, exp);
                }
            }
        }
    }

    const uint64_t exp_seq_delta = static_cast<uint64_t>(kTotalBands + (stress_a8a9_and_nonpairwise_tail ? 1 : 0));
    for (int r = 0; r < 4; ++r) {
        proxies[r].stop();
        CHECK(dev_states[r].gpu_seq_counter == initial_seq + exp_seq_delta,
              "final gpu_seq_counter mismatch r=%d", r);
    }
    fabric.stop();

    std::printf("[PASS] run_live_4rank_decoupled_w2 (%s, mode=%d, init=%llu, tail_np=%d, %llu elems, 0 BIT DIFFS)\n",
                ring4 ? "ring4" : "K4", late_rx_fence ? 2 : 1,
                static_cast<unsigned long long>(initial_seq),
                stress_a8a9_and_nonpairwise_tail ? 1 : 0,
                static_cast<unsigned long long>(checked_elems));
}

void test_live_fault_injection_transport_failure(bool ring4) {
    constexpr size_t kQElems = 1024u;
    constexpr int kBands = 12;
    constexpr uint64_t kFailSeq = 7ull;
    constexpr size_t kSlotTx = 64u * 1024u;
    constexpr size_t kSlotRx = 32u * 1024u;
    constexpr size_t kSlotAux = 16u * 1024u;

    DirectMrTestFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::unique_ptr<DirectMrTestTransport>, 4> transports;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<GpuRingDevState, 4> dev_states{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r; scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotTx; scfg.slot_rx_bytes = kSlotRx; scfg.slot_aux_bytes = kSlotAux;
        CHECK(allocs[r].allocate_ring_slab(scfg), "slab alloc failed");
        fabric.register_slab(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        transports[r] = std::make_unique<DirectMrTestTransport>(fabric, r, ring4, kSlotRx);
        GpuDirectRingControl* ctrl = allocs[r].control_host();
        dev_states[r].self_rank = static_cast<uint32_t>(r);
        dev_states[r].direct_mr_enabled = 1u;
        dev_states[r].rsbal_enabled = 1u;
        dev_states[r].rsbal_min_bytes = 512u;
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            dev_states[r].tx_buf[s] = ctrl->slots[s].tx_buf;
            for (uint32_t p = 0u; p < kGpuDirectRingPeers; ++p) dev_states[r].rx_buf[s][p] = ctrl->slots[s].rx_buf[p];
        }
    }
    // Fail Rank 1's RDMA post at seq=7 -> proxy MUST record kRingStatusTransportFailed (3), never 7!
    fabric.inject_fail_post(/*src_rank=*/1, kFailSeq);
    fabric.start();
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r; pcfg.world_size = 4;
        pcfg.rsbal_min_bytes = 512u;
        pcfg.pairwise_min_bytes = 1024u;
        CHECK(proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg), "proxy start failed");
    }

    std::atomic<bool> fault_observed{false};
    std::array<std::thread, 4> stream_threads;
    std::array<std::thread, 4> comm_threads;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_w2;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_rx_free;

    for (int r = 0; r < 4; ++r) {
        stream_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t reuse_gen = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots));
                // Mirror real CUDA stream event semantics: ALWAYS wait `sp_w2_tx_ev_[bslot]`
                // before touching `w2_decoupled_{seq,tx_ok}[bslot]` (comm_stream_ exits fast on fault
                // and still records `sp_w2_tx_ev_[bslot]`, preserving strict happens-before!).
                if (gbd >= static_cast<int>(kGpuDirectRingSlots)) {
                    ev_rx_free[r][bslot].wait(reuse_gen);
                }
                const uint64_t next_seq = ds.gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                if (ds.fault_cached == 0u && next_seq > kGpuDirectRingSlots) {
                    const uint64_t req = next_seq - kGpuDirectRingSlots;
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), req)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u || fault_observed.load(std::memory_order_acquire)) {
                            ds.fault_cached = 1u;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                // Check sticky ctrl->fault BEFORE publishing doorbell (matches ds41_ring_signal_ready_decoupled_kernel)!
                if (ds.fault_cached != 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    fault_observed.load(std::memory_order_acquire)) {
                    ds.fault_cached = 1u;
                    ds.w2_decoupled_seq[bslot]   = 0ull;
                    ds.w2_decoupled_tx_ok[bslot] = 0u;
                    ev_w2[r][bslot].record(reuse_gen + 1ull);
                    continue;
                }
                ds.gpu_seq_counter  = next_seq;
                ds.slot_op[sidx]    = static_cast<uint32_t>(GpuDirectRingOp::PREFILL_RS_F32_TO_BF16);
                ds.slot_flags[sidx] = kRingFlagRsbalDualRail | kRingFlagInlineHint | kRingFlagOutputBf16;
                slot.op             = GpuDirectRingOp::PREFILL_RS_F32_TO_BF16;
                slot.flags          = ds.slot_flags[sidx];
                slot.elem_count     = kQElems;
                slot.dtype_bytes    = sizeof(float);
                std::atomic_thread_fence(std::memory_order_release);
                ring_host_store_release(&slot.gpu_ready_seq, next_seq);
                ds.w2_decoupled_seq[bslot]   = next_seq;
                ds.w2_decoupled_tx_ok[bslot] = 1u;
                ev_w2[r][bslot].record(reuse_gen + 1ull);
            }
        });

        comm_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t gen   = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots)) + 1ull;
                ev_w2[r][bslot].wait(gen);
                // Warp-uniform fail-closed entry check (mirrors fixed ds41_ring_wait_ready_band_kernel)
                if (ds.w2_decoupled_tx_ok[bslot] == 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    fault_observed.load(std::memory_order_acquire)) {
                    ds.w2_decoupled_rx_ok[bslot] = 0u;
                    ev_rx_free[r][bslot].record(gen);
                    continue;
                }
                const uint64_t seq = ds.w2_decoupled_seq[bslot];
                const uint32_t sidx = ring_slot_index(seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                bool ok = true;
                for (uint32_t k = 0u; k < kGpuDirectRingPeers && ok; ++k) {
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), seq) ||
                           !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][1].seq), seq)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                            fault_observed.load(std::memory_order_acquire)) {
                            ok = false;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                // Preserve original fault code (do NOT OR kRingStatusTimeout on top of transport failure!)
                ds.w2_decoupled_rx_ok[bslot] = ok ? 1u : 0u;
                ev_rx_free[r][bslot].record(gen);
                if (!ok && r == 1) {
                    fault_observed.store(true, std::memory_order_release);
                }
            }
        });
    }

    // Wait for Rank 1's proxy to observe the injected post failure (fast: < 20 ms)
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (ring_host_load_acquire_u32(&allocs[1].control_host()->fault) == 0u &&
           std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const uint32_t r1_fault = ring_host_load_acquire_u32(&allocs[1].control_host()->fault);
    CHECK(r1_fault == kRingStatusTransportFailed,
          "Rank 1 fault must be exact kRingStatusTransportFailed (%u), got %u",
          kRingStatusTransportFailed, r1_fault);
    fault_observed.store(true, std::memory_order_release);
    // Propagate stop to peers waiting in pairwise phase-ack so shutdown is immediate
    for (int r = 0; r < 4; ++r) {
        ring_host_or_release_u32(&allocs[r].control_host()->fault, kRingStatusTransportFailed);
    }
    for (int r = 0; r < 4; ++r) {
        stream_threads[r].join();
        comm_threads[r].join();
        proxies[r].stop();
    }
    fabric.stop();
    CHECK(dev_states[1].gpu_seq_counter < static_cast<uint64_t>(kBands),
          "Rank 1 producer must stop fail-closed before completing all bands (seq=%llu)",
          static_cast<unsigned long long>(dev_states[1].gpu_seq_counter));
    std::printf("[PASS] test_live_fault_injection_transport_failure (%s, fault=%u preserved, fail-closed stop at seq=%llu)\n",
                ring4 ? "ring4" : "K4", r1_fault, static_cast<unsigned long long>(dev_states[1].gpu_seq_counter));
}

void test_live_fault_injection_missing_rail(bool ring4) {
    constexpr size_t kQElems = 1024u;
    constexpr int kBands = 10;
    constexpr uint64_t kDropSeq = 5ull;
    constexpr size_t kSlotTx = 64u * 1024u;
    constexpr size_t kSlotRx = 32u * 1024u;
    constexpr size_t kSlotAux = 16u * 1024u;
    constexpr uint16_t kSentinel = 0xBEEFu;

    DirectMrTestFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::unique_ptr<DirectMrTestTransport>, 4> transports;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<GpuRingDevState, 4> dev_states{};
    std::vector<uint16_t> r0_drop_out(kQElems, kSentinel);

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r; scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotTx; scfg.slot_rx_bytes = kSlotRx; scfg.slot_aux_bytes = kSlotAux;
        CHECK(allocs[r].allocate_ring_slab(scfg), "slab alloc failed");
        fabric.register_slab(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        transports[r] = std::make_unique<DirectMrTestTransport>(fabric, r, ring4, kSlotRx);
        GpuDirectRingControl* ctrl = allocs[r].control_host();
        dev_states[r].self_rank = static_cast<uint32_t>(r);
        dev_states[r].direct_mr_enabled = 1u;
        dev_states[r].rsbal_enabled = 1u;
        dev_states[r].rsbal_min_bytes = 512u;
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            dev_states[r].tx_buf[s] = ctrl->slots[s].tx_buf;
            for (uint32_t p = 0u; p < kGpuDirectRingPeers; ++p) dev_states[r].rx_buf[s][p] = ctrl->slots[s].rx_buf[p];
        }
    }
    // Drop rail 1 flag writes destined to Rank 0 on seq=5 (rail 0 still completes!).
    fabric.inject_drop_rail_flag(/*dst_rank=*/0, /*rail=*/1u, kDropSeq);
    fabric.start();
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r; pcfg.world_size = 4;
        pcfg.rsbal_min_bytes = 512u;
        pcfg.pairwise_min_bytes = 1024u;
        CHECK(proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg), "proxy start failed");
    }

    std::atomic<bool> r0_timed_out{false};
    std::array<std::thread, 4> stream_threads;
    std::array<std::thread, 4> comm_threads;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_w2;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_rx_free;

    for (int r = 0; r < 4; ++r) {
        stream_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t reuse_gen = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots));
                if (gbd >= static_cast<int>(kGpuDirectRingSlots)) {
                    ev_rx_free[r][bslot].wait(reuse_gen);
                }
                const uint64_t next_seq = ds.gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                if (ds.fault_cached == 0u && next_seq > kGpuDirectRingSlots) {
                    const uint64_t req = next_seq - kGpuDirectRingSlots;
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), req)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u || r0_timed_out.load(std::memory_order_acquire)) {
                            ds.fault_cached = 1u;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                if (ds.fault_cached != 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    r0_timed_out.load(std::memory_order_acquire)) {
                    ds.fault_cached = 1u;
                    ds.w2_decoupled_seq[bslot]   = 0ull;
                    ds.w2_decoupled_tx_ok[bslot] = 0u;
                    ev_w2[r][bslot].record(reuse_gen + 1ull);
                    continue;
                }
                ds.gpu_seq_counter  = next_seq;
                ds.slot_op[sidx]    = static_cast<uint32_t>(GpuDirectRingOp::PREFILL_RS_F32_TO_BF16);
                ds.slot_flags[sidx] = kRingFlagRsbalDualRail | kRingFlagInlineHint | kRingFlagOutputBf16;
                slot.op             = GpuDirectRingOp::PREFILL_RS_F32_TO_BF16;
                slot.flags          = ds.slot_flags[sidx];
                slot.elem_count     = kQElems;
                slot.dtype_bytes    = sizeof(float);
                std::atomic_thread_fence(std::memory_order_release);
                ring_host_store_release(&slot.gpu_ready_seq, next_seq);
                ds.w2_decoupled_seq[bslot]   = next_seq;
                ds.w2_decoupled_tx_ok[bslot] = 1u;
                ev_w2[r][bslot].record(reuse_gen + 1ull);
            }
        });

        comm_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t gen   = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots)) + 1ull;
                ev_w2[r][bslot].wait(gen);
                if (ds.w2_decoupled_tx_ok[bslot] == 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    r0_timed_out.load(std::memory_order_acquire)) {
                    ds.w2_decoupled_rx_ok[bslot] = 0u;
                    ev_rx_free[r][bslot].record(gen);
                    continue;
                }
                const uint64_t seq = ds.w2_decoupled_seq[bslot];
                const uint32_t sidx = ring_slot_index(seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                const auto wait_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(40);
                bool ok = true;
                for (uint32_t k = 0u; k < kGpuDirectRingPeers && ok; ++k) {
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), seq) ||
                           !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][1].seq), seq)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                            r0_timed_out.load(std::memory_order_acquire)) {
                            ok = false;
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= wait_dl) {
                            ring_host_or_release_u32(&ctrl->fault, kRingStatusTimeout);
                            ok = false;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                ds.w2_decoupled_rx_ok[bslot] = ok ? 1u : 0u;
                if (ok && r == 0 && seq == kDropSeq) {
                    // Must NEVER reach here when rail 1 was dropped!
                    std::fill(r0_drop_out.begin(), r0_drop_out.end(), 0u);
                }
                ev_rx_free[r][bslot].record(gen);
                if (!ok && r == 0) {
                    r0_timed_out.store(true, std::memory_order_release);
                }
            }
        });
    }

    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!r0_timed_out.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(r0_timed_out.load(std::memory_order_acquire), "Rank 0 must time out on missing rail-1 completion");
    const uint32_t r0_fault = ring_host_load_acquire_u32(&allocs[0].control_host()->fault);
    CHECK((r0_fault & kRingStatusTimeout) == kRingStatusTimeout,
          "Rank 0 fault must include kRingStatusTimeout (%u), got %u", kRingStatusTimeout, r0_fault);
    for (size_t i = 0; i < kQElems; ++i) {
        CHECK(r0_drop_out[i] == kSentinel, "Rank 0 output must remain untouched on missing-rail timeout");
    }

    for (int r = 0; r < 4; ++r) {
        ring_host_or_release_u32(&allocs[r].control_host()->fault, kRingStatusTimeout);
    }
    for (int r = 0; r < 4; ++r) {
        stream_threads[r].join();
        comm_threads[r].join();
        proxies[r].stop();
    }
    fabric.stop();
    std::printf("[PASS] test_live_fault_injection_missing_rail (%s, fault=%u, sentinel output untouched)\n",
                ring4 ? "ring4" : "K4", r0_fault);
}

void test_live_partial_post_tx_ownership(bool ring4) {
    // Regression test for failed transport TX ownership race in Mode 2:
    //   On Rank 1 at seq=4 (sidx=0): Rail 0 posts successfully with 25ms delayed DMA
    //   reading `tx_buf[0]`, while Rail 1 fails immediately (`post_direct_write_with_flag`
    //   returns false). Mode 2's producer advances toward `next_seq=7` (reusing `sidx=0`).
    //   Verifies:
    //     1. Proxy NEVER advances `slot[0].send_done_seq` to 4 on failed partial post.
    //     2. Mode 2 `reserve_tx` observes `ctrl->fault == kRingStatusTransportFailed (3)`,
    //        refuses to grant `direct_tx_slot[0]`, and NEVER overwrites live `tx_buf[0]`!
    //     3. Delayed Rail-0 DMA reads 100% intact `seq=4` payload with 0 TSan data races!
    constexpr size_t kQElems = 1024u;
    constexpr int kBands = 10;
    constexpr uint64_t kPartialFailSeq = 4ull; // sidx = (4 - 1) % 3 = 0
    constexpr size_t kSlotTx = 64u * 1024u;
    constexpr size_t kSlotRx = 32u * 1024u;
    constexpr size_t kSlotAux = 16u * 1024u;

    // Build expected first half (Rail 0) of Rank 1's peer-0 quarter for seq=4 (gbd=3)
    const uint64_t kSeed = ring4 ? 88101ull : 44101ull;
    std::vector<float> expected_r0(kQElems / 2u);
    for (size_t i = 0; i < expected_r0.size(); ++i) {
        expected_r0[i] = deterministic_f32(kSeed + 3ull * 97ull, 1, i);
    }

    DirectMrTestFabric fabric;
    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<std::unique_ptr<DirectMrTestTransport>, 4> transports;
    std::array<GpuDirectRingProxy, 4> proxies;
    std::array<GpuRingDevState, 4> dev_states{};

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r; scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotTx; scfg.slot_rx_bytes = kSlotRx; scfg.slot_aux_bytes = kSlotAux;
        CHECK(allocs[r].allocate_ring_slab(scfg), "slab alloc failed");
        fabric.register_slab(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()), allocs[r].slab_bytes());
        transports[r] = std::make_unique<DirectMrTestTransport>(fabric, r, ring4, kSlotRx);
        GpuDirectRingControl* ctrl = allocs[r].control_host();
        dev_states[r].self_rank = static_cast<uint32_t>(r);
        dev_states[r].direct_mr_enabled = 1u;
        dev_states[r].rsbal_enabled = 1u;
        dev_states[r].rsbal_min_bytes = 512u;
        for (uint32_t s = 0u; s < kGpuDirectRingSlots; ++s) {
            dev_states[r].tx_buf[s] = ctrl->slots[s].tx_buf;
            for (uint32_t p = 0u; p < kGpuDirectRingPeers; ++p) dev_states[r].rx_buf[s][p] = ctrl->slots[s].rx_buf[p];
        }
    }
    fabric.inject_partial_post_fail_rail1(/*src_rank=*/1, kPartialFailSeq, /*delay_ms=*/25, &expected_r0);
    fabric.start();
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r; pcfg.world_size = 4;
        pcfg.rsbal_min_bytes = 512u;
        pcfg.pairwise_min_bytes = 1024u;
        CHECK(proxies[r].start(allocs[r].control_host(), transports[r].get(), pcfg), "proxy start failed");
    }

    std::atomic<bool> r1_faulted{false};
    std::array<std::thread, 4> stream_threads;
    std::array<std::thread, 4> comm_threads;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_w2;
    std::array<std::array<HostStreamEvent, kGpuDirectRingSlots>, 4> ev_rx_free;

    for (int r = 0; r < 4; ++r) {
        // Mode 2 producer (`reserve_tx` BEFORE RX retirement!)
        stream_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t reuse_gen = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots));

                // 1. Mode 2 `reserve_tx`: wait `send_done_seq` credit AND recheck `ctrl->fault` AFTER!
                bool reserve_ok = (ds.fault_cached == 0u);
                const uint64_t next_seq = ds.gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                if (reserve_ok && next_seq > kGpuDirectRingSlots) {
                    const uint64_t req = next_seq - kGpuDirectRingSlots;
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), req)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                            r1_faulted.load(std::memory_order_acquire)) {
                            reserve_ok = false;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                // Recheck sticky `ctrl->fault` AFTER acquiring `send_done_seq` (mirrors fixed warp helper)!
                if (reserve_ok && ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
                    reserve_ok = false;
                }
                ds.fault_cached                 = reserve_ok ? 0u : 1u;
                ds.direct_tx_slot[0].tx_base    = reserve_ok ? reinterpret_cast<float*>(ds.tx_buf[sidx]) : nullptr;
                ds.direct_tx_slot[0].slot_idx   = sidx;
                ds.direct_tx_slot[0].ok         = reserve_ok ? 1u : 0u;
                ds.direct_tx_slot[0].target_seq = reserve_ok ? next_seq : 0ull;

                // 2. W2 kernel writes `tx_buf[sidx]` ONLY when `direct_tx_slot[0].ok != 0`!
                if (ds.direct_tx_slot[0].ok != 0u) {
                    float* tx_f32 = ds.direct_tx_slot[0].tx_base;
                    for (int pidx = 0; pidx < 3; ++pidx) {
                        for (size_t i = 0; i < kQElems; ++i) {
                            tx_f32[static_cast<size_t>(pidx) * kQElems + i] =
                                deterministic_f32(kSeed + static_cast<uint64_t>(gbd) * 97ull, r, i);
                        }
                    }
                }

                // 3. Mode 2 late RX reuse fence BEFORE `signal_tx_decoupled`
                if (gbd >= static_cast<int>(kGpuDirectRingSlots)) {
                    ev_rx_free[r][bslot].wait(reuse_gen);
                }

                // 4. `signal_tx_decoupled`
                if (ds.fault_cached != 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    r1_faulted.load(std::memory_order_acquire)) {
                    ds.fault_cached = 1u;
                    ds.w2_decoupled_seq[bslot]   = 0ull;
                    ds.w2_decoupled_tx_ok[bslot] = 0u;
                    ev_w2[r][bslot].record(reuse_gen + 1ull);
                    continue;
                }
                ds.gpu_seq_counter  = next_seq;
                ds.slot_op[sidx]    = static_cast<uint32_t>(GpuDirectRingOp::PREFILL_RS_F32_TO_BF16);
                ds.slot_flags[sidx] = kRingFlagRsbalDualRail | kRingFlagInlineHint | kRingFlagOutputBf16;
                slot.op             = GpuDirectRingOp::PREFILL_RS_F32_TO_BF16;
                slot.flags          = ds.slot_flags[sidx];
                slot.elem_count     = kQElems;
                slot.dtype_bytes    = sizeof(float);
                std::atomic_thread_fence(std::memory_order_release);
                ring_host_store_release(&slot.gpu_ready_seq, next_seq);
                ds.w2_decoupled_seq[bslot]   = next_seq;
                ds.w2_decoupled_tx_ok[bslot] = 1u;
                ev_w2[r][bslot].record(reuse_gen + 1ull);
            }
        });

        comm_threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = allocs[r].control_host();
            GpuRingDevState& ds = dev_states[r];
            for (int gbd = 0; gbd < kBands; ++gbd) {
                const uint32_t bslot = static_cast<uint32_t>(gbd) % kGpuDirectRingSlots;
                const uint64_t gen   = static_cast<uint64_t>(gbd / static_cast<int>(kGpuDirectRingSlots)) + 1ull;
                ev_w2[r][bslot].wait(gen);
                if (ds.w2_decoupled_tx_ok[bslot] == 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                    r1_faulted.load(std::memory_order_acquire)) {
                    ds.w2_decoupled_rx_ok[bslot] = 0u;
                    ev_rx_free[r][bslot].record(gen);
                    continue;
                }
                const uint64_t seq = ds.w2_decoupled_seq[bslot];
                const uint32_t sidx = ring_slot_index(seq, ds.initial_seq);
                GpuDirectRingSlot& slot = ctrl->slots[sidx];
                bool ok = true;
                for (uint32_t k = 0u; k < kGpuDirectRingPeers && ok; ++k) {
                    while (!ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][0].seq), seq) ||
                           !ring_seq_reached(ring_host_load_acquire(&slot.peer_rx_flag[k][1].seq), seq)) {
                        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u ||
                            r1_faulted.load(std::memory_order_acquire)) {
                            ok = false;
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                ds.w2_decoupled_rx_ok[bslot] = ok ? 1u : 0u;
                ev_rx_free[r][bslot].record(gen);
            }
        });
    }

    // Wait for Rank 1's proxy to fault on the partial post (rail 0 posted, rail 1 failed)
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (ring_host_load_acquire_u32(&allocs[1].control_host()->fault) == 0u &&
           std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const uint32_t r1_fault = ring_host_load_acquire_u32(&allocs[1].control_host()->fault);
    CHECK(r1_fault == kRingStatusTransportFailed,
          "partial post must record exact kRingStatusTransportFailed (3), got %u", r1_fault);
    // CRITICAL P0 CHECK: `slot[0].send_done_seq` MUST NOT have advanced to 4 on failed partial post!
    const uint64_t r1_s0_done = ring_host_load_acquire(&allocs[1].control_host()->slots[0].send_done_seq);
    CHECK(r1_s0_done < kPartialFailSeq,
          "P0 regression: failed partial post MUST NOT publish send_done_seq=%llu (got %llu)!",
          static_cast<unsigned long long>(kPartialFailSeq),
          static_cast<unsigned long long>(r1_s0_done));

    // Wait for delayed Rail-0 DMA (25 ms) to complete BEFORE stopping fabric, giving Mode 2
    // maximum opportunity to race if TX ownership were broken!
    while (!fabric.partial_post_r0_checked() && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(fabric.partial_post_r0_checked(), "delayed Rail-0 DMA never completed");
    CHECK(!fabric.partial_post_r0_corrupted(),
          "P0 regression: Mode 2 overwrote live TX buffer while delayed Rail-0 DMA was in flight!");

    r1_faulted.store(true, std::memory_order_release);
    for (int r = 0; r < 4; ++r) {
        ring_host_or_release_u32(&allocs[r].control_host()->fault, kRingStatusTransportFailed);
    }
    for (int r = 0; r < 4; ++r) {
        stream_threads[r].join();
        comm_threads[r].join();
        proxies[r].stop();
    }
    fabric.stop();
    CHECK(dev_states[1].direct_tx_slot[0].ok == 0u, "Rank 1 final reserve must be fail-closed (ok=0)");
    std::printf("[PASS] test_live_partial_post_tx_ownership (%s, Mode 2 refused overwrite, send_done_seq=%llu < 4, delayed Rail-0 DMA 100%% intact)\n",
                ring4 ? "ring4" : "K4", static_cast<unsigned long long>(r1_s0_done));
}

void test_unified_decoupled_policy_and_schedules() {
    CHECK(!parse_w2_decoupled_tx_unified(nullptr), "default unified decoupled must be OFF (false)");
    CHECK(!parse_w2_decoupled_tx_unified(""), "empty unified decoupled must be OFF (false)");
    CHECK(!parse_w2_decoupled_tx_unified("0"), "0 unified decoupled must be OFF");
    CHECK(parse_w2_decoupled_tx_unified("1"), "1 unified decoupled must be ON");

    // Startup digest must stay bit-identical when OFF, and differ when ON.
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    CHECK(fold_w2_decoupled_tx_unified_startup_digest(seed, false) == seed,
          "unified decoupled OFF must leave startup digest unchanged");
    CHECK(fold_w2_decoupled_tx_unified_startup_digest(seed, true) != seed,
          "unified decoupled ON must fold distinct startup digest");

    // Mode 1 8K (10 bands x 4 MiB) & CED L20..L35 (5 bands x 524 KiB..2.47 MiB) eligibility.
    constexpr size_t kPwMin = 256u * 1024u;
    CHECK(can_use_w2_decoupled_tx_unified(true, 2, false, true, 10, 4u << 20, kPwMin, true, 8u),
          "Mode 1 8K 10-band 4 MiB must be eligible");
    CHECK(can_use_w2_decoupled_tx_unified(true, 2, false, true, 5, 512u << 10, kPwMin, true, 8u),
          "CED L35 5-band 512 KiB must be eligible");
    CHECK(!can_use_w2_decoupled_tx_unified(false, 2, false, true, 10, 4u << 20, kPwMin, true, 8u),
          "disabled flag must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 0, false, true, 10, 4u << 20, kPwMin, true, 8u),
          "decoupled_mode=0 must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 2, true, true, 10, 4u << 20, kPwMin, true, 8u),
          "resw2=true must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 2, false, true, 1, 4u << 20, kPwMin, true, 8u),
          "num_bands < 2 must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 2, false, true, 5, kPwMin, kPwMin, true, 8u),
          "q_bytes <= pairwise_min_bytes must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 2, false, true, 10, 4u << 20, kPwMin, true, 2u),
          "ring_slots < 3 must reject");
    CHECK(!can_use_w2_decoupled_tx_unified(true, 2, false, true, 10, 4u << 20, kPwMin, true, 9u),
          "ring_slots > kP24aRingSlotLimit (8) must reject");

    // Exhaustive schedule verification for unified Mode 1 (10 bands), CED/4K (5 bands), and edge sizes.
    const int band_cases[] = {2, 4, 5, 8, 10, 20};
    const uint32_t slot_cases[] = {3u, 4u, 5u, 8u};
    const uint64_t seq_cases[] = {0ull, 7ull, std::numeric_limits<uint64_t>::max() - 5ull};
    for (int nb : band_cases) {
        for (uint32_t rs : slot_cases) {
            for (uint64_t s0 : seq_cases) {
                CHECK(verify_w2_decoupled_tx_unified_schedule(nb, rs, s0, s0, false),
                      "unified early-RX schedule failed (nb=%d rs=%u)", nb, rs);
                CHECK(verify_w2_decoupled_tx_unified_schedule(nb, rs, s0, s0, true),
                      "unified late-RX schedule failed (nb=%d rs=%u)", nb, rs);
            }
        }
    }
    std::printf("[PASS] test_unified_decoupled_policy_and_schedules (Mode 1 10-band + CED 5-band)\n");
}

void test_dev_state_layout() {
    static_assert(alignof(GpuRingDevState) == 64u, "GpuRingDevState alignment");
    static_assert(std::is_standard_layout<GpuRingDevState>::value, "GpuRingDevState standard layout");
    static_assert(kGpuDirectRingDecoupledBandSlots == 8u, "8 decoupled band slots");
    std::printf("[PASS] test_dev_state_layout (sizeof=%zu align=%zu)\n",
                sizeof(GpuRingDevState), alignof(GpuRingDevState));
}

} // namespace

int main() {
    std::printf("=== FlashOverlap Decoupled W2 TX Host Verification ===\n");
    test_env_and_policy_guards();
    test_unified_decoupled_policy_and_schedules();
    test_dev_state_layout();

    // Mode 1 (Early RX fence) + Mode 2 (Late RX fence before signal) on K4 & ring4,
    // including delayed A8/A9/B7 + immediate 64B non-pairwise subsequent collective AND wraparound!
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/false, 0ull, /*stress_tail=*/true);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/false, 0ull, /*stress_tail=*/true);
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true);
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/true,  std::numeric_limits<uint64_t>::max() - 5ull, /*stress_tail=*/true);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/true,  std::numeric_limits<uint64_t>::max() - 5ull, /*stress_tail=*/true);
    // 28b Unblocked C0->C1 continuous 40-band (20 C0 + 20 C1) Mode 1 & Mode 2 on K4 & switchless ring4!
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/false, 0ull, /*stress_tail=*/true, /*bands_a=*/20, /*bands_b=*/20);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/false, 0ull, /*stress_tail=*/true, /*bands_a=*/20, /*bands_b=*/20);
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true, /*bands_a=*/20, /*bands_b=*/20);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true, /*bands_a=*/20, /*bands_b=*/20);

    // Unified Mode 1 (10 bands = 5+5) & Cyclic-4 CED / SingleBatch 4K (5 bands = 3+2) on K4 & ring4!
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/false, 0ull, /*stress_tail=*/true, /*bands_a=*/5, /*bands_b=*/5);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true, /*bands_a=*/5, /*bands_b=*/5);
    run_live_4rank_decoupled_w2(/*ring4=*/false, /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true, /*bands_a=*/3, /*bands_b=*/2);
    run_live_4rank_decoupled_w2(/*ring4=*/true,  /*late_rx_fence=*/true,  0ull, /*stress_tail=*/true, /*bands_a=*/3, /*bands_b=*/2);

    // Real live transport fault injection on K4 & ring4!
    test_live_fault_injection_transport_failure(/*ring4=*/false);
    test_live_fault_injection_transport_failure(/*ring4=*/true);
    test_live_fault_injection_missing_rail(/*ring4=*/false);
    test_live_fault_injection_missing_rail(/*ring4=*/true);
    test_live_partial_post_tx_ownership(/*ring4=*/false);
    test_live_partial_post_tx_ownership(/*ring4=*/true);

    std::printf("ALL FLASHOVERLAP DECOUPLED W2 TX HOST TESTS PASSED!\n");
    return 0;
}
