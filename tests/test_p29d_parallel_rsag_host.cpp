#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace ds41::comm {
void ds41_ring_add4_f32_to_bf16_rn(const float*, const float*, const float*, const float*,
                                   uint16_t*, size_t) noexcept;
}

namespace {
using namespace ds41::comm;
using Clock = std::chrono::steady_clock;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (false)

constexpr size_t kMax = 163840;
constexpr size_t kCounts[] = {1, 7, 63, 64, 65, 5119, 10240, 16383, 16384, 16385,
                              20480, 40960, 81920, 163839, 163840};

// Exercise the real two-round proxy. Rank 3 gets the odd tail. Time from
// receipt of the FP32 peers to the BF16 send, including dispatch and join.
struct Peers final : IRingTransport {
    std::array<std::vector<float>, 4> inputs;
    std::thread::id owner;
    Clock::time_point received;
    double elapsed_us = 0;
    int rounding = FE_TONEAREST;

    int rank() const noexcept override { return 3; }
    int world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return kMax * sizeof(float); }

    bool exchange_round(const RingPeerTransfer* x, size_t n) override {
        const auto now = Clock::now();
        if (owner == std::thread::id{}) owner = std::this_thread::get_id();
        CHECK(owner == std::this_thread::get_id() && n == 3);
        if ((x[0].seq & 1u) == 0) {
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(x[i].rx_ptr, inputs[x[i].peer_rank].data(), x[i].rx_bytes);
            }
            CHECK(std::fesetround(rounding) == 0);
            received = Clock::now();
        } else {
            elapsed_us = std::chrono::duration<double, std::micro>(now - received).count();
        }
        return true;
    }

    void fill(bool edges) {
        std::mt19937 rng(29);
        for (auto& v : inputs) {
            v.resize(kMax);
            for (float& x : v) x = (static_cast<int>(rng() % 200001) - 100000) * 0.0001f;
        }
        if (!edges) return;
        // Homogeneous lanes preserve signed zero and subnormals. Mixed lanes
        // exercise cancellations, infinities, signed s/qNaNs and FP32 ties.
        constexpr uint32_t bits[][4] = {
            {0x80000000, 0x80000000, 0x80000000, 0x80000000},
            {0x00010000, 1, 2, 0}, {0x807fffff, 0x80000001, 0, 0},
            {0x7f800000, 0, 0, 0}, {0, 0xff800000, 0, 0},
            {0x7f800000, 0, 0xff800000, 0},
            {0x7fc12345, 0, 0, 0}, {0, 0xffc54321, 0, 0},
            {0, 0, 0x7f800001, 0}, {0, 0, 0, 0xff800023},
            {0x3f808000, 0x33000000, 0, 0}, {0x3f818000, 0, 0, 0},
            {0x4c000000, 0x3f800000, 0xcc000000, 0x3f800000}
        };
        for (size_t i = 0; i < kMax; ++i) {
            const size_t j = i % 23;
            if (j >= std::size(bits)) continue;
            for (size_t r = 0; r < 4; ++r) std::memcpy(&inputs[r][i], &bits[j][r], sizeof(float));
        }
    }
};

struct Fixture {
    Peers peers;
    GpuDirectRingControl ctrl{};
    std::vector<float> tx = std::vector<float>(4 * kMax);
    std::vector<uint16_t> rx[3];
    std::vector<uint16_t> aux = std::vector<uint16_t>(kMax + 64);
    std::vector<uint16_t> ref = std::vector<uint16_t>(kMax);
    uint16_t* dst = nullptr;
    size_t total = 0;
    GpuDirectRingProxy proxy;

    Fixture() {
        for (auto& v : rx) v.resize(kMax);
        peers.fill(true);
    }

    void start(int threads, bool force = false) {
        proxy.stop();
        ctrl = {};
        ctrl.self_rank = 3;
        ctrl.world_size = 4;
        peers.owner = {};
        if (threads < 0) CHECK(unsetenv("DS41_RING_RSAG_THREADS") == 0);
        else CHECK(setenv("DS41_RING_RSAG_THREADS", std::to_string(threads).c_str(), 1) == 0);
        if (force) CHECK(setenv("DS41_RING_RSAG_PAR_MIN_ELEMS", "1", 1) == 0);
        else CHECK(unsetenv("DS41_RING_RSAG_PAR_MIN_ELEMS") == 0);
        GpuDirectRingProxyConfig cfg;
        cfg.rank = 3;
        CHECK(proxy.start(&ctrl, &peers, cfg));
        CHECK(proxy.stats().rsag_threads == static_cast<unsigned>(threads < 0 ? 4 : std::max(1, threads)));
    }

    void prepare(size_t count, bool misalign = false, int rounding = FE_TONEAREST) {
        total = 3 * (count & ~size_t(3)) + count;
        CHECK(ring_make_quarter_partition(total).q_len[3] == count);
        const auto& v = peers.inputs;
        std::copy_n(v[3].data(), count, tx.data() + total - count);
        dst = aux.data() + 32 - (reinterpret_cast<uintptr_t>(aux.data()) % 64) / 2 + misalign;
        peers.rounding = rounding;
        CHECK(std::fesetround(rounding) == 0);
        ds41_ring_add4_f32_to_bf16_rn(v[0].data(), v[1].data(), v[2].data(), v[3].data(), ref.data(), count);
        CHECK(std::fesetround(FE_TONEAREST) == 0);
        for (size_t i = 0; i < count; ++i) dst[i] = ~ref[i];
        dst[-1] = dst[count] = 0xa55a;
        for (auto& slot : ctrl.slots) {
            slot.tx_buf = reinterpret_cast<uint8_t*>(tx.data());
            slot.tx_capacity_bytes = tx.size() * sizeof(float);
            slot.aux_buf = reinterpret_cast<uint8_t*>(dst);
            slot.aux_capacity_bytes = count * sizeof(uint16_t);
            slot.rx_capacity_bytes = kMax * sizeof(uint16_t);
            for (int k = 0; k < 3; ++k) slot.rx_buf[k] = reinterpret_cast<uint8_t*>(rx[k].data());
        }
    }

    void submit() {
        uint64_t seq = 0;
        CHECK(ring_host_try_submit_slot(&ctrl, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND,
                                        total, sizeof(float), kRingFlagDefault, &seq));
        CHECK(ring_host_wait_slot(&ctrl, seq));
    }

    void verify(size_t count) const {
        CHECK(dst[-1] == 0xa55a && dst[count] == 0xa55a);
        for (size_t i = 0; i < count; ++i) {
            if (dst[i] != ref[i]) {
                std::fprintf(stderr, "count=%zu i=%zu got=%04x expected=%04x\n", count, i, dst[i], ref[i]);
                std::abort();
            }
        }
    }

    void check(size_t count, bool parallel, bool misalign = false, int mode = FE_TONEAREST) {
        const auto before = proxy.stats().rsag_parallel_jobs;
        prepare(count, misalign, mode);
        submit();
        verify(count);
        CHECK(proxy.stats().rsag_parallel_jobs == before + parallel);
    }

    double bench(size_t count, int threads) {
        start(threads);
        prepare(count);
        for (int i = 0; i < 32; ++i) submit();
        const auto before = proxy.stats().rsag_parallel_jobs;
        std::array<double, 500> samples{};
        for (double& us : samples) {
            submit();
            us = peers.elapsed_us;
        }
        verify(count);
        CHECK(proxy.stats().rsag_parallel_jobs == before + (threads > 1 ? samples.size() : 0));
        proxy.stop();
        std::sort(samples.begin(), samples.end());
        return (samples[249] + samples[250]) / 2;
    }
};
} // namespace

int main() {
    CHECK(unsetenv("DS41_RING_PIN_CPU") == 0 && unsetenv("DS41_PIN_CPU") == 0);
    Fixture f;
    for (int threads : {0, 1, 2, 3, 4}) {
        f.start(threads, true);
        for (size_t count : kCounts) {
            f.check(count, threads > 1);
            f.check(count, threads > 1, true);
            if (count >= 63) {
                CHECK(f.dst[0] == 0x8000 && f.dst[3] == 0x7f80 && f.dst[4] == 0xff80);
                for (int i = 5; i <= 9; ++i) CHECK(f.dst[i] == 0x7fff);
            }
        }
        // Even a one-element job sees every edge pattern and normal inputs.
        for (int i = 0; i < 23; ++i) {
            for (auto& v : f.peers.inputs) std::rotate(v.begin(), v.begin() + 1, v.begin() + 23);
            f.check(1, threads > 1);
            f.check(7, threads > 1);
        }
        f.check(40961, threads > 1, false, FE_UPWARD);
        f.check(40961, threads > 1);
    }
    f.start(-1);
    for (size_t count : kCounts) f.check(count, count >= 16384);
    for (int ms : {70, 50, 70}) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        f.check(20480, true);
        f.check(20480, true);
    }
    // Shut down while workers are parked on wake_cv_.
    std::this_thread::sleep_for(std::chrono::milliseconds(70));
    f.proxy.stop();
    CHECK(!f.proxy.is_running());
    for (int i = 0; i < 16; ++i) {
        f.start(2 + i % 3);
        f.check(20481, true);
        f.proxy.stop();
        f.proxy.stop();
        CHECK(!f.proxy.is_running());
    }
    std::printf("[PASS] 29D RSAG 0 bit differences, thresholds, FP modes, idle wake and restart\n");
    f.peers.fill(false);
    for (size_t count : {40960, 81920}) {
        const double baseline = f.bench(count, 1);
        std::printf("RSAG count=%zu median of 500, 1T %.3f us", count, baseline);
        for (int threads : {2, 3, 4}) {
            const double us = f.bench(count, threads);
            std::printf(", %dT %.3f us (%.2fx)", threads, us, baseline / us);
        }
        std::printf("\n");
    }
    f.start(4); // Destructor joins an active pool without explicit stop().
    f.check(16385, true);
}
