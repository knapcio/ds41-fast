// ============================================================================
// tests/test_wfet_gumbel_host.cpp — P0 Gumbel Open-Interval Endpoint Audit
//                                   & ARM64 FEAT_WFxT Wait Unit Tests
// ============================================================================

#include "ds41_arm64_wfet.hpp"
#include "ds41_block_verify.hpp"
#include "ds41_cert_head_tc.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_sampler.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void test_legacy_tie_to_even_repro() {
    // 1. Legacy 24-bit FP32 bug (pico#40): (2^24 - 1 + 0.5f) rounds tie-to-even to 2^24 -> u = 1.0f -> +inf!
    const uint32_t max24 = (1u << 24) - 1u;
    const float u32_bad = (static_cast<float>(max24) + 0.5f) * (1.0f / 16777216.0f);
    CHECK(u32_bad == 1.0f);
    CHECK(std::isinf(-std::log(-std::log(u32_bad))));

    // 2. Legacy 53-bit FP64 bug (jayleaton#110): (2^53 - 1 + 0.5) rounds tie-to-even to 2^53 -> u = 1.0 -> +inf!
    const uint64_t max53 = (1ULL << 53) - 1ULL;
    const double u64_bad = (static_cast<double>(max53) + 0.5) * (1.0 / 9007199254740992.0);
    CHECK(u64_bad == 1.0);
    CHECK(std::isinf(-std::log(-std::log(u64_bad))));
}

void test_ds41_52bit_gumbel_endpoints() {
    constexpr uint64_t kMax52 = (1ULL << 52) - 1ULL;
    constexpr double kInv2p52 = 1.0 / 4503599627370496.0;
    const uint64_t edge_bits[] = {
        0ULL,
        1ULL,
        2ULL,
        (1ULL << 24) - 1ULL,
        (1ULL << 28) - 1ULL,
        (1ULL << 28),
        (1ULL << 51) - 1ULL,
        (1ULL << 51),
        (0xFF0000ULL << 28) - 1ULL,
        (0xFF0000ULL << 28),
        kMax52 - 64ULL,
        kMax52 - 2ULL,
        kMax52 - 1ULL,
        kMax52,
    };

    for (uint64_t b : edge_bits) {
        const double u = (static_cast<double>(b) + 0.5) * kInv2p52;
        CHECK(std::isfinite(u));
        CHECK(u > 0.0 && u < 1.0);

        const double g_exact = -std::log(-std::log(u));
        CHECK(std::isfinite(g_exact));
        CHECK(g_exact >= -3.604 && g_exact <= 36.737);

        const double g_tc = ds41::cert_p17c::gumbel_exact_from_bits52(b);
        CHECK(std::isfinite(g_tc));
        CHECK(g_tc == g_exact);

        float g_lb = 0.0f, g_ub = 0.0f;
        ds41::cert_p17c::gumbel_bounds_from_bits52(b, g_lb, g_ub);
        CHECK(std::isfinite(g_lb) && std::isfinite(g_ub));
        CHECK(static_cast<double>(g_lb) <= g_exact);
        CHECK(g_exact <= static_cast<double>(g_ub));

        // Verify the FP32 pruning upper-bound guard (hi24 < 0xFF0000u) used in CUDA kernels.
        const uint32_t hi24 = static_cast<uint32_t>(b >> 28);
        if (hi24 < 0xFF0000u) {
            const float u_hi = static_cast<float>(hi24 + 1u) * (1.0f / 16777216.0f);
            CHECK(u_hi > 0.0f && u_hi < 1.0f);
            const float g_ub_f = -std::log(-std::log(u_hi)) + 0.05f;
            CHECK(std::isfinite(g_ub_f));
            CHECK(static_cast<double>(g_ub_f) >= g_exact);
            if (hi24 > 0u) {
                const float u_lo = static_cast<float>(hi24) * (1.0f / 16777216.0f);
                CHECK(u_lo > 0.0f && u_lo < 1.0f);
                const float g_lb_f = -std::log(-std::log(u_lo)) - 0.05f;
                CHECK(std::isfinite(g_lb_f));
                CHECK(static_cast<double>(g_lb_f) <= g_exact);
            }
        }

        // Verify the split FP32 fast-Gumbel formula at every boundary (mirrors philox_ds41_gumbel_fast_f32).
        constexpr uint64_t kHalf52 = (1ULL << 51);
        constexpr float kInv2p52f = 2.2204460492503130808e-16f;
        float neg_log_u = 0.0f;
        if (b < kHalf52) {
            const float uf = (static_cast<float>(b) + 0.5f) * kInv2p52f;
            CHECK(uf > 0.0f && uf < 1.0f);
            neg_log_u = -std::log(uf);
        } else {
            const uint64_t comp52 = kMax52 - b;
            const float qf = (static_cast<float>(comp52) + 0.5f) * kInv2p52f;
            CHECK(qf > 0.0f && qf < 1.0f);
            neg_log_u = -std::log1p(-qf);
        }
        const float g_fast = -std::log(neg_log_u);
        CHECK(std::isfinite(g_fast));
        CHECK(std::fabs(static_cast<double>(g_fast) - g_exact) < 1e-4);
    }
}

void test_ds41_full_vocab_gumbel_sweep() {
    // Full DeepSeek-V4.1 vocab sweep (129,280 tokens x 3 seeds = 387,840 tokens)
    // verifying strict open-interval finiteness and exact cross-module parity across
    // Philox4x32, bverify, cert_p17c, and gumbel_top8.
    constexpr uint32_t kVocab = 129280u;
    const uint64_t seeds[] = {0ULL, 129ULL, 0xDEADBEEFCAFEBABEULL};
    for (uint64_t seed : seeds) {
        const uint64_t pos = seed & 0x3FFULL;
        for (uint32_t id = 0; id < kVocab; ++id) {
            const double u_s = ds41::Philox4x32::uniform_open_f64(seed, pos, id);
            CHECK(u_s > 0.0 && u_s < 1.0);
            const double g_s = ds41::Philox4x32::gumbel_f64(seed, pos, id);
            CHECK(std::isfinite(g_s));

            const uint64_t b52_tc = ds41::cert_p17c::philox_bits52(seed, pos, id);
            const uint64_t b52_bv = ds41::bverify::philox_verify_u64(
                seed, pos, id, ds41::gumbel_top8::kDomainDs41);
            CHECK(b52_tc == b52_bv);
            CHECK(ds41::cert_p17c::gumbel_exact_from_bits52(b52_tc) == g_s);
            CHECK(ds41::gumbel_top8::philox_ds41_gumbel_f64(seed, pos, id) == g_s);

            const double u_bv = ds41::bverify::philox_verify_uniform_f64(
                seed, pos, id, ds41::bverify::kDomainVerifyUniform);
            CHECK(u_bv > 0.0 && u_bv < 1.0);
            const double g_bv = ds41::bverify::philox_verify_gumbel_f64(
                seed, pos, id, ds41::bverify::kDomainVerifyResidual);
            CHECK(std::isfinite(g_bv));

            const float g_f32 = ds41::gumbel_top8::philox_ds41_gumbel_fast_f32(seed, pos, id);
            CHECK(std::isfinite(g_f32));
            CHECK(std::fabs(static_cast<double>(g_f32) - g_s) < 1e-4);
        }
    }
}

void test_arm64_wfet_parsers_and_math() {
    using namespace ds41::arm64_wfet;

    // Enable parser
    CHECK(!parse_enable_str(nullptr));
    CHECK(!parse_enable_str(""));
    CHECK(!parse_enable_str("   "));
    CHECK(!parse_enable_str("0"));
    CHECK(!parse_enable_str(" 0 "));
    CHECK(!parse_enable_str("false"));
    CHECK(!parse_enable_str("FALSE "));
    CHECK(!parse_enable_str("no"));
    CHECK(!parse_enable_str("off"));
    CHECK(!parse_enable_str("-1"));
    CHECK(!parse_enable_str("garbage"));
    CHECK(parse_enable_str("1"));
    CHECK(parse_enable_str(" 1 "));
    CHECK(parse_enable_str("true"));
    CHECK(parse_enable_str(" YES "));
    CHECK(parse_enable_str("On"));
    CHECK(parse_enable_str("7"));

    // Mask parser (conservative opt-in default: kDefaultMask = kBitProxy = 1)
    CHECK(kDefaultMask == kBitProxy);
    CHECK(parse_mask_str(nullptr) == kDefaultMask);
    CHECK(parse_mask_str("") == kDefaultMask);
    CHECK(parse_mask_str("0") == 0u);
    CHECK(parse_mask_str("1") == kBitProxy);
    CHECK(parse_mask_str("2") == kBitCtrl);
    CHECK(parse_mask_str("4") == kBitEngram);
    CHECK(parse_mask_str("7") == kMaskAll);
    CHECK(parse_mask_str("0xff") == kMaskAll);
    CHECK(parse_mask_str("-5") == kDefaultMask);
    CHECK(parse_mask_str("bad") == kDefaultMask);

    // Clamped nanosecond parsers (cap <= 10 us for bounded host waits)
    CHECK(kMaxWfetNs == 10000u);
    CHECK(parse_wfet_ns_str(nullptr) == kDefaultWfetNs);
    CHECK(parse_wfet_ns_str("0") == kMinWfetNs);
    CHECK(parse_wfet_ns_str("50") == kMinWfetNs);
    CHECK(parse_wfet_ns_str("2000") == 2000u);
    CHECK(parse_wfet_ns_str("10000") == 10000u);
    CHECK(parse_wfet_ns_str("99999999") == kMaxWfetNs);
    CHECK(parse_wfet_ns_str("-10") == kDefaultWfetNs);
    CHECK(parse_wfet_ns_str("abc") == kDefaultWfetNs);

    CHECK(kDefaultSpinNs == 500000u);
    CHECK(parse_spin_ns_str(nullptr) == kDefaultSpinNs);
    CHECK(parse_spin_ns_str("0") == 0u);
    CHECK(parse_spin_ns_str("5000") == 5000u);
    CHECK(parse_spin_ns_str("500000") == 500000u);
    CHECK(parse_spin_ns_str("99999999") == kMaxSpinNs);
    CHECK(parse_spin_ns_str("-1") == kDefaultSpinNs);

    // In-flight ring wait: off unless a positive value is given, then clamped like the WFET quantum
    CHECK(kDefaultInflightNs == 0u);
    CHECK(parse_inflight_ns_str(nullptr) == 0u);
    CHECK(parse_inflight_ns_str("") == 0u);
    CHECK(parse_inflight_ns_str("0") == 0u);
    CHECK(parse_inflight_ns_str("-5") == 0u);
    CHECK(parse_inflight_ns_str("abc") == 0u);
    CHECK(parse_inflight_ns_str("50") == kMinWfetNs);
    CHECK(parse_inflight_ns_str("2000") == 2000u);
    CHECK(parse_inflight_ns_str("99999999") == kMaxWfetNs);
    // boundaries of the clamp
    CHECK(parse_inflight_ns_str("1") == kMinWfetNs);
    CHECK(parse_inflight_ns_str("99") == kMinWfetNs);
    CHECK(parse_inflight_ns_str("100") == 100u);
    CHECK(parse_inflight_ns_str("10000") == 10000u);
    CHECK(parse_inflight_ns_str("10001") == kMaxWfetNs);
    // whitespace around the number is accepted, anything else after it is not
    CHECK(parse_inflight_ns_str(" 2000") == 2000u);
    CHECK(parse_inflight_ns_str("2000 ") == 2000u);
    CHECK(parse_inflight_ns_str("\t2000\n") == 2000u);
    CHECK(parse_inflight_ns_str("   ") == 0u);
    CHECK(parse_inflight_ns_str("2000ns") == 0u);
    CHECK(parse_inflight_ns_str("2000 5") == 0u);
    CHECK(parse_inflight_ns_str("2e3") == 0u);
    CHECK(parse_inflight_ns_str("0x7d0") == 0u);
    CHECK(parse_inflight_ns_str("+2000") == 2000u);
    // a value that overflows the integer parse is malformed, so the feature stays off
    CHECK(parse_inflight_ns_str("99999999999999999999999999") == 0u);
    CHECK(parse_inflight_ns_str("-99999999999999999999999999") == 0u);

    // In-flight poll plan: off keeps the spin and leaves the counter alone
    {
        uint32_t idle = 0u;
        for (int i = 0; i < 100; ++i) {
            const InflightPlan p = plan_inflight_poll(idle, 0ull, 1000ull, 2000ull);
            CHECK(p.step == InflightStep::kSpin && p.nap_ticks == 0ull);
        }
        CHECK(idle == 0u);
        CHECK(!inflight_nap_due(1000u, 0ull));
        // off never times out here either: the loop's own deadline check stays in charge
        CHECK(plan_inflight_poll(idle, 0ull, 5000ull, 2000ull).step == InflightStep::kSpin);
    }
    // On: exactly kInflightSpinPolls spins first, then naps with the configured cap
    {
        uint32_t idle = 0u;
        const uint64_t q = 48ull, elapsed = 1000ull, budget = 1000000ull;
        for (uint32_t i = 0; i < kInflightSpinPolls; ++i) {
            CHECK(!inflight_nap_due(idle, q));
            CHECK(plan_inflight_poll(idle, q, elapsed, budget).step == InflightStep::kSpin);
        }
        CHECK(idle == kInflightSpinPolls);
        CHECK(inflight_nap_due(idle, q));
        for (int i = 0; i < 10; ++i) {
            const InflightPlan p = plan_inflight_poll(idle, q, elapsed, budget);
            CHECK(p.step == InflightStep::kNap && p.nap_ticks == q);
        }
        CHECK(idle == kInflightSpinPolls); // naps do not grow the counter
        // Progress (also a reaped send completion) sets the count to 0: the full burst of 32 spins comes
        // first again, not 31.
        idle = 0u;
        uint32_t spins = 0u;
        while (plan_inflight_poll(idle, q, elapsed, budget).step == InflightStep::kSpin) ++spins;
        CHECK(spins == kInflightSpinPolls);
    }
    // On: the budget is checked before every nap and caps the request
    {
        uint32_t idle = kInflightSpinPolls;
        const uint64_t q = 48ull, budget = 10000ull;
        InflightPlan p = plan_inflight_poll(idle, q, budget - 49ull, budget);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == q);
        p = plan_inflight_poll(idle, q, budget - 48ull, budget);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == 48ull);
        p = plan_inflight_poll(idle, q, budget - 47ull, budget);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == 47ull);
        p = plan_inflight_poll(idle, q, budget - 1ull, budget);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == 1ull);
        p = plan_inflight_poll(idle, q, budget, budget);
        CHECK(p.step == InflightStep::kTimeout && p.nap_ticks == 0ull);
        p = plan_inflight_poll(idle, q, budget + 12345ull, budget);
        CHECK(p.step == InflightStep::kTimeout && p.nap_ticks == 0ull);
        // No usable counter (timeout_ticks 0): never a timeout from the plan, the cap is the plain request
        p = plan_inflight_poll(idle, q, 0ull, 0ull);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == q);
        p = plan_inflight_poll(idle, q, 999999ull, 0ull);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == q);
        // During the spin burst a used-up budget is left to the loop's own check
        idle = 0u;
        CHECK(plan_inflight_poll(idle, q, budget + 1ull, budget).step == InflightStep::kSpin);
        // Elapsed time is `now - start` on an unsigned counter, so a counter that wraps between the
        // start of the operation and now still gives the right budget.
        idle = kInflightSpinPolls;
        const uint64_t start = std::numeric_limits<uint64_t>::max() - 100ull;
        uint64_t now = start + 150ull; // wrapped: now == 49
        CHECK(now < start);
        p = plan_inflight_poll(idle, q, now - start, 1000ull);
        CHECK(p.step == InflightStep::kNap && p.nap_ticks == q);
        now = start + 1000ull;
        CHECK(plan_inflight_poll(idle, q, now - start, 1000ull).step == InflightStep::kTimeout);
        // A 10 s budget at the widest nap: two budget checks are one nap apart, not 4096 of them
        const uint64_t frq = 1000000000ull, wide = ns_to_cntvct_ticks(kMaxWfetNs, frq);
        uint64_t t = 0ull, worst = 0ull; const uint64_t budget10 = 10ull * frq;
        for (;;) {
            p = plan_inflight_poll(idle, wide, t, budget10);
            if (p.step == InflightStep::kTimeout) break;
            CHECK(p.step == InflightStep::kNap && p.nap_ticks <= wide && t + p.nap_ticks <= budget10);
            if (p.nap_ticks > worst) worst = p.nap_ticks;
            t += p.nap_ticks;
        }
        CHECK(t == budget10);   // never past the budget
        CHECK(worst == wide);   // 10 us between checks at most
    }
    // Test override: 0 leaves the environment in charge
    CHECK(inflight_ticks_test_override().load() == 0ull);

    // Overflow-safe saturating tick math
    CHECK(ns_to_cntvct_ticks(0ull, 1000000000ull) == 0ull);
    CHECK(ns_to_cntvct_ticks(2000ull, 0ull) == 0ull);
    CHECK(ns_to_cntvct_ticks(2000ull, 1000000000ull) == 2000ull);
    CHECK(ns_to_cntvct_ticks(2000ull, 24000000ull) == 48ull);
    CHECK(ns_to_cntvct_ticks(1ull, 24000000ull) == 1ull); // floor >= 1 when ns > 0 && frq > 0
    CHECK(ns_to_cntvct_ticks(100000000000ull, 500000000ull) == 50000000000ull);
    CHECK(ns_to_cntvct_ticks(100000000000ull, 1000000000ull) == 100000000000ull);
    CHECK(ns_to_cntvct_ticks(std::numeric_limits<uint64_t>::max(), 2000000000ull) ==
          std::numeric_limits<uint64_t>::max());

    // Default-OFF invariant (when env vars are unset)
    if (!std::getenv("DS41_HOST_WFET") && !std::getenv("DS41_ARM64_WFET_WAIT")) {
        CHECK(!enabled(kBitProxy));
        CHECK(!enabled(kBitCtrl));
        CHECK(!enabled(kBitEngram));
        CHECK(wfet_ticks() == 0ull);
        CHECK(inflight_ticks() == 0ull);
    }

    // Null-pointer and direct wait safety (works on both FEAT_WFxT and fallback hosts)
    park_eq_u64(nullptr, 0ull, 1000u);
    park_eq_u32(nullptr, 0u, 1000u);
    park_eq_u64_ticks(nullptr, 0ull, 1000ull);
    park_eq_u32_ticks(nullptr, 0u, 1000ull);
    nap_ns(0u);
    nap_ns(500u);
    nap_until_ticks(read_cntvct() + 100ull);

    uint64_t v64 = 42ull;
    park_eq_u64(&v64, 99ull, 1000u); // mismatch fast-exit
    park_eq_u64(&v64, 42ull, 500u);  // timeout or fallback exit

    uint32_t v32 = 7u;
    park_eq_u32(&v32, 8u, 1000u);
    park_eq_u32(&v32, 7u, 500u);

    // Watchdog-protected multithreaded atomic wake check (u64 + i32)
    std::atomic<uint64_t> a64{0ull};
    std::atomic<int32_t> a32{-1};
    std::atomic<bool> ready{false};
    std::thread producer([&]() {
        while (!ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        a64.store(1ull, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        a32.store(0, std::memory_order_release);
    });
    ready.store(true, std::memory_order_release);
    const auto wd = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (a64.load(std::memory_order_acquire) == 0ull) {
        CHECK(std::chrono::steady_clock::now() < wd);
        if (std::chrono::steady_clock::now() >= wd) break;
        park_eq_atomic_u64(&a64, 0ull, 1000u);
    }
    while (a32.load(std::memory_order_acquire) < 0) {
        CHECK(std::chrono::steady_clock::now() < wd);
        if (std::chrono::steady_clock::now() >= wd) break;
        park_eq_atomic_i32(&a32, -1, 1000u);
    }
    producer.join();
    CHECK(a64.load(std::memory_order_acquire) == 1ull);
    CHECK(a32.load(std::memory_order_acquire) == 0);
}

void test_arm64_dsb_sy_and_doorbell_stores() {
    // Verify ds41::arm64_dsb_sy() and hardened CPU->GPU release helpers compile and execute cleanly.
    ds41::arm64_dsb_sy();

    uint64_t seq64 = 0ull;
    ds41::comm::ring_host_store_release(&seq64, 17ull);
    CHECK(ds41::comm::ring_host_load_acquire(&seq64) == 17ull);

    uint32_t word32 = 0u;
    ds41::comm::ring_host_store_release_u32(&word32, 3u);
    CHECK(ds41::comm::ring_host_load_acquire_u32(&word32) == 3u);
    CHECK(ds41::comm::ring_host_or_release_u32(&word32, 4u) == 3u);
    CHECK(ds41::comm::ring_host_load_acquire_u32(&word32) == 7u);

    uint32_t fault32 = 0u;
    CHECK(ds41::comm::ring_host_latch_fault_release_u32(&fault32, 2u) == 0u);
    CHECK(ds41::comm::ring_host_latch_fault_release_u32(&fault32, 5u) == 2u);
    CHECK(ds41::comm::ring_host_load_acquire_u32(&fault32) == 2u);

    ds41::tp2::Tp2DoorbellAbi db{};
    db.store_w13_done_seq_release(9ull);
    db.store_done_seq_release(9ull);
    db.store_fault_release(1u);
    CHECK(db.load_w13_done_seq_acquire() == 9ull);
    CHECK(db.load_done_seq_acquire() == 9ull);
    CHECK(db.load_fault_acquire() == 1u);

    uint32_t tp2_ring_fault = 0u;
    ds41::tp2::latch_ring_fault(&tp2_ring_fault);
    CHECK(__atomic_load_n(&tp2_ring_fault, __ATOMIC_ACQUIRE) == ds41::tp2::kTp2RingStatusTransportFailed);
}

} // namespace

int main() {
    test_legacy_tie_to_even_repro();
    test_ds41_52bit_gumbel_endpoints();
    test_ds41_full_vocab_gumbel_sweep();
    test_arm64_wfet_parsers_and_math();
    test_arm64_dsb_sy_and_doorbell_stores();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_wfet_gumbel_host: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("test_wfet_gumbel_host: PASS (Gumbel 52-bit open-interval + ARM64 WFET unit tests)\n");
    return 0;
}
