// ============================================================================
// tests/test_p24a_w2_prefill_host.cpp — Pass 24A Blackwell sm_121a Prefill W2
//   Host unit tests under `-Wall -Wextra -Werror`:
//   1. Env defaults & overrides (`DS41_W2_P24A*`)
//   2. Direct-MR Persisting L2 Window Planner (`plan_p24a_l2_pin`, `prearm_p24a_l2_pin_bytes`)
//   3. 0-ULP Fused `shared_w2` Eligibility Guard (`can_use_w2_p24a_fused_shared`)
//   4. 1-Band-Ahead Early Direct-MR TX Reservation Schedule (`seq_offset=2`, 3-slot ring)
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_gpu_direct_ring.hpp"

namespace {

int g_fails = 0;

#define EXPECT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_fails;                                                         \
        }                                                                      \
    } while (0)

struct EnvGuard {
    std::string name;
    bool had_old = false;
    std::string old_val;

    explicit EnvGuard(const char* n) : name(n) {
        const char* cur = std::getenv(n);
        if (cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
    }
    ~EnvGuard() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    void set(const char* v) { setenv(name.c_str(), v, 1); }
    void unset() { unsetenv(name.c_str()); }
};

void test_env_controls() {
    using namespace ds41::prefill_p24a;
    EnvGuard g_en("DS41_W2_P24A");
    EnvGuard g_l2("DS41_W2_P24A_L2PIN_MB");
    EnvGuard g_sh("DS41_W2_P24A_FUSED_SHARED");
    EnvGuard g_er("DS41_W2_P24A_EARLY_RESERVE");

    g_en.unset(); g_l2.unset(); g_sh.unset(); g_er.unset();
    EXPECT_TRUE(env_w2_p24a_enabled(), "DS41_W2_P24A default ON");
    EXPECT_TRUE(env_w2_p24a_l2pin_mb() == kDefaultP24aL2PinMb, "DS41_W2_P24A_L2PIN_MB default 13");
    EXPECT_TRUE(env_w2_p24a_fused_shared(), "DS41_W2_P24A_FUSED_SHARED default ON");
    EXPECT_TRUE(!env_w2_p24a_early_reserve(), "DS41_W2_P24A_EARLY_RESERVE default OFF");

    g_en.set("0");
    EXPECT_TRUE(!env_w2_p24a_enabled(), "DS41_W2_P24A=0 disables");
    g_en.set("1");
    EXPECT_TRUE(env_w2_p24a_enabled(), "DS41_W2_P24A=1 enables");

    g_l2.set("0");
    EXPECT_TRUE(env_w2_p24a_l2pin_mb() == 0, "DS41_W2_P24A_L2PIN_MB=0 disables");
    g_l2.set("-5");
    EXPECT_TRUE(env_w2_p24a_l2pin_mb() == 0, "negative L2PIN_MB clamps to 0");
    g_l2.set("11");
    EXPECT_TRUE(env_w2_p24a_l2pin_mb() == 11, "L2PIN_MB=11 preserved");
    g_l2.set("24");
    EXPECT_TRUE(env_w2_p24a_l2pin_mb() == kMaxP24aL2PinMb, "L2PIN_MB>18 clamps to hw max 18");

    g_sh.set("0");
    EXPECT_TRUE(!env_w2_p24a_fused_shared(), "DS41_W2_P24A_FUSED_SHARED=0 disables");
    g_er.set("1");
    EXPECT_TRUE(env_w2_p24a_early_reserve(), "DS41_W2_P24A_EARLY_RESERVE=1 enables");
    g_er.set("0");
    EXPECT_TRUE(!env_w2_p24a_early_reserve(), "DS41_W2_P24A_EARLY_RESERVE=0 disables");
}

void test_l2_pin_planner() {
    using namespace ds41::prefill_p24a;
    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kHwMaxPin = 18u * kMiB;
    constexpr size_t kHwMaxWin = 128u * kMiB;

    // Mode 4 Split Half B (Mb=7040, 512 cols FP32 = 13.75 MiB) -> 13 MiB cap leaves >=11 MiB L2!
    const size_t mb_acc = static_cast<size_t>(7040) * 512u * sizeof(float);
    const auto pb = plan_p24a_l2_pin(mb_acc, kHwMaxPin, kHwMaxWin, kDefaultP24aL2PinMb);
    EXPECT_TRUE(pb.active, "Mb=7040 plan active");
    EXPECT_TRUE(pb.pin_bytes == 13u * kMiB, "Mb=7040 pin clamped to 13 MiB");
    EXPECT_TRUE(pb.win_bytes == mb_acc, "Mb=7040 window equals acc_bytes");
    EXPECT_TRUE(std::fabs(pb.hit_ratio - (13.0f / 13.75f)) < 1e-5f, "Mb=7040 hit_ratio = 13/13.75");

    // Mode 4 Split Half A (Ma=9344, 512 cols FP32 = 18.25 MiB) -> 13 MiB cap avoids >=17 MiB cliff!
    const size_t ma_acc = static_cast<size_t>(9344) * 512u * sizeof(float);
    const auto pa = plan_p24a_l2_pin(ma_acc, kHwMaxPin, kHwMaxWin, kDefaultP24aL2PinMb);
    EXPECT_TRUE(pa.active, "Ma=9344 plan active");
    EXPECT_TRUE(pa.pin_bytes == 13u * kMiB, "Ma=9344 pin clamped to 13 MiB");
    EXPECT_TRUE(pa.win_bytes == ma_acc, "Ma=9344 window equals acc_bytes");
    EXPECT_TRUE(std::fabs(pa.hit_ratio - (13.0f / 18.25f)) < 1e-5f, "Ma=9344 hit_ratio = 13/18.25");

    // Small prefill (M=2048, 512 cols FP32 = 4 MiB < 13 MiB) -> full 1.0 hitRatio
    const size_t sm_acc = static_cast<size_t>(2048) * 512u * sizeof(float);
    const auto ps = plan_p24a_l2_pin(sm_acc, kHwMaxPin, kHwMaxWin, kDefaultP24aL2PinMb);
    EXPECT_TRUE(ps.active && ps.pin_bytes == sm_acc && ps.win_bytes == sm_acc && ps.hit_ratio == 1.0f,
                "Small prefill 4 MiB gets full hitRatio=1.0");

    // Smaller max_win clamps both win and pin
    const auto pw = plan_p24a_l2_pin(ma_acc, kHwMaxPin, 8u * kMiB, kDefaultP24aL2PinMb);
    EXPECT_TRUE(pw.active && pw.win_bytes == 8u * kMiB && pw.pin_bytes == 8u * kMiB && pw.hit_ratio == 1.0f,
                "Small max_win clamps pin & win");

    // Disabled / zero cases
    EXPECT_TRUE(!plan_p24a_l2_pin(ma_acc, kHwMaxPin, kHwMaxWin, 0).active, "cap_mb=0 disables plan");
    EXPECT_TRUE(!plan_p24a_l2_pin(0u, kHwMaxPin, kHwMaxWin, 13).active, "acc_bytes=0 disables plan");
    EXPECT_TRUE(!plan_p24a_l2_pin(ma_acc, 0u, kHwMaxWin, 13).active, "hw_max=0 disables plan");
    EXPECT_TRUE(!plan_p24a_l2_pin(ma_acc, kHwMaxPin, 0u, 13).active, "max_win=0 disables plan");

    // Pre-arm once per prefill, NEVER for decode M <= 128!
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(1, kHwMaxPin, kHwMaxWin, true, 13) == 0u, "decode M=1 -> 0 prearm");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(128, kHwMaxPin, kHwMaxWin, true, 13) == 0u, "decode M=128 -> 0 prearm");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(129, kHwMaxPin, kHwMaxWin, true, 13) == 13u * kMiB, "prefill M=129 -> 13 MiB");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(16384, kHwMaxPin, kHwMaxWin, true, 13) == 13u * kMiB, "prefill M=16384 -> 13 MiB");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(16384, 10u * kMiB, kHwMaxWin, true, 13) == 10u * kMiB, "clamps to hw max");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(16384, kHwMaxPin, kHwMaxWin, false, 13) == 0u, "disabled -> 0 prearm");
    EXPECT_TRUE(prearm_p24a_l2_pin_bytes(16384, kHwMaxPin, kHwMaxWin, true, 0) == 0u, "cap=0 -> 0 prearm");
}

void test_fused_shared_guard() {
    using namespace ds41::prefill_p24a;
    const uintptr_t a16 = 0x10000u;
    const uintptr_t s2  = 0x20002u;

    // Valid Mode 4 Split Half B (Mb=7040, TP4 sharded I_sh=576)
    EXPECT_TRUE(can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0,
        7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "Valid Half B fused shared");

    // Odd M still valid!
    EXPECT_TRUE(can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0,
        6869, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "Valid odd-M fused shared");

    // Negative cases
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        false, true, true, true, false, 0, 7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "p24a_enabled=false rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, false, true, true, false, 0, 7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "fused_shared_enabled=false rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, false, true, false, 0, 7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "run_shared=false rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, false, false, 0, 7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "sh_inline=false (hoisted A) rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, true, 0, 7040, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "has_ext_shared_out=true rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 9344, 16384, 5120, 576, 5120, 576, a16, s2, a16, s2),
        "sh_ext_limit_tok>0 (Mode 4 Unified hybrid) rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 2304, 5120, 2304, a16, s2, a16, s2),
        "replicated shared I_sh=2304 rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 576, 5120, 2304, a16, s2, a16, s2),
        "mismatched sh_w2_cols rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 576, 2560, 576, a16, s2, a16, s2),
        "mismatched sh_w2_rows rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 576, 5120, 576, a16 + 8u, s2, a16, s2),
        "unaligned sh_act_fp8 rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 576, 5120, 576, a16, s2 + 1u, a16, s2),
        "odd sh_act_sc rejects");
    EXPECT_TRUE(!can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 7040, 5120, 576, 5120, 576, 0u, s2, a16, s2),
        "null ptr rejects");

    // Width 768 (world_size 3): the shared expert must have the width of the instance that runs it.
    auto fused = [&](int i_sh, int cols, int i_rank) {
        return can_use_w2_p24a_fused_shared(true, true, true, true, false, 0, 7040, 5120, i_sh, 5120, cols, a16, s2, a16, s2, i_rank);
    };
    EXPECT_TRUE(fused(768, 768, 768), "768 fused shared");
    EXPECT_TRUE(!fused(576, 576, 768) && !fused(768, 768, 576) && !fused(768, 576, 768), "mixed widths reject");
    EXPECT_TRUE(!fused(2304, 2304, 2304) && !fused(512, 512, 512), "widths without a P24A instance reject");
}

// Every prefill W2 kernel but P24A is built for 576, so 768 must not reach one of them.
void test_width_dispatch() {
    using namespace ds41::prefill_p24a;
    EXPECT_TRUE(prefill_w2_width_ok(768, true) && !prefill_w2_width_ok(768, false), "768 runs P24A only");
    EXPECT_TRUE(prefill_w2_width_ok(576, true) && prefill_w2_width_ok(576, false), "576 is unchanged");
    for (int width : {576, 768})
        for (int bits = 0; bits < 8; ++bits) {
            int calls = 0, seen = -1, seen_width = 0;
            dispatch_p24a_band(bits & 1, bits & 2, bits & 4, width, [&](auto d, auto f, auto fresh, auto w) {
                ++calls;
                seen = int(d()) | int(f()) << 1 | int(fresh()) << 2;
                seen_width = w();
            });
            EXPECT_TRUE(calls == 1 && seen == bits && seen_width == width, "one launch with the chosen arguments");
        }
}

void test_early_reserve_schedule() {
    using namespace ds41::prefill_p24a;
    static_assert(kP24aRingSlots == ds41::comm::kGpuDirectRingSlots, "Ring slot constant match");

    EXPECT_TRUE(!can_use_p24a_early_reserve(true, true, true, 1), "num_bands=1 disables early reserve");
    EXPECT_TRUE(!can_use_p24a_early_reserve(true, true, false, 10), "missing ahead hook disables");
    EXPECT_TRUE(!can_use_p24a_early_reserve(false, true, true, 10), "p24a=false disables");
    EXPECT_TRUE(!can_use_p24a_early_reserve(true, false, true, 10), "early_reserve=false disables");
    EXPECT_TRUE(can_use_p24a_early_reserve(true, true, true, 2), "num_bands=2 enables");
    EXPECT_TRUE(can_use_p24a_early_reserve(true, true, true, 10), "num_bands=10 enables");

    EXPECT_TRUE(!verify_p24a_early_reserve_schedule(1, 0ull, 0ull), "verify rejects num_bands=1");
    EXPECT_TRUE(!verify_p24a_early_reserve_schedule(10, 5ull, 4ull), "verify rejects gpu_seq_start < initial_seq");

    const int bands_list[] = {2, 3, 4, 5, 8, 10, 20};
    const uint64_t init_list[] = {0ull, 1ull, 7ull, 1024ull};
    const uint64_t off_list[]  = {0ull, 1ull, 2ull, 3ull, 17ull, 999ull};
    for (int nb : bands_list) {
        for (uint64_t init_seq : init_list) {
            for (uint64_t off : off_list) {
                EXPECT_TRUE(verify_p24a_early_reserve_schedule(nb, init_seq, init_seq + off),
                            "verify_p24a_early_reserve_schedule failed");
            }
        }
    }

    // End-to-end 20-layer Split A+B (400 bands) simulation against ds41::comm::ring_slot_index
    const uint64_t init_seq = 13ull;
    uint64_t gpu_seq = init_seq;
    for (int half = 0; half < 40; ++half) {
        const int nb = (half % 3 == 0) ? 5 : 10;
        EXPECT_TRUE(verify_p24a_early_reserve_schedule(nb, init_seq, gpu_seq),
                    "20-layer A+B consecutive schedule invariant");
        // Verify ring_slot_index matches formula for every band in this half
        for (int bd = 0; bd < nb; ++bd) {
            const uint64_t next_seq = gpu_seq + 1ull;
            const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, init_seq);
            const uint32_t exp_sidx = static_cast<uint32_t>(((next_seq - init_seq) - 1ull) % 3ull);
            EXPECT_TRUE(sidx == exp_sidx, "ring_slot_index bijection");
            ++gpu_seq;
        }
    }
    EXPECT_TRUE(gpu_seq > init_seq + 300ull, "simulated all 40 halves");
}

void test_one_fence_switch() {
    EnvGuard g("DS41_W2_ONE_FENCE");
    g.unset();
    EXPECT_TRUE(ds41::prefill_p24a::env_w2_one_fence(), "on by default");
    g.set("1");
    EXPECT_TRUE(ds41::prefill_p24a::env_w2_one_fence(), "on with 1");
    g.set("0");
    EXPECT_TRUE(!ds41::prefill_p24a::env_w2_one_fence(), "off with 0");
}

} // namespace

int main() {
    test_env_controls();
    test_one_fence_switch();
    test_l2_pin_planner();
    test_fused_shared_guard();
    test_width_dispatch();
    test_early_reserve_schedule();
    if (g_fails == 0) {
        std::printf("PASS: test_p24a_w2_prefill_host (all checks passed, 0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: test_p24a_w2_prefill_host (%d failures)\n", g_fails);
    return 1;
}
