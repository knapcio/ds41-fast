#pragma once

// ============================================================================
// include/ds41_arm64_wfet.hpp — Opt-in ARM64 FEAT_WFxT (WFET) Host Waits
//
// Replaces tight CPU `yield` spin-waits in host polling loops with hardware
// clock-gated ARMv8.7 `WFET` waits (Wait For Event with Timeout) on aarch64
// Linux hosts that advertise `HWCAP2_WFXT` (such as NVIDIA GB10 ARM64 cores).
//
// Design invariants:
//   - Strictly opt-in (`DS41_HOST_WFET=1`, default OFF = 0).
//   - Bounded wait interval (`DS41_HOST_WFET_NS`, default 2000 ns, clamped to
//     [100, 10000] ns = <= 10 us) with precomputed CNTVCT_EL0 tick counts so
//     wait loops execute zero division instructions.
//   - Pure-spin hot-burst grace window (`DS41_HOST_WFET_SPIN_NS`, default
//     500000 ns = 500 us) before parking proxy/RSAG/ctrl/engram loops so
//     active-decode bursts stay in pure spin and WFET saves idle power.
//   - In-flight ring operations (`DS41_HOST_WFET_INFLIGHT_NS`, default 0 =
//     off, clamped to [100, 10000] ns; needs `kBitProxy`): while the ring
//     proxy waits inside an operation for the GPU, a peer or a send
//     completion, it asks for a WFET wait of at most that long per poll after
//     a short burst of empty polls, instead of yielding flat out until the
//     operation ends. WFET is an architectural hint: the value is a requested
//     cap, the core may return earlier or a little later.
//   - Conservative default opt-in mask (`DS41_HOST_WFET_MASK`, default 1 =
//     `kBitProxy` only); set `DS41_HOST_WFET_MASK=7` to include ctrl/engram.
//   - Monitored waits arm the core's exclusive monitor with `LDAXR` after
//     `SEVL; WFE` (clearing any stale event register) and always exit via
//     `CLREX`, waking via NVLink-C2C / coherent cache-line invalidation when
//     the GPU, NIC, or peer CPU updates the watched word, or at the deadline.
//   - Compile-time `__aarch64__` + `__linux__` guard and runtime
//     `getauxval(AT_HWCAP2) & HWCAP2_WFXT` + `cntfrq_el0 > 0` check:
//     non-ARM64 and non-WFxT hosts compile cleanly and fall back to pause.
//   - Timing only: never alters values, ordering, or protocol semantics.
// ============================================================================

#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace ds41 {

// Defensive full-system barrier paired with mapped-host CPU->GPU release stores
// on ARM64 Grace/GB10. It does not by itself order payload stores before a flag
// (use an explicit outer-shareable DMA fence before the release store for that)
// or force cache writes out; it hardens sequence/fault visibility boundaries on
// host passes and compiles to a no-op in device code and on non-aarch64 hosts.
inline void arm64_dsb_sy() noexcept {
#if defined(__aarch64__) && !defined(__CUDA_ARCH__)
    asm volatile("dsb sy" ::: "memory");
#endif
}

} // namespace ds41

namespace ds41::arm64_wfet {

inline constexpr uint32_t kBitProxy    = 1u << 0; // GpuDirectRingProxy & RsagPool
inline constexpr uint32_t kBitCtrl     = 1u << 1; // ClusterMesh worker ctrl_spin wait
inline constexpr uint32_t kBitEngram   = 1u << 2; // ExternalEngramStore draft-prefetch waits
inline constexpr uint32_t kMaskAll     = kBitProxy | kBitCtrl | kBitEngram;
inline constexpr uint32_t kDefaultMask = kBitProxy; // Conservative opt-in default (proxy only)

inline constexpr uint32_t kDefaultWfetNs = 2000u;    // 2 us default per WFET park/nap
inline constexpr uint32_t kMinWfetNs     = 100u;     // 100 ns floor
inline constexpr uint32_t kMaxWfetNs     = 10000u;   // 10 us cap (crisp shutdown/cancel/reap)

inline constexpr uint32_t kDefaultInflightNs    = 0u;  // in-flight naps off unless asked for
inline constexpr uint32_t kInflightSpinPolls    = 32u; // empty polls of an in-flight op before the first nap

inline constexpr uint32_t kDefaultSpinNs = 500000u;  // 500 us pure-spin burst grace
inline constexpr uint32_t kMaxSpinNs     = 1000000u; // 1 ms cap

inline constexpr unsigned long kHwcap2WfxtBit = 1UL << 31; // Linux HWCAP2_WFXT

inline bool parse_enable_str(const char* v) noexcept {
    if (!v || !*v) return false;
    while (*v && std::isspace(static_cast<unsigned char>(*v))) ++v;
    if (!*v) return false;
    const char* endp = v + std::strlen(v);
    while (endp > v && std::isspace(static_cast<unsigned char>(endp[-1]))) --endp;
    const size_t len = static_cast<size_t>(endp - v);
    auto ieq = [v, len](const char* lit) noexcept -> bool {
        const size_t llen = std::strlen(lit);
        if (len != llen) return false;
        for (size_t i = 0; i < len; ++i) {
            if (std::tolower(static_cast<unsigned char>(v[i])) !=
                static_cast<unsigned char>(lit[i])) {
                return false;
            }
        }
        return true;
    };
    if (ieq("0") || ieq("false") || ieq("no") || ieq("off")) return false;
    if (ieq("1") || ieq("true") || ieq("yes") || ieq("on")) return true;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 0);
    if (errno == 0 && end == endp) return parsed > 0;
    return false;
}

inline uint32_t parse_mask_str(const char* v, uint32_t dflt = kDefaultMask) noexcept {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 0);
    if (errno != 0 || end == v) return dflt;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0' || parsed < 0) return dflt;
    return static_cast<uint32_t>(parsed) & kMaskAll;
}

inline uint32_t parse_clamped_u32_str(
    const char* v, uint32_t lo, uint32_t hi, uint32_t dflt
) noexcept {
    if (!v || !*v) return dflt;
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(v, &end, 10);
    if (errno != 0 || end == v) return dflt;
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0' || parsed < 0) return dflt;
    if (parsed < static_cast<long long>(lo)) return lo;
    if (parsed > static_cast<long long>(hi)) return hi;
    return static_cast<uint32_t>(parsed);
}

inline uint32_t parse_wfet_ns_str(const char* v) noexcept {
    return parse_clamped_u32_str(v, kMinWfetNs, kMaxWfetNs, kDefaultWfetNs);
}

inline uint32_t parse_spin_ns_str(const char* v) noexcept {
    return parse_clamped_u32_str(v, 0u, kMaxSpinNs, kDefaultSpinNs);
}

// 0, empty, negative or malformed = off; anything else is clamped like DS41_HOST_WFET_NS.
inline uint32_t parse_inflight_ns_str(const char* v) noexcept {
    const uint32_t ns = parse_clamped_u32_str(v, 0u, kMaxWfetNs, kDefaultInflightNs);
    return (ns != 0u && ns < kMinWfetNs) ? kMinWfetNs : ns;
}

inline const char* first_nonempty_env(const char* primary, const char* fallback) noexcept {
    const char* v = std::getenv(primary);
    if (v && *v) return v;
    if (!fallback) return nullptr;
    v = std::getenv(fallback);
    return (v && *v) ? v : nullptr;
}

// Overflow-safe saturating conversion of nanoseconds to CNTVCT_EL0 ticks
// (returns >= 1 when ns > 0 and frq_hz > 0; saturates to UINT64_MAX on overflow).
inline uint64_t ns_to_cntvct_ticks(uint64_t ns, uint64_t frq_hz) noexcept {
    if (ns == 0ull || frq_hz == 0ull) return 0ull;
    constexpr uint64_t kNsPerSec = 1000000000ull;
    constexpr uint64_t kU64Max   = std::numeric_limits<uint64_t>::max();
#if defined(__SIZEOF_INT128__)
    const __uint128_t prod = static_cast<__uint128_t>(ns) * static_cast<__uint128_t>(frq_hz);
    const __uint128_t quot = prod / static_cast<__uint128_t>(kNsPerSec);
    if (quot >= static_cast<__uint128_t>(kU64Max)) return kU64Max;
    const uint64_t ticks = static_cast<uint64_t>(quot);
#else
    const uint64_t nq = ns / kNsPerSec;
    const uint64_t nr = ns % kNsPerSec;
    const uint64_t fq = frq_hz / kNsPerSec;
    const uint64_t fr = frq_hz % kNsPerSec;
    auto add_sat = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > kU64Max - b) ? kU64Max : (a + b);
    };
    auto mul_sat = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        if (a == 0ull || b == 0ull) return 0ull;
        return (a > kU64Max / b) ? kU64Max : (a * b);
    };
    uint64_t ticks = mul_sat(nq, frq_hz);
    ticks = add_sat(ticks, mul_sat(nr, fq));
    ticks = add_sat(ticks, (nr * fr) / kNsPerSec);
#endif
    return (ticks == 0ull) ? 1ull : ticks;
}

inline void pause_fallback() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline uint64_t read_cntvct() noexcept {
#if defined(__aarch64__)
    uint64_t v = 0ull;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    return 0ull;
#endif
}

inline uint64_t read_cntfrq() noexcept {
#if defined(__aarch64__)
    uint64_t v = 0ull;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 0ull;
#endif
}

inline uint64_t cached_cntfrq() noexcept {
    static const uint64_t f = read_cntfrq();
    return f;
}

inline uint64_t ns_to_ticks(uint64_t ns) noexcept {
    return ns_to_cntvct_ticks(ns, cached_cntfrq());
}

inline bool hwcap_wfxt() noexcept {
    static const bool supported = []() -> bool {
#if defined(__aarch64__) && defined(__linux__)
        const unsigned long hc2 = ::getauxval(AT_HWCAP2);
        return ((hc2 & kHwcap2WfxtBit) != 0UL) && (cached_cntfrq() > 0ull);
#else
        return false;
#endif
    }();
    return supported;
}

struct RuntimeConfig {
    uint32_t active_mask = 0u;
    uint32_t wfet_ns     = kDefaultWfetNs;
    uint32_t spin_ns     = kDefaultSpinNs;
    uint64_t wfet_ticks  = 0ull;
    uint64_t spin_ticks  = 0ull;
    uint32_t inflight_ns    = kDefaultInflightNs;
    uint64_t inflight_ticks = 0ull; // 0 = in-flight ring waits keep spinning
};

inline const RuntimeConfig& config() noexcept {
    static const RuntimeConfig cfg = []() -> RuntimeConfig {
        RuntimeConfig c{};
        const char* en = first_nonempty_env("DS41_HOST_WFET", "DS41_ARM64_WFET_WAIT");
        if (!parse_enable_str(en)) return c;

        const uint32_t req_mask = parse_mask_str(
            first_nonempty_env("DS41_HOST_WFET_MASK", "DS41_ARM64_WFET_MASK"), kDefaultMask);
        c.wfet_ns = parse_wfet_ns_str(
            first_nonempty_env("DS41_HOST_WFET_NS", "DS41_ARM64_WFET_NS"));
        c.spin_ns = parse_spin_ns_str(
            first_nonempty_env("DS41_HOST_WFET_SPIN_NS", "DS41_ARM64_WFET_SPIN_NS"));
        if (req_mask == 0u) return c;

        if (!hwcap_wfxt()) {
            std::fprintf(stderr,
                "[ds41_wfet] DS41_HOST_WFET requested, but FEAT_WFxT is unavailable on this host; keeping stock spin\n");
            return c;
        }
        c.wfet_ticks = ns_to_ticks(c.wfet_ns);
        c.spin_ticks = ns_to_ticks(c.spin_ns);
        if (c.wfet_ticks == 0ull) return c;

        c.active_mask = req_mask;
        if ((c.active_mask & kBitProxy) != 0u) {
            c.inflight_ns    = parse_inflight_ns_str(std::getenv("DS41_HOST_WFET_INFLIGHT_NS"));
            c.inflight_ticks = ns_to_ticks(c.inflight_ns);
        }
        std::fprintf(stderr,
            "[ds41_wfet] ARM64 FEAT_WFxT enabled (mask=0x%x:%s%s%s wfet_ns=%u spin_ns=%u inflight_ns=%u cntfrq=%llu Hz)\n",
            c.active_mask,
            (c.active_mask & kBitProxy)  ? " proxy"  : "",
            (c.active_mask & kBitCtrl)   ? " ctrl"   : "",
            (c.active_mask & kBitEngram) ? " engram" : "",
            c.wfet_ns,
            c.spin_ns,
            c.inflight_ns,
            static_cast<unsigned long long>(cached_cntfrq()));
        return c;
    }();
    return cfg;
}

inline bool enabled(uint32_t bit) noexcept {
    return (config().active_mask & bit) != 0u;
}

inline uint32_t wfet_ns() noexcept {
    return config().wfet_ns;
}

inline uint32_t spin_ns() noexcept {
    return config().spin_ns;
}

inline uint64_t wfet_ticks() noexcept {
    return config().wfet_ticks;
}

inline uint64_t spin_ticks() noexcept {
    return config().spin_ticks;
}

// Host tests only: a non-zero value replaces the configured in-flight wait, so the in-flight path can be driven
// on any CPU (without FEAT_WFxT the wait itself is the pause fallback). 0 = use the environment.
inline std::atomic<uint64_t>& inflight_ticks_test_override() noexcept {
    static std::atomic<uint64_t> v{0ull};
    return v;
}

inline uint64_t inflight_ticks() noexcept {
    const uint64_t forced = inflight_ticks_test_override().load(std::memory_order_relaxed);
    return forced != 0ull ? forced : config().inflight_ticks;
}

// What one poll without progress of an in-flight ring operation does next.
enum class InflightStep : uint8_t { kSpin = 0u, kNap = 1u, kTimeout = 2u };

struct InflightPlan {
    InflightStep step      = InflightStep::kSpin;
    uint64_t     nap_ticks = 0ull; // kNap only: requested cap, never longer than the budget that is left
};

// Pure decision, no clock read and no wait, so that host tests can drive it.
//   - `idle_polls` counts the polls without progress since the last progress. The caller sets it to 0 on any
//     progress, and a reaped send completion counts as progress.
//   - `inflight_ticks` 0 (the default): always kSpin, `idle_polls` untouched.
//   - The budget is given as elapsed ticks since the operation started (`now - start`, which is
//     wrap-safe on an unsigned counter) against the operation timeout in ticks, both from ONE
//     snapshot of the timeout.
//   - The first kInflightSpinPolls polls spin. After that: kTimeout once `elapsed_ticks` has reached
//     `timeout_ticks` (looked at before every nap), else kNap with a requested cap of
//     min(inflight_ticks, timeout_ticks - elapsed_ticks).
//   - `timeout_ticks` 0 means there is no usable counter (a host without CNTVCT_EL0, reachable only
//     through the host-test override): no tick budget is applied, the plan never reports kTimeout and
//     the loop's steady-clock check alone ends the operation.
inline InflightPlan plan_inflight_poll(
    uint32_t& idle_polls, uint64_t inflight_ticks, uint64_t elapsed_ticks, uint64_t timeout_ticks
) noexcept {
    InflightPlan p{};
    if (inflight_ticks == 0ull) return p;
    if (idle_polls < kInflightSpinPolls) {
        ++idle_polls;
        return p;
    }
    if (timeout_ticks == 0ull) {
        p.step      = InflightStep::kNap;
        p.nap_ticks = inflight_ticks;
        return p;
    }
    if (elapsed_ticks >= timeout_ticks) {
        p.step = InflightStep::kTimeout;
        return p;
    }
    const uint64_t left = timeout_ticks - elapsed_ticks;
    p.step      = InflightStep::kNap;
    p.nap_ticks = (left < inflight_ticks) ? left : inflight_ticks;
    return p;
}

// True when the next poll without progress would nap: the caller polls the send CQ first.
inline bool inflight_nap_due(uint32_t idle_polls, uint64_t inflight_ticks) noexcept {
    return inflight_ticks != 0ull && idle_polls >= kInflightSpinPolls;
}

namespace detail {

inline void park_eq_u64_raw_ticks(const void* addr, uint64_t expected_unchanged, uint64_t ticks) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    if (!addr || ticks == 0ull || !hwcap_wfxt()) {
        pause_fallback();
        return;
    }
    const uint64_t dl = read_cntvct() + ticks;
    uint64_t tmp = 0ull;
    __asm__ __volatile__(
        "mov x9, %[dl]\n\t"
        "sevl\n\t"
        "wfe\n\t"
        "ldaxr %[tmp], [%[addr]]\n\t"
        "cmp %[tmp], %[exp]\n\t"
        "b.ne 1f\n\t"
        ".inst 0xd5031009\n\t" // wfet x9
        "1:\n\t"
        "clrex\n\t"
        : [tmp] "=&r"(tmp)
        : [addr] "r"(addr), [exp] "r"(expected_unchanged), [dl] "r"(dl)
        : "x9", "cc", "memory");
    (void)tmp;
#else
    (void)addr;
    (void)expected_unchanged;
    (void)ticks;
    pause_fallback();
#endif
}

inline void park_eq_u32_raw_ticks(const void* addr, uint32_t expected_unchanged, uint64_t ticks) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    if (!addr || ticks == 0ull || !hwcap_wfxt()) {
        pause_fallback();
        return;
    }
    const uint64_t dl = read_cntvct() + ticks;
    uint32_t tmp = 0u;
    __asm__ __volatile__(
        "mov x9, %[dl]\n\t"
        "sevl\n\t"
        "wfe\n\t"
        "ldaxr %w[tmp], [%[addr]]\n\t"
        "cmp %w[tmp], %w[exp]\n\t"
        "b.ne 1f\n\t"
        ".inst 0xd5031009\n\t" // wfet x9
        "1:\n\t"
        "clrex\n\t"
        : [tmp] "=&r"(tmp)
        : [addr] "r"(addr), [exp] "r"(expected_unchanged), [dl] "r"(dl)
        : "x9", "cc", "memory");
    (void)tmp;
#else
    (void)addr;
    (void)expected_unchanged;
    (void)ticks;
    pause_fallback();
#endif
}

} // namespace detail

// Tick-based wait helpers (zero division on hot polling paths).
inline void park_eq_u64_ticks(const uint64_t* ptr, uint64_t expected_unchanged, uint64_t ticks) noexcept {
    detail::park_eq_u64_raw_ticks(static_cast<const void*>(ptr), expected_unchanged, ticks);
}

inline void park_eq_u32_ticks(const uint32_t* ptr, uint32_t expected_unchanged, uint64_t ticks) noexcept {
    detail::park_eq_u32_raw_ticks(static_cast<const void*>(ptr), expected_unchanged, ticks);
}

inline void park_eq_atomic_u64_ticks(
    const std::atomic<uint64_t>* ptr, uint64_t expected_unchanged, uint64_t ticks
) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t),
                  "std::atomic<uint64_t> must match uint64_t size on Linux ARM64");
    static_assert(alignof(std::atomic<uint64_t>) == alignof(uint64_t),
                  "std::atomic<uint64_t> must match uint64_t alignment on Linux ARM64");
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "std::atomic<uint64_t> must be lock-free on Linux ARM64");
    detail::park_eq_u64_raw_ticks(static_cast<const void*>(ptr), expected_unchanged, ticks);
#else
    (void)ptr;
    (void)expected_unchanged;
    (void)ticks;
    pause_fallback();
#endif
}

inline void park_eq_atomic_i32_ticks(
    const std::atomic<int32_t>* ptr, int32_t expected_unchanged, uint64_t ticks
) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    static_assert(sizeof(std::atomic<int32_t>) == sizeof(uint32_t),
                  "std::atomic<int32_t> must match uint32_t size on Linux ARM64");
    static_assert(alignof(std::atomic<int32_t>) == alignof(uint32_t),
                  "std::atomic<int32_t> must match uint32_t alignment on Linux ARM64");
    static_assert(std::atomic<int32_t>::is_always_lock_free,
                  "std::atomic<int32_t> must be lock-free on Linux ARM64");
    detail::park_eq_u32_raw_ticks(
        static_cast<const void*>(ptr), static_cast<uint32_t>(expected_unchanged), ticks);
#else
    (void)ptr;
    (void)expected_unchanged;
    (void)ticks;
    pause_fallback();
#endif
}

// Sleep in WFET until absolute CNTVCT_EL0 deadline `deadline_ticks` (clamped by caller).
inline void nap_until_ticks(uint64_t deadline_ticks) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    if (!hwcap_wfxt()) {
        pause_fallback();
        return;
    }
    __asm__ __volatile__(
        "mov x9, %[dl]\n\t"
        "sevl\n\t"
        "wfe\n\t"
        ".inst 0xd5031009\n\t" // wfet x9
        :
        : [dl] "r"(deadline_ticks)
        : "x9", "memory");
#else
    (void)deadline_ticks;
    pause_fallback();
#endif
}

// Convenience nanosecond wrappers (useful for tests or cold paths).
inline void park_eq_u64(const uint64_t* ptr, uint64_t expected_unchanged, uint32_t max_ns) noexcept {
    park_eq_u64_ticks(ptr, expected_unchanged, ns_to_ticks(max_ns));
}

inline void park_eq_u32(const uint32_t* ptr, uint32_t expected_unchanged, uint32_t max_ns) noexcept {
    park_eq_u32_ticks(ptr, expected_unchanged, ns_to_ticks(max_ns));
}

inline void park_eq_atomic_u64(
    const std::atomic<uint64_t>* ptr, uint64_t expected_unchanged, uint32_t max_ns
) noexcept {
    park_eq_atomic_u64_ticks(ptr, expected_unchanged, ns_to_ticks(max_ns));
}

inline void park_eq_atomic_i32(
    const std::atomic<int32_t>* ptr, int32_t expected_unchanged, uint32_t max_ns
) noexcept {
    park_eq_atomic_i32_ticks(ptr, expected_unchanged, ns_to_ticks(max_ns));
}

inline void nap_ns(uint32_t max_ns) noexcept {
#if defined(__aarch64__) && defined(__linux__)
    const uint64_t ticks = ns_to_ticks(max_ns);
    if (ticks == 0ull) {
        pause_fallback();
        return;
    }
    nap_until_ticks(read_cntvct() + ticks);
#else
    (void)max_ns;
    pause_fallback();
#endif
}

} // namespace ds41::arm64_wfet
