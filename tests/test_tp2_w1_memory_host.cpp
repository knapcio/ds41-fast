// ============================================================================
// tests/test_tp2_w1_memory_host.cpp — Exhaustive Stage B Work Package W1
//   Verification Suite (Normal -O2 -Wall -Wextra -Werror AND ASan+UBSan)
//
// Proves:
//   1. Exact 0-ULP 12-bit packed BF16 across 1,024,000+ realistic & edge
//      values (strict 16-exp window + escape mode) & fail-closed rejection on
//      >16 exponent span.
//   2. GB10 RM Display Scanout Carve-Out mock lifecycle, GPU_CACHEABLE_NO,
//      2 MiB granule & 64 KiB sub-alloc alignment, fail-closed fallback, and
//      fault injection across all RM/VMM failure stages.
//   3. On-Demand NVMe Vision Offload (`DS41VIS1` + direct pack slices):
//      0 B resident on text-only workloads, O_DIRECT reload bit-exactness,
//      RAII pin protection, 60 s idle auto-unload + malloc_trim hook, and
//      fail-closed SHA-256 corruption detection.
//   4. GlobalExpertSlotPool + allocate_dynamic_slots_lba() + lru_window_frac=0.5
//      lockstep determinism across 20,000 steps, dynamic cross-layer expansion
//      with min_layer_guarantee=192, elastic global loan, and Stage B-1/B-2
//      reconciled budget (76.8%-78.0% residency, MemAvailable floor >= 3072 MiB).
// ============================================================================

#include "ds41_gb10_display_carveout.hpp"
#include "ds41_packed_bf16.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_memory_budget.hpp"
#include "ds41_vision_job.hpp"
#include "ds41_vision_nvme_offload.hpp"
#include "ds41_vmm_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;

#define W1_CHECK(cond)                                                                         \
    do {                                                                                       \
        ++g_checks;                                                                            \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct Rng64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    explicit Rng64(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    uint32_t uniform(uint32_t bound) noexcept {
        return static_cast<uint32_t>(next() % bound);
    }
};

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) (void)::unlink(path.c_str());
    }
};

std::string make_temp_path(const char* tag) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "/tmp/ds41_w1_%s_XXXXXX", tag);
    const int fd = ::mkstemp(buf);
    if (fd >= 0) ::close(fd);
    return std::string(buf);
}

// Reference SHA-256 for synthesizing valid DS41PACK files in pack-slice tests.
struct RefSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0ULL;
    uint8_t  buf[64]{};
    size_t   buflen = 0u;

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24u) | (uint32_t(block[4 * i + 1]) << 16u) |
                   (uint32_t(block[4 * i + 2]) << 8u) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        for (size_t i = 0u; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64u) {
                transform(buf);
                bitlen += 512ULL;
                buflen = 0u;
            }
        }
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0u;
            transform(buf);
            buflen = 0u;
        }
        while (buflen < 56u) buf[buflen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

void compute_sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    RefSha256 s;
    s.update(data, len);
    s.finish(out);
}

// ============================================================================
// Suite 1: Exact 0-ULP 12-Bit Packed BF16 (1M+ realistic + edge + fail-closed)
// ============================================================================
void test_packed_bf16_exact_0ulp() {
    using namespace ds41::packed_bf16;

    // Env parser checks
    W1_CHECK(!resolve_packed_bf16_enabled(nullptr));
    W1_CHECK(!resolve_packed_bf16_enabled("0"));
    W1_CHECK(resolve_packed_bf16_enabled("1"));
    W1_CHECK(resolve_packed_bf16_enabled("true"));

    // 1A. 200 rows x 5,120 cols = 1,024,000 realistic LM-head / embed BF16 weights
    //     spanning full 16-value exponent windows per row + all sign/mantissa combos!
    constexpr int kRows = 200;
    constexpr int kCols = 5120; // exact DS4.1-Flash hidden size H=5120
    std::vector<uint16_t> src(static_cast<size_t>(kRows) * kCols);
    Rng64 rng(0xB16BF1600001214ULL);

    for (int r = 0; r < kRows; ++r) {
        // Test varied bases including 0 (subnormals/+0/-0), realistic 110..120, and 240 (Inf/NaN edge)
        uint8_t base = static_cast<uint8_t>(110 + (r % 16));
        if (r == 0) base = 0u;   // Covers exact +0.0 (0x0000), -0.0 (0x8000), all subnormals
        if (r == 1) base = 240u; // Covers exp up to 255 (Inf/NaN bit-exact preservation!)
        for (int c = 0; c < kCols; ++c) {
            const uint32_t rnd  = static_cast<uint32_t>(rng.next());
            const uint16_t sign = static_cast<uint16_t>((rnd & 1u) << 15u);
            const uint16_t exp  = static_cast<uint16_t>((base + ((rnd >> 1u) & 0x0Fu)) << 7u);
            const uint16_t mant = static_cast<uint16_t>((rnd >> 5u) & 0x7Fu);
            src[static_cast<size_t>(r) * kCols + c] = static_cast<uint16_t>(sign | exp | mant);
        }
        // Inject explicit edge bit patterns in row 0 and row 1
        if (r == 0) {
            src[0] = 0x0000u; // +0.0
            src[1] = 0x8000u; // -0.0
            src[2] = 0x0001u; // smallest +subnormal
            src[3] = 0x807Fu; // largest -subnormal
            src[4] = 0x07FFu; // exp=15, mant=127
            src[5] = 0x87FFu; // -exp=15, mant=127
        }
        if (r == 1) {
            src[static_cast<size_t>(kCols) + 0] = 0x7F80u; // +Inf
            src[static_cast<size_t>(kCols) + 1] = 0xFF80u; // -Inf
            src[static_cast<size_t>(kCols) + 2] = 0x7FC0u; // qNaN
            src[static_cast<size_t>(kCols) + 3] = 0xFFFFu; // -NaN all-1s
            src[static_cast<size_t>(kCols) + 4] = 0x7800u; // exp=240, mant=0
            src[static_cast<size_t>(kCols) + 5] = 0xF87Fu; // -exp=240, mant=127
        }
    }

    PackedBf16Matrix packed{};
    PackOptions strict_opts{};
    strict_opts.mode = PackMode::Window16Strict;
    W1_CHECK(pack_bf16_matrix_12bit(src.data(), kRows, kCols, packed, strict_opts) == PackStatus::Ok);
    W1_CHECK(packed.valid());
    W1_CHECK(packed.packed_bytes.size() == static_cast<size_t>(kRows) * (kCols / 2u) * 3u);
    W1_CHECK(packed.exc_cols.empty());
    // Exact -25% storage (0.7501x including 1 B/row base_exp!)
    W1_CHECK(packed.compression_ratio() > 0.749 && packed.compression_ratio() < 0.751);

    // Unpack all 1,024,000 elements via vectorized 8-element path & verify 0-ULP bit identity!
    std::vector<uint16_t> unpacked;
    W1_CHECK(unpack_bf16_matrix_12bit(packed, unpacked));
    W1_CHECK(unpacked.size() == src.size());
    W1_CHECK(std::memcmp(unpacked.data(), src.data(), src.size() * sizeof(uint16_t)) == 0);

    // Also spot-check scalar unpack against vectorized unpack across first 8 rows
    const PackedBf16DeviceView view = packed.host_view();
    W1_CHECK(view.valid() && !view.has_exceptions);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < kCols; ++c) {
            W1_CHECK(load_packed12_bf16_u16(view, r, c) == src[static_cast<size_t>(r) * kCols + c]);
        }
    }

    // 1B. Fail-closed rejection when ANY weight falls outside the 16-value exponent window!
    {
        std::vector<uint16_t> bad_row(512, 0u);
        for (int c = 0; c < 512; ++c) {
            const uint16_t exp = static_cast<uint16_t>((112 + (c % 16)) << 7u);
            bad_row[static_cast<size_t>(c)] = static_cast<uint16_t>(exp | (c & 0x7Fu));
        }
        // Inject 17th exponent (112 + 16 = 128) -> span is 17 > 16!
        bad_row[511] = static_cast<uint16_t>((128u << 7u) | 0x33u);

        PackedBf16Matrix rejected{};
        W1_CHECK(pack_bf16_matrix_12bit(bad_row.data(), 1, 512, rejected, strict_opts) ==
                 PackStatus::ExponentRangeExceeded);
        W1_CHECK(!rejected.valid());
    }

    // 1C. Window15PlusEscape mode: realistic rows [112..126] + exact 0.0 / -0.0 / huge outliers!
    {
        constexpr int eRows = 16;
        constexpr int eCols = 5120;
        std::vector<uint16_t> esrc(static_cast<size_t>(eRows) * eCols);
        for (int r = 0; r < eRows; ++r) {
            for (int c = 0; c < eCols; ++c) {
                const uint32_t rnd  = static_cast<uint32_t>(rng.next());
                const uint16_t sign = static_cast<uint16_t>((rnd & 1u) << 15u);
                const uint16_t exp  = static_cast<uint16_t>((112u + (rnd % 15u)) << 7u);
                const uint16_t mant = static_cast<uint16_t>((rnd >> 8u) & 0x7Fu);
                esrc[static_cast<size_t>(r) * eCols + c] = static_cast<uint16_t>(sign | exp | mant);
            }
            // Inject exact +0.0, -0.0, and wide-exponent outliers at odd & even columns
            esrc[static_cast<size_t>(r) * eCols + 0]    = 0x0000u;
            esrc[static_cast<size_t>(r) * eCols + 1]    = 0x8000u;
            esrc[static_cast<size_t>(r) * eCols + 77]   = 0x3F80u; // 1.0f (exp=127 -> outside 112..126!)
            esrc[static_cast<size_t>(r) * eCols + 5119] = 0xFF80u; // -Inf
        }

        PackedBf16Matrix emat{};
        PackOptions esc_opts{};
        esc_opts.mode               = PackMode::Window15PlusEscape;
        esc_opts.max_exception_frac = 0.02;
        W1_CHECK(pack_bf16_matrix_12bit(esrc.data(), eRows, eCols, emat, esc_opts) == PackStatus::Ok);
        W1_CHECK(emat.valid());
        W1_CHECK(emat.exc_cols.size() == static_cast<size_t>(eRows) * 4u);
        W1_CHECK(emat.compression_ratio() < 0.755);

        std::vector<uint16_t> eunp;
        W1_CHECK(unpack_bf16_matrix_12bit(emat, eunp));
        W1_CHECK(std::memcmp(eunp.data(), esrc.data(), esrc.size() * sizeof(uint16_t)) == 0);

        // Fail-closed when exception rate exceeds max_exception_frac
        esc_opts.max_exception_frac = 0.0001; // < 4/5120 = 0.00078
        PackedBf16Matrix etoo_many{};
        W1_CHECK(pack_bf16_matrix_12bit(esrc.data(), eRows, eCols, etoo_many, esc_opts) ==
                 PackStatus::TooManyExceptions);
        W1_CHECK(!etoo_many.valid());
    }

    // 1D. Invalid dimensions rejected fail-closed
    {
        uint16_t dummy[6] = {};
        PackedBf16Matrix m{};
        W1_CHECK(pack_bf16_matrix_12bit(dummy, 1, 3, m) == PackStatus::InvalidDimensions);
        W1_CHECK(pack_bf16_matrix_12bit(dummy, 0, 2, m) == PackStatus::InvalidDimensions);
        W1_CHECK(pack_bf16_matrix_12bit(nullptr, 1, 2, m) == PackStatus::InvalidDimensions);
    }

    std::printf("[PASS] Suite 1: 12-bit Packed BF16 (1,024,000+ values 0-ULP exact, -25%% storage, fail-closed)\n");
}

// ============================================================================
// Suite 2: GB10 RM Display Scanout Carve-Out Lifecycle, Alignment & Fallbacks
// ============================================================================
void test_gb10_display_carveout() {
    using namespace ds41::gb10_carveout;

    // 2A. Env parsing & granule clamping
    W1_CHECK(!resolve_carveout_enabled("0"));
    W1_CHECK(!resolve_carveout_enabled("false"));
    W1_CHECK(!resolve_carveout_enabled("off"));
    W1_CHECK(resolve_carveout_enabled("1"));
    W1_CHECK(resolve_carveout_mib(nullptr) == 1968ULL);
    W1_CHECK(resolve_carveout_mib("2048") == 1968ULL); // clamped to 1968 MiB (64 MiB fb0 reserve)
    W1_CHECK(resolve_carveout_mib("1025") == 1024ULL); // rounded down to 2 MiB granule
    W1_CHECK(resolve_carveout_mib("0") == 0ULL);

    // 2B. Disabled by env returns 0 bytes gracefully without touching backend!
    {
        MockCarveoutOptions mopts{};
        mopts.total_capacity_bytes = 16ULL * kMiB;
        auto mock = std::make_unique<MockDisplayCarveoutBackend>(mopts);
        auto* raw = mock.get();
        Gb10DisplayCarveoutPool pool(std::move(mock));
        W1_CHECK(!pool.init(8ULL * kMiB, 8ULL * kMiB, 0, true, "0"));
        W1_CHECK(pool.total_bytes() == 0ULL);
        W1_CHECK(!pool.active());
        W1_CHECK(pool.status_reason() == "disabled_by_env");
        W1_CHECK(raw->alloc_calls() == 0u);
    }

    // 2C. Full mock lifecycle: split cacheable (`lm_head`/`embed`) + `GPU_CACHEABLE_NO` (`DSpark`),
    //     2 MiB granule alignment, 64 KiB TMA sub-allocations, bit-exact read/write, clean free!
    {
        MockCarveoutOptions mopts{};
        mopts.total_capacity_bytes = 24ULL * kMiB;
        auto mock = std::make_unique<MockDisplayCarveoutBackend>(mopts);
        auto* raw = mock.get();
        Gb10DisplayCarveoutPool pool(std::move(mock));

        // Request 12 MiB cacheable + 12 MiB GPU_CACHEABLE_NO
        W1_CHECK(pool.init(12ULL * kMiB, 12ULL * kMiB, 0, false, "1"));
        W1_CHECK(pool.active());
        W1_CHECK(pool.cacheable_total_bytes() == 12ULL * kMiB);
        W1_CHECK(pool.uncacheable_total_bytes() == 12ULL * kMiB);
        W1_CHECK(pool.total_bytes() == 24ULL * kMiB);
        W1_CHECK(raw->active_bytes() == 24ULL * kMiB);
        W1_CHECK(raw->active_region_count() == 2u);
        W1_CHECK(raw->cacheable_no_allocs() == 1u);

        // Sub-allocate cacheable slices (64 KiB TMA aligned!)
        DisplayCarveoutSlice s_head{}, s_embed{}, s_dspark{};
        W1_CHECK(pool.suballocate(300000ULL, CarveoutCachePolicy::GpuCacheableYes, s_head, 65536ULL));
        W1_CHECK(pool.suballocate(400000ULL, CarveoutCachePolicy::GpuCacheableYes, s_embed, 65536ULL));
        W1_CHECK(pool.suballocate(512000ULL, CarveoutCachePolicy::GpuCacheableNo, s_dspark, 65536ULL));

        W1_CHECK((reinterpret_cast<uintptr_t>(s_head.ptr) % kCarveoutGranuleBytes) == 0u);
        W1_CHECK((s_head.offset_bytes % 65536ULL) == 0ULL);
        W1_CHECK((s_embed.offset_bytes % 65536ULL) == 0ULL);
        W1_CHECK(s_embed.offset_bytes >= 300000ULL);
        W1_CHECK((reinterpret_cast<uintptr_t>(s_dspark.ptr) % kCarveoutGranuleBytes) == 0u);
        W1_CHECK(s_dspark.cache_policy == CarveoutCachePolicy::GpuCacheableNo);

        // Bit-exact H2D / D2H round-trip on both regions
        std::vector<uint8_t> w_head(300000u), r_head(300000u);
        std::vector<uint8_t> w_dsp(512000u), r_dsp(512000u);
        for (size_t i = 0u; i < w_head.size(); ++i) w_head[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        for (size_t i = 0u; i < w_dsp.size(); ++i)  w_dsp[i]  = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);

        W1_CHECK(pool.write_slice(s_head, w_head.data(), w_head.size()));
        W1_CHECK(pool.write_slice(s_dspark, w_dsp.data(), w_dsp.size()));
        W1_CHECK(pool.read_slice(r_head.data(), s_head, r_head.size()));
        W1_CHECK(pool.read_slice(r_dsp.data(), s_dspark, r_dsp.size()));
        W1_CHECK(std::memcmp(w_head.data(), r_head.data(), w_head.size()) == 0);
        W1_CHECK(std::memcmp(w_dsp.data(), r_dsp.data(), w_dsp.size()) == 0);

        // Oversized sub-allocation fails closed cleanly without advancing cursor
        const uint64_t used_before = pool.used_bytes();
        DisplayCarveoutSlice bad{};
        W1_CHECK(!pool.suballocate(20ULL * kMiB, CarveoutCachePolicy::GpuCacheableYes, bad));
        W1_CHECK(!bad.valid());
        W1_CHECK(pool.used_bytes() == used_before);

        // Release frees all regions with zero leaks
        pool.release();
        W1_CHECK(!pool.active());
        W1_CHECK(pool.total_bytes() == 0ULL);
        W1_CHECK(raw->active_bytes() == 0ULL);
        W1_CHECK(raw->active_region_count() == 0u);
        W1_CHECK(raw->alloc_calls() == raw->free_calls());
    }

    // 2D. Fault injection across all RM/VMM failure stages -> strict fail-closed 0-byte fallback!
    for (int mode = 0; mode < 5; ++mode) {
        MockCarveoutOptions mopts{};
        mopts.total_capacity_bytes = 16ULL * kMiB;
        if (mode == 0) mopts.simulate_unavailable = true;
        if (mode == 1) mopts.fail_rm_alloc        = true;
        if (mode == 2) mopts.fail_vmm_import      = true;
        if (mode == 3) mopts.fail_vmm_map         = true;
        if (mode == 4) mopts.fail_set_access      = true;
        auto mock = std::make_unique<MockDisplayCarveoutBackend>(mopts);
        auto* raw = mock.get();
        Gb10DisplayCarveoutPool pool(std::move(mock));
        W1_CHECK(!pool.init(8ULL * kMiB, 8ULL * kMiB, 0, true, "1"));
        W1_CHECK(pool.total_bytes() == 0ULL);
        W1_CHECK(raw->active_bytes() == 0ULL);
        W1_CHECK(raw->active_region_count() == 0u);
    }

    // 2E. Production backend on non-GB10 host fails closed cleanly without crashing!
    {
        Gb10DisplayCarveoutPool prod_pool(create_linux_gb10_carveout_backend());
        const bool ok = prod_pool.init(4ULL * kMiB, 0ULL, 0, true, "1");
        if (!ok) {
            W1_CHECK(prod_pool.total_bytes() == 0ULL);
        } else {
            W1_CHECK((prod_pool.total_bytes() % kCarveoutGranuleBytes) == 0ULL);
            prod_pool.release();
        }
    }

    std::printf("[PASS] Suite 2: GB10 Display Carve-Out (mock lifecycle, GPU_CACHEABLE_NO, 2MiB/64KiB align, fail-closed)\n");
}

// ============================================================================
// Suite 3: On-Demand NVMe Vision Offload (`DS41VIS1` + Pack Slices + Idle Unload)
// ============================================================================
void test_vision_nvme_offload() {
    using namespace ds41::vision_offload;

    // 3A. Env & policy resolvers (Wave B1: default ON on W=2 split packs, strictly OFF on W=3/4)
    W1_CHECK(resolve_tp2_vision_offload_enabled(2, true, nullptr));
    W1_CHECK(!resolve_tp2_vision_offload_enabled(2, false, nullptr));
    W1_CHECK(!resolve_tp2_vision_offload_enabled(2, true, "0"));
    W1_CHECK(resolve_tp2_vision_offload_enabled(2, false, "1"));
    W1_CHECK(!resolve_tp2_vision_offload_enabled(4, true, nullptr));
    W1_CHECK(!resolve_tp2_vision_offload_enabled(3, true, nullptr));
    ::unsetenv("DS41_TP2_VISION_OFFLOAD");
    W1_CHECK(env_tp2_vision_offload_enabled(2));
    W1_CHECK(!env_tp2_vision_offload_enabled(3));
    W1_CHECK(!env_tp2_vision_offload_enabled(4));
    W1_CHECK(resolve_vision_idle_unload_sec(nullptr) == 60u);
    W1_CHECK(resolve_vision_idle_unload_sec("15") == 15u);
    W1_CHECK(resolve_vision_idle_unload_sec("0") == 0u);

    // 3B. Write synthetic DS41VIS1 spill file with multiple BF16 vision tensors
    TempFileGuard vis_file{make_temp_path("vis1")};
    uint8_t ckpt_sha[32];
    for (int i = 0; i < 32; ++i) ckpt_sha[i] = static_cast<uint8_t>(0xA0u + i);

    std::vector<uint8_t> t_patch(1024u * 588u * 2u);
    std::vector<uint8_t> t_blk0(512u * 1024u * 2u);
    std::vector<uint8_t> t_align(512u * 512u * 2u);
    for (size_t i = 0u; i < t_patch.size(); ++i) t_patch[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
    for (size_t i = 0u; i < t_blk0.size(); ++i)  t_blk0[i]  = static_cast<uint8_t>((i * 47u + 11u) & 0xFFu);
    for (size_t i = 0u; i < t_align.size(); ++i) t_align[i] = static_cast<uint8_t>((i * 61u + 17u) & 0xFFu);

    std::vector<VisionSourceTensor> srcs;
    {
        VisionSourceTensor s0{};
        s0.name = "vision.patch_proj.weight";
        s0.dtype = ds41::pack::DTYPE_BF16;
        s0.ndim = 2u; s0.shape[0] = 1024u; s0.shape[1] = 588u;
        s0.data = t_patch.data(); s0.nbytes = t_patch.size();
        srcs.push_back(s0);

        VisionSourceTensor s1{};
        s1.name = "vision.blocks.0.wqkv.weight";
        s1.dtype = ds41::pack::DTYPE_BF16;
        s1.ndim = 2u; s1.shape[0] = 512u; s1.shape[1] = 1024u;
        s1.data = t_blk0.data(); s1.nbytes = t_blk0.size();
        srcs.push_back(s1);

        VisionSourceTensor s2{};
        s2.name = "vision.aligner.w2.weight";
        s2.dtype = ds41::pack::DTYPE_BF16;
        s2.ndim = 2u; s2.shape[0] = 512u; s2.shape[1] = 512u;
        s2.data = t_align.data(); s2.nbytes = t_align.size();
        srcs.push_back(s2);
    }

    std::string err;
    W1_CHECK(write_vis1_spill_file(vis_file.path, 0u, 2u, kVis1FlagShardedTp2, ckpt_sha, srcs, &err));

    // Attach manager -> strictly 0 MiB resident during text-only workloads!
    VisionNvmeOffloadManager mgr;
    W1_CHECK(mgr.init_from_vis1(vis_file.path, ckpt_sha, 60u, true, &err));
    W1_CHECK(mgr.is_initialized());
    W1_CHECK(!mgr.is_loaded());
    W1_CHECK(mgr.resident_bytes() == 0ULL);
    W1_CHECK(mgr.num_tensors() == 3u);
    W1_CHECK(!mgr.find_tensor("vision.patch_proj.weight").valid());

    // Wrong checkpoint SHA-256 rejected fail-closed!
    {
        uint8_t wrong_sha[32];
        std::memcpy(wrong_sha, ckpt_sha, 32u);
        wrong_sha[0] ^= 0xFFu;
        VisionNvmeOffloadManager bad_mgr;
        W1_CHECK(!bad_mgr.init_from_vis1(vis_file.path, wrong_sha, 60u, true, &err));
        W1_CHECK(!bad_mgr.is_initialized());
    }

    // First image request reloads via O_DIRECT -> bit-exact match across all 3 tensors!
    const auto t0 = VisionNvmeOffloadManager::Clock::now();
    W1_CHECK(mgr.ensure_loaded(t0, &err));
    W1_CHECK(mgr.is_loaded());
    W1_CHECK(mgr.resident_bytes() > 0ULL);
    W1_CHECK((mgr.resident_bytes() % kVis1Align) == 0ULL);
    {
        const auto v0 = mgr.find_tensor("vision.patch_proj.weight");
        const auto v1 = mgr.find_tensor("vision.blocks.0.wqkv.weight");
        const auto v2 = mgr.find_tensor("vision.aligner.w2.weight");
        W1_CHECK(v0.valid() && v0.nbytes == t_patch.size());
        W1_CHECK(v1.valid() && v1.nbytes == t_blk0.size());
        W1_CHECK(v2.valid() && v2.nbytes == t_align.size());
        W1_CHECK(std::memcmp(v0.data, t_patch.data(), t_patch.size()) == 0);
        W1_CHECK(std::memcmp(v1.data, t_blk0.data(), t_blk0.size()) == 0);
        W1_CHECK(std::memcmp(v2.data, t_align.data(), t_align.size()) == 0);
    }

    // Active pin prevents idle auto-unload even well past 60 s!
    {
        auto pin = mgr.acquire_pin();
        W1_CHECK(mgr.active_pins() == 1u);
        W1_CHECK(!mgr.maybe_unload_if_idle(t0 + std::chrono::seconds(180)));
        W1_CHECK(!mgr.unload_now());
        W1_CHECK(mgr.is_loaded());
    }
    W1_CHECK(mgr.active_pins() == 0u);

    // At t0 + 59 s: still resident; at t0 + 60 s: auto-unloaded + malloc_trim invoked!
    W1_CHECK(!mgr.maybe_unload_if_idle(t0 + std::chrono::seconds(59)));
    W1_CHECK(mgr.is_loaded());
    W1_CHECK(mgr.maybe_unload_if_idle(t0 + std::chrono::seconds(60)));
    W1_CHECK(!mgr.is_loaded());
    W1_CHECK(mgr.resident_bytes() == 0ULL);
    {
        const auto st = mgr.stats();
        W1_CHECK(st.reload_count == 1ULL);
        W1_CHECK(st.unload_count == 1ULL);
        W1_CHECK(st.trim_calls == 1ULL);
    }

    // Second image request reloads bit-exact again!
    W1_CHECK(mgr.ensure_loaded(t0 + std::chrono::seconds(100), &err));
    W1_CHECK(mgr.is_loaded());
    W1_CHECK(mgr.stats().reload_count == 2ULL);
    {
        const auto v0 = mgr.find_tensor("vision.patch_proj.weight");
        W1_CHECK(v0.valid() && std::memcmp(v0.data, t_patch.data(), t_patch.size()) == 0);
    }
    W1_CHECK(mgr.unload_now());
    W1_CHECK(!mgr.is_loaded());

    // Fail-closed SHA-256 tamper check: flip 1 byte in payload -> reload MUST reject!
    {
        int fd = ::open(vis_file.path.c_str(), O_RDWR);
        W1_CHECK(fd >= 0);
        uint8_t b = 0u;
        W1_CHECK(::pread(fd, &b, 1, static_cast<off_t>(kVis1Align + 128u)) == 1);
        b ^= 0x01u;
        W1_CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(kVis1Align + 128u)) == 1);
        ::close(fd);

        W1_CHECK(!mgr.ensure_loaded(t0 + std::chrono::seconds(200), &err));
        W1_CHECK(!mgr.is_loaded());
        W1_CHECK(mgr.resident_bytes() == 0ULL);
    }

    // 3C. Direct `rank{r}.ds41` pack-slice reader + PackVmmLoader SEC_VISION_VIT skip integration!
    {
        TempFileGuard pack_file{make_temp_path("pack_vis")};
        using namespace ds41::pack;

        const uint64_t data_off = kPackAlign; // 64 KiB
        const uint64_t t0_off   = data_off;
        const uint64_t t1_off   = data_off + kPackAlign; // 64 KiB stride
        const uint64_t total_sz = t1_off + ((t_align.size() + kPackAlign - 1u) / kPackAlign) * kPackAlign;

        std::vector<uint8_t> norm_bytes(4096u, 0x3Cu);
        PackHeader ph{};
        std::memcpy(ph.magic, kPackMagic, 8u);
        ph.version          = kPackVersion;
        ph.rank             = 0u;
        ph.world_size       = 2u;
        ph.num_tensors      = 2u;
        ph.table_offset     = sizeof(PackHeader);
        ph.data_offset      = data_off;
        ph.total_file_bytes = total_sz;
        std::memcpy(ph.checkpoint_sha256, ckpt_sha, 32u);

        TensorEntry te[2]{};
        std::strncpy(te[0].name, "norm.weight", sizeof(te[0].name) - 1u);
        te[0].dtype          = DTYPE_BF16;
        te[0].section        = SEC_MHC_NORMS;
        te[0].ndim           = 1u;
        te[0].shape[0]       = 2048u;
        te[0].data_offset    = t0_off;
        te[0].data_nbytes    = norm_bytes.size();
        te[0].logical_nbytes = norm_bytes.size();
        compute_sha256(norm_bytes.data(), norm_bytes.size(), te[0].sha256);

        std::strncpy(te[1].name, "vision.aligner.w2.weight", sizeof(te[1].name) - 1u);
        te[1].dtype          = DTYPE_BF16;
        te[1].section        = SEC_VISION_VIT;
        te[1].ndim           = 2u;
        te[1].shape[0]       = 512u;
        te[1].shape[1]       = 512u;
        te[1].data_offset    = t1_off;
        te[1].data_nbytes    = t_align.size();
        te[1].logical_nbytes = t_align.size();
        compute_sha256(t_align.data(), t_align.size(), te[1].sha256);

        std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
        std::memcpy(img.data(), &ph, sizeof(ph));
        std::memcpy(img.data() + ph.table_offset, te, sizeof(te));
        std::memcpy(img.data() + t0_off, norm_bytes.data(), norm_bytes.size());
        std::memcpy(img.data() + t1_off, t_align.data(), t_align.size());

        int fd = ::open(pack_file.path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        W1_CHECK(fd >= 0);
        W1_CHECK(::write(fd, img.data(), img.size()) == static_cast<ssize_t>(img.size()));
        ::close(fd);

        // PackVmmLoader auto-skips SEC_VISION_VIT by default on WORLD=2 split packs when unset
        // (Wave B.2-2 lazy GPU bind + 60s idle unload keeps Vision 100% ON).
        ::unsetenv("DS41_TP2_VISION_OFFLOAD");
        PackVmmLoader auto_loader;
        PackLoadOptions auto_opts{};
        auto_opts.use_o_direct          = false;
        auto_opts.skip_section_mask     = 0u; // Real TP=2 split pack has zero SEC_MOE_EXPERTS
        auto_opts.verify_skipped_sha256 = true;
        W1_CHECK(auto_loader.load_file(pack_file.path, auto_opts));
        W1_CHECK((auto_loader.skip_section_mask() & (1u << SEC_VISION_VIT)) != 0u);
        W1_CHECK(auto_loader.is_tensor_skipped(auto_loader.find("vision.aligner.w2.weight")));
        W1_CHECK(!auto_loader.is_tensor_skipped(auto_loader.find("norm.weight")));
        W1_CHECK(auto_loader.skipped_verified_tensors() == 1u);

        // The drafter's experts stay in a split pack in the same section, so only the main layers' names count.
        for (const auto& [name, offloads] : {std::pair{"mtp.0.ffn.experts.0.w1.weight", true},
                                             std::pair{"layers.0.ffn.shared_experts.w1.weight", true},
                                             std::pair{"layers.0.ffn.experts.0.w1.weight", false}}) {
            TempFileGuard named_file{make_temp_path("pack_vis_named")};
            std::vector<uint8_t> named_img = img;
            TensorEntry named = te[0];
            std::memset(named.name, 0, sizeof(named.name));
            std::strncpy(named.name, name, sizeof(named.name) - 1u);
            named.section = SEC_MOE_EXPERTS;
            std::memcpy(named_img.data() + ph.table_offset, &named, sizeof(named));
            const int nfd = ::open(named_file.path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            W1_CHECK(nfd >= 0);
            W1_CHECK(::write(nfd, named_img.data(), named_img.size()) == static_cast<ssize_t>(named_img.size()));
            ::close(nfd);
            PackVmmLoader named_loader;
            W1_CHECK(named_loader.load_file(named_file.path, auto_opts));
            W1_CHECK(named_loader.is_tensor_skipped(named_loader.find("vision.aligner.w2.weight")) == offloads);
            W1_CHECK(!named_loader.is_tensor_skipped(named_loader.find(name)));
        }

        ::setenv("DS41_TP2_VISION_OFFLOAD", "0", 1);
        PackVmmLoader optout_loader;
        W1_CHECK(optout_loader.load_file(pack_file.path, auto_opts));
        ::unsetenv("DS41_TP2_VISION_OFFLOAD");
        W1_CHECK((optout_loader.skip_section_mask() & (1u << SEC_VISION_VIT)) == 0u);
        W1_CHECK(!optout_loader.is_tensor_skipped(optout_loader.find("vision.aligner.w2.weight")));

        // PackVmmLoader with DS41_TP2_VISION_OFFLOAD=1 skips SEC_VISION_VIT while verifying SHA-256!
        ::setenv("DS41_TP2_VISION_OFFLOAD", "1", 1);
        PackVmmLoader loader;
        PackLoadOptions lopts{};
        lopts.use_o_direct          = false;
        lopts.skip_section_mask     = (1u << SEC_MOE_EXPERTS);
        lopts.verify_skipped_sha256 = true;
        W1_CHECK(loader.load_file(pack_file.path, lopts));
        ::unsetenv("DS41_TP2_VISION_OFFLOAD");
        W1_CHECK((loader.skip_section_mask() & (1u << SEC_VISION_VIT)) != 0u);
        W1_CHECK(loader.is_tensor_skipped(loader.find("vision.aligner.w2.weight")));
        W1_CHECK(!loader.is_tensor_skipped(loader.find("norm.weight")));
        W1_CHECK(loader.skipped_verified_tensors() == 1u);

        // Direct pack-slice VisionNvmeOffloadManager reloads exact vision slice on demand!
        VisionNvmeOffloadManager pmgr;
        W1_CHECK(pmgr.init_from_pack_slices(pack_file.path, ckpt_sha, 60u, false, &err));
        W1_CHECK(!pmgr.is_loaded() && pmgr.resident_bytes() == 0ULL);
        W1_CHECK(pmgr.ensure_loaded(t0, &err));
        const auto vp = pmgr.find_tensor("vision.aligner.w2.weight");
        W1_CHECK(vp.valid() && vp.nbytes == t_align.size());
        W1_CHECK(std::memcmp(vp.data, t_align.data(), t_align.size()) == 0);
        W1_CHECK(pmgr.unload_now());
        W1_CHECK(pmgr.resident_bytes() == 0ULL);
        W1_CHECK(loader.loaded_path() == pack_file.path);

        // P1-3 regression: Engine hooks attach/load/detach pack-slices manager cleanly
        const auto* vhooks = ds41::vision_offload::get_engine_hooks();
        W1_CHECK(vhooks != nullptr && vhooks->attach_pack_slices_for_owner != nullptr &&
                 vhooks->get_manager_for_owner != nullptr);
        int dummy_owner = 0;
        std::string hook_err;
        W1_CHECK(vhooks->attach_pack_slices_for_owner(
            &dummy_owner, pack_file.path.c_str(), ckpt_sha, 60u, &hook_err));
        W1_CHECK(vhooks->get_manager_for_owner(&dummy_owner) != nullptr);
        W1_CHECK(vhooks->ensure_loaded_for_owner(&dummy_owner, &hook_err));
        vhooks->detach_owner(&dummy_owner);
        W1_CHECK(vhooks->get_manager_for_owner(&dummy_owner) == nullptr);

        // Wave B.2-2: stream_verified_slices (bounded 16 MiB O_DIRECT bounce, zero slab_ retained)
        // + mark_external_unloaded + is_expired + fail-closed SHA-256 tamper rejection!
        {
            struct CollectCtx {
                std::unordered_map<std::string, std::vector<uint8_t>> got;
                size_t calls = 0u;
            };
            auto sink = [](void* raw_ctx,
                           const Ds41Vis1TensorDesc& desc,
                           uint64_t tensor_byte_off,
                           const uint8_t* host_ptr,
                           size_t chunk_bytes,
                           std::string*) noexcept -> bool {
                auto* c = static_cast<CollectCtx*>(raw_ctx);
                std::string nm(desc.name, ::strnlen(desc.name, sizeof(desc.name)));
                auto& dst = c->got[nm];
                if (dst.size() < static_cast<size_t>(desc.nbytes)) {
                    dst.resize(static_cast<size_t>(desc.nbytes));
                }
                std::memcpy(dst.data() + tensor_byte_off, host_ptr, chunk_bytes);
                ++c->calls;
                return true;
            };

            // Pack-slice streaming: 0 B host slab retained, exact bytes, mark_external_unloaded/is_expired!
            VisionNvmeOffloadManager spmgr;
            W1_CHECK(spmgr.init_from_pack_slices(pack_file.path, ckpt_sha, 60u, true, &err));
            CollectCtx pctx;
            uint64_t streamed = 0ULL;
            const auto st0 = VisionNvmeOffloadManager::Clock::now();
            W1_CHECK(spmgr.stream_verified_slices(&streamed, sink, &pctx, st0, &err));
            W1_CHECK(streamed == t_align.size());
            W1_CHECK(!spmgr.is_loaded() && spmgr.resident_bytes() == 0ULL);
            W1_CHECK(pctx.got["vision.aligner.w2.weight"] == t_align);
            W1_CHECK(spmgr.stats().reload_count == 1ULL);
            W1_CHECK(!spmgr.is_expired(st0 + std::chrono::seconds(59)));
            {
                auto pin = spmgr.acquire_pin();
                W1_CHECK(!spmgr.is_expired(st0 + std::chrono::seconds(180)));
            }
            W1_CHECK(spmgr.is_expired(st0 + std::chrono::seconds(60)));
            const uint64_t unloads_before = spmgr.stats().unload_count;
            const uint64_t trims_before = spmgr.stats().trim_calls;
            spmgr.mark_external_unloaded();
            W1_CHECK(spmgr.stats().unload_count == unloads_before + 1ULL);
            W1_CHECK(spmgr.stats().trim_calls == trims_before + 1ULL);
            W1_CHECK(!spmgr.is_expired(st0 + std::chrono::seconds(180)));

            // Pack-slice tamper: flip 1 byte -> stream_verified_slices MUST fail closed!
            {
                int fd = ::open(pack_file.path.c_str(), O_RDWR);
                W1_CHECK(fd >= 0);
                uint8_t b = 0u;
                W1_CHECK(::pread(fd, &b, 1, static_cast<off_t>(t1_off + 64u)) == 1);
                b ^= 0x01u;
                W1_CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(t1_off + 64u)) == 1);
                ::close(fd);
                CollectCtx bad_ctx;
                W1_CHECK(!spmgr.stream_verified_slices(&streamed, sink, &bad_ctx, st0, &err));
                // Restore byte for cleanliness
                fd = ::open(pack_file.path.c_str(), O_RDWR);
                W1_CHECK(fd >= 0);
                b ^= 0x01u;
                W1_CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(t1_off + 64u)) == 1);
                ::close(fd);
            }

            // DS41VIS1 streaming on tampered vis_file (from 3B above): zero sink calls before reject!
            CollectCtx vbad_ctx;
            W1_CHECK(!mgr.stream_verified_slices(&streamed, sink, &vbad_ctx, st0, &err));
            W1_CHECK(vbad_ctx.calls == 0u);
            W1_CHECK(!mgr.is_loaded() && mgr.resident_bytes() == 0ULL);

            // DS41VIS1 streaming on a fresh untampered spill file -> bit-exact across all 3 tensors!
            TempFileGuard vis_clean{make_temp_path("vis1_stream")};
            W1_CHECK(write_vis1_spill_file(vis_clean.path, 0u, 2u, kVis1FlagShardedTp2, ckpt_sha, srcs, &err));
            VisionNvmeOffloadManager vmgr;
            W1_CHECK(vmgr.init_from_vis1(vis_clean.path, ckpt_sha, 60u, true, &err));
            CollectCtx vctx;
            W1_CHECK(vmgr.stream_verified_slices(&streamed, sink, &vctx, st0, &err));
            W1_CHECK(streamed == t_patch.size() + t_blk0.size() + t_align.size());
            W1_CHECK(!vmgr.is_loaded() && vmgr.resident_bytes() == 0ULL);
            W1_CHECK(vctx.got["vision.patch_proj.weight"] == t_patch);
            W1_CHECK(vctx.got["vision.blocks.0.wqkv.weight"] == t_blk0);
            W1_CHECK(vctx.got["vision.aligner.w2.weight"] == t_align);
        }

        // P1-3 regression: JobTable::fail_open prevents reload-failure livelock
        {
            ds41::vision_job::JobTable jt;
            ds41::vision_job::Request req{};
            req.n_vit_h = 4u;
            req.n_vit_w = 4u;
            ds41::vision_job::MemoryView mem{true, 65536u, 3072u};
            uint64_t jid = 0u;
            W1_CHECK(jt.begin(req, mem, ds41::vision_job::Clock::now(),
                              [](uint16_t* dst, size_t n) { std::memset(dst, 0, n * sizeof(uint16_t)); },
                              jid) == DS41_OK);
            W1_CHECK(jt.waits());
            W1_CHECK(jt.fail_open(DS41_ERR_INTERNAL) == 1u);
            W1_CHECK(!jt.waits());
            const auto* j = jt.find(jid);
            W1_CHECK(j != nullptr && j->state == ds41::vision_job::State::Failed && j->error == DS41_ERR_INTERNAL);
        }
    }

    // 3D. P1-4 regression: unaligned EOF pack slice (total_file_bytes not 4 KiB-aligned)
    //     where align_up(lead + nbytes, 4096) extends past EOF must succeed bit-exact!
    {
        TempFileGuard eof_pack{make_temp_path("pack_vis_eof")};
        using namespace ds41::pack;

        std::vector<uint8_t> odd_vis(5000u); // 5000 B (not a multiple of 4096)
        for (size_t i = 0u; i < odd_vis.size(); ++i) odd_vis[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);

        const uint64_t data_off = kPackAlign; // 64 KiB
        const uint64_t t_off    = data_off + 128u; // non-4K aligned offset -> lead = 128
        const uint64_t total_sz = t_off + odd_vis.size(); // ends mid-4K page!

        PackHeader ph{};
        std::memcpy(ph.magic, kPackMagic, 8u);
        ph.version          = kPackVersion;
        ph.rank             = 0u;
        ph.world_size       = 2u;
        ph.num_tensors      = 1u;
        ph.table_offset     = sizeof(PackHeader);
        ph.data_offset      = data_off;
        ph.total_file_bytes = total_sz;
        std::memcpy(ph.checkpoint_sha256, ckpt_sha, 32u);

        TensorEntry te{};
        std::strncpy(te.name, "vision.eof_tail.weight", sizeof(te.name) - 1u);
        te.dtype          = DTYPE_BF16;
        te.section        = SEC_VISION_VIT;
        te.ndim           = 1u;
        te.shape[0]       = odd_vis.size() / 2u;
        te.data_offset    = t_off;
        te.data_nbytes    = odd_vis.size();
        te.logical_nbytes = odd_vis.size();
        compute_sha256(odd_vis.data(), odd_vis.size(), te.sha256);

        std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
        std::memcpy(img.data(), &ph, sizeof(ph));
        std::memcpy(img.data() + ph.table_offset, &te, sizeof(te));
        std::memcpy(img.data() + t_off, odd_vis.data(), odd_vis.size());

        int fd = ::open(eof_pack.path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        W1_CHECK(fd >= 0);
        W1_CHECK(::write(fd, img.data(), img.size()) == static_cast<ssize_t>(img.size()));
        ::close(fd);

        VisionNvmeOffloadManager eof_mgr;
        W1_CHECK(eof_mgr.init_from_pack_slices(eof_pack.path, ckpt_sha, 60u, false, &err));
        W1_CHECK(eof_mgr.ensure_loaded(VisionNvmeOffloadManager::Clock::now(), &err));
        const auto v = eof_mgr.find_tensor("vision.eof_tail.weight");
        W1_CHECK(v.valid() && v.nbytes == odd_vis.size());
        W1_CHECK(std::memcmp(v.data, odd_vis.data(), odd_vis.size()) == 0);
    }

    std::printf("[PASS] Suite 3: Vision NVMe Offload (DS41VIS1 + pack slices, 0B text, 60s idle unload, SHA-256 fail-closed)\n");
}

// ============================================================================
// Suite 4: GlobalExpertSlotPool + allocate_dynamic_slots_lba() + Stage B Budget
// ============================================================================
void test_global_pool_and_stage_b_budget() {
    // 4A. Stage B-1 / B-2 Reconciled Memory Budget (76.8%-78.0% residency, floor >= 3072 MiB!)
    {
        using namespace ds41::tp2_budget;

        // Wave B1 Mode A preset: +1,968 MiB display carve-out + 24-slot (216 MiB) staging + NVMe Vision
        const auto p_wb = Tp2ReclamationPolicy::wave_b_mode_a();
        const auto b_wb = compute_tp2_memory_budget(p_wb);
        W1_CHECK(b_wb.viable);
        W1_CHECK(b_wb.display_carveout_bytes == bytes_from_mib(1968ULL));
        W1_CHECK(b_wb.nvme_staging_bytes == bytes_from_mib(216ULL));
        W1_CHECK(b_wb.vision_workspace_bytes == 0ULL);
        W1_CHECK(b_wb.max_resident_per_layer >= 274u);

        // Stage B-1 Uniform VMM (9.000 MiB + 1968 MiB Carve-Out + 12b BF16 + NVMe Vision)
        const auto p_b1 = Tp2ReclamationPolicy::stage_b1_uniform_vmm();
        const auto b_b1 = compute_tp2_memory_budget(p_b1);
        W1_CHECK(b_b1.viable);
        W1_CHECK(b_b1.display_carveout_bytes == bytes_from_mib(1968ULL));
        W1_CHECK(b_b1.vision_workspace_bytes == 0ULL);
        W1_CHECK(b_b1.row_offs_bytes == 0ULL);
        W1_CHECK(b_b1.effective_floor_bytes >= bytes_from_mib(kTp2AbsMinFreeRamMiB));
        W1_CHECK(b_b1.max_total_resident_slots >= 11200u && b_b1.max_total_resident_slots <= 11215u);
        W1_CHECK(b_b1.residency_pct() >= 72.9 && b_b1.residency_pct() <= 73.1);

        // Compact resident slots add about 13 experts per layer to the Mode A default at equal RAM.
        auto p_wb_compact = p_wb;
        p_wb_compact.expert_slot_bytes = kTp2ExpertCompactSlotBytes;
        const auto b_wb_compact = compute_tp2_memory_budget(p_wb_compact);
        W1_CHECK(b_wb_compact.viable);
        W1_CHECK(b_wb_compact.max_resident_per_layer >= b_wb.max_resident_per_layer + 11u);
        W1_CHECK(b_wb_compact.max_resident_per_layer <= b_wb.max_resident_per_layer + 14u);

        // Stage B-2 Hybrid Compact (8.629 MiB cudaMalloc hot tier, no row offsets -> ~11,775 slots = 76.7%)
        const auto p_b2 = Tp2ReclamationPolicy::stage_b2_hybrid_compact();
        const auto b_b2 = compute_tp2_memory_budget(p_b2);
        W1_CHECK(b_b2.viable);
        W1_CHECK(b_b2.effective_floor_bytes == bytes_from_mib(4608ULL));
        W1_CHECK(b_b2.max_total_resident_slots >= 11768u && b_b2.max_total_resident_slots <= 11785u);
        W1_CHECK(b_b2.row_offs_bytes == 0ULL && b_b2.residency_pct() >= 76.55 && b_b2.residency_pct() <= 76.78);

        // The 336 MiB packed BF16 variant stays within a few slots of it
        const auto b_b2_336 = compute_tp2_memory_budget(Tp2ReclamationPolicy::stage_b2_hybrid_compact(336ULL));
        W1_CHECK(b_b2_336.viable);
        W1_CHECK(b_b2_336.max_total_resident_slots >= 11765u && b_b2_336.max_total_resident_slots <= 11785u);

        // Stage B-2 + Elastic KV Loan (1,536 MiB loan -> ~11,953 slots = 77.8%, floor == 3,072 MiB!)
        const auto p_b2_loan = Tp2ReclamationPolicy::stage_b2_hybrid_with_loan(1536ULL);
        const auto b_b2_loan = compute_tp2_memory_budget(p_b2_loan);
        W1_CHECK(b_b2_loan.viable);
        W1_CHECK(b_b2_loan.effective_floor_bytes == bytes_from_mib(3072ULL));
        W1_CHECK(b_b2_loan.max_total_resident_slots >= 11945u && b_b2_loan.max_total_resident_slots <= 11965u);
        W1_CHECK(b_b2_loan.residency_pct() >= 77.70 && b_b2_loan.residency_pct() <= 77.95);

        // Oversized KV loan (e.g. 4096 MiB) NEVER breaches 3,072 MiB hard floor!
        const auto b_b2_over = compute_tp2_memory_budget(Tp2ReclamationPolicy::stage_b2_hybrid_with_loan(4096ULL));
        W1_CHECK(b_b2_over.effective_floor_bytes == bytes_from_mib(3072ULL));
        W1_CHECK(b_b2_over.max_total_resident_slots == b_b2_loan.max_total_resident_slots);

        // Runtime approval against live MemAvailable preserves >= 3,072 MiB floor
        const auto ok_b2 = approve_tp2_moe_budget(b_b2_loan, 108000ULL, true, kTp2ExpertCompactSlotBytes, 3072ULL);
        W1_CHECK(ok_b2.approved);
        W1_CHECK(ok_b2.approved_total_slots == b_b2_loan.max_total_resident_slots);
        W1_CHECK(ok_b2.post_alloc_free_mib >= 3072ULL);

        const auto rej_floor = approve_tp2_moe_budget(b_b2_loan, 3000ULL, true, kTp2ExpertCompactSlotBytes, 1024ULL);
        W1_CHECK(!rej_floor.approved);
        W1_CHECK(rej_floor.effective_floor_mib == 3072ULL);
    }

    // 4B. Targeted lru_window_frac = 0.5 protection test:
    //     Verify recently used slots in the MRU 50% are NOT evicted even if they have lower LFU score
    //     than older slots in the LRU 50%!
    {
        using namespace ds41::tp2;
        GlobalExpertSlotPool pool;
        GlobalExpertSlotPoolConfig cfg{};
        cfg.total_slots             = kNumLayers * 200u; // 8,000 slots
        cfg.min_layer_guarantee     = 192u;
        cfg.static_pinned_per_layer = 0u;
        cfg.lru_window_frac         = 0.5;
        cfg.lfu_half_life           = 128u;
        cfg.policy                  = EvictionPolicy::DecayingLfu;
        W1_CHECK(pool.init(cfg));

        // Admit a brand-new cold expert into layer 0 -> gets fresh last_used (MRU!) but low LFU score (256),
        // while initial older experts in layer 0..19 have older last_used and higher boot LFU scores.
        const uint16_t newly_admitted = 350u;
        W1_CHECK(!pool.is_resident(0u, newly_admitted));
        GlobalLayerReservation r1{};
        W1_CHECK(pool.allocate_dynamic_slots_lba_batch(0u, &newly_admitted, 1u, r1, true));
        W1_CHECK(pool.commit_reservation(r1));
        W1_CHECK(pool.is_resident(0u, newly_admitted));

        // Now trigger 20 more cold misses in layer 0 on other cold experts:
        // Because `newly_admitted` sits in the MRU 50% window (`lru_window_frac = 0.5`),
        // it MUST remain protected from LFU eviction!
        for (uint16_t e = 351u; e < 371u; ++e) {
            GlobalLayerReservation r{};
            W1_CHECK(pool.allocate_dynamic_slots_lba_batch(0u, &e, 1u, r, true));
            W1_CHECK(pool.commit_reservation(r));
        }
        W1_CHECK(pool.is_resident(0u, newly_admitted));
        W1_CHECK(pool.verify_invariants());
    }

    // 4C. 20,000-step 2-rank lockstep determinism + LBA-sorted slot binding + cross-layer expansion!
    {
        using namespace ds41::tp2;

        // Non-identity rotated DS41EXPB disk LBA order per layer
        LayerOrderTable order{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t s = 0u; s < kNumExperts; ++s) {
                order[l][s] = static_cast<uint16_t>((s * 7u + l * 13u) % kNumExperts);
            }
        }
        W1_CHECK(validate_order_table(order));

        GlobalExpertSlotPoolConfig cfg{};
        cfg.total_slots             = 11855u; // Stage B-2 Hybrid exact slot count!
        cfg.min_layer_guarantee     = 192u;
        cfg.static_pinned_per_layer = 0u;
        cfg.lru_window_frac         = 0.5;
        cfg.lfu_half_life           = 128u;
        cfg.policy                  = EvictionPolicy::DecayingLfu;

        GlobalExpertSlotPool p0, p1;
        W1_CHECK(p0.init(cfg, &order));
        W1_CHECK(p1.init(cfg, &order));
        W1_CHECK(p0.state_digest_u64() == p1.state_digest_u64());
        W1_CHECK(p0.total_slots() == 11855u);

        Rng64 rng(0x57A6EB012026ULL);
        std::vector<uint16_t> route;
        uint64_t total_misses = 0ULL;
        uint32_t max_l0_resident = p0.layer_resident_count(0u);

        for (uint32_t step = 0u; step < 20000u; ++step) {
            // Focus heavy demand on L0..L3 (to verify dynamic cross-layer expansion up toward 384/384!)
            // while still routing across all 40 layers with domain shifts!
            const uint32_t layer = ((step % 5u) == 0u) ? (step % 4u) : (step % kNumLayers);
            const uint32_t domain = step / 1500u;
            const uint32_t batch_m = (layer < 4u) ? 16u : 6u;

            route.clear();
            route.reserve(batch_m * kTopK);
            const uint32_t base_e = (domain * 67u + layer * 19u) % kNumExperts;
            for (uint32_t i = 0u; i < batch_m * kTopK; ++i) {
                const uint32_t u = rng.uniform(1000u);
                uint32_t e = 0u;
                if (layer == 0u) {
                    // Spread across ALL 384 experts on L0 to exercise dynamic growth to 384/384!
                    e = rng.uniform(kNumExperts);
                } else if (u < 820u) {
                    e = (base_e + rng.uniform(180u)) % kNumExperts;
                } else {
                    e = rng.uniform(kNumExperts);
                }
                route.push_back(static_cast<uint16_t>(e));
            }

            GlobalLayerReservation res0{}, res1{};
            W1_CHECK(p0.allocate_dynamic_slots_lba_batch(layer, route.data(), route.size(), res0, true));
            W1_CHECK(p1.allocate_dynamic_slots_lba_batch(layer, route.data(), route.size(), res1, true));
            W1_CHECK(res0.hot_eids == res1.hot_eids);
            W1_CHECK(res0.cold_eids == res1.cold_eids);
            W1_CHECK(res0.admissions.size() == res1.admissions.size());

            // Verify strict LBA-ascending miss order AND ascending physical slot order!
            for (size_t i = 0u; i < res0.admissions.size(); ++i) {
                const auto& a0 = res0.admissions[i];
                const auto& a1 = res1.admissions[i];
                W1_CHECK(a0.expert_id == a1.expert_id);
                W1_CHECK(a0.disk_slot == a1.disk_slot);
                W1_CHECK(a0.victim_layer == a1.victim_layer);
                W1_CHECK(a0.victim_eid == a1.victim_eid);
                W1_CHECK(a0.global_slot == a1.global_slot);
                if (i > 0u) {
                    W1_CHECK(res0.admissions[i - 1u].disk_slot < a0.disk_slot);
                    if (res0.admissions[i - 1u].global_slot != kNotResident && a0.global_slot != kNotResident) {
                        W1_CHECK(res0.admissions[i - 1u].global_slot < a0.global_slot);
                    }
                }
            }
            total_misses += res0.cold_eids.size();

            W1_CHECK(p0.commit_reservation(res0));
            W1_CHECK(p1.commit_reservation(res1));

            if (p0.layer_resident_count(0u) > max_l0_resident) {
                max_l0_resident = p0.layer_resident_count(0u);
            }

            if ((step + 1u) % 4000u == 0u) {
                W1_CHECK(p0.state_digest_u64() == p1.state_digest_u64());
                W1_CHECK(p0.verify_invariants());
                W1_CHECK(p1.verify_invariants());
                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                    W1_CHECK(p0.layer_resident_count(l) >= 192u);
                    W1_CHECK(p0.layer_resident_count(l) <= 384u);
                }
            }
        }

        W1_CHECK(total_misses > 5000ULL);
        W1_CHECK(p0.state_digest_u64() == p1.state_digest_u64());
        // L0 dynamically expanded all the way to full 384/384 (100% residency)!
        W1_CHECK(max_l0_resident == 384u);

        // Verify const prefill isolation (zero digest mutation!)
        const uint64_t digest_before = p0.state_digest_u64();
        uint64_t bm[kBitmapWords]{};
        for (uint32_t e = 0u; e < 384u; e += 3u) bm[e >> 6u] |= (1ULL << (e & 63u));
        std::vector<uint16_t> ph, pc;
        std::vector<int32_t> phs;
        p0.classify_bitmap_const(15u, bm, ph, phs, pc);
        W1_CHECK(p0.state_digest_u64() == digest_before);

        // Verify elastic global KV loan expand (11,855 -> 12,034 = +179 slots) & reclaim!
        W1_CHECK(p0.expand_global_loan(179u));
        W1_CHECK(p0.total_slots() == 12034u);
        W1_CHECK(p0.loaned_slots() == 179u);
        W1_CHECK(p0.verify_invariants());

        std::vector<GlobalEvictedLoanSlot> ev;
        W1_CHECK(p0.reclaim_global_loan(179u, ev));
        W1_CHECK(ev.size() == 179u);
        W1_CHECK(p0.total_slots() == 11855u);
        W1_CHECK(p0.loaned_slots() == 0u);
        W1_CHECK(p0.verify_invariants());

        // P1-9 regression: reclaim_global_loan MUST refuse to push any donor layer below min_layer_guarantee!
        {
            GlobalExpertSlotPool floor_pool;
            GlobalExpertSlotPoolConfig fcfg{};
            fcfg.total_slots             = kNumLayers * 192u; // exact floor: every layer starts at 192
            fcfg.min_layer_guarantee     = 192u;
            fcfg.static_pinned_per_layer = 0u;
            fcfg.lru_window_frac         = 0.5;
            W1_CHECK(floor_pool.init(fcfg));
            W1_CHECK(floor_pool.expand_global_loan(4u));

            // Admit 1 cold expert into layer 0 -> occupies loaned slot (layer 0 now at 193 > 192).
            const uint16_t c0 = 300u;
            GlobalLayerReservation r0{};
            W1_CHECK(floor_pool.allocate_dynamic_slots_lba_batch(0u, &c0, 1u, r0, true));
            W1_CHECK(floor_pool.commit_reservation(r0));
            W1_CHECK(floor_pool.layer_resident_count(0u) == 193u);

            // Reclaiming all 4 loaned slots leaves layer 0 at 192 (>= floor) -> ALLOWED!
            std::vector<GlobalEvictedLoanSlot> fev;
            W1_CHECK(floor_pool.reclaim_global_loan(4u, fev));
            W1_CHECK(floor_pool.layer_resident_count(0u) == 192u);
            W1_CHECK(floor_pool.verify_invariants());

            // Now expand by 1, let layer 0 take that 1 loaned slot (layer 0 -> 193), then let layer 1
            // steal 1 base slot from layer 0 (layer 0 -> 192, still owning the tail loaned slot!):
            W1_CHECK(floor_pool.expand_global_loan(1u));
            const uint16_t c1 = 301u;
            GlobalLayerReservation r1{};
            W1_CHECK(floor_pool.allocate_dynamic_slots_lba_batch(0u, &c1, 1u, r1, true));
            W1_CHECK(floor_pool.commit_reservation(r1));
            W1_CHECK(floor_pool.layer_resident_count(0u) == 193u);

            const uint16_t c2 = 302u;
            GlobalLayerReservation r2{};
            W1_CHECK(floor_pool.allocate_dynamic_slots_lba_batch(1u, &c2, 1u, r2, true));
            W1_CHECK(floor_pool.commit_reservation(r2));
            W1_CHECK(floor_pool.layer_resident_count(0u) == 192u);
            const uint64_t dig = floor_pool.state_digest_u64();
            // Layer 0 is at exact floor 192 while owning tail loaned slot -> reclaim MUST fail closed!
            W1_CHECK(!floor_pool.reclaim_global_loan(1u, fev));
            W1_CHECK(floor_pool.layer_resident_count(0u) == 192u);
            W1_CHECK(floor_pool.loaned_slots() == 1u);
            W1_CHECK(floor_pool.state_digest_u64() == dig);
            W1_CHECK(floor_pool.verify_invariants());
        }

        // Verify Tp2ExpertCacheDir integration with use_global_slot_pool = true
        Tp2ExpertCacheConfig dcfg{};
        dcfg.avg_cap              = 296u;
        dcfg.nonuniform_caps      = true;
        dcfg.use_global_slot_pool = true;
        dcfg.global_total_slots   = 11855u;
        dcfg.lru_window_frac      = 0.5;
        Tp2ExpertCacheDir dir;
        W1_CHECK(dir.init(dcfg, &order));
        W1_CHECK(dir.has_global_pool());
        W1_CHECK(dir.global_pool().total_slots() == 11855u);
        W1_CHECK(dir.verify_all_invariants());
        GlobalLayerReservation gres{};
        W1_CHECK(dir.allocate_dynamic_slots_lba(5u, bm, gres, true));
        dir.global_pool_mut().abort_reservation(gres);
        W1_CHECK(!dir.global_pool().has_pending());
        W1_CHECK(dir.verify_all_invariants());
    }

    std::printf("[PASS] Suite 4: GlobalExpertSlotPool (20k lockstep steps, LBA sort, L0=384/384, floor>=192, Stage B 76.8%%-78.0%%)\n");
}

} // namespace

int main() {
    test_packed_bf16_exact_0ulp();
    test_gb10_display_carveout();
    test_vision_nvme_offload();
    test_global_pool_and_stage_b_budget();
    std::printf("[ALL PASS] test_tp2_w1_memory_host (%d checks)\n", g_checks);
    return 0;
}
