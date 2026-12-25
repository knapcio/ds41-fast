// tests/test_p21b_prefill_mhc_host.cpp — Pass 21B Prefill mHC + Zero-Unpack Host Unit Tests
// Verifies env-flag parsing, dispatch gates, scratch/alignment math, Knuth TwoSum exact
// parity vs FP64 (including high-dynamic-range & near-subnormal inputs), FP32->3xBF16 split
// exact reconstruction, and Zero-Unpack Direct MoE-AG [A|B] row/offset layout math.

#include "ds41_config.h"
#include "ds41_longctx_decode.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_scratch_arena.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void host_twosum_f32(float& s, float& e, float x) {
    const float t = s + x;
    const float v = t - s;
    const float err = (s - (t - v)) + (x - v);
    s = t;
    e += err;
}

bool bf16_unsafe_for_twosum(uint16_t b) {
    const uint32_t a = static_cast<uint32_t>(b) & 0x7FFFu;
    return (a != 0u) && ((a - 0x2080u) >= 0x3F00u);
}

void test_env_and_constants() {
    using namespace ds41::prefill_p21b;

    CHECK(kHidden5120 == 5120, "H == 5120");
    CHECK(kMoeAgLegacyRowBytes == 5328, "MoeAgLegacyRowBytes == 5328");
    CHECK(kMoeAgRowBytes == 5376, "MoeAgRowBytes == 5376 (Pass 24C 128B L2-line aligned)");
    CHECK(kMoeAgScaleOffset == 5120, "MoeAgScaleOffset == 5120");
    CHECK(kMoeAgEidsOffset == 5280, "MoeAgEidsOffset == 5280");
    CHECK(kMoeAgRwOffset == 5304, "MoeAgRwOffset == 5304");
    CHECK(kHcFnHiloScratchBytes == 80u * 2304u * 16u, "hc_fn scratch == 2.8125 MiB");
    CHECK((kMoeAgRowBytes % 128) == 0, "5376 is 128B L2-line aligned");
    CHECK((kMoeAgRowBytes % 16) == 0, "5376 is 16B aligned");
    CHECK((kMoeAgScaleOffset % 16) == 0, "5120 is 16B aligned");
    CHECK((kMoeAgEidsOffset % 16) == 0, "5280 is 16B aligned");

    CHECK(parse_p21b_flag(nullptr, true) == true, "nullptr default true");
    CHECK(parse_p21b_flag(nullptr, false) == false, "nullptr default false");
    CHECK(parse_p21b_flag("", true) == true, "empty default true");
    CHECK(parse_p21b_flag("1", false) == true, "1 -> true");
    CHECK(parse_p21b_flag("true", false) == true, "true -> true");
    CHECK(parse_p21b_flag("0", true) == false, "0 -> false");
    CHECK(parse_p21b_flag("false", true) == false, "false -> false");
    CHECK(parse_p21b_flag("FALSE", true) == false, "FALSE -> false");
    CHECK(parse_p21b_flag("no", true) == false, "no -> false");
    CHECK(parse_p21b_flag("No", true) == false, "No -> false");
    CHECK(parse_mhc_w1(nullptr) == kMhcW1Default && parse_mhc_w1("") == kMhcW1Default && kMhcW1Default == 15, "W=1 mHC default");
    CHECK(parse_mhc_w1("0") == 0 && parse_mhc_w1("1") == 1 && parse_mhc_w1("3") == 3 && parse_mhc_w1("7") == 7 &&
              parse_mhc_w1("15") == 15, "W=1 mHC modes");
    CHECK(parse_mhc_w1("2") == kMhcW1Frame && parse_mhc_w1("4") == 0 && parse_mhc_w1("14") == kMhcW1Frame,
          "one pass over h4 and BF16 need P21B");
    CHECK(parse_mhc_w1("16") == 0 && parse_mhc_w1("-1") == 0 && parse_mhc_w1("7x") == 0 && parse_mhc_w1("on") == 0 &&
              parse_mhc_w1("99999999999") == 0,
          "a malformed W=1 mHC value enables nothing");
}

void test_mhc_p21b_policy() {
    using namespace ds41::prefill_p21b;

    // Grid sizing matches p13e: full tiles = ceil(M/16), balanced waves <= cap
    CHECK(mhc_p21b_grid(1, 48, 1) == 1, "M=1 -> 1 CTA");
    CHECK(mhc_p21b_grid(16, 48, 1) == 1, "M=16 -> 1 CTA");
    CHECK(mhc_p21b_grid(17, 48, 1) == 2, "M=17 -> 2 CTAs");
    CHECK(mhc_p21b_grid(1024, 48, 1) == 64, "M=1024 -> 64 CTAs (<= 96)");
    CHECK(mhc_p21b_grid(2048, 48, 1) == 64, "M=2048 wxn=1 -> 128 tiles / 2 waves = 64 CTAs");
    CHECK(mhc_p21b_grid(2048, 48, 0) == 64, "M=2048 wxn=0 -> 64 CTAs");
    CHECK(mhc_p21b_grid(4096, 48, 0) == 43, "M=4096 wxn=0 -> cap=48 -> 256/6=43 CTAs");
    CHECK(mhc_p21b_grid(4096, 48, 1) == 86, "M=4096 wxn=1 -> cap=96 -> 256/3=86 CTAs");

    // Scratch byte computation
    CHECK(mhc_p21b_x_scratch_bytes(64, 5120) == 64u * 16u * 5120u * 2u, "64 CTAs -> 10.48576 MiB");
    CHECK(mhc_p21b_x_scratch_bytes(0, 5120) == 0u, "grid=0 -> 0 B");

    // Dispatch gate
    CHECK(should_use_mhc_p21b(true, 2048, 5120, true, true), "valid 2048/5120");
    CHECK(!should_use_mhc_p21b(false, 2048, 5120, true, true), "disabled");
    CHECK(!should_use_mhc_p21b(true, 0, 5120, true, true), "M=0");
    CHECK(!should_use_mhc_p21b(true, 2048, 4096, true, true), "H!=5120");
    CHECK(!should_use_mhc_p21b(true, 2048, 5120, false, true), "no hilo/scratch");
    CHECK(!should_use_mhc_p21b(true, 2048, 5120, true, false), "norm not BF16");
}

void test_zero_unpack_policy() {
    using namespace ds41::prefill_p21b;

    const uintptr_t p_a = 0x100000u;
    const uintptr_t p_b = 0x200000u;
    CHECK(should_use_zero_unpack(true, true, true, true, true, 8192, 8192, 5120, p_a, p_b),
          "16K H16 valid");
    CHECK(should_use_zero_unpack(true, true, true, true, true, 8192, 8189, 5120, p_a, p_b),
          "odd Mb valid (contiguous rows 0..Mb-1 in moe_ag_buf)");
    CHECK(!should_use_zero_unpack(false, true, true, true, true, 8192, 8192, 5120, p_a, p_b),
          "disabled");
    CHECK(!should_use_zero_unpack(true, false, true, true, true, 8192, 8192, 5120, p_a, p_b),
          "requires direct_moe_ag");
    CHECK(!should_use_zero_unpack(true, true, false, true, true, 8192, 8192, 5120, p_a, p_b),
          "requires hybrid_16k");
    CHECK(!should_use_zero_unpack(true, true, true, false, true, 8192, 8192, 5120, p_a, p_b),
          "requires w1w3_direct_ok");
    CHECK(!should_use_zero_unpack(true, true, true, true, false, 8192, 8192, 5120, p_a, p_b),
          "requires shared_strided_ok");
    CHECK(!should_use_zero_unpack(true, true, true, true, true, 8192, 8192, 4096, p_a, p_b),
          "H != 5120");
    CHECK(!should_use_zero_unpack(true, true, true, true, true, 8192, 8192, 5120, 0u, p_b),
          "null ag_a");
    CHECK(!should_use_zero_unpack(true, true, true, true, true, 8192, 8192, 5120, p_a + 8u, p_b),
          "unaligned ag_a");
    CHECK(!should_use_zero_unpack(true, true, true, true, true, 8192, 8192, 5120, p_a, p_b + 4u),
          "unaligned ag_b");

    // Verify can_use_moe_tma_w1w3 accepts moe_ag_buf + kMoeAgScaleOffset (16B aligned)
    CHECK(ds41::prefill_moe_tma::can_use_moe_tma_w1w3(
              16384, 5120, 576, true, false, -1, p_a, p_a + kMoeAgScaleOffset, 128),
          "TMA W1W3 accepts moe_ag_buf + 5120 scale offset");

    // Verify row byte offset math for [A | B] split
    CHECK(compute_zero_unpack_row_offset_bytes(0) == 0, "row 0 offset");
    CHECK(compute_zero_unpack_row_offset_bytes(1) == 5376, "row 1 offset");
    CHECK(compute_zero_unpack_row_offset_bytes(8191) == 8191 * 5376, "row 8191 offset");
}

void test_fp32_3xbf16_split_exact() {
    // Verify 3xBF16 split used by `rt_mhc_presplit_hc_fn_f32_p21b_kernel` reconstructs
    // arbitrary normal FP32 values to exact 24-bit mantissa (0 ULP in FP32!).
    std::mt19937 rng(21021);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    for (int i = 0; i < 4096; ++i) {
        const float w = dist(rng);
        const uint16_t hi = f32_to_bf16_rn(w);
        const float r1 = w - bf16_to_f32(hi);
        const uint16_t mid = f32_to_bf16_rn(r1);
        const float r2 = r1 - bf16_to_f32(mid);
        const uint16_t lo = f32_to_bf16_rn(r2);
        const float recon = bf16_to_f32(hi) + (bf16_to_f32(mid) + bf16_to_f32(lo));
        uint32_t uw = 0, ur = 0;
        std::memcpy(&uw, &w, 4);
        std::memcpy(&ur, &recon, 4);
        CHECK(uw == ur, "3xBF16 split reconstructs FP32 to 0 ULP");
        if (uw != ur) break;
    }
}

void test_twosum_vs_fp64_rsqrt_exact() {
    // Verify standalone MODE=2 Knuth TwoSum + unsafe-exponent FP64 fallback matches pure
    // FP64 accumulation to 0 ULP on rsqrt(sum/N + eps), even on extreme dynamic ranges!
    std::mt19937 rng(424242);
    std::normal_distribution<float> norm(0.0f, 2.5f);
    constexpr int H4 = 20480;
    constexpr float eps = 1e-6f;

    for (int trial = 0; trial < 32; ++trial) {
        std::vector<uint16_t> vals(H4);
        for (int i = 0; i < H4; ++i) {
            float v = norm(rng);
            if (trial == 30 && (i % 1024 == 0)) v = 1e20f;       // huge -> triggers FP64 fallback
            if (trial == 31 && (i % 1024 == 0)) v = 1e-25f;      // tiny -> triggers FP64 fallback
            vals[i] = f32_to_bf16_rn(v);
        }

        double ref_sum = 0.0;
        double fast_sum = 0.0;
        for (int blk = 0; blk < H4; blk += 32) {
            float hi = 0.0f, lo = 0.0f;
            double ext = 0.0;
            for (int j = 0; j < 32; ++j) {
                const uint16_t b = vals[blk + j];
                const float f = bf16_to_f32(b);
                ref_sum += static_cast<double>(f) * static_cast<double>(f);
                if (!bf16_unsafe_for_twosum(b)) {
                    host_twosum_f32(hi, lo, f * f);
                } else {
                    ext += static_cast<double>(f) * static_cast<double>(f);
                }
            }
            fast_sum += (static_cast<double>(hi) + static_cast<double>(lo)) + ext;
        }
        const float r_ref = static_cast<float>(1.0 / std::sqrt(ref_sum / static_cast<double>(H4) + static_cast<double>(eps)));
        const float r_fast = static_cast<float>(1.0 / std::sqrt(fast_sum / static_cast<double>(H4) + static_cast<double>(eps)));
        uint32_t u0 = 0, u1 = 0;
        std::memcpy(&u0, &r_ref, 4);
        std::memcpy(&u1, &r_fast, 4);
        CHECK(u0 == u1, "TwoSum+fallback rsqrt matches pure FP64 to 0 ULP");
        if (u0 != u1) break;
    }
}

void test_packed_csr_ab_offset_math() {
    using namespace ds41::prefill_p21b;
    // Verify packed [A | B] CSR extraction matches contiguous [eids_a, rw_a] + [eids_b, rw_b].
    const int Ma = 37;
    const int Mb = 29;
    std::vector<uint8_t> ag_a(static_cast<size_t>(Ma) * kMoeAgRowBytes, 0);
    std::vector<uint8_t> ag_b(static_cast<size_t>(Mb) * kMoeAgRowBytes, 0);
    std::vector<int32_t> eids_a(Ma * 6), eids_b(Mb * 6);
    std::vector<float> rw_a(Ma * 6), rw_b(Mb * 6);

    for (int t = 0; t < Ma; ++t) {
        uint8_t* row = ag_a.data() + compute_zero_unpack_row_offset_bytes(t);
        for (int s = 0; s < 6; ++s) {
            const int32_t e = (t * 7 + s * 13) % 384;
            const float w = 0.1f + 0.05f * static_cast<float>(s);
            eids_a[t * 6 + s] = e;
            rw_a[t * 6 + s] = w;
            std::memcpy(row + kMoeAgEidsOffset + s * 4, &e, 4);
            std::memcpy(row + kMoeAgRwOffset + s * 4, &w, 4);
        }
    }
    for (int t = 0; t < Mb; ++t) {
        uint8_t* row = ag_b.data() + compute_zero_unpack_row_offset_bytes(t);
        for (int s = 0; s < 6; ++s) {
            const int32_t e = (t * 11 + s * 17 + 3) % 384;
            const float w = 0.2f + 0.03f * static_cast<float>(s);
            eids_b[t * 6 + s] = e;
            rw_b[t * 6 + s] = w;
            std::memcpy(row + kMoeAgEidsOffset + s * 4, &e, 4);
            std::memcpy(row + kMoeAgRwOffset + s * 4, &w, 4);
        }
    }

    for (int i = 0; i < Ma * 6; ++i) {
        const int tok = i / 6, slot = i % 6;
        int32_t e = -1;
        float w = 0.0f;
        std::memcpy(&e, ag_a.data() + static_cast<size_t>(tok) * kMoeAgRowBytes + kMoeAgEidsOffset + slot * 4, 4);
        std::memcpy(&w, ag_a.data() + static_cast<size_t>(tok) * kMoeAgRowBytes + kMoeAgRwOffset + slot * 4, 4);
        CHECK(e == eids_a[i] && w == rw_a[i], "packed A eids/rw exact");
    }
    for (int i = 0; i < Mb * 6; ++i) {
        const int tok = i / 6, slot = i % 6;
        int32_t e = -1;
        float w = 0.0f;
        std::memcpy(&e, ag_b.data() + static_cast<size_t>(tok) * kMoeAgRowBytes + kMoeAgEidsOffset + slot * 4, 4);
        std::memcpy(&w, ag_b.data() + static_cast<size_t>(tok) * kMoeAgRowBytes + kMoeAgRwOffset + slot * 4, 4);
        CHECK(e == eids_b[i] && w == rw_b[i], "packed B eids/rw exact");
    }
}

} // namespace

// The scratch of P21B on one rank is d_o_local_, 16 MiB with DS41_SCRATCH_FIT. It holds the pre-mix of every grid, and in
// the arena it is clear of what the shared expert and the CSR of the layer before have there. The other inputs of the
// kernel (d_sub_out_, the frames, d_h4_*) are not in the arena.
void test_one_rank_scratch() {
    namespace sa = ds41::scratch_arena;
    namespace p21b = ds41::prefill_p21b;
    struct Bf16 { uint16_t raw; };
    using Ptrs = sa::RuntimeScratchPtrs<Bf16, ds41::longctx::PackedIndexQuery>;
    const auto no_alloc = [](auto**, size_t, const char*) { return false; };
    size_t most = 0u;
    for (const size_t max_m : {size_t{1024}, size_t{4096}, size_t{8192}, size_t{16384}}) {
        for (const size_t slots : {size_t{1}, size_t{16}, size_t{64}}) {
            for (const bool fit : {true, false}) {
                const auto d = sa::make_runtime_scratch_dims(max_m, slots, 327680u, 1u, 0u, ds41::kMoeInterSize, ds41::kHiddenSize, fit);
                sa::ScratchArena a{};
                Ptrs p{};
                CHECK(sa::bind_runtime_scratch_arena(a, d, p, no_alloc) &&
                      a.begin_bind(reinterpret_cast<uint8_t*>(uintptr_t{1} << 40)) &&
                      sa::bind_runtime_scratch_arena(a, d, p, no_alloc), "arena of one rank");
                const size_t have = d.o_local_rows * d.heads_local * d.head_dim * sizeof(Bf16);
                size_t need = 0u;
                for (int rows = p21b::kMhcW1MinRows; rows <= static_cast<int>(max_m); ++rows) {
                    for (const int x : {0, 1}) {
                        const int grid = p21b::mhc_p21b_grid(rows, 48, x);
                        CHECK(p21b::mhc_p21b_x_scratch_fits(have, grid, ds41::kHiddenSize), "P21B scratch of one rank");
                        need = std::max(need, p21b::mhc_p21b_x_scratch_bytes(grid, ds41::kHiddenSize));
                    }
                }
                most = std::max(most, need);
                const auto lo = reinterpret_cast<uintptr_t>(p.o_local), hi = lo + need;
                const auto clear = [&](const auto* q, size_t n) {
                    const auto at = reinterpret_cast<uintptr_t>(q);
                    return at + n * sizeof(*q) <= lo || at >= hi;
                };
                CHECK(clear(p.shared_gate, d.max_m * d.shared_inter_max) && clear(p.shared_act, d.max_m * d.shared_inter_max) &&
                      clear(p.shared_out, d.max_m_pad4 * d.hidden_size) && clear(p.shared_up, d.max_m * d.shared_inter_max) &&
                      clear(p.moe_out_band, d.max_m * 1024u), "P21B scratch against the experts");
            }
        }
    }
    CHECK(most == size_t{96} * 16u * 5120u * 2u, "largest P21B scratch");
    CHECK(!p21b::mhc_p21b_x_scratch_fits(most - 1u, 96, 5120) && p21b::mhc_p21b_x_scratch_fits(most, 96, 5120) &&
          !p21b::mhc_p21b_x_scratch_fits(0u, 1, 5120) && !p21b::mhc_p21b_x_scratch_fits(most, 0, 5120), "too small a scratch");
}

int main() {
    test_env_and_constants();
    test_mhc_p21b_policy();
    test_zero_unpack_policy();
    test_fp32_3xbf16_split_exact();
    test_twosum_vs_fp64_rsqrt_exact();
    test_packed_csr_ab_offset_math();
    test_one_rank_scratch();

    if (g_failures > 0) {
        std::fprintf(stderr, "test_p21b_prefill_mhc_host FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_p21b_prefill_mhc_host PASS\n");
    return 0;
}
