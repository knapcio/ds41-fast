// tests/test_tp2_kernels_host.cpp — Host verification for TP=2 (I_rank=1152,
//   H_local=32, V_local=64640, W=2) kernel geometry, SMEM/occupancy budgets,
//   36-block scale packing/decoding, mHC/sharded-read/Direct-MR/LM-head
//   invariants, P43A<1152> 48-SM scheduling bijection, and 0-ULP Split-Dispatch
//   Hybrid RAM + NVMe MoE canonical combine & prefill bank sweep planning.

#include "ds41_config.h"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_dspark_head_g16.hpp"
#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_inline_w2_scales.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_tp2_doorbell_abi.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

static uint32_t f32_bits(float x) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

static void test_geom_and_smem_budgets() {
    namespace w2 = ds41::moe_w2;
    namespace lpt = ds41::decode_moe_lpt;
    namespace dsm3 = ds41::dspark_moe_m3;
    namespace p24d = ds41::prefill_w1w3_p24d;
    namespace pm = ds41::prefill_moe;

    // 1. Width-1152 kernel & policy gates unlocked directly for W=2!
    static_assert(w2::kTp2InterPerRank == 1152);
    assert(w2::p13c_width(1152));
    assert(w2::lpt_width(1152));
    assert(w2::dspark_width(1152));
    assert(w2::p13c_kernel_width(1152));
    assert(w2::lpt_kernel_width(1152));
    assert(w2::dspark_kernel_width(1152));
    assert(pm::has_tile_kernels(1152));
    assert(pm::has_tile_kernel_inst(1152));
    assert(pm::tile_world(1152) == 2);
    assert(pm::tile_kernel_world(1152) == 2);
    {
        int dispatched = 0;
        pm::with_tile_width(1152, [&](auto w) { dispatched = decltype(w)::value; });
        assert(dispatched == 1152);
        pm::with_tile_width(768, [&](auto w) { dispatched = decltype(w)::value; });
        assert(dispatched == 768);
        pm::with_tile_width(576, [&](auto w) { dispatched = decltype(w)::value; });
        assert(dispatched == 576);
    }
    // pair_out_rows(1152) must cap prefill rows identically to 576 / 768 (no OOM bloat!)
    assert(w2::pair_out_rows(1152, 4096, 6, 5120) == w2::pair_out_rows(576, 4096, 6, 5120));
    assert(w2::pair_out_rows(1152, 4096, 6, 5120) < 4096 * 6);

    // TP=2 policy enables split_prefill, w1w3_pipe, lpt_moe, dspark_fast_moe, c1_t1 (only 8 four-rank features off)
    {
        const auto p2 = ds41::tp::tp_feature_policy(2);
        assert(p2.split_prefill);
        assert(p2.w1w3_pipe);
        assert(p2.lpt_moe);
        assert(p2.dspark_fast_moe);
        assert(p2.c1_t1);
        assert(ds41::tp::num_features_off(p2) == 8);
        assert(ds41::tp::num_features_off(ds41::tp::tp_feature_policy(3)) == 11);
        assert(ds41::tp::num_features_off(ds41::tp::tp_feature_policy(4)) == 0);
    }
    // Prefill P24A<1152> & W1W3_PIPE<1152> policy gates unlocked
    assert(ds41::prefill_p24a::prefill_w2_width_ok(1152, true));
    assert(!ds41::prefill_p24a::prefill_w2_width_ok(1152, false));
    assert(ds41::prefill_p24a::can_use_w2_p24a_fused_shared(
        true, true, true, true, false, 0, 1024, 5120, 1152, 5120, 1152,
        0x1000u, 0x2000u, 0x3000u, 0x4000u, 1152));
    {
        int p24a_w = 0;
        ds41::prefill_p24a::dispatch_p24a_band(true, false, false, 1152,
            [&](auto, auto, auto, auto w) { p24a_w = decltype(w)::value; });
        assert(p24a_w == 1152);
    }

    // 2. Geom<1152>: K_CHUNK=576 staging (2 chunks x 18 blocks = 36 blocks total)
    using G1152 = w2::Geom<1152>;
    static_assert(G1152::kChunkDim == 576);
    static_assert(G1152::kNumChunks == 2);
    static_assert(G1152::kTotalBlks == 36);
    static_assert(G1152::kBlks == 18);
    static_assert(G1152::kSfWords == 5);
    static_assert(G1152::kAStride == 40);
    static_assert(G1152::kBStride == 19);
    static_assert(G1152::kBurstU4 == 576);
    static_assert(G1152::kBurstIters == 5);
    static_assert(G1152::kCtasHalfM == 4);
    static_assert(G1152::kCtasSub1 == 4);
    static_assert(G1152::kCtasSub2 == 3);

    // Verify burst_row covers every (r, kb) in [0..31] x [0..17] bijectively.
    std::array<std::array<int, 18>, 32> seen{};
    for (int u = 0; u < G1152::kBurstU4; ++u) {
        const int r = G1152::burst_row(u);
        const int kb = u - r * G1152::kBlks;
        assert(r >= 0 && r < 32 && kb >= 0 && kb < 18);
        assert(seen[static_cast<size_t>(r)][static_cast<size_t>(kb)] == 0);
        seen[static_cast<size_t>(r)][static_cast<size_t>(kb)] = 1;
    }
    for (int r = 0; r < 32; ++r) {
        for (int kb = 0; kb < 18; ++kb) assert(seen[static_cast<size_t>(r)][static_cast<size_t>(kb)] == 1);
    }

    // Verify XOR swizzle collision-freedom on chunk activations (36 uint4 cols, stride 40).
    for (int mr = 0; mr < 32; ++mr) {
        std::array<int, G1152::kAStride> slot_hit{};
        for (int c16 = 0; c16 < 36; ++c16) {
            const int swz = c16 ^ (mr & 7);
            assert(swz >= 0 && swz < G1152::kAStride);
            assert(slot_hit[static_cast<size_t>(swz)] == 0);
            slot_hit[static_cast<size_t>(swz)] = 1;
        }
    }

    // 3. p13c / LPT / DSpark / Split-MoE SMEM budgets strictly <= 32 KiB (>= 3 CTAs/SM)
    assert(G1152::smem_bytes(8) == 16332 && G1152::smem_bytes(8) <= 32768);
    assert(G1152::smem_bytes(16) == 21652 && G1152::smem_bytes(16) <= 32768);
    assert(G1152::smem_bytes(32) == 32292 && G1152::smem_bytes(32) <= 32768);
    assert(G1152::smem_bytes(8) * G1152::kCtasHalfM <= w2::kSmemPerSm);
    assert(G1152::smem_bytes(16) * G1152::kCtasSub1 <= w2::kSmemPerSm);
    assert(G1152::smem_bytes(32) * G1152::kCtasSub2 <= w2::kSmemPerSm);

    static_assert(lpt::detail::kLay<1152> == 576);
    static_assert(lpt::detail::kSfW<1152> == 5);
    static_assert(lpt::detail::kLptThreeCtaBytes<false, lpt::detail::kLay<1152>> <= 32768);
    static_assert(lpt::detail::kLptThreeCtaBytes<true, lpt::detail::kLay<1152>> <= 32768);
    constexpr size_t kLpt1152M16 = lpt::detail::kLptThreeCtaBytes<false, lpt::detail::kLay<1152>>;
    constexpr size_t kLpt1152M32 = lpt::detail::kLptThreeCtaBytes<true, lpt::detail::kLay<1152>>;
    assert(kLpt1152M16 * 3 <= w2::kSmemPerSm);
    assert(kLpt1152M32 * 3 <= w2::kSmemPerSm);

    // DSpark M3 compact W2 at width 1152: chunked to 18 blocks -> exact 576 SMEM footprint
    assert(dsm3::compact_w2_ctas_per_sm(8, 1152) == 4);
    assert(dsm3::compact_w2_ctas_per_sm(16, 1152) == 3);
    assert(dsm3::compact_w2_smem_bytes(8, 1152) == dsm3::compact_w2_smem_bytes(8, 576));
    assert(dsm3::compact_w2_smem_bytes(16, 1152) == dsm3::compact_w2_smem_bytes(16, 576));
    assert(dsm3::compact_w2_smem_bytes(8, 1152) * 4 <= w2::kSmemPerSm);
    assert(dsm3::compact_w2_smem_bytes(16, 1152) * 3 <= w2::kSmemPerSm);

    // Prefill P24A<1152> SMEM calculation (64 KiB dynamic + static):
    //   dyn_p24a_w2 (65,536 B) + smSFA[9][128] (4,608 B) + smSFB[9][256] (9,216 B) +
    //   sm_tok[128] (512 B) + sm_slot[128] (128 B) + scalars (48 B) = 80,048 B (~78.2 KiB <= 99 KiB)
    constexpr size_t kP24a1152SmemEst =
        65536u + 9u * 128u * 4u + 9u * 256u * 4u + 128u * 5u + 48u;
    static_assert(kP24a1152SmemEst == 80048u && kP24a1152SmemEst <= 99u * 1024u,
                  "P24A<1152> SMEM must stay <= 99 KiB");

    // P43A<1152> gate: exact 6 N panels x 8 M tiles = 48 SMs (both use_p43a and alias!)
    assert(p24d::compute_n_tiles_192(1152) == 6);
    assert(p24d::use_p43a(4096, 5120, 1152, false, 1, -1));
    assert(p24d::use_p43a(32768, 5120, 1152, false, 1, -1));
    assert(!p24d::use_p43a(2048, 5120, 1152, false, 1, -1));
    assert(p24d::use_p43a_for_width(4096, 5120, 1152, false, 1, -1));
    assert(p24d::use_p43a_for_width(32768, 5120, 1152, false, 1, -1));
    assert(!p24d::use_p43a_for_width(2048, 5120, 1152, false, 1, -1));
}

static void test_p43a_1152_bijection() {
    namespace p24d = ds41::prefill_w1w3_p24d;
    constexpr int kE = ds41::kNumRoutedExperts;
    constexpr int kNT = 6; // 1152 / 192

    std::mt19937 rng(20261223u);
    for (int M : {4096, 8192, 16384, 32768}) {
        // Test both skewed Zipf-like counts and uniform counts
        for (int skew = 0; skew < 2; ++skew) {
            std::vector<int32_t> offs(kE + 1, 0);
            int rem = M * 6;
            for (int e = 0; e < kE; ++e) {
                int c = 0;
                if (e == kE - 1) {
                    c = rem;
                } else if (skew == 0) {
                    c = rem / (kE - e);
                } else {
                    const int hot = (e < 8) ? (rem / 10) : static_cast<int>(rng() % static_cast<uint32_t>(std::max(1, rem / (kE - e) * 2)));
                    c = std::min(rem, hot);
                }
                offs[static_cast<size_t>(e + 1)] = offs[static_cast<size_t>(e)] + c;
                rem -= c;
            }

            const int cap = p24d::compute_max_work_items(M, 1152, kE, 1);
            std::vector<p24d::P24dWorkItem> items(static_cast<size_t>(cap));
            int n_work = 0;
            // Verify P43A emits exact bijection over every (ei, m_tile, n_panel) for width 1152
            int expected_work = 0;
            for (int e = 0; e < kE; ++e) {
                const int cnt = offs[static_cast<size_t>(e + 1)] - offs[static_cast<size_t>(e)];
                expected_work += p24d::work_count_96(cnt, kNT, false, 1);
            }
            n_work = p24d::build_work_96(offs.data(), kE, kNT, cap, false, items.data(), 1);
            assert(n_work == expected_work);
            assert(n_work <= cap);

            // Verify every single (e, m_off, nt) appears once and only once
            std::vector<int> per_e_n(static_cast<size_t>(kE) * kNT, 0);
            for (int i = 0; i < n_work; ++i) {
                const auto& it = items[static_cast<size_t>(i)];
                assert(it.ei < kE && it.nt < kNT);
                const int cnt = offs[static_cast<size_t>(it.ei + 1)] - offs[static_cast<size_t>(it.ei)];
                const int m0 = it.m_off & ~3;
                assert(m0 >= 0 && m0 < cnt);
                per_e_n[static_cast<size_t>(it.ei) * kNT + it.nt] += 1;
            }
            for (int e = 0; e < kE; ++e) {
                const int cnt = offs[static_cast<size_t>(e + 1)] - offs[static_cast<size_t>(e)];
                const int tiles = (cnt > 0) ? (1 + (cnt - 1) / p24d::kW1W3P24dMTile) : 0;
                for (int n = 0; n < kNT; ++n) {
                    assert(per_e_n[static_cast<size_t>(e) * kNT + n] == tiles);
                }
            }
        }
    }
}

static void test_36blk_scales_and_inline64() {
    namespace iw2 = ds41::inline_w2;
    namespace split = ds41::tp2_split_moe;

    // 1. 64-bit inline descriptor pack36 / decode36 / unpack36_inline_chunk round-trip
    std::mt19937_64 rng(0x1152BEEFull);
    for (int trial = 0; trial < 2000; ++trial) {
        const uint8_t base = static_cast<uint8_t>(rng() & 0xFEu); // base <= 254 so base+1 fits u8
        const uint64_t bits = rng() & ((1ull << 36) - 1ull);
        uint64_t desc = 0ull;
        assert(iw2::pack36(base, bits, desc));
        assert(iw2::is_inline64(desc));

        uint8_t dec_row[36]{};
        assert(iw2::decode36(desc, dec_row));
        for (int b = 0; b < 36; ++b) {
            const uint8_t exp = static_cast<uint8_t>(base + ((bits >> b) & 1ull));
            assert(dec_row[b] == exp);
        }

        // Also test encode36 round-trip from raw 36-byte row
        uint64_t enc_desc = 0ull;
        assert(iw2::encode36(dec_row, /*offset=*/1234u, enc_desc));
        assert(iw2::is_inline64(enc_desc));

        for (int kc = 0; kc < 2; ++kc) {
            uint32_t w[5]{};
            iw2::unpack36_inline_chunk(desc, kc, w[0], w[1], w[2], w[3], w[4]);
            for (int b = 0; b < 18; ++b) {
                const uint8_t got = static_cast<uint8_t>((w[b >> 2] >> ((b & 3) * 8)) & 0xFFu);
                const uint8_t exp = static_cast<uint8_t>(base + ((bits >> (kc * 18 + b)) & 1ull));
                assert(got == exp);
            }
            assert((w[4] >> 16) == 0x7F7Fu);
        }
    }
    // Reject base == 255 with non-zero deltas and deltas >= 2^36
    {
        uint64_t desc = 0ull;
        assert(!iw2::pack36(255u, 1ull, desc));
        assert(!iw2::pack36(120u, 1ull << 36, desc));
    }

    // Canonical `ds41::inline_w2_u64::InlineW2Scale64<36>::encode_from_hybrid` validation:
    // MUST reject corrupt mode > 2, truncated payloads, mode==1 base==255 overflow, and mode==2 base+delta>255!
    {
        namespace u64 = ds41::inline_w2_u64;
        uint64_t word = 0ull;
        // Corrupt mode > 2
        const uint8_t bad_mode3[8] = {3u, 120u, 0u, 0u, 0u, 0u, 0u, 0u};
        assert(!u64::encode_from_hybrid(bad_mode3, 0u, sizeof(bad_mode3), word));
        const uint8_t bad_mode255[8] = {255u, 120u, 0u, 0u, 0u, 0u, 0u, 0u};
        assert(!u64::encode_from_hybrid(bad_mode255, 0u, sizeof(bad_mode255), word));
        // Mode 1 with base == 255 and non-zero delta (uint8 overflow!) -> MUST reject!
        const uint8_t bad_m1_ovf[7] = {1u, 255u, 0x01u, 0u, 0u, 0u, 0u};
        assert(!u64::encode_from_hybrid(bad_m1_ovf, 0u, sizeof(bad_m1_ovf), word));
        // Mode 1 with base == 255 and ALL-ZERO deltas (no overflow) -> valid inline!
        const uint8_t ok_m1_255[7] = {1u, 255u, 0u, 0u, 0u, 0u, 0u};
        assert(u64::encode_from_hybrid(ok_m1_255, 0u, sizeof(ok_m1_255), word));
        assert(u64::is_inline(word));
        // Mode 1 truncated payload (< 7 bytes) -> MUST reject!
        assert(!u64::encode_from_hybrid(ok_m1_255, 0u, 6u, word));
        // Mode 2 with base == 254 and delta == 2 (254+2=256 overflow!) -> MUST reject!
        const uint8_t bad_m2_ovf[11] = {2u, 254u, 0x02u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        assert(!u64::encode_from_hybrid(bad_m2_ovf, 0u, sizeof(bad_m2_ovf), word));
        // Mode 2 valid (no overflow) -> returns true with fallback word!
        const uint8_t ok_m2[11] = {2u, 120u, 0xE4u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        assert(u64::encode_from_hybrid(ok_m2, 0u, sizeof(ok_m2), word));
        assert(!u64::is_inline(word));
        // Mode 0 truncated (< 37 bytes) -> MUST reject!
        const uint8_t bad_m0_short[16] = {0u};
        assert(!u64::encode_from_hybrid(bad_m0_short, 0u, sizeof(bad_m0_short), word));
    }

    // 2. Full 36-block hybrid decoder (raw, mode 0, mode 1 [5 B], mode 2 [9 B])
    constexpr int N = 64;
    std::vector<uint8_t> raw_scales(static_cast<size_t>(N) * 36u);
    std::vector<uint8_t> hyb_blob;
    std::vector<uint32_t> hyb_offs(static_cast<size_t>(N), 0u);

    for (int r = 0; r < N; ++r) {
        hyb_offs[static_cast<size_t>(r)] = static_cast<uint32_t>(hyb_blob.size());
        const int mode = r % 3; // 0=raw, 1=1-bit (5B), 2=2-bit (9B)
        if (mode == 0) {
            hyb_blob.push_back(0u);
            for (int b = 0; b < 36; ++b) {
                const uint8_t s = static_cast<uint8_t>(110u + (rng() % 30u));
                raw_scales[static_cast<size_t>(r) * 36u + b] = s;
                hyb_blob.push_back(s);
            }
        } else if (mode == 1) {
            const uint8_t base = static_cast<uint8_t>(115u + (rng() % 20u));
            hyb_blob.push_back(1u);
            hyb_blob.push_back(base);
            uint64_t bits = 0ull;
            for (int b = 0; b < 36; ++b) {
                const uint64_t d = rng() & 1ull;
                bits |= (d << b);
                raw_scales[static_cast<size_t>(r) * 36u + b] = static_cast<uint8_t>(base + d);
            }
            for (int k = 0; k < 5; ++k) hyb_blob.push_back(static_cast<uint8_t>((bits >> (k * 8)) & 0xFFu));
        } else {
            const uint8_t base = static_cast<uint8_t>(112u + (rng() % 20u));
            hyb_blob.push_back(2u);
            hyb_blob.push_back(base);
            std::array<uint8_t, 9> bytes{};
            for (int b = 0; b < 36; ++b) {
                const uint8_t d = static_cast<uint8_t>(rng() & 3u);
                raw_scales[static_cast<size_t>(r) * 36u + b] = static_cast<uint8_t>(base + d);
                const int bit = b * 2;
                bytes[static_cast<size_t>(bit >> 3)] |= static_cast<uint8_t>(d << (bit & 7));
            }
            for (uint8_t by : bytes) hyb_blob.push_back(by);
        }
    }

    for (int r = 0; r < N; ++r) {
        for (int kc = 0; kc < 2; ++kc) {
            uint32_t out_raw[5]{}, out_hyb[5]{};
            split::decode_row_scales_36_chunk_host(raw_scales.data(), nullptr, r, N, kc, out_raw);
            split::decode_row_scales_36_chunk_host(hyb_blob.data(), hyb_offs.data(), r, N, kc, out_hyb);
            for (int i = 0; i < 5; ++i) assert(out_raw[i] == out_hyb[i]);
            for (int b = 0; b < 18; ++b) {
                const uint8_t got = static_cast<uint8_t>((out_hyb[b >> 2] >> ((b & 3) * 8)) & 0xFFu);
                assert(got == raw_scales[static_cast<size_t>(r) * 36u + kc * 18 + b]);
            }
            assert((out_hyb[4] >> 16) == 0x7F7Fu);
        }
    }
    // OOB row returns neutral 0x7F7F7F7F
    {
        uint32_t oob[5]{};
        split::decode_row_scales_36_chunk_host(hyb_blob.data(), hyb_offs.data(), N, N, 0, oob);
        for (int i = 0; i < 5; ++i) assert(oob[i] == 0x7F7F7F7Fu);
    }
}

static void test_mhc_sharded_directmr_lmhead_attn_tp2() {
    // 1. mHC WholeSumShape<5> (TP=2: 20 splits/rank, 5 whole sums/rank, exact 0-ULP vs FourRankShape)
    namespace mhc = ds41::mhc_sharded;
    using S2 = mhc::WholeSumShape<mhc::kTp2Sums>;
    static_assert(S2::kGroups == 5);
    static_assert(S2::kSplitsLocal == 20);
    static_assert(S2::split_begin(0) == 0 && S2::split_begin(1) == 20);
    static_assert(S2::kSplitsLocal * 2 == mhc::kSplits);
    static_assert(mhc::tp2_qkv_cols() == 896);
    static_assert(mhc::kTp2PayloadBytesPerRow == 480);
    static_assert(mhc::kTp2SlotU16PerRow == 1136);
    assert(mhc::shard_ctas(2, 0) == mhc::kOutBlocks * 20);
    assert(mhc::shard_slot_elems(2, 16, 0u) == 16u * 1136u);

    std::mt19937 rng(0x5A5A2u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, 10> full{};
        for (float& v : full) v = dist(rng);
        float r0[5], r1[5];
        for (int i = 0; i < 5; ++i) { r0[i] = full[static_cast<size_t>(i)]; r1[i] = full[static_cast<size_t>(5 + i)]; }
        const float sum2 = mhc::reduce_two_ranks_to_f32(r0, r1);
        // Must be bit-identical to ascending 10-sum accumulation matching FourRankShape & WholeSumShape<3/4>
        float ref = 0.0f;
        for (int i = 0; i < 10; ++i) ref = mhc::add_rn_f32(ref, full[static_cast<size_t>(i)]);
        assert(f32_bits(sum2) == f32_bits(ref));
    }

    // 2. Sharded reads W=2 geometry across Q/K/V/O/H/Wo dimensions
    for (int total : {640, 256, 5120, 25600}) {
        const auto r0 = ds41::sharded::row_shard(total, 0, 2);
        const auto r1 = ds41::sharded::row_shard(total, 1, 2);
        assert(r0.first == 0 && r0.rows == total / 2);
        assert(r1.first == total / 2 && r1.rows == total / 2);
        assert(r0.rows + r1.rows == total);
        constexpr int kM = 8;
        for (int c = 0; c < total; c += 17) {
            const auto pos = ds41::sharded::shard_pos<2>(total, c, 3);
            const auto behind = ds41::sharded::shard_pos_behind<2>(640, total, c, 3, kM);
            assert(pos.rank == behind.rank);
            assert(pos.rank == (c < total / 2 ? 0 : 1));
            assert(pos.in_rank == static_cast<size_t>(3) * static_cast<size_t>(total / 2) +
                                      static_cast<size_t>(c - pos.rank * (total / 2)));
            assert(behind.in_rank == pos.in_rank + static_cast<size_t>(kM) * 320u);
        }
    }

    // 3. Direct-MR W2 token mapping for World == 2 (both ranks, contiguous & split A/B)
    namespace p16b = ds41::prefill_p16b;
    {
        const int M = 1024, band_cols = 512, q_rows = M / 2;
        for (int self = 0; self < 2; ++self) {
            std::vector<int> own_hit(static_cast<size_t>(q_rows), 0);
            std::vector<int> peer_hit(static_cast<size_t>(q_rows), 0);
            for (int t = 0; t < M; ++t) {
                const auto d = p16b::w2_direct_mr_map_token_for<2>(t, self, q_rows, band_cols, 0, 0, 0, 0, -1);
                const auto d_rt = p16b::w2_direct_mr_map_token(t, self, q_rows, band_cols, 0, 0, 0, 0, -1, 2);
                assert(d.peer_k == d_rt.peer_k && d.local_row == d_rt.local_row && d.elem_off == d_rt.elem_off);
                assert(d.local_row >= 0 && d.local_row < q_rows);
                if (d.peer_k < 0) own_hit[static_cast<size_t>(d.local_row)]++;
                else {
                    assert(d.peer_k == 0); // only 1 peer at W=2
                    peer_hit[static_cast<size_t>(d.local_row)]++;
                }
            }
            for (int r = 0; r < q_rows; ++r) {
                assert(own_hit[static_cast<size_t>(r)] == 1);
                assert(peer_hit[static_cast<size_t>(r)] == 1);
            }
        }
    }

    // 4. LM head g16 + DSpark head g16 unified for W=1 (129,280) & W=2 (64,640)
    namespace lmg = ds41::lmhead_g16;
    namespace dsg = ds41::dspark_g16;
    static_assert(lmg::kVocabRows1 == 129280);
    static_assert(lmg::kVocabRows2 == 64640);
    assert(lmg::shard_supported(129280) && lmg::shard_supported(64640));
    assert(lmg::shard_fits(0, 1, 129280) && !lmg::shard_fits(1, 1, 129280));
    assert(lmg::shard_fits(0, 2, 64640) && lmg::shard_fits(1, 2, 64640));
    assert(!lmg::shard_fits(2, 2, 64640));
    {
        const float gathered[4] = {1.5f, 3.25f, 2.75f, -4.0f}; // [2 ranks][2 rows]
        assert(lmg::merge_threshold<2>(1.0, gathered, 2, 0) == 2.75);
        assert(lmg::merge_threshold<2>(1.0, gathered, 2, 1) == 3.25);
    }
    assert(dsg::can_launch(1, 129280, 5120) && dsg::can_launch(56, 129280, 5120));
    assert(dsg::can_launch(1, 64640, 5120) && dsg::can_launch(56, 64640, 5120));
    assert(!dsg::can_launch(0, 64640, 5120) && !dsg::can_launch(57, 64640, 5120));
    assert(dsg::use_for_draft(8, 64640, 5120, false));
    assert(!dsg::use_for_draft(8, 64640, 5120, true));
    assert(dsg::plane_bytes(64640) == static_cast<size_t>(64640) * 5120u / 16u * 9u);

    // 5. 32-head Decode Attention SWA/CSA2 plan check (H_local = 32, 32 % 16 == 0 -> zero tail window!)
    {
        static_assert(!ds41::p17g::decode_attn_tail_window(32));
        for (int M : {1, 4, 8, 12, 16, 32, 64}) {
            for (int ratio : {0, 2}) {
                const int hpc = ds41::p17g::select_decode_attn_heads_per_cta(M, /*H_local=*/32, /*num_splits=*/3, ratio, 4096);
                assert(hpc == 4 || hpc == 8 || hpc == 16);
                assert((32 % hpc) == 0);
                if (M > 12) assert(hpc == 16);
                assert(ds41::p17g::decode_attn_smem_bytes(hpc) <= 50176u);
            }
        }
    }

    // 6. Prefill TMA W=2 descriptor alignment check
    assert(ds41::prefill_tma::ptr_and_stride_tma_aligned(4096u, 8192, 8192u, 8192));
}

static void test_split_dispatch_0ulp_and_prefill_bank() {
    namespace sp = ds41::tp2_split_moe;

    // 1. Streaming record geometry & canonical 4-slot ring doorbell ABI (`ds41_tp2_doorbell_abi.hpp`)
    static_assert(std::is_same_v<sp::Tp2ColdDoorbell, ds41::tp2::Tp2DoorbellAbi>);
    static_assert(std::is_same_v<ds41::tp2::Tp2ProxyDoorbell, ds41::tp2::Tp2DoorbellAbi>);
    static_assert(sizeof(sp::Tp2DoorbellAbi) == 4096);
    static_assert(alignof(sp::Tp2DoorbellAbi) == 128);
    static_assert(sizeof(sp::Tp2DoorbellSlot) == 128);
    static_assert(sizeof(sp::Tp2PromotionRecord) == 32);
    static_assert(offsetof(sp::Tp2DoorbellAbi, req_seq) == 0);
    static_assert(offsetof(sp::Tp2DoorbellAbi, promo_done_seq) == 8);
    static_assert(offsetof(sp::Tp2DoorbellAbi, done_seq) == 128);
    static_assert(offsetof(sp::Tp2DoorbellAbi, fault) == 136);
    static_assert(offsetof(sp::Tp2DoorbellAbi, slots) == 384);
    static_assert(offsetof(sp::Tp2DoorbellAbi, out_promotions) == 896);
    static_assert(sp::kTp2SlotStrideBytes == 9437184u);
    static_assert(sp::kTp2MdtsChunksPerSlot == 72 && (sp::kTp2MdtsChunksPerSlot % 8) == 0);
    static_assert(sp::kTp2MaxSlabBytes == 1056964608ull && sp::kTp2MaxSlabBytes < (1ull << 30));

    // 2. Adversarial FP32 Non-Associativity Proof:
    //    Demonstrate that naive hot-first accumulation into `moe_out` FAILS 0-ULP parity,
    //    while Phase A + Phase B disjoint partials + Phase C canonical ascending-slot combine
    //    achieves EXACT 0-ULP bit-for-bit equality across ALL 64 `(hot/cold)^6` masks!
    constexpr int M = 16;
    constexpr int H = 64; // test 64 columns with adversarial large + tiny canceling magnitudes
    std::mt19937 rng(0xC0DEC01Du);

    std::vector<float> shared_out(static_cast<size_t>(M) * H);
    std::vector<float> true_partials(static_cast<size_t>(M) * 6u * H);
    for (int tok = 0; tok < M; ++tok) {
        for (int c = 0; c < H; ++c) {
            // Mix huge positive/negative values with small ULPs to force non-associative rounding!
            const float big = ((tok + c) & 1) ? 16777216.0f : -16777216.0f;
            shared_out[static_cast<size_t>(tok) * H + c] = 0.375f * static_cast<float>((tok * 7 + c) % 13 - 6);
            true_partials[(static_cast<size_t>(tok) * 6u + 0u) * H + c] = big;
            true_partials[(static_cast<size_t>(tok) * 6u + 1u) * H + c] = 1.25f + 0.0625f * static_cast<float>(c & 7);
            true_partials[(static_cast<size_t>(tok) * 6u + 2u) * H + c] = -big;
            true_partials[(static_cast<size_t>(tok) * 6u + 3u) * H + c] = 0.5f + 0.125f * static_cast<float>(tok & 3);
            true_partials[(static_cast<size_t>(tok) * 6u + 4u) * H + c] = 3.1415927f * (static_cast<float>(rng() % 100) * 0.01f - 0.5f);
            true_partials[(static_cast<size_t>(tok) * 6u + 5u) * H + c] = -0.75f + 0.03125f * static_cast<float>((tok + c) & 15);
        }
    }

    // All-resident canonical baseline
    std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
    sp::canonical_combine_f32_host(shared_out.data(), true_partials.data(), ref_out.data(), M, H);

    // Proof 2A: Naive hot-first accumulation (`hot_mask = 0b101101`, slot 1 cold -> summed AFTER slot 2=-big)
    // MUST diverge from canonical reference (confirming why hot-first accumulation is forbidden!).
    int naive_diffs = 0;
    {
        const uint32_t mask_cold = (1u << 1); // slot 1 is cold, slots {0,2,3,4,5} are hot
        for (int tok = 0; tok < M; ++tok) {
            for (int c = 0; c < H; ++c) {
                volatile float acc = shared_out[static_cast<size_t>(tok) * H + c];
                for (int s = 0; s < 6; ++s) {
                    if ((mask_cold & (1u << s)) == 0u) {
                        acc = acc + true_partials[(static_cast<size_t>(tok) * 6u + s) * H + c];
                    }
                }
                for (int s = 0; s < 6; ++s) {
                    if ((mask_cold & (1u << s)) != 0u) {
                        acc = acc + true_partials[(static_cast<size_t>(tok) * 6u + s) * H + c];
                    }
                }
                if (f32_bits(acc) != f32_bits(ref_out[static_cast<size_t>(tok) * H + c])) ++naive_diffs;
            }
        }
    }
    assert(naive_diffs > 0); // Proves adversarial non-associativity actually triggers!

    // Proof 2B: Split-Dispatch Phase A (hot) + Phase B (cold) -> Disjoint Partials -> Phase C Canonical Combine
    // MUST have EXACTLY 0 bit diffs across ALL 64 residency bitmasks (0..63)!
    std::vector<float> split_partials(static_cast<size_t>(M) * 6u * H);
    std::vector<float> split_out(static_cast<size_t>(M) * H);
    for (uint32_t cold_mask = 0u; cold_mask < 64u; ++cold_mask) {
        std::fill(split_partials.begin(), split_partials.end(), -999.0f);
        // Phase A: write ONLY hot slots (arbitrary order)
        for (int s = 5; s >= 0; --s) {
            if ((cold_mask & (1u << s)) == 0u) {
                for (int tok = 0; tok < M; ++tok) {
                    std::memcpy(
                        split_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        true_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        static_cast<size_t>(H) * sizeof(float));
                }
            }
        }
        // Phase B: write ONLY cold slots (arbitrary order)
        for (int s = 0; s < 6; ++s) {
            if ((cold_mask & (1u << s)) != 0u) {
                for (int tok = 0; tok < M; ++tok) {
                    std::memcpy(
                        split_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        true_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        static_cast<size_t>(H) * sizeof(float));
                }
            }
        }
        // Phase C: ONE canonical ascending-slot combine
        sp::canonical_combine_f32_host(shared_out.data(), split_partials.data(), split_out.data(), M, H);
        for (size_t i = 0; i < ref_out.size(); ++i) {
            assert(f32_bits(split_out[i]) == f32_bits(ref_out[i]));
        }
    }

    // Proof 2C: Fail-closed fault zeroing in Phase C canonical combine (no stale partial leak!)
    {
        std::vector<float> stale_partials(static_cast<size_t>(M) * 6u * H, 123.5f);
        std::vector<float> fault_out(static_cast<size_t>(M) * H, -42.25f);
        sp::canonical_combine_f32_host(
            shared_out.data(), stale_partials.data(), fault_out.data(), M, H, sp::kTp2FaultIoError);
        for (float v : fault_out) assert(f32_bits(v) == 0u);

        std::fill(fault_out.begin(), fault_out.end(), 99.0f);
        sp::canonical_combine_f32_host(
            shared_out.data(), stale_partials.data(), fault_out.data(), M, H, sp::kTp2FaultTimeout);
        for (float v : fault_out) assert(f32_bits(v) == 0u);
    }

    // 3. Schedule partitioning invariance across 0%, 25%, 50%, 75%, 100% cold residency
    constexpr int kE = sp::kTp2NumExperts;
    std::vector<std::array<int, 6>> routes(M);
    for (int tok = 0; tok < M; ++tok) {
        std::array<int, 6> pick{};
        for (int s = 0; s < 6; ++s) {
            int e;
            do {
                e = static_cast<int>(rng() % kE);
            } while (std::find(pick.begin(), pick.begin() + s, e) != pick.begin() + s);
            pick[static_cast<size_t>(s)] = e;
        }
        std::sort(pick.begin(), pick.end()); // canonical ascending expert_id == slot 0..5
        routes[static_cast<size_t>(tok)] = pick;
    }
    std::vector<int32_t> active_exp, expert_offs{0}, expert_rows;
    std::vector<uint8_t> pair_slot;
    for (int e = 0; e < kE; ++e) {
        int start = static_cast<int>(expert_rows.size());
        for (int tok = 0; tok < M; ++tok) {
            for (int s = 0; s < 6; ++s) {
                if (routes[static_cast<size_t>(tok)][static_cast<size_t>(s)] == e) {
                    expert_rows.push_back(tok);
                    pair_slot.push_back(static_cast<uint8_t>(s));
                }
            }
        }
        if (static_cast<int>(expert_rows.size()) > start) {
            active_exp.push_back(e);
            expert_offs.push_back(static_cast<int>(expert_rows.size()));
        }
    }
    const int n_act = static_cast<int>(active_exp.size());

    for (int cold_pct : {0, 25, 50, 75, 100}) {
        std::array<bool, kE> hot_res{};
        std::array<bool, kE> cold_loaded{};
        for (int e = 0; e < kE; ++e) {
            hot_res[static_cast<size_t>(e)] = ((e * 100) / kE) >= cold_pct;
            cold_loaded[static_cast<size_t>(e)] = !hot_res[static_cast<size_t>(e)] && ((e & 3) == 0);
        }
        const auto sched = sp::split_hot_cold_schedule_host(
            M, n_act, active_exp.data(), expert_offs.data(), expert_rows.data(), pair_slot.data(),
            hot_res.data(), cold_loaded.data());

        // Hot + Cold must form an exact disjoint partition of [0..n_act-1] preserving canonical order!
        assert(static_cast<int>(sched.hot_ei_map.size() + sched.cold_ei_map.size()) == n_act);
        assert(sched.cold_ei_map.size() == sched.cold_eids.size());
        assert(std::is_sorted(sched.hot_ei_map.begin(), sched.hot_ei_map.end()));
        assert(std::is_sorted(sched.cold_ei_map.begin(), sched.cold_ei_map.end()));

        // Bitmaps must be disjoint and match exact popcounts
        int hot_bits = 0, cold_bits = 0;
        for (int w = 0; w < sp::kTp2BitmapWords; ++w) {
            assert((sched.hot_bm[static_cast<size_t>(w)] & sched.cold_bm[static_cast<size_t>(w)]) == 0ull);
            hot_bits += __builtin_popcountll(sched.hot_bm[static_cast<size_t>(w)]);
            cold_bits += __builtin_popcountll(sched.cold_bm[static_cast<size_t>(w)]);
        }
        assert(hot_bits == static_cast<int>(sched.hot_ei_map.size()));
        assert(cold_bits == static_cast<int>(sched.cold_ei_map.size()));

        // Verify exact slot-by-slot reconstruction of `d_partials` -> `d_moe_out` == `ref_out`
        std::fill(split_partials.begin(), split_partials.end(), -777.0f);
        auto fill_subset = [&](const std::vector<int32_t>& ei_map) {
            for (int32_t ei : ei_map) {
                for (int p = expert_offs[static_cast<size_t>(ei)]; p < expert_offs[static_cast<size_t>(ei + 1)]; ++p) {
                    const int tok = expert_rows[static_cast<size_t>(p)];
                    const int s = static_cast<int>(pair_slot[static_cast<size_t>(p)]);
                    std::memcpy(
                        split_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        true_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H,
                        static_cast<size_t>(H) * sizeof(float));
                }
            }
        };
        fill_subset(sched.hot_ei_map);  // Phase A
        fill_subset(sched.cold_ei_map); // Phase B
        sp::canonical_combine_f32_host(shared_out.data(), split_partials.data(), split_out.data(), M, H);
        for (size_t i = 0; i < ref_out.size(); ++i) {
            assert(f32_bits(split_out[i]) == f32_bits(ref_out[i]));
        }
    }

    // 4. Method 2 Prefill Cold Scratch Bank Sweep Planner
    {
        // Zero cold experts -> single-shot P24A, zero sweeps, zero decode cache mutation
        const auto p0 = sp::plan_prefill_cold_sweeps(/*num_hot=*/384, /*num_cold=*/0, /*total_cold=*/0);
        assert(p0.single_shot_p24a && !p0.requires_partials_fold && p0.sweeps.empty() && !p0.mutates_decode_cache);

        // 128 cold experts in 2x64 double-buffered bank -> 2 sweeps, single-shot P24A<1152>!
        const auto p128 = sp::plan_prefill_cold_sweeps(/*num_hot=*/256, /*num_cold=*/128, /*total_cold=*/128);
        assert(p128.single_shot_p24a && !p128.requires_partials_fold && !p128.sparse_demand_mode);
        assert(!p128.mutates_decode_cache);
        assert(p128.sweeps.size() == 2);
        assert(p128.sweeps[0].bank_half == 0 && p128.sweeps[0].slot_offset == 0 && p128.sweeps[0].cold_count == 64);
        assert(p128.sweeps[1].bank_half == 1 && p128.sweeps[1].slot_offset == 64 && p128.sweeps[1].cold_count == 64);

        // Sparse cold (< 25% of cold partition touched) -> sparse demand reads!
        const auto psp = sp::plan_prefill_cold_sweeps(/*num_hot=*/256, /*num_cold=*/20, /*total_cold=*/128);
        assert(psp.sparse_demand_mode && psp.single_shot_p24a && psp.sweeps.size() == 1);

        // > 128 cold experts (e.g. 200 cold in low-RAM mode) -> 4 ping-pong sweeps + partials fold fallback!
        const auto p200 = sp::plan_prefill_cold_sweeps(/*num_hot=*/184, /*num_cold=*/200, /*total_cold=*/200);
        assert(!p200.single_shot_p24a && p200.requires_partials_fold && !p200.mutates_decode_cache);
        assert(p200.sweeps.size() == 4);
        int covered = 0;
        for (size_t i = 0; i < p200.sweeps.size(); ++i) {
            assert(p200.sweeps[i].bank_half == static_cast<int>(i & 1u));
            assert(p200.sweeps[i].cold_begin == covered);
            covered += p200.sweeps[i].cold_count;
        }
        assert(covered == 200);
    }

    // 5. Canonical 4-Slot Ring Backpressure, All-Hot LRU Ring, Split Slot Table & Disk Permutation Lookup
    {
        // 5A. Multi-threaded 4-slot ring producer-backpressure stress test (`done_seq >= seq - 4`)
        //     Exercises long fire-and-forget all-hot (`nc == 0`) bursts interleaved with cold misses
        //     and `promo_done_seq` staging release — verifies zero overwritten slots & zero skipped seqs!
        ds41::tp2::Tp2DoorbellAbi db{};
        db.reset();
        auto split_tbl = std::make_unique<ds41::tp2::Tp2SplitSlotTable>();
        split_tbl->clear();

        constexpr uint64_t kTotalReqs = 400ull;
        std::atomic<uint64_t> consumer_handled{0ull};
        std::atomic<uint64_t> consumer_lru_only{0ull};
        std::atomic<bool>     consumer_ok{true};

        uint8_t fake_hot_blob[64]{};
        uint8_t fake_stage_blob[64]{};

        std::thread consumer([&]() {
            uint64_t last = 0ull;
            while (last < kTotalReqs) {
                const uint64_t req = db.load_req_seq_acquire();
                if (req > last) {
                    const uint64_t next = last + 1ull;
                    const ds41::tp2::Tp2DoorbellSlot s = db.slot_for_seq(next);
                    const uint32_t exp_layer = static_cast<uint32_t>(next % 40ull);
                    const bool exp_lru_only  = (next % 7ull) != 0ull; // 6 of 7 steps are all-hot bursts!
                    if (s.step_id != next || s.layer != exp_layer) {
                        consumer_ok.store(false, std::memory_order_release);
                        db.store_fault_release(ds41::tp2::kTp2FaultInvalid);
                        ds41::tp2::abi_host_to_gpu_dma_fence();
                        db.store_done_seq_release(next);
                        return;
                    }
                    if (exp_lru_only) {
                        if ((s.flags & ds41::tp2::kTp2DoorbellFlagLruOnly) == 0u || s.num_cold != 0u) {
                            consumer_ok.store(false, std::memory_order_release);
                        }
                        consumer_lru_only.fetch_add(1ull, std::memory_order_relaxed);
                    } else {
                        // Cold miss: publish transient staging pointer ONLY in cold_staging_ptrs (never hot!)
                        const uint16_t cold_eid = static_cast<uint16_t>(next % 384ull);
                        split_tbl->publish_cold_staging(exp_layer, cold_eid, fake_stage_blob, 0);
                        db.out_promotions[0] = ds41::tp2::Tp2PromotionRecord{
                            exp_layer, cold_eid, 0, 1, -1, fake_stage_blob, fake_hot_blob};
                        db.out_num_promotions = 1u;
                        db.out_promo_seq      = next;
                    }
                    ds41::tp2::abi_host_to_gpu_dma_fence();
                    db.store_done_seq_release(next);
                    last = next;
                    consumer_handled.fetch_add(1ull, std::memory_order_relaxed);
                } else {
                    std::this_thread::yield();
                }
            }
        });

        for (uint64_t seq = 1ull; seq <= kTotalReqs; ++seq) {
            // Producer backpressure: NEVER overwrite `slots[seq & 3]` until `done_seq >= seq - 4`!
            while (!db.can_write_slot_acquire(seq)) {
                assert(db.load_fault_acquire() == ds41::tp2::kTp2FaultNone);
                std::this_thread::yield();
            }
            const uint32_t layer = static_cast<uint32_t>(seq % 40ull);
            const bool lru_only  = (seq % 7ull) != 0ull;
            auto& slot           = db.slot_for_seq(seq);
            slot.step_id         = seq;
            slot.layer           = layer;
            slot.flags           = lru_only ? ds41::tp2::kTp2DoorbellFlagLruOnly : ds41::tp2::kTp2DoorbellFlagNone;
            slot.phase_kind      = ds41::tp2::kTp2PhaseDecodeSplit;
            slot.bank_half       = 0u;
            slot.num_hot         = lru_only ? 6u : 5u;
            slot.num_cold        = lru_only ? 0u : 1u;
            slot.num_nvme_misses = lru_only ? 0u : 1u;
            slot.gen_seq         = static_cast<uint32_t>(seq);
            std::memset(slot.hot_bm, 0, sizeof(slot.hot_bm));
            std::memset(slot.cold_bm, 0, sizeof(slot.cold_bm));
            slot.hot_bm[0] = 0x3Full;
            if (!lru_only) slot.cold_bm[(seq % 384ull) >> 6u] = 1ull << ((seq % 384ull) & 63ull);

            ds41::tp2::abi_host_to_gpu_dma_fence();
            db.store_req_seq_release(seq);

            if (!lru_only) {
                // Only cold-miss steps stall on `done_seq >= seq`!
                while (db.load_done_seq_acquire() < seq) std::this_thread::yield();
                const uint16_t cold_eid = static_cast<uint16_t>(seq % 384ull);
                assert(split_tbl->load_cold_staging_ptr_acquire(layer, cold_eid) == fake_stage_blob);
                assert(db.out_promo_seq == seq && db.out_num_promotions == 1u);
                // Simulate GPU promotion epilogue: promote to hot_slot_ptrs, clear transient staging, release promo_done_seq!
                split_tbl->publish_hot(layer, cold_eid, fake_hot_blob, 1);
                split_tbl->clear_layer_cold_staging(layer);
                assert(split_tbl->load_cold_staging_ptr_acquire(layer, cold_eid) == nullptr);
                assert(split_tbl->load_hot_ptr_acquire(layer, cold_eid) == fake_hot_blob);
                db.store_promo_done_seq_release(seq);
            }
        }
        consumer.join();
        assert(consumer_ok.load(std::memory_order_acquire));
        assert(consumer_handled.load(std::memory_order_acquire) == kTotalReqs);
        assert(consumer_lru_only.load(std::memory_order_acquire) > 300ull);
        assert(db.load_done_seq_acquire() == kTotalReqs);

        // 5B. Explicit non-identity `disk_slot_of` & `expert_byte_offset_of` lookup in Tp2PoolBacking
        ds41::tp2::Tp2PoolBacking backing{};
        backing.file_data_offset = 1048576ull; // 1 MiB DS41EXPB data offset
        backing.slot_bytes       = sp::kTp2SlotStrideBytes;
        std::vector<uint32_t> disk_slot_of(40u * 384u, 0u);
        std::vector<uint64_t> byte_offset_of(40u * 384u, 0ull);
        for (uint32_t l = 0u; l < 40u; ++l) {
            for (uint32_t e = 0u; e < 384u; ++e) {
                const uint32_t phys = 383u - e; // Reversed frequency permutation (disk_slot != eid!)
                disk_slot_of[l * 384u + e]   = phys;
                byte_offset_of[l * 384u + e] = backing.file_data_offset +
                    (static_cast<uint64_t>(l) * 384ull + phys) * backing.slot_bytes + 4096ull;
            }
        }
        // Identity fallback when tables are null
        assert(backing.expert_file_offset(3u, 17u) ==
               backing.file_data_offset + (3ull * 384ull + 17ull) * backing.slot_bytes);
        // Explicit disk_slot_of permutation (MUST NOT assume disk_slot == eid!)
        backing.disk_slot_of = disk_slot_of.data();
        assert(backing.expert_file_offset(3u, 17u) ==
               backing.file_data_offset + (3ull * 384ull + (383u - 17u)) * backing.slot_bytes);
        // Explicit byte_offset_of override takes precedence over disk_slot_of
        assert(backing.expert_file_offset(3u, 17u, nullptr, byte_offset_of.data()) ==
               byte_offset_of[3u * 384u + 17u]);
    }
}

} // namespace

int main() {
    test_geom_and_smem_budgets();
    test_p43a_1152_bijection();
    test_36blk_scales_and_inline64();
    test_mhc_sharded_directmr_lmhead_attn_tp2();
    test_split_dispatch_0ulp_and_prefill_bank();
    std::printf("PASS: test_tp2_kernels_host (width=1152, H_local=32, V_local=64640, W=2, 0-ULP split-dispatch)\n");
    return 0;
}
