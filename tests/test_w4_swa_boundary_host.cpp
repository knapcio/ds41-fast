// tests/test_w4_swa_boundary_host.cpp — Host unit tests & CPU poison-omitted-rows
//   falsifier for Wave-4 Opt-In SWA Boundary-Only AllGather (`DS41_PREFILL_SWA_BOUNDARY_AG`).

#include "ds41_config.h"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_prefill_swa_boundary.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_dual_mb_plan.hpp"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_startup_agree.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace swa = ds41::prefill_swa_boundary;

static void test_env_and_startup_agreement() {
    unsetenv("DS41_PREFILL_SWA_BOUNDARY_AG");
    assert(swa::env_enabled() == swa::kDefaultSwaBoundaryAg);
    assert(swa::parse_env_flag(nullptr, false) == false);
    assert(swa::parse_env_flag("", false) == false);
    assert(swa::parse_env_flag(nullptr, true) == true);
    assert(swa::parse_env_flag("0", true) == false);
    assert(swa::parse_env_flag("false", true) == false);
    assert(swa::parse_env_flag("1", false) == true);
    assert(swa::parse_env_flag("true", false) == true);
    assert(swa::parse_env_flag("2", true) == false);

    setenv("DS41_PREFILL_SWA_BOUNDARY_AG", "1", 1);
    assert(swa::env_enabled() == true);
    setenv("DS41_PREFILL_SWA_BOUNDARY_AG", "0", 1);
    assert(swa::env_enabled() == false);
    unsetenv("DS41_PREFILL_SWA_BOUNDARY_AG");

    // Startup agreement folding: 0-change when off, fail-closed on mixed ranks when on.
    const uint64_t base_digest = 0x123456789ABCDEF0ULL;
    assert(swa::fold_startup_agreement(base_digest, false) == base_digest);
    const uint64_t on_digest = swa::fold_startup_agreement(base_digest, true);
    assert(on_digest != base_digest);

    std::array<ds41::StartupAgreement, 4> ranks{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 1;
        ranks[r].world_size = 4;
        ranks[r].max_slots = 64;
        ranks[r].max_graph_m = 96;
        ranks[r].max_model_len = 1048576;
        ranks[r].kv_pool_tokens = 20971520;
        ranks[r].flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
        ranks[r].engram_meta_digest = 0xCAFEBABE00000001ULL;
        ranks[r].pack_digest_u64 = 0xDEADBEEF00000001ULL;
        ranks[r].binary_digest_u64 = on_digest;
    }
    std::string err;
    assert(ds41::verify_cluster_agreement(ranks.data(), 4, &err));
    // Mixed rank 2 = off -> must fail closed!
    ranks[2].binary_digest_u64 = base_digest;
    assert(!ds41::verify_cluster_agreement(ranks.data(), 4, &err));
}

static void test_contiguous_single_slot_guard() {
    const int M = 1024;
    std::vector<int32_t> slots(M, 3);
    std::vector<int32_t> pos(M);
    for (int i = 0; i < M; ++i) pos[i] = 16384 + i;

    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == true);
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, true) == false); // active fork
    assert(swa::is_contiguous_single_slot(nullptr, pos.data(), M, false) == false);
    assert(swa::is_contiguous_single_slot(slots.data(), nullptr, M, false) == false);
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), 0, false) == false);

    // Multi-slot in middle
    slots[512] = 4;
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == false);
    slots[512] = 3;

    // Non-contiguous position gap
    pos[700] = pos[699] + 2;
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == false);
    pos[700] = pos[699] + 1;

    // Duplicate position
    pos[1] = pos[0];
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == false);
    pos[1] = pos[0] + 1;

    // Negative start position or negative slot
    pos[0] = -1;
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == false);
    pos[0] = 0;
    for (int i = 1; i < M; ++i) pos[i] = i;
    slots[0] = -1;
    assert(swa::is_contiguous_single_slot(slots.data(), pos.data(), M, false) == false);
}

static void test_plan_microbatch_geometry_and_fail_closed() {
    constexpr size_t kSpQkvRowBytes = 2352u;
    auto cap_for = [](int m) -> size_t {
        const int pad = ((m + 3) & ~3);
        return static_cast<size_t>(pad) * kSpQkvRowBytes;
    };

    // Standard 8,192-row microbatch (16K ping-pong half): exact 93.75% wire reduction!
    const auto p8k = swa::plan_microbatch(true, true, true, 4, 8192, cap_for(8192));
    assert(p8k.valid);
    assert(p8k.m == 8192);
    assert(p8k.m_sp_stride == 2048);
    assert(p8k.m_pad == 8192);
    assert(p8k.quarter_bytes == 67584u);
    assert(p8k.full_ag_bytes == 1081344u);
    // 67584 / 1081344 == 1/16 -> 93.75% reduction
    assert(p8k.quarter_bytes * 16u == p8k.full_ag_bytes);
    assert(p8k.rank_row0[0] == 0    && p8k.rank_valid[0] == 2048 && p8k.rank_tail0[0] == 1920);
    assert(p8k.rank_row0[1] == 2048 && p8k.rank_valid[1] == 2048 && p8k.rank_tail0[1] == 3968);
    assert(p8k.rank_row0[2] == 4096 && p8k.rank_valid[2] == 2048 && p8k.rank_tail0[2] == 6016);
    assert(p8k.rank_row0[3] == 6144 && p8k.rank_valid[3] == 2048 && p8k.rank_tail0[3] == 8064);
    assert((p8k.scratch_off & 15u) == 0u);
    assert(p8k.scratch_off + swa::kBoundaryAllBytes <= cap_for(8192));

    // Standard 4,096 and 2,048 halves
    const auto p4k = swa::plan_microbatch(true, true, true, 4, 4096, cap_for(4096));
    assert(p4k.valid && p4k.quarter_bytes == 67584u && p4k.full_ag_bytes == 540672u);
    const auto p2k = swa::plan_microbatch(true, true, true, 4, 2048, cap_for(2048));
    assert(p2k.valid && p2k.quarter_bytes == 67584u && p2k.full_ag_bytes == 270336u);

    // Odd microbatches: smallest valid odd is 515 (s=129, rank3 valid = 515 - 387 = 128)
    const auto p515 = swa::plan_microbatch(true, true, true, 4, 515, cap_for(515));
    assert(p515.valid);
    assert(p515.m_sp_stride == 129);
    assert(p515.rank_valid[0] == 129 && p515.rank_valid[3] == 128);
    assert(p515.rank_tail0[0] == 1 && p515.rank_tail0[1] == 130 &&
           p515.rank_tail0[2] == 259 && p515.rank_tail0[3] == 387);

    // m=517 has s=130 -> rank 3 valid = 517 - 390 = 127 < 128 -> MUST reject!
    // m=518 has s=130 -> rank 3 valid = 518 - 390 = 128 == 128 -> MUST accept!
    assert(!swa::plan_microbatch(true, true, true, 4, 517, cap_for(517)).valid);
    const auto p518 = swa::plan_microbatch(true, true, true, 4, 518, cap_for(518));
    assert(p518.valid && p518.m_sp_stride == 130 && p518.rank_valid[3] == 128);

    const auto p8193 = swa::plan_microbatch(true, true, true, 4, 8193, cap_for(8193));
    assert(p8193.valid);
    assert(p8193.m_sp_stride == 2049);
    assert(p8193.rank_valid[3] == 2046);
    assert(p8193.rank_tail0[3] == 8193 - 128);

    // Fail-closed cases: disabled, !prefill_opt, !contiguous, invalid rank count, small/irregular m, tight cap.
    assert(!swa::plan_microbatch(false, true, true, 4, 8192, cap_for(8192)).valid);
    assert(!swa::plan_microbatch(true, false, true, 4, 8192, cap_for(8192)).valid);
    assert(!swa::plan_microbatch(true, true, false, 4, 8192, cap_for(8192)).valid);
    assert(swa::plan_microbatch(true, true, true, 2, 8192, cap_for(8192)).valid);
    for (int w : {0, 1, 5, 6, 8}) {
        assert(!swa::plan_microbatch(true, true, true, w, 8192, cap_for(8192)).valid);
    }
    for (int small_m : {0, 1, 64, 128, 129, 256, 511, 512, 513, 514}) {
        assert(!swa::plan_microbatch(true, true, true, 4, small_m, cap_for(std::max(small_m, 1024))).valid);
    }
    // Tight capacity: 1 byte short of scratch_off + kBoundaryAllBytes
    const size_t exact_need = p8k.scratch_off + swa::kBoundaryAllBytes;
    assert(swa::plan_microbatch(true, true, true, 4, 8192, exact_need).valid);
    assert(!swa::plan_microbatch(true, true, true, 4, 8192, exact_need - 1u).valid);
}

static void test_cluster_agreement_word() {
    // Verify real W2 dual-MB and CDFP16 agreement words never collide with bits 62..63.
    const auto dual = ds41::prefill_dual_mb::plan_p24a(8192, 8192, 16u * 1024u * 1024u, 10);
    const uint64_t w_dual = dual.agreement(8192, 8192);
    assert(w_dual != 0ULL && (w_dual & swa::kAgreeBitsMask) == 0ULL);

    const auto cdf = ds41::prefill_p16l::plan_w2_direct_mr_cdfp16(
        16384, ds41::kHiddenSize, 16u * 1024u * 1024u, 4u * 1024u * 1024u, 8192, 8192, 10);
    const uint64_t w_cdf = ds41::p35a::cdfp16_agreement(cdf);
    assert(w_cdf != 0ULL && (w_cdf & swa::kAgreeBitsMask) == 0ULL);

    // 1. All 4 ranks agree on (true, true).
    uint64_t words[4];
    for (int r = 0; r < 4; ++r) words[r] = swa::pack_cluster_agreement_word(true, w_dual, true, true);
    auto res = swa::resolve_cluster_agreement(words, 4, w_dual);
    assert(res.pp_ok && res.swa_boundary_a && res.swa_boundary_b);

    // 2. All 4 ranks agree on (false, false): wire word == base_wire verbatim!
    for (int r = 0; r < 4; ++r) {
        words[r] = swa::pack_cluster_agreement_word(true, w_dual, false, false);
        assert(words[r] == w_dual);
    }
    res = swa::resolve_cluster_agreement(words, 4, w_dual);
    assert(res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);

    // 3. Asymmetric half agreement (A on, B off).
    for (int r = 0; r < 4; ++r) words[r] = swa::pack_cluster_agreement_word(true, w_cdf, true, false);
    res = swa::resolve_cluster_agreement(words, 4, w_cdf);
    assert(res.pp_ok && res.swa_boundary_a && !res.swa_boundary_b);

    // 4. Single-rank disagreement on A falls back cleanly to stock full SWA KV AG WITHOUT killing ping-pong!
    for (int r = 0; r < 4; ++r) words[r] = swa::pack_cluster_agreement_word(true, w_dual, true, true);
    words[3] = swa::pack_cluster_agreement_word(true, w_dual, false, true);
    res = swa::resolve_cluster_agreement(words, 4, w_dual);
    assert(res.pp_ok && !res.swa_boundary_a && res.swa_boundary_b);

    // 5. Base wire mismatch or local alloc failure rejects ping-pong and boundary AG.
    words[3] = swa::pack_cluster_agreement_word(false, w_dual, true, true);
    assert(words[3] == 0ULL);
    res = swa::resolve_cluster_agreement(words, 4, w_dual);
    assert(!res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);

    words[3] = swa::pack_cluster_agreement_word(true, w_cdf, true, true);
    res = swa::resolve_cluster_agreement(words, 4, w_dual);
    assert(!res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);

    // 6. P0 regression: fallback agreement word (`!pp_cdf.valid && !pp_reuse.valid`,
    //    where `pp_reuse.agreement(ma, mb)` returns constant 1) MUST distinguish
    //    symmetric vs asymmetric splits and differing modes when boundary AG is ON,
    //    while keeping identical geometry + 1 dissenting boundary vote on ping-pong!
    const ds41::prefill_dual_mb::Plan no_reuse{};
    assert(no_reuse.agreement(8192, 8192) == 1ULL);
    assert(no_reuse.agreement(9344, 7040) == 1ULL);

    // 6a. When boundary AG is OFF, fallback wire remains 1ULL verbatim.
    assert(swa::encode_fallback_split_wire(1ULL, false, false, 8192, 8192, 4) == 1ULL);
    // 6b. When explicit W2 wire exists, encode_fallback_split_wire is a no-op.
    assert(swa::encode_fallback_split_wire(w_dual, true, true, 8192, 8192, 4) == w_dual);

    // 6c. Symmetric (8192,8192) vs Asymmetric (9344,7040) on Mode 4 MUST reject ping-pong!
    const uint64_t fb_sym_m4  = swa::encode_fallback_split_wire(1ULL, true, false, 8192, 8192, 4);
    const uint64_t fb_asym_m4 = swa::encode_fallback_split_wire(1ULL, true, false, 9344, 7040, 4);
    assert(fb_sym_m4 != 0ULL && (fb_sym_m4 & swa::kAgreeBitsMask) == 0ULL);
    assert(fb_asym_m4 != 0ULL && (fb_asym_m4 & swa::kAgreeBitsMask) == 0ULL);
    assert(fb_sym_m4 != fb_asym_m4);
    assert(fb_sym_m4 != w_dual && fb_sym_m4 != w_cdf);
    words[0] = swa::pack_cluster_agreement_word(true, fb_asym_m4, true, true);
    words[1] = swa::pack_cluster_agreement_word(true, fb_sym_m4,  true, true);
    words[2] = swa::pack_cluster_agreement_word(true, fb_sym_m4,  true, true);
    words[3] = swa::pack_cluster_agreement_word(true, fb_sym_m4,  true, true);
    res = swa::resolve_cluster_agreement(words, 4, fb_sym_m4);
    assert(!res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);
    res = swa::resolve_cluster_agreement(words, 4, fb_asym_m4);
    assert(!res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);

    // 6d. Differing modes (Mode 1 vs Mode 2 vs Mode 4) with identical (8192,8192) MUST reject ping-pong!
    const uint64_t fb_sym_m1 = swa::encode_fallback_split_wire(1ULL, true, false, 8192, 8192, 1);
    const uint64_t fb_sym_m2 = swa::encode_fallback_split_wire(1ULL, true, false, 8192, 8192, 2);
    assert(fb_sym_m1 != fb_sym_m2 && fb_sym_m1 != fb_sym_m4 && fb_sym_m2 != fb_sym_m4);
    words[0] = swa::pack_cluster_agreement_word(true, fb_sym_m1, true, true);
    words[1] = swa::pack_cluster_agreement_word(true, fb_sym_m4, true, true);
    words[2] = swa::pack_cluster_agreement_word(true, fb_sym_m4, true, true);
    words[3] = swa::pack_cluster_agreement_word(true, fb_sym_m4, true, true);
    res = swa::resolve_cluster_agreement(words, 4, fb_sym_m4);
    assert(!res.pp_ok && !res.swa_boundary_a && !res.swa_boundary_b);

    // 6e. Identical fallback geometry (9344,7040,Mode 4) + 1 dissenting boundary vote RETAINS ping-pong!
    for (int r = 0; r < 4; ++r) words[r] = swa::pack_cluster_agreement_word(true, fb_asym_m4, true, true);
    words[2] = swa::pack_cluster_agreement_word(true, fb_asym_m4, true, false);
    res = swa::resolve_cluster_agreement(words, 4, fb_asym_m4);
    assert(res.pp_ok && res.swa_boundary_a && !res.swa_boundary_b);
}

// CPU end-to-end poison-omitted-rows falsifier across A->B microbatch transitions.
static void test_cpu_poison_falsifier_ab() {
    constexpr uint8_t kPoison = 0x7Fu;
    constexpr int kWin = ds41::kSwaWindow;
    constexpr int kRowB = swa::kKvRowBytes;

    struct Case { int ma; int mb; int p0; };
    const Case cases[] = {
        {8192, 8192, 0},
        {8192, 8192, 16384},
        {8192, 8192, 114688},
        {8192, 8193, 12345},
        {4096, 4095, 7},
        {2048, 2048, 127},
        {516,  515,  0},
        {516,  515,  513},
        {9344, 7040, 32768},
    };

    auto fill_row = [](uint8_t* dst, int global_pos) {
        uint32_t x = static_cast<uint32_t>(global_pos) * 2654435761u + 0x9E3779B9u;
        for (int b = 0; b < kRowB; ++b) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            uint8_t v = static_cast<uint8_t>(x & 0xFFu);
            if (v == kPoison) v = 0x5Au; // ensure valid data never accidentally equals poison
            dst[b] = v;
        }
    };

    for (const auto& tc : cases) {
        // Maintain a simulated win_ring [128, 528] per rank (exact packed bytes).
        std::array<std::vector<uint8_t>, 4> ring_ref;
        std::array<std::vector<uint8_t>, 4> ring_bnd;
        for (int r = 0; r < 4; ++r) {
            ring_ref[r].assign(static_cast<size_t>(kWin) * kRowB, 0u);
            ring_bnd[r].assign(static_cast<size_t>(kWin) * kRowB, 0u);
            for (int p = std::max(0, tc.p0 - kWin); p < tc.p0; ++p) {
                fill_row(ring_ref[r].data() + static_cast<size_t>(p & (kWin - 1)) * kRowB, p);
                fill_row(ring_bnd[r].data() + static_cast<size_t>(p & (kWin - 1)) * kRowB, p);
            }
        }

        const int half_m[2]  = {tc.ma, tc.mb};
        const int half_p0[2] = {tc.p0, tc.p0 + tc.ma};

        for (int h = 0; h < 2; ++h) {
            const int m  = half_m[h];
            const int p0 = half_p0[h];
            const int s  = (m + 3) / 4;
            const int m_pad = 4 * s;
            const size_t qkv_cap = static_cast<size_t>(m_pad) * 2352u;
            const auto plan = swa::plan_microbatch(true, true, true, 4, m, qkv_cap);
            assert(plan.valid);

            // Ground truth full KV buffer [m_pad, 528]
            std::vector<uint8_t> full_kv(static_cast<size_t>(m_pad) * kRowB, kPoison);
            for (int i = 0; i < m; ++i) {
                fill_row(full_kv.data() + static_cast<size_t>(i) * kRowB, p0 + i);
            }

            // Simulate compact boundary AG across all 4 ranks (67,584 B/rank).
            std::vector<uint8_t> bnd_all(swa::kBoundaryAllBytes, kPoison);
            for (int r = 0; r < 4; ++r) {
                std::memcpy(
                    bnd_all.data() + static_cast<size_t>(r) * swa::kBoundaryQuarterBytes,
                    full_kv.data() + static_cast<size_t>(plan.rank_tail0[r]) * kRowB,
                    swa::kBoundaryQuarterBytes);
            }

            for (int r = 0; r < 4; ++r) {
                // Start with ENTIRE kv buffer poisoned with 0x7F!
                std::vector<uint8_t> cand_kv(static_cast<size_t>(m_pad) * kRowB, kPoison);
                // 1. Local emit: copy ONLY rank r's own rows [a_r, b_r)
                std::memcpy(
                    cand_kv.data() + static_cast<size_t>(plan.rank_row0[r]) * kRowB,
                    full_kv.data() + static_cast<size_t>(plan.rank_row0[r]) * kRowB,
                    static_cast<size_t>(plan.rank_valid[r]) * kRowB);
                // 2. Scatter preceding boundary (r > 0) and rank 3 tail (r < 3)
                if (r > 0) {
                    const int dst_row0 = plan.rank_row0[r] - kWin;
                    std::memcpy(
                        cand_kv.data() + static_cast<size_t>(dst_row0) * kRowB,
                        bnd_all.data() + static_cast<size_t>(r - 1) * swa::kBoundaryQuarterBytes,
                        swa::kBoundaryQuarterBytes);
                }
                if (r < 3) {
                    const int dst_row0 = m - kWin;
                    std::memcpy(
                        cand_kv.data() + static_cast<size_t>(dst_row0) * kRowB,
                        bnd_all.data() + static_cast<size_t>(3) * swa::kBoundaryQuarterBytes,
                        swa::kBoundaryQuarterBytes);
                }

                // 3. Verify every required row matches full_kv byte-for-byte, and every
                //    omitted row is STILL poisoned with 0x7F!
                for (int row = 0; row < m_pad; ++row) {
                    const uint8_t* cr = cand_kv.data() + static_cast<size_t>(row) * kRowB;
                    const uint8_t* fr = full_kv.data() + static_cast<size_t>(row) * kRowB;
                    if (swa::is_row_required_for_rank(r, row, m, s)) {
                        assert(std::memcmp(cr, fr, kRowB) == 0);
                    } else {
                        for (int b = 0; b < kRowB; ++b) assert(cr[b] == kPoison);
                    }
                }

                // 4. Verify prepare_swa_bf16 span (`p37b::swa_span`) reads ONLY valid exact rows!
                const auto span = ds41::p37b::swa_span(plan.rank_row0[r], plan.rank_valid[r]);
                for (int row = span.first; row < span.first + span.count; ++row) {
                    assert(swa::is_row_required_for_rank(r, row, m, s));
                    assert(std::memcmp(
                        cand_kv.data() + static_cast<size_t>(row) * kRowB,
                        full_kv.data() + static_cast<size_t>(row) * kRowB, kRowB) == 0);
                }

                // 5. Verify EVERY query q in [a_r, b_r) sees identical SWA-128 KV bytes (in-batch + ring)!
                for (int q = 0; q < plan.rank_valid[r]; ++q) {
                    const int pos = p0 + plan.rank_row0[r] + q;
                    const int w0 = std::max(0, pos - kWin + 1);
                    for (int kp = w0; kp <= pos; ++kp) {
                        const int bm = kp - p0;
                        const uint8_t* ref_p = (bm >= 0)
                            ? (full_kv.data() + static_cast<size_t>(bm) * kRowB)
                            : (ring_ref[r].data() + static_cast<size_t>(kp & (kWin - 1)) * kRowB);
                        const uint8_t* bnd_p = (bm >= 0)
                            ? (cand_kv.data() + static_cast<size_t>(bm) * kRowB)
                            : (ring_bnd[r].data() + static_cast<size_t>(kp & (kWin - 1)) * kRowB);
                        assert(std::memcmp(ref_p, bnd_p, kRowB) == 0);
                    }
                }

                // 6. Commit last 128 rows to win_ring (exact order of contig kernel) and compare!
                for (int k = 0; k < kWin; ++k) {
                    const int row = (m - kWin) + k;
                    const int pos = p0 + row;
                    const int slot_off = (pos & (kWin - 1)) * kRowB;
                    std::memcpy(ring_ref[r].data() + slot_off, full_kv.data() + static_cast<size_t>(row) * kRowB, kRowB);
                    std::memcpy(ring_bnd[r].data() + slot_off, cand_kv.data() + static_cast<size_t>(row) * kRowB, kRowB);
                }
                assert(ring_ref[r] == ring_bnd[r]);
            }
            // All 4 ranks must hold bit-identical committed SWA rings after each half!
            for (int r = 1; r < 4; ++r) {
                assert(ring_bnd[r] == ring_bnd[0]);
            }
        }
    }
}

int main() {
    test_env_and_startup_agreement();
    test_contiguous_single_slot_guard();
    test_plan_microbatch_geometry_and_fail_closed();
    test_cluster_agreement_word();
    test_cpu_poison_falsifier_ab();
    // P0-2 regression: ordinary split W2 transport/half-band geometry wire + fatal transport_mismatch
    {
        namespace sb = ds41::prefill_swa_boundary;
        const uint64_t w_b10 = sb::encode_ordinary_split_w2_wire(
            9344, 7040, 4, true, 10, 1196032ULL, true, 10, 901120ULL, false, 0, 3u, false);
        const uint64_t w_b20 = sb::encode_ordinary_split_w2_wire(
            9344, 7040, 4, true, 20, 598016ULL, true, 20, 450560ULL, false, 0, 3u, false);
        const uint64_t w_dec = sb::encode_ordinary_split_w2_wire(
            9344, 7040, 4, true, 10, 1196032ULL, true, 10, 901120ULL, true, 2, 3u, false);
        assert(w_b10 != 0ULL && w_b10 != 1ULL && (w_b10 & sb::kAgreeBitsMask) == 0ULL);
        assert(w_b10 != w_b20);
        assert(w_b10 != w_dec);

        // Unanimous match -> pp_ok=true, transport_mismatch=false
        const uint64_t all_match[4] = {
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
        };
        const auto r_ok = sb::resolve_cluster_agreement(all_match, 4, w_b10);
        assert(r_ok.pp_ok && !r_ok.transport_mismatch && r_ok.swa_boundary_a && r_ok.swa_boundary_b);

        // All ranks opted in (nonzero) with mismatched bands (10 vs 20) -> fatal transport_mismatch=true!
        const uint64_t all_mismatch[4] = {
            sb::pack_cluster_agreement_word(true, w_b10, false, false),
            sb::pack_cluster_agreement_word(true, w_b20, false, false),
            sb::pack_cluster_agreement_word(true, w_b10, false, false),
            sb::pack_cluster_agreement_word(true, w_b10, false, false),
        };
        const auto r_bad = sb::resolve_cluster_agreement(all_mismatch, 4, w_b10);
        assert(!r_bad.pp_ok && r_bad.transport_mismatch);

        // Clean RAM decline (rank 3 votes 0ULL) -> pp_ok=false, transport_mismatch=false
        const uint64_t all_decline[4] = {
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            sb::pack_cluster_agreement_word(true, w_b10, true, true),
            0ULL,
        };
        const auto r_dec = sb::resolve_cluster_agreement(all_decline, 4, w_b10);
        assert(!r_dec.pp_ok && !r_dec.transport_mismatch);

        // Pass 2 P0-2 regression: [10 bands, 20 bands, 10 bands, 0 decline] MUST NOT suppress transport_mismatch!
        const uint64_t mixed_with_zero[4] = {
            sb::pack_cluster_agreement_word(true, w_b10, false, false),
            sb::pack_cluster_agreement_word(true, w_b20, false, false),
            sb::pack_cluster_agreement_word(true, w_b10, false, false),
            0ULL,
        };
        const auto r_mix = sb::resolve_cluster_agreement(mixed_with_zero, 4, w_b10);
        assert(!r_mix.pp_ok && r_mix.transport_mismatch);
        const auto r_mix_from_zero = sb::resolve_cluster_agreement(mixed_with_zero, 4, 0ULL);
        assert(!r_mix_from_zero.pp_ok && r_mix_from_zero.transport_mismatch);

        // Pass 2 P0-2 regression: SingleBatch fallback W2 band mismatch (10 vs 20) MUST fail closed even when all decline PP!
        const uint64_t sb10 = sb::encode_single_batch_w2_wire(16384, true, true, 10, 2097152ULL);
        const uint64_t sb20 = sb::encode_single_batch_w2_wire(16384, true, true, 20, 1048576ULL);
        assert(sb10 != 0ULL && sb20 != 0ULL && sb10 != sb20);
        const uint64_t all_zero_pp[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        const uint64_t sb_ok_arr[4] = {sb10, sb10, sb10, sb10};
        const uint64_t sb_bad_arr[4] = {sb10, sb20, sb10, sb10};
        const auto r_sb_ok = sb::resolve_prefill_transport_agreement(all_zero_pp, sb_ok_arr, 4, 0ULL, sb10);
        assert(!r_sb_ok.pp_ok && !r_sb_ok.transport_mismatch && !r_sb_ok.collective_failed);
        const auto r_sb_bad = sb::resolve_prefill_transport_agreement(all_zero_pp, sb_bad_arr, 4, 0ULL, sb10);
        assert(!r_sb_bad.pp_ok && r_sb_bad.transport_mismatch);

        // Pass 3 P0-2 regressions: Mode 1 staged bands (4 vs 5) and Mode 2 P13C dispatch MUST diverge on wire!
        const uint64_t m1_st4 = sb::encode_ordinary_split_w2_wire(
            4096, 4096, 1, false, 0, 0ULL, false, 0, 0ULL, false, 0, 3u, false, 4, false, false);
        const uint64_t m1_st5 = sb::encode_ordinary_split_w2_wire(
            4096, 4096, 1, false, 0, 0ULL, false, 0, 0ULL, false, 0, 3u, false, 5, false, false);
        assert(m1_st4 != 0ULL && m1_st5 != 0ULL && m1_st4 != m1_st5);
        const uint64_t m2_p13c_off = sb::encode_ordinary_split_w2_wire(
            4096, 4096, 2, true, 5, 1048576ULL, true, 5, 1048576ULL, false, 0, 3u, false, 0, false, false);
        const uint64_t m2_p13c_on = sb::encode_ordinary_split_w2_wire(
            4096, 4096, 2, false, 0, 0ULL, false, 0, 0ULL, false, 0, 3u, false, 0, true, true);
        assert(m2_p13c_off != 0ULL && m2_p13c_on != 0ULL && m2_p13c_off != m2_p13c_on);
        const uint64_t sb_st4 = sb::encode_single_batch_w2_wire(4096, true, false, 0, 0ULL, 4);
        const uint64_t sb_st5 = sb::encode_single_batch_w2_wire(4096, true, false, 0, 0ULL, 5);
        assert(sb_st4 != 0ULL && sb_st5 != 0ULL && sb_st4 != sb_st5);
    }

    std::printf("[PASS] test_w4_swa_boundary_host: all env, geometry, cluster-agreement, and A->B poison checks passed.\n");
    return 0;
}
