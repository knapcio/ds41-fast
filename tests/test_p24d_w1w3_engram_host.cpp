// ============================================================================
// tests/test_p24d_w1w3_engram_host.cpp — Pass 24D Host Unit Tests
//   Tests:
//     1) ds41::prefill_w1w3_p24d policy, env gates, work bounds, alignment
//     2) ds41::engram_dedup_p24d exact 4-gram deduplication planner, boundary
//        safety, multi-slot isolation, SP slice lookback, and BINV guards
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

void test_w1w3_p24d_policy() {
    using namespace ds41::prefill_w1w3_p24d;

    static_assert(sizeof(P24dWorkItem) == 8, "P24dWorkItem size check");

    // Env tri-state parsing
    assert(parse_env_tristate(nullptr) == -1);
    assert(parse_env_tristate("") == -1);
    assert(parse_env_tristate("0") == 0);
    assert(parse_env_tristate("1") == 1);
    assert(parse_env_tristate("2") == 1);

    // Tile counts & max work bounds for both I_rank=576 and I_rank=512
    assert(compute_n_tiles_192(576) == 3);
    assert(compute_n_tiles_192(512) == 3);
    assert(compute_n_tiles_192(384) == 2);
    assert(compute_n_tiles_192(192) == 1);
    assert(compute_n_tiles_192(32)  == 1);

    const int max_w_16k = compute_max_work_items(16384, 576);
    assert(max_w_16k == ((16384 * 6 + 95) / 96 + 384) * 3);
    assert(max_w_16k <= 4096 * 6); // Fits comfortably in existing p16a_work_cap_!

    // WS variant selection
    assert(!should_use_ws_variant(16384, 0));
    assert(should_use_ws_variant(4096, 1));
    assert(!should_use_ws_variant(8192, -1));
    assert(!should_use_ws_variant(11999, -1));
    assert(should_use_ws_variant(12000, -1));
    assert(should_use_ws_variant(16384, -1));

    const uintptr_t aligned = 0x10000u;
    const uintptr_t unaligned = 0x10004u;
    const int cap = 4096 * 6;

    // Auto mode (-1): ON for M >= 4096, OFF for M < 4096
    assert(!can_use_w1w3_p24d(4095, 5120, 576, true, false, -1, aligned, aligned, true, cap));
    assert( can_use_w1w3_p24d(4096, 5120, 576, true, false, -1, aligned, aligned, true, cap));
    assert( can_use_w1w3_p24d(16384, 5120, 576, true, false, -1, aligned, aligned, true, cap));
    assert( can_use_w1w3_p24d(16384, 5120, 512, true, false, -1, aligned, aligned, true, cap));

    // Forced OFF (0)
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true, false, 0, aligned, aligned, true, cap));

    // Forced ON (1): ON for M >= 129
    assert(!can_use_w1w3_p24d(128, 5120, 576, true, false, 1, aligned, aligned, true, cap));
    assert( can_use_w1w3_p24d(129, 5120, 576, true, false, 1, aligned, aligned, true, cap));

    // Guard rails: tmaps, zipf_interleave, alignment, H/I divisibility, work_cap
    assert(!can_use_w1w3_p24d(16384, 5120, 576, false, false, 1, aligned, aligned, true, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true,  true,  1, aligned, aligned, true, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true,  false, 1, unaligned, aligned, true, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true,  false, 1, aligned, unaligned, true, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true,  false, 1, aligned, aligned, false, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 576, true,  false, 1, aligned, aligned, true, max_w_16k - 1));
    assert(!can_use_w1w3_p24d(16384, 5000, 576, true,  false, 1, aligned, aligned, true, cap));
    assert(!can_use_w1w3_p24d(16384, 5120, 560, true,  false, 1, aligned, aligned, true, cap));
}

void test_engram_dedup_exact_4gram() {
    using namespace ds41::engram_dedup_p24d;

    // 1. Repetitive 4-token pattern: [10, 20, 30, 40, 10, 20, 30, 40, ...] for M=256
    {
        const int M = 256;
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            pos[i] = i;
            toks[i] = 10 + (i % 4) * 10;
        }
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/-1, /*preserve_binv_cublas_boundary=*/false, plan);
        assert(plan.active);
        assert(plan.orig_m == M);
        // pos 0: (10, pad, pad, pad) -> unique 0
        // pos 1: (20, 10,  pad, pad) -> unique 1
        // pos 2: (30, 20,  10,  pad) -> unique 2
        // pos 3: (40, 30,  20,  10)  -> unique 3
        // pos 4: (10, 40,  30,  20)  -> unique 4
        // pos 5: (20, 10,  40,  30)  -> unique 5
        // pos 6: (30, 20,  10,  40)  -> unique 6
        // pos >= 7 repeats 3, 4, 5, 6 identically! -> Total unique = 7!
        assert(plan.unique_m == 7);
        for (int i = 0; i < 7; ++i) {
            assert(plan.unique_src[i] == i);
            assert(plan.row_to_unique[i] == i);
        }
        for (int i = 7; i < M; ++i) {
            assert(plan.row_to_unique[i] == 3 + ((i - 3) % 4));
        }
    }

    // 2. Partial 3-gram match MUST NOT merge (only identical 4-grams may merge!)
    {
        // Construct sequence where [A, B, C] repeats with DIFFERENT t_{m-3}:
        // [100, 1, 2, 3,  200, 1, 2, 3,  300, 1, 2, 3, ...]
        const int M = 128;
        std::vector<int32_t> slots(M, 0), toks(M), pos(M);
        for (int i = 0; i < M; ++i) {
            pos[i] = i;
            toks[i] = ((i % 4) == 0) ? (1000 + i) : (i % 4);
        }
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/false, plan,
            EngramDedupConfig{1, 100});
        // Every single 4-gram contains a unique `1000 + 4k` token in one of the 4 positions!
        assert(plan.unique_m == M);
        assert(!plan.active);
    }

    // 3. Chunk continuation boundary safety (pos starts at 500, so g=0,1,2 have unknown history!)
    {
        const int M = 128;
        std::vector<int32_t> slots(M, 0), toks(M, 42), pos(M);
        for (int i = 0; i < M; ++i) pos[i] = 500 + i;
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/false, plan);
        assert(plan.active);
        // g=0,1,2 cannot verify history prior to g=0 -> 3 guaranteed-unique boundary entries!
        // g=3..127 all have verified exact 4-gram (42, 42, 42, 42) -> 1 shared unique entry!
        assert(plan.unique_m == 4);
        assert(plan.row_to_unique[0] == 0);
        assert(plan.row_to_unique[1] == 1);
        assert(plan.row_to_unique[2] == 2);
        for (int i = 3; i < M; ++i) {
            assert(plan.row_to_unique[i] == 3);
        }
    }

    // 4. SP slice lookback (proj_start > 0): history in [proj_start - 3 .. proj_start - 1] IS known!
    {
        const int M_tot = 256;
        std::vector<int32_t> slots(M_tot, 0), toks(M_tot, 77), pos(M_tot);
        for (int i = 0; i < M_tot; ++i) pos[i] = 100 + i;
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M_tot,
            /*proj_start=*/64, /*proj_m=*/128,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/false, plan);
        assert(plan.active);
        // All 128 rows in [64..191] have verified contiguous history in [61..191] -> 1 unique 4-gram!
        assert(plan.unique_m == 1);
        assert(plan.unique_src[0] == 0);
        for (int r = 0; r < 128; ++r) assert(plan.row_to_unique[r] == 0);
    }

    // 5. Multi-slot isolation: two slots starting at pos=0 with SAME 4-grams CAN merge,
    //    while slot transition at pos >= 1 MUST NOT pull tokens from previous slot!
    {
        const int M = 128;
        std::vector<int32_t> slots(M), toks(M, 9), pos(M);
        for (int i = 0; i < 64; ++i) { slots[i] = 0; pos[i] = i; }
        for (int i = 64; i < 128; ++i) { slots[i] = 1; pos[i] = (i - 64) + 10; } // slot 1 starts at pos=10 (unknown history for first 3!)
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/false, plan);
        assert(plan.active);
        // Slot 0: pos 0, 1, 2 (3 pad variants) + pos 3..63 (1 full (9,9,9,9)) = 4 unique
        // Slot 1: i=64,65,66 (unknown history -> 3 guaranteed-unique!) + i=67..127 (matches (9,9,9,9) -> reuses u=3!)
        assert(plan.unique_m == 7);
        assert(plan.row_to_unique[64] == 4);
        assert(plan.row_to_unique[65] == 5);
        assert(plan.row_to_unique[66] == 6);
        assert(plan.row_to_unique[67] == 3);
    }

    // 6. Env disable & BINV cuBLAS boundary guard
    {
        const int M = 2048;
        std::vector<int32_t> slots(M, 0), toks(M, 5), pos(M);
        for (int i = 0; i < M; ++i) pos[i] = i;
        EngramDedupPlan plan;
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/0, /*preserve_binv_cublas_boundary=*/false, plan);
        assert(!plan.active);

        // With preserve_binv_cublas_boundary=true, proj_m=2048 -> unique_m=4 crosses 1024 -> skipped
        build_exact_4gram_dedup_plan(
            slots.data(), toks.data(), pos.data(), M, 0, M,
            /*env_mode=*/1, /*preserve_binv_cublas_boundary=*/true, plan);
        assert(!plan.active);
        assert(plan.unique_m == 4);
    }
}

void test_w1w3_scale_unpack_and_bounds() {
    using namespace ds41::prefill_w1w3_p24d;

    // 1. Exhaustive Mode-1 packed unpack equivalence across all valid (base, bits4).
    for (int base = 0; base <= 255; ++base) {
        const uint32_t brep = replicate_u8x4(static_cast<uint8_t>(base));
        for (uint32_t bits = 0; bits < 16u; ++bits) {
            if (base == 255 && bits != 0u) continue;
            const uint32_t ref =
                (static_cast<uint32_t>(base) + (bits & 1u))
                | ((static_cast<uint32_t>(base) + ((bits >> 1) & 1u)) << 8)
                | ((static_cast<uint32_t>(base) + ((bits >> 2) & 1u)) << 16)
                | ((static_cast<uint32_t>(base) + ((bits >> 3) & 1u)) << 24);
            assert(unpack_mode1_4(brep, bits) == ref);
        }
    }

    // 2. Exhaustive Mode-2 packed unpack equivalence across all valid (base, bv8).
    for (int base = 0; base <= 255; ++base) {
        const uint32_t brep = replicate_u8x4(static_cast<uint8_t>(base));
        for (uint32_t bv = 0; bv < 256u; ++bv) {
            const uint32_t d0 = bv & 3u;
            const uint32_t d1 = (bv >> 2) & 3u;
            const uint32_t d2 = (bv >> 4) & 3u;
            const uint32_t d3 = (bv >> 6) & 3u;
            if (base + static_cast<int>(d0) > 255 ||
                base + static_cast<int>(d1) > 255 ||
                base + static_cast<int>(d2) > 255 ||
                base + static_cast<int>(d3) > 255) {
                continue;
            }
            const uint32_t ref =
                (static_cast<uint32_t>(base) + d0)
                | ((static_cast<uint32_t>(base) + d1) << 8)
                | ((static_cast<uint32_t>(base) + d2) << 16)
                | ((static_cast<uint32_t>(base) + d3) << 24);
            assert(unpack_mode2_4(brep, bv) == ref);
        }
    }

    // 3. ASan + explicit bounds regression across admitted H <= 5120 (notably H=4096 -> 16B payload).
    const uintptr_t aligned = 0x10000u;
    const int cap = 4096 * 6;
    const int kTestHs[] = {128, 256, 384, 512, 768, 1024, 1152, 2048, 3968, 4096, 4224, 4992, 5120};
    for (int H : kTestHs) {
        assert(can_use_w1w3_p24d(4096, H, 576, true, false, -1, aligned, aligned, true, cap));
        const int k_blks = H >> 5;
        const int k_steps = H / 128;
        const int nbytes = mode1_payload_bytes(k_blks);
        if (H == 4096) assert(nbytes == 16);
        if (H == 5120) assert(nbytes == 20);

        // Exact-sized heap allocation: ASan places a poisoned redzone at row[2 + nbytes].
        const size_t total_bytes = static_cast<size_t>(2 + nbytes);
        auto row = std::make_unique<uint8_t[]>(total_bytes);
        const uint8_t base = static_cast<uint8_t>(118 + (H / 128) % 13);
        row[0] = 1u;
        row[1] = base;
        std::vector<uint8_t> raw_scales(static_cast<size_t>(k_blks), base);
        for (int b = 0; b < nbytes; ++b) row[2 + b] = 0u;
        for (int kb = 0; kb < k_blks; ++kb) {
            const uint8_t bit = static_cast<uint8_t>(((kb * 7 + H / 128) & 1));
            raw_scales[static_cast<size_t>(kb)] = static_cast<uint8_t>(base + bit);
            if (bit) row[2 + (kb >> 3)] |= static_cast<uint8_t>(1u << (kb & 7));
        }

        const uint8_t* payload = row.get() + 2;
        uint32_t hw[5] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
        size_t bytes_read = 0;
        preload_mode1_words(payload, k_blks, hw, [&](const uint8_t* p) -> uint8_t {
            assert(p >= payload && p < payload + nbytes);
            ++bytes_read;
            return *p;
        });
        assert(bytes_read == static_cast<size_t>(nbytes));

        const uint32_t brep = replicate_u8x4(base);
        for (int ks = 0; ks < k_steps; ++ks) {
            const uint32_t bits = (hw[ks >> 3] >> ((ks & 7) * 4)) & 0xFu;
            const uint32_t got = unpack_mode1_4(brep, bits);
            const uint32_t expected =
                static_cast<uint32_t>(raw_scales[static_cast<size_t>(ks * 4 + 0)])
                | (static_cast<uint32_t>(raw_scales[static_cast<size_t>(ks * 4 + 1)]) << 8)
                | (static_cast<uint32_t>(raw_scales[static_cast<size_t>(ks * 4 + 2)]) << 16)
                | (static_cast<uint32_t>(raw_scales[static_cast<size_t>(ks * 4 + 3)]) << 24);
            assert(got == expected);
        }
    }
}

} // namespace

int main() {
    test_w1w3_p24d_policy();
    test_w1w3_scale_unpack_and_bounds();
    test_engram_dedup_exact_4gram();
    std::printf("PASS test_p24d_w1w3_engram_host\n");
    return 0;
}
