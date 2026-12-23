// ============================================================================
// tests/test_p18d_policy_host.cpp — Pass 18D Host Policy Unit Test
//   Verifies DS41_PREFILL_CQSP64_QTILED env parsing, silicon-verified dispatch
//   gates (SWA-only P48 + Chunk 0 Q=4 + deep-ctx fallback), GB10 SMEM bounds,
//   and TMA wq_a+wkv dispatch policy.
// ============================================================================

#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_tma.cuh"

#include <cassert>
#include <cstdio>

using namespace ds41::prefill_cqsp64;
using namespace ds41::prefill_tma;

int main() {
    // 1. SMEM budget strictly within GB10 99 KiB (101,376 B) max dynamic SMEM
    static_assert(kCqsp64FlashSmemBytes <= 101376u, "V0 SMEM overflow");
    static_assert(kCqsp64HalfRegQSmemBytes <= 101376u, "HalfRegQ SMEM overflow");
    assert(kCqsp64HalfRegQSmemBytes == 100928u);

    // 2. DS41_PREFILL_CQSP64_QTILED env parsing
    assert(parse_prefill_cqsp64_qtiled_env(nullptr) == 1);
    assert(parse_prefill_cqsp64_qtiled_env("")      == 1);
    assert(parse_prefill_cqsp64_qtiled_env("0")     == 0);
    assert(parse_prefill_cqsp64_qtiled_env("1")     == 1);
    assert(parse_prefill_cqsp64_qtiled_env("2")     == 2);

    // DS41_PREFILL_FA_FAST_START: default 3 (unset/empty); 1 = layers 0-1, 2 and 3 = layers 2-19 as well, "0"/malformed off
    assert(parse_prefill_fa_fast_start_env(nullptr) == 3);
    assert(parse_prefill_fa_fast_start_env("") == 3);
    for (const char* off : {"0", "4", "-1", "10", "on", "1 ", "/", ":"}) assert(parse_prefill_fa_fast_start_env(off) == 0);
    assert(parse_prefill_fa_fast_start_env("1") == 1 && parse_prefill_fa_fast_start_env("2") == 2 && parse_prefill_fa_fast_start_env("3") == 3);
    for (bool csa2 : {false, true}) for (int mode = 0; mode <= 3; ++mode)
        assert(prefill_fa_fast_start_applies(mode, csa2) == (mode > 0 && (!csa2 || mode > 1)));

    // 3. Mode 0 disables HalfRegQ on all shapes
    assert(select_cqsp64_qtiled_plan(0, 4096, false, false, true, 114688, false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(0, 4096, true,  true,  true, 0,      false, true) == Cqsp64QtiledPlan::Baseline);

    // 4. Mode 1 (default): SWA-only (L0/L1) uses P48 contiguous query-tiled HalfRegQ across M_sp >= 256
    assert(select_cqsp64_qtiled_plan(1, 1024, false, false, true, 114688, false, true) == Cqsp64QtiledPlan::HalfRegQP48Swa);
    assert(select_cqsp64_qtiled_plan(1, 2048, false, false, true, 0,      false, true) == Cqsp64QtiledPlan::HalfRegQP48Swa);
    assert(select_cqsp64_qtiled_plan(1, 4096, false, false, true, 114688, false, true) == Cqsp64QtiledPlan::HalfRegQP48Swa);
    // Guardrails: too small M_sp, missing inline MXFP8, batch_win_prev, or missing O_fp8 fall back cleanly
    assert(select_cqsp64_qtiled_plan(1,  128, false, false, true, 114688, false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, false, false, false, 114688, false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, false, false, true, -1,     false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, false, false, true, 114688, true,  true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, false, false, true, 114688, false, false) == Cqsp64QtiledPlan::Baseline);

    // 5. Mode 1 (default): CSA2+SWA Chunk 0 (inline_win_p0 == 0, M_sp >= 2048) uses Q=4 Interleaved HalfRegQ
    assert(select_cqsp64_qtiled_plan(1, 2048, true, true, true, 0, false, true) == Cqsp64QtiledPlan::HalfRegQQ4Csa2);
    assert(select_cqsp64_qtiled_plan(1, 4096, true, true, true, 0, false, true) == Cqsp64QtiledPlan::HalfRegQQ4Csa2);
    // Small Chunk 0 (M_sp=1024), missing phys_rows, or deep ctx (inline_win_p0 > 0) stay on V0 in mode 1
    assert(select_cqsp64_qtiled_plan(1, 1024, true, true,  true, 0,      false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, true, false, true, 0,      false, true) == Cqsp64QtiledPlan::Baseline);
    assert(select_cqsp64_qtiled_plan(1, 4096, true, true,  true, 114688, false, true) == Cqsp64QtiledPlan::Baseline);

    // 6. Mode 2 forces HalfRegQ Q=4 on deep ctx CSA2+SWA as well
    assert(select_cqsp64_qtiled_plan(2, 4096, true, true, true, 114688, false, true) == Cqsp64QtiledPlan::HalfRegQQ4Csa2);
    assert(select_cqsp64_qtiled_plan(2, 1024, true, true, true, 114688, false, true) == Cqsp64QtiledPlan::HalfRegQQ4Csa2);

    // 7. TMA wq_a+wkv shape gates
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,  1024, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,  2048, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,  4096, 1792, 5120));
    assert( should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1, 16384, 1792, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv, 0,  4096, 1792, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,   256, 1792, 5120));
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,  4096, 1728, 5120)); // N % 128 != 0
    assert(!should_use_tma_for_shape(TmaShapeKind::WqAWkv, 1,  4096, 1792, 5100)); // K % 64 != 0

    std::printf("[PASS] test_p18d_policy_host (DS41_PREFILL_CQSP64_QTILED + HalfRegQ SMEM + TMA wq_a+wkv gates)\n");
    return 0;
}
