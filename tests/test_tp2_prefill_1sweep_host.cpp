// ============================================================================
// tests/test_tp2_prefill_1sweep_host.cpp — Wave A3 Host Verification:
//   1. Zero-Extra-RAM 1-Sweep 16K/32K/64K Column-Tiled W2 + Arena Stash Planner
//      (`plan_tp2_prefill_w2_tiles`), exact byte budgets & non-overlap
//   2. Contiguous W2-Tail + S2 Stash Addressing Parity (`T = 2, 4, 8`) with
//      ZERO pointer-underflow UB (`w2_slot_off = 0, w2_col_base = N_tile`)
//   3. 0-ULP Bit-Exact Multi-Tile Canonical Combine (including in-place
//      `d_shared_out == d_moe_out` aliasing & fail-closed fault zeroing)
//   4. Exact `live_bytes_bound_overlap` & `parking_fits` for TP=2/3/4
//      (proving `parking_fits(16384, 16384, 2, false) == true` with >500 MiB slack
//      and `parking_fits(16384, 16384, 2, true) == false`, plus exact runtime
//      `copy_overlap()` upper-bound verification!)
//   5. Staggered C4 `14 -> 4` Encoder Sweeps & `DualRegimeConfig` (`16384` cap,
//      2-layer Engram-safe yield cadence for `rows > 8192`)
//   6. Source wiring checks across owned `.cuh`/`.hpp` files
// ============================================================================

#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif

#include "ds41_prefill_slice.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp2_prefill_plan.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_checks = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static uint32_t f32_bits(float x) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

static std::string read_file_text(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string out(sz > 0 ? static_cast<size_t>(sz) : 0u, '\0');
    if (sz > 0) {
        (void)std::fread(out.data(), 1u, static_cast<size_t>(sz), f);
    }
    std::fclose(f);
    return out;
}

static void verify_arena_non_overlap(
    const ds41::tp2_split_moe::Tp2PrefillW2TilePlan& p,
    size_t arena_bytes
) {
    namespace sp = ds41::tp2_split_moe;
    if (!p.use_arena) return;
    CHECK(p.partials_offset == 0u);
    CHECK(p.partials_bytes > 0u);
    CHECK(p.csr_tail_offset + p.csr_tail_bytes == arena_bytes);
    if (p.num_tiles > 1) {
        CHECK(p.num_windows == 1);
        CHECK((p.tile_width % 64) == 0);
        CHECK((p.partials_bytes % 256u) == 0u);
        CHECK((p.stash_offset % 256u) == 0u);
        CHECK((p.stash_slot_stride % 256u) == 0u);
        CHECK((p.stash_src_off % 16u) == 0u);
        CHECK(p.stash_offset >= p.partials_offset + p.partials_bytes);
        CHECK(p.stash_total_bytes == static_cast<size_t>(p.max_stashed_cold) * p.stash_slot_stride);
        CHECK(p.stash_offset + p.stash_total_bytes <= p.csr_tail_offset);
        CHECK(p.stash_src_off >= sp::kTp2OffW2);
        CHECK(p.stash_src_off + p.stash_copy_bytes == sp::kTp2RawRecordBytes);
        CHECK(p.stash_src_off + p.stash_copy_bytes <= sp::kTp2SlotStrideBytes);
        CHECK(p.stash_s2_off + sp::kTp2S2Bytes == p.stash_copy_bytes);
        CHECK(p.arena_slack_bytes == p.csr_tail_offset - (p.stash_offset + p.stash_total_bytes));
    } else {
        CHECK(p.partials_offset + p.partials_bytes <= p.csr_tail_offset);
        CHECK(p.stash_copy_bytes == 0u);
        CHECK(p.stash_total_bytes == 0u);
    }
}

// ============================================================================
// Suite 1: `plan_tp2_prefill_w2_tiles` Exact Byte Math & Non-Overlap Proofs
// ============================================================================
static void test_w2_tile_planner_and_arena_layout() {
    std::printf("[Suite 1] plan_tp2_prefill_w2_tiles: M=64..65536, n_cold=0..265, exact bytes...\n");
    namespace sp = ds41::tp2_split_moe;

    constexpr size_t kArenaBytes   = 1462590464ull; // 1,394.835 MiB real GB10 16K ScratchArena peak
    constexpr size_t kCsrTailBytes = 16ULL << 20;   // 16,777,216 B
    constexpr int    kDefaultCap   = 64;             // Mode B dedicated partials cap

    // 1a. Small batch M <= 64 -> dedicated d_tp2_partials_ (zero arena reuse!)
    {
        const auto p = sp::plan_tp2_prefill_w2_tiles(64, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(!p.use_arena);
        CHECK(p.num_tiles == 1);
        CHECK(p.tile_width == 5120);
        CHECK(p.win_cap == 64);
        CHECK(p.num_windows == 1);
    }

    // 1b. Medium batches M = 2048, 8192, 11766 -> T = 1 single-window arena (zero stash copy!)
    for (int M : {2048, 8192, 11766}) {
        const auto p = sp::plan_tp2_prefill_w2_tiles(M, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(p.use_arena);
        CHECK(p.num_tiles == 1);
        CHECK(p.tile_width == 5120);
        CHECK(p.win_cap == 11766);
        CHECK(p.num_windows == 1);
        CHECK(p.stash_copy_bytes == 0u);
        verify_arena_non_overlap(p, kArenaBytes);
    }

    // 1c. Boundary M = 11767 -> immediately switches to T = 2, 1 single window!
    {
        const auto p = sp::plan_tp2_prefill_w2_tiles(11767, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(p.use_arena);
        CHECK(p.num_tiles == 2);
        CHECK(p.tile_width == 2560);
        CHECK(p.num_windows == 1);
        CHECK(p.win_cap == 11767);
        verify_arena_non_overlap(p, kArenaBytes);
    }

    // 1d. M = 16,384 across ALL n_cold in 0..192 (exact match)
    for (int n_cold = 0; n_cold <= 192; ++n_cold) {
        const auto p = sp::plan_tp2_prefill_w2_tiles(16384, sp::kTp2BlobOffsets, kArenaBytes, n_cold, kDefaultCap);
        CHECK(p.use_arena);
        CHECK(p.num_tiles == 2);
        CHECK(p.tile_width == 2560);
        CHECK(p.num_windows == 1);
        CHECK(p.win_cap == 16384);
        CHECK(p.max_stashed_cold == n_cold);
        CHECK(p.partials_bytes == 1006632960ull);  // 960.0 MiB exact
        CHECK(p.stash_src_off == 7766016ull);      // 6,291,456 + 2560 * 576
        CHECK(p.stash_copy_bytes == 1658880ull);   // 1,474,560 + 184,320
        CHECK(p.stash_slot_stride == 1658880ull);  // exact multiple of 4096 B
        CHECK(p.stash_s2_off == 1474560ull);
        CHECK(p.stash_total_bytes == static_cast<size_t>(n_cold) * 1658880ull);
        verify_arena_non_overlap(p, kArenaBytes);
    }
    // Exact slack at M = 16,384, n_cold = 158: 177,077,248 B!
    {
        const auto p158 = sp::plan_tp2_prefill_w2_tiles(16384, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(p158.stash_total_bytes == 262103040ull);
        CHECK(p158.arena_slack_bytes == 177077248ull);
        CHECK(p158.csr_tail_offset == kArenaBytes - kCsrTailBytes);
        std::printf("  16K T=2 (n_cold=158): partials=%zu B, stash=%zu B, slack=%zu B (%.2f MiB)\n",
                    p158.partials_bytes, p158.stash_total_bytes, p158.arena_slack_bytes,
                    static_cast<double>(p158.arena_slack_bytes) / (1024.0 * 1024.0));
    }

    // 1e. M = 32,768 (T = 4) and M = 65,536 (T = 8) exact numbers + graceful fallback!
    {
        const auto p32k = sp::plan_tp2_prefill_w2_tiles(32768, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(p32k.use_arena && p32k.num_tiles == 4 && p32k.tile_width == 1280 && p32k.num_windows == 1);
        CHECK(p32k.partials_bytes == 1006632960ull);
        CHECK(p32k.stash_copy_bytes == 2396160ull);
        CHECK(p32k.stash_total_bytes == 378593280ull);
        CHECK(p32k.arena_slack_bytes == 60587008ull);
        verify_arena_non_overlap(p32k, kArenaBytes);

        const auto p64k = sp::plan_tp2_prefill_w2_tiles(65536, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap);
        CHECK(p64k.use_arena && p64k.num_tiles == 8 && p64k.tile_width == 640 && p64k.num_windows == 1);
        CHECK(p64k.partials_bytes == 1006632960ull);
        CHECK(p64k.stash_copy_bytes == 2764800ull);
        CHECK(p64k.stash_total_bytes == 436838400ull);
        CHECK(p64k.arena_slack_bytes == 2341888ull);
        verify_arena_non_overlap(p64k, kArenaBytes);

        // 159 cold experts at 64K overflows T=8 by ~423 KB -> MUST fall back cleanly to T=1 windowed!
        const auto p64k_fb = sp::plan_tp2_prefill_w2_tiles(65536, sp::kTp2BlobOffsets, kArenaBytes, 159, kDefaultCap);
        CHECK(p64k_fb.use_arena && p64k_fb.num_tiles == 1 && p64k_fb.win_cap == 11766 && p64k_fb.num_windows == 6);
        verify_arena_non_overlap(p64k_fb, kArenaBytes);
    }

    // 1f. DS41_TP2_PREFILL_1SWEEP=0 fallback at M = 16,384 -> existing 2-window T=1 path!
    {
        const auto p_off = sp::plan_tp2_prefill_w2_tiles(
            16384, sp::kTp2BlobOffsets, kArenaBytes, 158, kDefaultCap, /*enable_1sweep=*/false);
        CHECK(p_off.use_arena && p_off.num_tiles == 1 && p_off.win_cap == 11766 && p_off.num_windows == 2);
        verify_arena_non_overlap(p_off, kArenaBytes);
    }
}

// ============================================================================
// Suite 2: Contiguous W2-Tail + S2 Stash Byte Addressing Parity (`T = 2, 4, 8`)
//          Proves zero-UB `w2_slot_off = 0, w2_col_base = N_tile` reads the
//          EXACT same W2 & S2 bytes as the original 9.000 MiB slot!
// ============================================================================
static void test_stash_addressing_exact_parity() {
    std::printf("[Suite 2] Contiguous W2-tail + S2 stash byte-for-byte addressing parity (T=2,4,8)...\n");
    namespace sp = ds41::tp2_split_moe;

    constexpr size_t kArenaBytes = 1462590464ull;
    constexpr size_t kW2RowBytes = static_cast<size_t>(sp::kTp2InterRank / 2); // 576
    constexpr size_t kS2RowBytes = static_cast<size_t>(sp::kTp2KBlksI);        // 36

    // Populate one synthetic 9.000 MiB expert slot with deterministic pseudo-random bytes
    std::vector<uint8_t> slot(sp::kTp2SlotStrideBytes);
    for (size_t i = 0; i < slot.size(); ++i) {
        slot[i] = static_cast<uint8_t>((i * 1315423911ull + 17ull) >> 24);
    }

    const int test_ms[3] = {16384, 32768, 65536};
    const int want_ts[3] = {2, 4, 8};
    for (int idx = 0; idx < 3; ++idx) {
        const auto plan = sp::plan_tp2_prefill_w2_tiles(test_ms[idx], sp::kTp2BlobOffsets, kArenaBytes, 158, 64);
        CHECK(plan.num_tiles == want_ts[idx]);

        // Perform the exact single contiguous stash copy performed by `rt_tp2_stash_cold_w2_tail_kernel`
        std::vector<uint8_t> stash(plan.stash_copy_bytes);
        std::memcpy(stash.data(), slot.data() + plan.stash_src_off, plan.stash_copy_bytes);

        // Verify every column across Tiles 1 .. T-1 reads IDENTICAL W2 and S2 bytes
        const int n_tile = plan.tile_width;
        for (int tile = 1; tile < plan.num_tiles; ++tile) {
            const int col0        = tile * n_tile;
            const int w2_col_base = n_tile;
            const uint8_t* w2_stash = stash.data() + 0u;
            const uint8_t* s2_stash = stash.data() + plan.stash_s2_off;
            const uint8_t* w2_orig  = slot.data() + sp::kTp2OffW2;
            const uint8_t* s2_orig  = slot.data() + sp::kTp2OffS2;

            for (int local_c = 0; local_c < n_tile; ++local_c) {
                const int global_c = col0 + local_c;
                const int stash_w2_row = (col0 - w2_col_base) + local_c;
                CHECK(std::memcmp(
                    w2_stash + static_cast<size_t>(stash_w2_row) * kW2RowBytes,
                    w2_orig  + static_cast<size_t>(global_c) * kW2RowBytes,
                    kW2RowBytes) == 0);
                CHECK(std::memcmp(
                    s2_stash + static_cast<size_t>(global_c) * kS2RowBytes,
                    s2_orig  + static_cast<size_t>(global_c) * kS2RowBytes,
                    kS2RowBytes) == 0);
            }
        }
    }
}

// ============================================================================
// Suite 3: 0-ULP Bit-Exact Multi-Tile Canonical Combine (Including In-Place
//          `d_shared_out == d_moe_out` Aliasing & Fail-Closed Fault Zeroing)
// ============================================================================
static void test_multitile_canonical_combine_0ulp() {
    std::printf("[Suite 3] 0-ULP multi-tile canonical combine (T=1 vs T=2,4,8, in-place alias, fail-closed)...\n");
    namespace sp = ds41::tp2_split_moe;

    constexpr int M = 16;
    constexpr int H = 512; // multiple of 8 * 64 = 512
    std::mt19937 rng(0xA315EE9u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    std::vector<float> shared(static_cast<size_t>(M) * H);
    std::vector<float> full_partials(static_cast<size_t>(M) * 6u * H);
    for (float& v : shared) v = dist(rng);
    for (float& v : full_partials) v = dist(rng);

    std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
    sp::canonical_combine_f32_host(shared.data(), full_partials.data(), ref_out.data(), M, H);

    for (int T : {2, 4, 8}) {
        const int n_tile = H / T;
        // Simulate in-place aliasing (`pf_sh_base == d_moe_out`), matching arena mode in `26_moe.cuh`!
        std::vector<float> tiled_out = shared;
        std::vector<float> tile_partials(static_cast<size_t>(M) * 6u * n_tile, -777.0f);

        for (int tile = 0; tile < T; ++tile) {
            const int col0 = tile * n_tile;
            for (int tok = 0; tok < M; ++tok) {
                for (int s = 0; s < 6; ++s) {
                    std::memcpy(
                        tile_partials.data() + (static_cast<size_t>(tok) * 6u + s) * n_tile,
                        full_partials.data() + (static_cast<size_t>(tok) * 6u + s) * H + col0,
                        static_cast<size_t>(n_tile) * sizeof(float));
                }
            }
            sp::canonical_combine_f32_host(
                tiled_out.data(), tile_partials.data(), tiled_out.data(),
                M, n_tile, sp::kTp2FaultNone, /*out_stride=*/H, /*col0=*/col0);
        }

        for (size_t i = 0; i < ref_out.size(); ++i) {
            CHECK(f32_bits(tiled_out[i]) == f32_bits(ref_out[i]));
        }

        // Fail-closed: latched fault zeros all columns across every tile
        std::vector<float> fault_out(static_cast<size_t>(M) * H, 42.0f);
        for (int tile = 0; tile < T; ++tile) {
            sp::canonical_combine_f32_host(
                shared.data(), tile_partials.data(), fault_out.data(),
                M, n_tile, sp::kTp2FaultIoError, /*out_stride=*/H, /*col0=*/tile * n_tile);
        }
        for (float v : fault_out) CHECK(f32_bits(v) == 0u);
    }
}

// ============================================================================
// Suite 4: `live_bytes_bound_overlap` & `parking_fits` for TP=2/3/4
// ============================================================================
static void test_parking_overlap_and_tp234_bounds() {
    std::printf("[Suite 4] live_bytes_bound_overlap & parking_fits for TP=2/3/4 (normal vs poison)...\n");
    namespace ps = ds41::prefill_slice;

    constexpr size_t kCap16k = static_cast<size_t>(16384 - ps::kReservedRows) * ps::kH4RowBytes; // 560 MiB
    CHECK(kCap16k == 587202560ull);

    // 4a. TP=2 production non-poison vs poison mode
    const size_t ov_tp2_16k = ps::live_bytes_bound_overlap(16384, 2);
    const size_t full_tp2_16k = ps::live_bytes_bound(16384, 2);
    CHECK(ov_tp2_16k < 50ULL * 1024ULL * 1024ULL); // ~44.53 MiB
    CHECK(kCap16k - ov_tp2_16k > 500ULL * 1024ULL * 1024ULL); // > 500 MiB slack!
    CHECK(full_tp2_16k > kCap16k); // ~661 MiB > 560 MiB
    std::printf("  TP=2 16K parking: overlap=%.2f MiB (slack=%.2f MiB), full_poison=%.2f MiB, cap=%.2f MiB\n",
                static_cast<double>(ov_tp2_16k) / (1024.0 * 1024.0),
                static_cast<double>(kCap16k - ov_tp2_16k) / (1024.0 * 1024.0),
                static_cast<double>(full_tp2_16k) / (1024.0 * 1024.0),
                static_cast<double>(kCap16k) / (1024.0 * 1024.0));

    CHECK(ps::parking_fits(16384, 16384, 2) == true);
    CHECK(ps::parking_fits(16384, 16384, 2, false) == true);
    CHECK(ps::parking_fits(16384, 16384, 2, true) == false);
    CHECK(ps::parking_fits(15457, 16384, 2, false) == true);
    CHECK(ps::parking_fits(15457, 16384, 2, true) == false);
    CHECK(ps::parking_fits(13876, 16384, 2, true) == true);
    CHECK(ps::parking_fits(13877, 16384, 2, true) == false);
    CHECK(ps::parking_fits(8192, 8192, 2, false) == true);
    CHECK(ps::parking_fits(4096, 4096, 2, false) == true);
    CHECK(ps::parking_fits(2048, 2048, 2, false) == false);

    // 4b. TP=3 and TP=4 compatibility (both normal and poison!)
    CHECK(ps::parking_fits(16384, 16384, 3, false) == true);
    CHECK(ps::parking_fits(16384, 16384, 3, true) == true);
    CHECK(ps::parking_fits(8192, 8192, 3, false) == true);
    CHECK(ps::parking_fits(16384, 16384, 4, false) == true);
    CHECK(ps::parking_fits(16384, 16384, 4, true) == true);
    CHECK(ps::parking_fits(8192, 8192, 4, false) == true);
    CHECK(ps::parking_fits(4096, 4096, 4, false) == false); // preserves existing TP=4 test contract!

    // 4c. Exact runtime `copy_overlap()` upper-bound simulation for Block-SP & Ping-Pong
    //     on Rank 0 (worst-case offset == 0) across world in {2, 3, 4} and rows in {2048..16384}!
    for (int world : {2, 3, 4}) {
        const size_t act_row = std::max<size_t>(
            8192u, static_cast<size_t>(ds41::tp::max_heads(world)) * size_t(ds41::kHeadDim));
        for (int rows : {2048, 4096, 8192, 15457, 16384}) {
            const size_t n = static_cast<size_t>(ds41::tp::sp_stride(rows, ds41::tp::sp_layout_world(world)));
            const size_t h = static_cast<size_t>(ds41::kHiddenSize);
            struct Region { size_t off; size_t bytes; size_t row_bytes; };
            std::vector<Region> block_sp = {
                {0u, n * ps::kH4RowBytes, ps::kH4RowBytes},
                {0u, n * 16u, 16u},
                {0u, n * h * 2u, h * 2u},
                {0u, n * h, act_row},
                {0u, n * (h / 32u), act_row / 32u},
                {0u, n * 96u, 96u},
                {0u, n * 16u, 16u},
                {0u, n * 16u, 16u},
                {0u, n * 64u, 64u},
                {0u, n * 4u, 4u},
                // append_prefill_common_live (6 x int32 + comp_topk + cqsp64_topk_phys + win_prev)
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * 4u, 4u},
                {0u, size_t(rows) * ds41::kIndexTopK * 4u, size_t(ds41::kIndexTopK) * 4u},
                {0u, (n + 1u) * ps::kCqsp64TopkPhysRowBytes, ps::kCqsp64TopkPhysRowBytes},
                {0u, size_t(rows) * ds41::kSwaWindow * 4u, size_t(ds41::kSwaWindow) * 4u},
            };
            size_t used = 0u;
            for (const auto& r : block_sp) {
                const size_t ov = ps::overlap_bytes(r.off, r.bytes, r.row_bytes);
                if (ov == 0u) continue;
                used = (used + ov + 255u) & ~size_t(255u);
            }
            const size_t bound = ps::live_bytes_bound_overlap(rows, world);
            CHECK(used <= bound);
        }
    }
}

// ============================================================================
// Suite 5: Staggered C4 `14 -> 4` Sweeps & `DualRegimeConfig` Lifted Default
// ============================================================================
static void test_staggered_c4_4_sweeps_and_dual_regime() {
    std::printf("[Suite 5] Staggered C4 14->4 sweeps & DualRegimeConfig (16384 cap, 2-layer wide yields)...\n");
    namespace ps = ds41::prefill_slice;

    // 5a. Default active_decode_chunk_cap is 16384 for TP=2 (overridable via DS41_TP2_INTERLEAVE_CHUNK)
    {
        ps::DualRegimeConfig def{};
        CHECK(def.active_decode_chunk_cap == 16384);
        ::unsetenv("DS41_TP2_DUAL_REGIME_PREFILL");
        ::unsetenv("DS41_TP2_INTERLEAVE_CHUNK");
        const auto env_tp2 = ps::DualRegimeConfig::from_env(2);
        CHECK(env_tp2.enabled);
        CHECK(env_tp2.active_decode_chunk_cap == 16384);
        ::setenv("DS41_TP2_INTERLEAVE_CHUNK", "4096", 1);
        CHECK(ps::DualRegimeConfig::from_env(2).active_decode_chunk_cap == 4096);
        ::unsetenv("DS41_TP2_INTERLEAVE_CHUNK");
    }

    // 5b. Simulate Staggered C4 prompts [15457, 15460, 15460, 15459]:
    //     Stream 1 solo (0 active decoders), Streams 2..4 with active decoders -> 4 sweeps total!
    {
        const auto cfg = ps::DualRegimeConfig::from_env(2);
        const std::array<int, 4> prompts = {15457, 15460, 15460, 15459};
        int total_encoder_sweeps = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const int decoders = static_cast<int>(i); // 0, 1, 2, 3 active decoders
            const auto dec = ps::plan_dual_regime_prefill(cfg, decoders, 16384, 0, prompts[i], true);
            const int chunks = (prompts[i] + dec.chunk_cap - 1) / dec.chunk_cap;
            CHECK(chunks == 1);
            CHECK(ps::parking_fits(prompts[i], 16384, 2, false));
            total_encoder_sweeps += chunks;
        }
        CHECK(total_encoder_sweeps == 4); // Down from 14 sweeps -> 4 sweeps!
    }

    // 5c. Wide-chunk (> 8192 rows) 2-layer Engram-safe yield cadence vs <= 8192 3-layer cadence
    {
        auto cfg = ps::DualRegimeConfig::from_env(2);
        std::vector<int> wide_cuts;
        int cur = 0;
        while (true) {
            const auto d = ps::plan_dual_regime_prefill(cfg, /*active_decoders=*/2, 16384, cur, 15457, true);
            CHECK(d.regime == ps::PrefillRegime::ActiveDecodeInterleave);
            CHECK(d.chunk_cap == 16384);
            if (d.next_cut_mask == 0u) break;
            CHECK(ps::valid_mask(d.next_cut_mask));
            CHECK((d.next_cut_mask & ps::kEngramNoYieldMask) == 0u); // Never yields on Engram L14!
            int bit = 0;
            while (((d.next_cut_mask >> bit) & 1u) == 0u) ++bit;
            CHECK(bit - cur <= 2); // Every segment <= 2 layers!
            wide_cuts.push_back(bit);
            cur = bit;
        }
        const std::vector<int> want_wide = {2, 4, 6, 8, 10, 12, 13, 15, 17, 19, 20};
        CHECK(wide_cuts == want_wide);

        // <= 8192 rows keeps the classic [2,5,8,11,13,17,20] cadence
        std::vector<int> narrow_cuts;
        cur = 0;
        while (true) {
            const auto d = ps::plan_dual_regime_prefill(cfg, 2, 16384, cur, 4096, true);
            if (d.next_cut_mask == 0u) break;
            int bit = 0;
            while (((d.next_cut_mask >> bit) & 1u) == 0u) ++bit;
            narrow_cuts.push_back(bit);
            cur = bit;
        }
        const std::vector<int> want_narrow = {2, 5, 8, 11, 13, 17, 20};
        CHECK(narrow_cuts == want_narrow);
    }
}

// ============================================================================
// Suite 6: Source Integration Contract Checks Across Owned Files
// ============================================================================
static void test_source_wiring_contracts() {
    std::printf("[Suite 6] Source wiring contracts across ds41_tp2_split_moe.cuh, 26_moe.cuh, ds41_prefill_slice.hpp, 27b_prefill_slice.cuh...\n");
    const std::string sp  = read_file_text("include/ds41_tp2_split_moe.cuh");
    const std::string m26 = read_file_text("src/runtime/26_moe.cuh");
    const std::string ps  = read_file_text("include/ds41_prefill_slice.hpp");
    const std::string s27 = read_file_text("src/runtime/27b_prefill_slice.cuh");
    CHECK(!sp.empty() && !m26.empty() && !ps.empty() && !s27.empty());

    CHECK(sp.find("plan_tp2_prefill_w2_tiles(") != std::string::npos);
    CHECK(sp.find("launch_tp2_prefill_w1w3_slots(") != std::string::npos);
    CHECK(sp.find("launch_tp2_prefill_w2_tile_slots(") != std::string::npos);
    CHECK(sp.find("rt_tp2_stash_cold_w2_tail_kernel") != std::string::npos);
    CHECK(sp.find("launch_tp2_stash_cold_w2_tail(") != std::string::npos);

    // Ensure stash copy happens BEFORE cudaEventRecord(tp2_pf_bank_ev_[cur_bank]) in 26_moe.cuh fallback path
    const size_t stash_pos = m26.find("launch_tp2_stash_cold_w2_tail(");
    const size_t ev_pos    = (stash_pos != std::string::npos)
        ? m26.find("cudaEventRecord(tp2_pf_bank_ev_[cur_bank]", stash_pos)
        : std::string::npos;
    CHECK(stash_pos != std::string::npos && ev_pos != std::string::npos && stash_pos < ev_pos);
    CHECK(m26.find("DS41_TP2_PREFILL_1SWEEP") != std::string::npos);
    CHECK(m26.find("plan_tp2_prefill_w2_tiles(") != std::string::npos);
    CHECK(m26.find("launch_tp2_prefill_w2_tile_slots(") != std::string::npos);
    // The stash copies the W2 tail and S2 as one run of bytes. A compact slot keeps S2 in front of W2.
    for (const int ir : {1152, 2304}) {
        const auto raw = ds41::tp::make_offload_blob_offsets(ir, 5120);
        CHECK(raw.off_s2 == raw.off_w2 + 5120ull * static_cast<size_t>(ir / 2));
        CHECK(ds41::tp::compact_slot_layout(raw).off_s2 < ds41::tp::compact_slot_layout(raw).off_w2);
    }
    CHECK(m26.find("enable_1sweep && !tp2_pool_backing_.blob_compact()") != std::string::npos);

    CHECK(ps.find("live_bytes_bound_overlap(") != std::string::npos);
    CHECK(ps.find("active_decode_chunk_cap = 16384;") != std::string::npos);
    CHECK(s27.find("kTestPoison) != 0") != std::string::npos);

    // Wave B3 source wiring contracts
    const std::string eng = read_file_text("src/engine/07_engram_store.cuh");
    const std::string wob = read_file_text("include/ds41_prefill_wob_canon4.cuh");
    const std::string f29 = read_file_text("src/runtime/29_decode_forward.cuh");
    CHECK(!eng.empty() && !wob.empty() && !f29.empty());

    CHECK(eng.find("caller_is_unsplit && layer_sparse") != std::string::npos);
    CHECK(eng.find("FAIL-CLOSED ownership desync") != std::string::npos);
    CHECK(eng.find("sp_plan.skip && !caller_plan.skip") != std::string::npos);

    CHECK(wob.find("if (world == 2)") != std::string::npos);
    CHECK(wob.find("launch_prefill_wob_canon4<2>(") != std::string::npos);
    CHECK(wob.find("W > 2 && slice_r == 1") != std::string::npos);
    CHECK(wob.find("if constexpr (W > 2)") != std::string::npos);

    CHECK(f29.find("DS41_TP2_PREFILL_WAVE_LM_INCLUDED") != std::string::npos);
    CHECK(f29.find("plan_tp2_layer_major_superchunk(") != std::string::npos);
}

// ============================================================================
// Suite 7: Wave B3 Zero-Partials Ascending-`eid` Wave Sweep Planner + 0-ULP
//          Ticketed Multi-Wave Accumulation (500 Random Tokens) + `eff_*`
// ============================================================================
static void test_wave_b3_ascending_eid_waves_and_0ulp() {
    std::printf("[Suite 7] plan_ascending_eid_waves: all-hot/sparse/bulk, cap=226..384, bank=8/16/64/72, 0-ULP 500 tok...\n");
    namespace wl = ds41::tp2_wave_lm;
    namespace sp = ds41::tp2_split_moe;

    // 7a. Fail-closed invalid inputs
    {
        std::array<bool, wl::kNumExperts> res{};
        res.fill(true);
        CHECK(!wl::plan_ascending_eid_waves(nullptr, nullptr, 64).valid);
        CHECK(!wl::plan_ascending_eid_waves(res.data(), nullptr, 0).valid);
        CHECK(!wl::plan_ascending_eid_waves(res.data(), nullptr, -4).valid);
    }

    // 7b. All-hot cases: (i) 384/384 resident; (ii) 226/384 resident but all active experts happen to be hot!
    {
        std::array<bool, wl::kNumExperts> res{};
        std::array<bool, wl::kNumExperts> act{};
        res.fill(true);
        act.fill(true);
        const auto p_full = wl::plan_ascending_eid_waves(res, act, 64);
        CHECK(p_full.valid && p_full.all_hot && p_full.num_cold_waves == 0);
        CHECK(p_full.waves.size() == 1u);
        CHECK(p_full.waves[0].bank_idx == -1 && p_full.waves[0].e_lo == 0 && p_full.waves[0].e_hi == 384);
        CHECK(p_full.waves[0].num_hot() == 384 && p_full.waves[0].num_cold() == 0);
        CHECK(p_full.partials_bytes == 0u && p_full.stash_copy_bytes == 0u);

        // Partial residency (226/384), active mask hits ONLY resident experts -> still 0 cold waves!
        res.fill(false);
        act.fill(false);
        for (int e = 0; e < 226; ++e) res[static_cast<size_t>(e)] = true;
        for (int e = 0; e < 226; e += 3) act[static_cast<size_t>(e)] = true;
        const auto p_hot_only = wl::plan_ascending_eid_waves(res, act, 64);
        CHECK(p_hot_only.valid && p_hot_only.all_hot && p_hot_only.num_cold_waves == 0);
        CHECK(p_hot_only.waves.size() == 1u && p_hot_only.waves[0].bank_idx == -1);
    }

    // 7b2. Only large prefill reads whole banks. A decode fallback or a short prompt reads what it routes to.
    {
        CHECK(!wl::use_bulk_cold(14, 0) && !wl::use_bulk_cold(64, 0) && !wl::use_bulk_cold(1023, 0));
        CHECK(wl::use_bulk_cold(1024, 0) && wl::use_bulk_cold(8192, 36) && !wl::use_bulk_cold(8192, 37));
        std::array<bool, wl::kNumExperts> res{};
        std::array<bool, wl::kNumExperts> act{};
        for (int e = 0; e < 280; ++e) res[static_cast<size_t>(e)] = true;
        act[3] = act[300] = act[383] = true; // 14 rows with two cold experts
        auto cold_reads = [&](int rows) {
            size_t n = 0u;
            for (const auto& w : wl::plan_ascending_eid_waves(res, act, 64, wl::use_bulk_cold(rows, 0)).waves) {
                n += w.cold_eids.size();
            }
            return n;
        };
        CHECK(cold_reads(14) == 2u && cold_reads(1023) == 2u && cold_reads(1024) == 104u);
    }

    // 7c. Exhaustive cap in {226, 256, 280, 320, 384} x bank_slots in {8, 16, 48, 64, 72} (sparse + bulk)
    std::mt19937 rng(0xB301E1Du);
    for (int cap : {226, 256, 280, 320, 384}) {
        // Interleaved non-contiguous resident pattern (realistic Zipf hot-set!)
        std::array<bool, wl::kNumExperts> res{};
        std::vector<int> perm(wl::kNumExperts);
        for (int i = 0; i < wl::kNumExperts; ++i) perm[static_cast<size_t>(i)] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < cap; ++i) res[static_cast<size_t>(perm[static_cast<size_t>(i)])] = true;

        for (bool sparse : {false, true}) {
            std::array<bool, wl::kNumExperts> act{};
            int want_active = 0;
            int want_active_cold = 0;
            for (int e = 0; e < wl::kNumExperts; ++e) {
                const bool is_act = sparse ? ((e % 7) == 0 || (e % 11) == 0) : true;
                act[static_cast<size_t>(e)] = is_act;
                if (is_act) {
                    ++want_active;
                    if (!res[static_cast<size_t>(e)]) ++want_active_cold;
                }
            }
            for (int bs : {8, 16, 48, 64, 72}) {
                const auto p = wl::plan_ascending_eid_waves(res, act, bs);
                CHECK(p.valid);
                CHECK(p.partials_bytes == 0u && p.stash_copy_bytes == 0u);
                CHECK(p.total_active == want_active);
                CHECK(p.total_active_cold == want_active_cold);
                if (want_active_cold == 0) {
                    CHECK(p.all_hot && p.num_cold_waves == 0 && p.waves.size() == 1u);
                } else {
                    const int expected_w = (want_active_cold + bs - 1) / bs;
                    CHECK(!p.all_hot);
                    CHECK(static_cast<int>(p.waves.size()) == expected_w);
                    CHECK(p.num_cold_waves == expected_w);
                    CHECK(p.waves.front().e_lo == 0);
                    CHECK(p.waves.back().e_hi == wl::kNumExperts);

                    std::array<int, wl::kNumExperts> seen_active{};
                    int prev_hi = 0;
                    for (size_t wi = 0; wi < p.waves.size(); ++wi) {
                        const auto& w = p.waves[wi];
                        CHECK(w.wave_idx == static_cast<int>(wi));
                        CHECK(w.bank_idx == static_cast<int>(wi & 1u));
                        CHECK(w.e_lo == prev_hi && w.e_lo < w.e_hi);
                        CHECK(w.num_cold() <= bs);
                        for (int e = w.e_lo; e < w.e_hi; ++e) {
                            CHECK(p.wave_of_eid[static_cast<size_t>(e)] == static_cast<int16_t>(wi));
                        }
                        for (size_t k = 0; k < w.active_eids.size(); ++k) {
                            const int e = static_cast<int>(w.active_eids[k]);
                            CHECK(e >= w.e_lo && e < w.e_hi);
                            if (k > 0) CHECK(w.active_eids[k] > w.active_eids[k - 1]);
                            ++seen_active[static_cast<size_t>(e)];
                        }
                        prev_hi = w.e_hi;
                    }
                    for (int e = 0; e < wl::kNumExperts; ++e) {
                        CHECK(seen_active[static_cast<size_t>(e)] == (act[static_cast<size_t>(e)] ? 1 : 0));
                    }
                }
            }
        }
    }

    // 7d. Wave CSR slicing & Unified `eff_*` table builder + fail-closed missing pointer test
    {
        std::array<bool, wl::kNumExperts> res{};
        std::array<bool, wl::kNumExperts> act{};
        std::vector<int32_t> active_exp;
        std::array<const uint8_t*, wl::kNumExperts> hot_ptrs{};
        std::array<const uint8_t*, wl::kNumExperts> cold_ptrs{};
        std::array<uint8_t, 64> dummy_base{};
        for (int e = 0; e < wl::kNumExperts; ++e) {
            res[static_cast<size_t>(e)] = ((e % 3) != 0); // 256 hot, 128 cold
            act[static_cast<size_t>(e)] = ((e & 1) == 0); // 192 active
            if (act[static_cast<size_t>(e)]) active_exp.push_back(e);
            if (res[static_cast<size_t>(e)]) {
                hot_ptrs[static_cast<size_t>(e)] = dummy_base.data() + (e & 31);
            } else {
                cold_ptrs[static_cast<size_t>(e)] = dummy_base.data() + 32 + (e & 31);
            }
        }
        const auto p = wl::plan_ascending_eid_waves(res, act, 16);
        CHECK(p.valid && p.waves.size() == 4u); // 64 active cold / 16 = 4 waves
        int total_sliced = 0;
        for (const auto& w : p.waves) {
            const auto sl = wl::find_wave_csr_slice(active_exp.data(), static_cast<int>(active_exp.size()), w.e_lo, w.e_hi);
            CHECK(sl.valid && sl.ei_count == w.num_active());
            total_sliced += sl.ei_count;
            wl::Tp2WaveEffectivePtrTables eff{};
            CHECK(wl::build_wave_effective_ptrs(w, ds41::tp2_split_moe::kTp2BlobOffsets, hot_ptrs.data(), cold_ptrs.data(), eff));
            CHECK(eff.bound_hot == w.num_hot() && eff.bound_cold == w.num_active_cold());
            for (int e = 0; e < wl::kNumExperts; ++e) {
                const bool in_w = (e >= w.e_lo && e < w.e_hi && act[static_cast<size_t>(e)]);
                if (in_w) {
                    CHECK(eff.w1_ptrs[static_cast<size_t>(e)] == eff.slot_bases[static_cast<size_t>(e)] + sp::kTp2OffW1);
                    CHECK(eff.w2_ptrs[static_cast<size_t>(e)] == eff.slot_bases[static_cast<size_t>(e)] + sp::kTp2OffW2);
                    CHECK(eff.s2_ptrs[static_cast<size_t>(e)] == eff.slot_bases[static_cast<size_t>(e)] + sp::kTp2OffS2);
                    CHECK(eff.s2_offs[static_cast<size_t>(e)] == nullptr);
                } else {
                    CHECK(eff.w1_ptrs[static_cast<size_t>(e)] == nullptr);
                    CHECK(eff.w2_ptrs[static_cast<size_t>(e)] == nullptr);
                }
            }
            // Fail-closed: missing cold bank pointer must fail cleanly and leave tables cleared!
            if (!w.active_cold_eids.empty()) {
                auto bad_cold = cold_ptrs;
                bad_cold[static_cast<size_t>(w.active_cold_eids[0])] = nullptr;
                CHECK(!wl::build_wave_effective_ptrs(w, ds41::tp2_split_moe::kTp2BlobOffsets, hot_ptrs.data(), bad_cold.data(), eff));
                CHECK(eff.bound_hot == 0 && eff.bound_cold == 0);
            }
        }
        CHECK(total_sliced == static_cast<int>(active_exp.size()));
    }

    // 7e. 0-ULP Bit-Exact Ascending-Ticket Multi-Wave Accumulation vs `canonical_combine_f32_host`
    //     across 500 random tokens (forward & reverse CTA arrival order, bank_slots=8/16/64/72)!
    {
        constexpr int M = 500;
        constexpr int H = 32;
        std::uniform_real_distribution<float> fdist(-4.0f, 4.0f);
        std::vector<int32_t> routed_eids(static_cast<size_t>(M) * wl::kTopK);
        std::array<bool, wl::kNumExperts> act{};
        std::array<bool, wl::kNumExperts> res{};

        std::vector<int> pool(wl::kNumExperts);
        for (int i = 0; i < wl::kNumExperts; ++i) pool[static_cast<size_t>(i)] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < 226; ++i) res[static_cast<size_t>(pool[static_cast<size_t>(i)])] = true;

        for (int tok = 0; tok < M; ++tok) {
            std::array<int, wl::kTopK> pick{};
            int got = 0;
            while (got < wl::kTopK) {
                const int cand = static_cast<int>(rng() % wl::kNumExperts);
                bool dup = false;
                for (int j = 0; j < got; ++j) if (pick[static_cast<size_t>(j)] == cand) dup = true;
                if (!dup) pick[static_cast<size_t>(got++)] = cand;
            }
            std::sort(pick.begin(), pick.end()); // Router outputs strictly ascending eids!
            for (int s = 0; s < wl::kTopK; ++s) {
                routed_eids[static_cast<size_t>(tok) * wl::kTopK + static_cast<size_t>(s)] = pick[static_cast<size_t>(s)];
                act[static_cast<size_t>(pick[static_cast<size_t>(s)])] = true;
            }
        }

        std::vector<float> shared(static_cast<size_t>(M) * H);
        std::vector<float> partials(static_cast<size_t>(M) * wl::kTopK * H);
        for (float& v : shared)   v = fdist(rng);
        for (float& v : partials) v = fdist(rng);

        std::vector<float> ref_with_sh(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float> ref_no_sh(static_cast<size_t>(M) * H, 0.0f);
        sp::canonical_combine_f32_host(shared.data(), partials.data(), ref_with_sh.data(), M, H);
        sp::canonical_combine_f32_host(nullptr, partials.data(), ref_no_sh.data(), M, H);

        for (int bs : {8, 16, 64, 72}) {
            const auto plan = wl::plan_ascending_eid_waves(res, act, bs);
            CHECK(plan.valid && plan.num_cold_waves >= 2);
            for (bool rev : {false, true}) {
                std::vector<float> got_sh(static_cast<size_t>(M) * H, -999.0f);
                std::vector<uint32_t> tickets;
                CHECK(wl::accumulate_ascending_eid_waves_f32_host(
                    plan, routed_eids.data(), shared.data(), partials.data(), got_sh.data(), M, H, &tickets, rev));
                CHECK(tickets.size() == static_cast<size_t>(M));
                for (uint32_t t : tickets) CHECK(t == 0u);
                for (size_t i = 0; i < ref_with_sh.size(); ++i) {
                    CHECK(f32_bits(got_sh[i]) == f32_bits(ref_with_sh[i]));
                }

                std::vector<float> got_nosh(static_cast<size_t>(M) * H, -999.0f);
                CHECK(wl::accumulate_ascending_eid_waves_f32_host(
                    plan, routed_eids.data(), nullptr, partials.data(), got_nosh.data(), M, H, nullptr, rev));
                for (size_t i = 0; i < ref_no_sh.size(); ++i) {
                    CHECK(f32_bits(got_nosh[i]) == f32_bits(ref_no_sh[i]));
                }
            }
        }
    }
}

// ============================================================================
// Suite 8: Wave B3 Deterministic Next-Layer Bank-0 Pre-Stream Planner
// ============================================================================
static void test_wave_b3_deterministic_bank0_prestream() {
    std::printf("[Suite 8] plan_deterministic_bank0_prestream: L0 all-hot, LBA sort, resident disjointness...\n");
    namespace wl = ds41::tp2_wave_lm;
    namespace sp = ds41::tp2_split_moe;

    // 8a. Layer 0 (384/384 resident) -> valid, has_work == false, empty cold list!
    {
        std::array<bool, wl::kNumExperts> res_all{};
        res_all.fill(true);
        const auto p0 = wl::plan_deterministic_bank0_prestream(0, res_all, 64);
        CHECK(p0.valid && !p0.has_work);
        CHECK(p0.total_cold_in_layer == 0);
        CHECK(p0.wave0_e_lo == 0 && p0.wave0_e_hi == 384);
        CHECK(p0.wave0_cold_eids_asc.empty() && p0.cold_eids_lba.empty() && p0.cold_file_offsets_lba.empty());
    }

    // 8b. Permuted disk_slot_of & explicit byte_offset_of across bank_slots={8,16,64,72}
    {
        std::array<bool, wl::kNumExperts> res{};
        for (int e = 0; e < wl::kNumExperts; ++e) {
            res[static_cast<size_t>(e)] = ((e * 17 + 5) % 384) < 226; // 226 resident, 158 cold
        }
        std::vector<uint32_t> disk_slot_of(static_cast<size_t>(wl::kNumLayers) * wl::kNumExperts, 0u);
        std::vector<uint64_t> byte_offset_of(static_cast<size_t>(wl::kNumLayers) * wl::kNumExperts, 0ULL);
        constexpr int kLayer = 7;
        for (int e = 0; e < wl::kNumExperts; ++e) {
            const size_t flat = static_cast<size_t>(kLayer) * wl::kNumExperts + static_cast<size_t>(e);
            // Reverse physical disk layout to verify LBA sorting genuinely reorders Wave 0 experts!
            const uint32_t dslot = static_cast<uint32_t>(wl::kNumExperts - 1 - e);
            disk_slot_of[flat]   = dslot;
            byte_offset_of[flat] = wl::kDefaultFileDataOffset +
                                   (static_cast<uint64_t>(kLayer) * wl::kNumExperts + dslot) * sp::kTp2SlotStrideBytes;
        }

        for (int bs : {8, 16, 64, 72}) {
            const auto pre_d = wl::plan_deterministic_bank0_prestream(kLayer, res, bs, disk_slot_of.data(), nullptr);
            const auto pre_b = wl::plan_deterministic_bank0_prestream(kLayer, res, bs, nullptr, byte_offset_of.data());
            const auto bulk  = wl::plan_ascending_eid_waves(res.data(), nullptr, bs, /*contiguous_bulk_cold=*/true);

            CHECK(pre_d.valid && pre_d.has_work);
            CHECK(pre_b.valid && pre_b.has_work);
            CHECK(pre_d.total_cold_in_layer == 158 && pre_b.total_cold_in_layer == 158);
            CHECK(pre_d.wave0_e_lo == 0 && pre_d.wave0_e_hi == bulk.waves[0].e_hi);
            CHECK(pre_d.wave0_cold_eids_asc == bulk.waves[0].cold_eids);
            CHECK(pre_d.cold_eids_lba == pre_b.cold_eids_lba);
            CHECK(pre_d.cold_file_offsets_lba == pre_b.cold_file_offsets_lba);
            CHECK(static_cast<int>(pre_d.cold_eids_lba.size()) == bs);

            // Strictly ascending LBA offsets, 100% disjoint from resident set, exact same set as Wave 0!
            for (size_t i = 0; i < pre_d.cold_eids_lba.size(); ++i) {
                const uint16_t e = pre_d.cold_eids_lba[i];
                CHECK(!res[static_cast<size_t>(e)]);
                CHECK(static_cast<int>(e) >= pre_d.wave0_e_lo && static_cast<int>(e) < pre_d.wave0_e_hi);
                if (i > 0) {
                    CHECK(pre_d.cold_file_offsets_lba[i] > pre_d.cold_file_offsets_lba[i - 1]);
                }
            }
            auto sorted_lba = pre_d.cold_eids_lba;
            std::sort(sorted_lba.begin(), sorted_lba.end());
            CHECK(sorted_lba == pre_d.wave0_cold_eids_asc);
        }

        // Fail-closed on invalid layer / bank_slots
        CHECK(!wl::plan_deterministic_bank0_prestream(-1, res, 64).valid);
        CHECK(!wl::plan_deterministic_bank0_prestream(40, res, 64).valid);
        CHECK(!wl::plan_deterministic_bank0_prestream(1, res, 0).valid);
    }
}

// ============================================================================
// Suite 9: Wave B3 Zero-Extra-RAM 32K (S=2) / 64K (S=4) & Staggered C4 (S=3)
//          Layer-Major Super-Chunk Planner & Disjoint Byte-Range Proofs
// ============================================================================
static void test_wave_b3_layer_major_superchunk_planner() {
    std::printf("[Suite 9] plan_tp2_layer_major_superchunk: S=2 32K, S=4 64K, Staggered C4 S=3, fail-closed...\n");
    namespace wl = ds41::tp2_wave_lm;
    namespace pf = ds41::tp2_prefill;

    constexpr size_t kArenaBytes  = 1462590464ull;       // 1,394.835 MiB GB10 16K ScratchArena peak
    constexpr size_t kH4ABytes    = 640ULL << 20;        // 671,088,640 B (d_h4_a_)
    constexpr size_t kH4BBytes    = 640ULL << 20;        // 671,088,640 B (d_h4_b_)
    constexpr size_t kSubOutBytes = 320ULL << 20;        // 335,544,320 B (d_sub_out_)
    constexpr int    kSubM        = 16384;

    // Exact per-subchunk byte math: 320 MiB h4, 320 MiB moe_out, 83.25 MiB FFN staging!
    CHECK(wl::tp2_ffn_staging_slot_bytes(kSubM) == 87293952ull);

    // 9a. S = 2 (32,768 tokens): fits inside d_h4_a_ ALONE (d_h4_b_ untouched!), works with & without decoders!
    for (int dec : {0, 1, 3}) {
        for (bool cqsp : {true, false}) {
            const auto p32 = wl::plan_tp2_layer_major_superchunk(
                32768, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, kSubOutBytes, dec, cqsp);
            CHECK(p32.valid);
            CHECK(p32.num_subchunks == 2);
            CHECK(p32.extra_permanent_ram_bytes == 0u);
            CHECK(!p32.uses_h4_b);
            CHECK(p32.h4_b_free_bytes == kH4BBytes);
            CHECK(p32.compatible_with_slicing);
            CHECK(p32.phase1_disjoint_ok && p32.phase2_disjoint_ok);
            CHECK(p32.nvme_sweeps_saved == 1);
            CHECK(p32.h4_slice_bytes == (320ULL << 20));
            CHECK(p32.moe_out_slot_bytes == (320ULL << 20));
            CHECK(p32.arena_moe_out_bytes == (320ULL << 20));
            CHECK(p32.subchunks[0].h4_range.backing == wl::SuperChunkBacking::H4A);
            CHECK(p32.subchunks[1].h4_range.backing == wl::SuperChunkBacking::H4A);
            CHECK(p32.subchunks[0].moe_out_range.backing == wl::SuperChunkBacking::SubOut);
            CHECK(p32.subchunks[1].moe_out_range.backing == wl::SuperChunkBacking::ScratchArena);
            CHECK(p32.arena_ffn_phase2_begin == 1288002560ull); // 1,228.335 MiB
            CHECK(p32.arena_ffn_phase2_end == kArenaBytes);
            if (cqsp) {
                CHECK(p32.arena_ffn_phase1_begin == (528ULL << 20));
                CHECK(p32.arena_ffn_phase1_end == (528ULL << 20) + 2u * 87293952ull);
            } else {
                CHECK(p32.subchunks[0].ffn_phase1_range.backing == wl::SuperChunkBacking::ActFp8);
            }
        }
    }

    // 9b. S = 4 (65,536 tokens, resident_decoders == 0): uses d_h4_a_ + d_h4_b_, 960 MiB arena moe_out,
    //     333 MiB FFN staging at [1,061.8..1,394.8 MiB) (staged in d_o_local_ tail [528..861 MiB) during Phase 1!)
    for (bool cqsp : {true, false}) {
        const auto p64 = wl::plan_tp2_layer_major_superchunk(
            65536, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, kSubOutBytes, /*resident_decoders=*/0, cqsp);
        CHECK(p64.valid);
        CHECK(p64.num_subchunks == 4);
        CHECK(p64.extra_permanent_ram_bytes == 0u);
        CHECK(p64.uses_h4_b && p64.h4_b_free_bytes == 0u);
        CHECK(p64.phase1_disjoint_ok && p64.phase2_disjoint_ok);
        CHECK(p64.nvme_sweeps_saved == 3);
        CHECK(p64.arena_moe_out_bytes == (960ULL << 20));
        CHECK(p64.arena_ffn_phase2_begin == 1113414656ull); // 1,061.835 MiB
        CHECK(p64.arena_ffn_phase2_end == kArenaBytes);
        CHECK(p64.arena_phase2_csr_gap_bytes == 106781696ull); // 101.835 MiB >= 16 MiB
        if (cqsp) {
            CHECK(p64.arena_ffn_phase1_begin == (528ULL << 20));
            CHECK(p64.arena_ffn_phase1_end == (861ULL << 20)); // Exact 528 + 333 = 861 MiB!
            CHECK(p64.arena_ffn_phase1_end < p64.arena_ffn_phase2_begin); // Disjoint D2D relocation!
        }
    }

    // 9c. S = 4 with active resident_decoders > 0 MUST fail closed!
    {
        const auto p64_dec = wl::plan_tp2_layer_major_superchunk(
            65536, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, kSubOutBytes, /*resident_decoders=*/1, true);
        CHECK(!p64_dec.valid);
        CHECK(p64_dec.extra_permanent_ram_bytes == 0u);
    }

    // 9d. Coalesced Multi-Slot Long Prefill (Staggered C4 S = 3 distinct request slots with active decoder!)
    {
        const int slots[3]  = {1, 2, 3};
        const int tokens[3] = {15460, 15460, 15459};
        const auto pc4 = wl::plan_tp2_coalesced_multislot_prefill(
            slots, tokens, 3, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, kSubOutBytes,
            /*resident_decoders=*/1, /*use_enc_cqsp64=*/true);
        CHECK(pc4.valid);
        CHECK(pc4.coalesced_multislot && pc4.per_slot_attention_isolated);
        CHECK(pc4.num_subchunks == 3 && pc4.nvme_sweeps_saved == 2);
        CHECK(pc4.yield_cadence_layers == 2); // 2-layer Engram-safe yield cadence!
        CHECK(pc4.h4_b_free_bytes == (320ULL << 20)); // >> 44.53 MiB overlap parking & 5 MiB yield!
        CHECK(pc4.compatible_with_slicing);
        CHECK(pc4.phase1_disjoint_ok && pc4.phase2_disjoint_ok);
        CHECK(pc4.extra_permanent_ram_bytes == 0u);
        for (int s = 0; s < 3; ++s) {
            CHECK(pc4.subchunks[static_cast<size_t>(s)].slot_id == slots[s]);
            CHECK(pc4.subchunks[static_cast<size_t>(s)].tokens == tokens[s]);
        }

        // Duplicate slot IDs must fail closed!
        const int dup_slots[3] = {1, 2, 1};
        CHECK(!wl::plan_tp2_coalesced_multislot_prefill(
            dup_slots, tokens, 3, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, kSubOutBytes, 1, true).valid);
    }

    // 9e. Fail-closed when arena_bytes / h4_a_bytes / sub_out_bytes are too small!
    {
        CHECK(!wl::plan_tp2_layer_major_superchunk(
            32768, kSubM, 400ULL << 20, kH4ABytes, kH4BBytes, kSubOutBytes, 0, true).valid);
        CHECK(!wl::plan_tp2_layer_major_superchunk(
            65536, kSubM, 1200ULL << 20, kH4ABytes, kH4BBytes, kSubOutBytes, 0, true).valid);
        CHECK(!wl::plan_tp2_layer_major_superchunk(
            32768, kSubM, kArenaBytes, 300ULL << 20, kH4BBytes, kSubOutBytes, 0, true).valid);
        CHECK(!wl::plan_tp2_layer_major_superchunk(
            32768, kSubM, kArenaBytes, kH4ABytes, kH4BBytes, 200ULL << 20, 0, true).valid);
    }

    // 9f. Env helpers & ds41_tp2_prefill_plan.hpp SuperChunkSweepSummary integration
    {
        CHECK(wl::parse_tp2_prefill_eid_wave_env(nullptr, true) == true);
        CHECK(wl::parse_tp2_prefill_eid_wave_env("0", true) == false);
        CHECK(wl::parse_tp2_prefill_layer_major_env("1", false) == true);
        CHECK(wl::parse_tp2_prefill_layer_major_env("false", true) == false);
        CHECK(wl::parse_tp2_prefill_bank0_prestream_env("no", true) == false);
        unsetenv("DS41_TP2_PREFILL_BANK0_PRESTREAM");
        CHECK(!wl::env_tp2_prefill_bank0_prestream());
        setenv("DS41_TP2_PREFILL_BANK0_PRESTREAM", "1", 1);
        CHECK(wl::env_tp2_prefill_bank0_prestream());
        unsetenv("DS41_TP2_PREFILL_BANK0_PRESTREAM");

        const auto sum64 = pf::plan_layer_major_superchunk_sweeps(65536u, 16384u, 0u, false);
        CHECK(sum64.valid && sum64.subchunks_per_superchunk == 4u && sum64.num_superchunk_sweeps == 1u);
        CHECK(sum64.encoder_sweeps_saved == 3u && sum64.ced_decoder_sweeps == 1u && sum64.extra_permanent_ram_bytes == 0ULL);

        const auto sum_c4 = pf::plan_layer_major_superchunk_sweeps(46379u, 16384u, 1u, true);
        CHECK(sum_c4.valid && sum_c4.subchunks_per_superchunk == 3u && sum_c4.num_superchunk_sweeps == 1u);
        CHECK(sum_c4.compatible_with_slicing && sum_c4.encoder_sweeps_saved == 2u);
    }
}

// ============================================================================
// Suite 10: Wave C.1 — Direct-MR W=2 Unlock + Option B2 Zero-Partials Wave Accum
//           0-ULP Reference Parity (including d_shared_out == d_moe_out aliasing
//           and null-slot fault latching) + Runtime Source Wiring Checks
// ============================================================================
static void test_wave_c1_direct_mr_and_w2_wave_accum_0ulp() {
    std::printf("[Suite 10] Wave C.1: w2_direct_mr_world_ok(2) + Option B2 wave_accum 0-ULP + wiring...\n");
    namespace sp   = ds41::tp2_split_moe;
    namespace wl   = ds41::tp2_wave_lm;
    namespace p16b = ds41::prefill_p16b;

    CHECK(p16b::w2_direct_mr_world_ok(2));
    CHECK(p16b::w2_direct_mr_world_ok(3) == p16b::kP24aMapsThreeRanks);
    CHECK(p16b::w2_direct_mr_world_ok(4));
    CHECK(!p16b::w2_direct_mr_world_ok(1));
    CHECK(!p16b::w2_direct_mr_world_ok(5));

    // Verify Option B2 wave_accum matches canonical_combine_f32_host bit-for-bit across
    // multi-wave ascending-eid sweeps AND aliased d_shared_out == d_moe_out!
    constexpr int M = 64;
    constexpr int H = 96; // 3 column tiles of 32 cols
    std::mt19937 rng(0xC1032026u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    std::array<bool, wl::kNumExperts> is_res{};
    std::array<bool, wl::kNumExperts> act_mask{};
    for (int e = 0; e < wl::kNumExperts; ++e) is_res[static_cast<size_t>(e)] = ((e % 3) != 0);

    std::vector<int32_t> routed_eids(static_cast<size_t>(M) * wl::kTopK);
    std::vector<float> shared_orig(static_cast<size_t>(M) * H);
    std::vector<float> slot_partials(static_cast<size_t>(M) * wl::kTopK * H);
    for (auto& v : shared_orig) v = dist(rng);
    for (auto& v : slot_partials) v = dist(rng);

    for (int tok = 0; tok < M; ++tok) {
        std::array<int32_t, wl::kTopK> pick{};
        int cnt = 0;
        while (cnt < wl::kTopK) {
            const int32_t e = static_cast<int32_t>(rng() % wl::kNumExperts);
            bool dup = false;
            for (int j = 0; j < cnt; ++j) if (pick[static_cast<size_t>(j)] == e) dup = true;
            if (!dup) pick[static_cast<size_t>(cnt++)] = e;
        }
        std::sort(pick.begin(), pick.end());
        for (int s = 0; s < wl::kTopK; ++s) {
            routed_eids[static_cast<size_t>(tok) * wl::kTopK + s] = pick[static_cast<size_t>(s)];
            act_mask[static_cast<size_t>(pick[static_cast<size_t>(s)])] = true;
        }
    }

    // Build canonical CSR (strictly ascending eid).
    std::vector<int32_t> active_exp;
    std::vector<int32_t> expert_offs(1, 0);
    std::vector<int32_t> expert_rows;
    std::vector<uint8_t> pair_slot;
    std::vector<float>   pair_w2_vals;
    for (int e = 0; e < wl::kNumExperts; ++e) {
        if (!act_mask[static_cast<size_t>(e)]) continue;
        active_exp.push_back(e);
        for (int tok = 0; tok < M; ++tok) {
            for (int s = 0; s < wl::kTopK; ++s) {
                if (routed_eids[static_cast<size_t>(tok) * wl::kTopK + s] == e) {
                    expert_rows.push_back(tok);
                    pair_slot.push_back(static_cast<uint8_t>(s));
                    const float* pv = slot_partials.data() +
                        (static_cast<size_t>(tok) * wl::kTopK + s) * H;
                    pair_w2_vals.insert(pair_w2_vals.end(), pv, pv + H);
                }
            }
        }
        expert_offs.push_back(static_cast<int32_t>(expert_rows.size()));
    }
    const int n_act = static_cast<int>(active_exp.size());

    // Canonical reference output
    std::vector<float> ref_out(static_cast<size_t>(M) * H, 0.0f);
    sp::canonical_combine_f32_host(shared_orig.data(), slot_partials.data(), ref_out.data(), M, H);

    // Run Option B2 wave_accum across waves (bank_slots = 8 -> many waves!) with ALIASED shared == out!
    const auto plan = wl::plan_ascending_eid_waves(is_res.data(), act_mask.data(), 8, true);
    CHECK(plan.valid && plan.waves.size() >= 4u);

    std::vector<float> wave_out = shared_orig;
    uint8_t dummy_slot = 0u;
    std::array<const uint8_t*, wl::kNumExperts> slot_ptrs{};
    slot_ptrs.fill(&dummy_slot);
    uint32_t fault = 0u;
    for (const auto& w : plan.waves) {
        const auto sl = wl::find_wave_csr_slice(active_exp.data(), n_act, w.e_lo, w.e_hi);
        CHECK(sl.valid);
        if (sl.ei_count <= 0) continue;
        CHECK(sp::tp2_w2_wave_accum_ref_host(
            expert_offs.data() + sl.ei_begin,
            active_exp.data() + sl.ei_begin,
            sl.ei_count,
            slot_ptrs.data(),
            expert_rows.data(),
            pair_slot.data(),
            pair_w2_vals.data(),
            wave_out.data(), // aliased shared == out!
            wave_out.data(),
            H,
            &fault));
    }
    CHECK(fault == 0u);
    for (size_t i = 0; i < ref_out.size(); ++i) {
        CHECK(f32_bits(wave_out[i]) == f32_bits(ref_out[i]));
    }

    // Verify fail-closed fault latching on null slot pointer!
    slot_ptrs[static_cast<size_t>(active_exp[0])] = nullptr;
    std::vector<float> dummy_out = shared_orig;
    CHECK(sp::tp2_w2_wave_accum_ref_host(
        expert_offs.data(), active_exp.data(), 1, slot_ptrs.data(),
        expert_rows.data(), pair_slot.data(), pair_w2_vals.data(),
        dummy_out.data(), dummy_out.data(), H, &fault));
    CHECK((fault & sp::kTp2FaultIoError) != 0u);

    // Source wiring checks for Wave C.1 deliverables.
    const std::string src_22 = read_file_text("src/runtime/22_init_lifecycle.cuh");
    const std::string src_26b = read_file_text("src/runtime/26b_tp2_prefill_waves.cuh");
    const std::string src_29 = read_file_text("src/runtime/29_decode_forward.cuh");
    CHECK(src_22.find("NvmeOffloadSpec::for_world(W).inter_per_rank") != std::string::npos);
    CHECK(src_22.find("tp2_overflow_staging_slots_") != std::string::npos);
    CHECK(src_22.find("drain_tp2_pf_prestream()") != std::string::npos);
    CHECK(src_26b.find("launch_tp2_prefill_w2_wave_accum_slots") != std::string::npos);
    CHECK(src_26b.find("use_bulk_cold(") != std::string::npos);
    CHECK(src_26b.find("start_eids_async") != std::string::npos);
    CHECK(wl::kBulkColdEndLayer == 37);
    CHECK(src_29.find("tp2_lm_handoff_l20_active_") != std::string::npos);
    CHECK(src_29.find("tp2_layer_major_ready_pending_moe_wave_wiring") == std::string::npos);
}

} // namespace

int main() {
    test_w2_tile_planner_and_arena_layout();
    test_stash_addressing_exact_parity();
    test_multitile_canonical_combine_0ulp();
    test_parking_overlap_and_tp234_bounds();
    test_staggered_c4_4_sweeps_and_dual_regime();
    test_source_wiring_contracts();
    test_wave_b3_ascending_eid_waves_and_0ulp();
    test_wave_b3_deterministic_bank0_prestream();
    test_wave_b3_layer_major_superchunk_planner();
    test_wave_c1_direct_mr_and_w2_wave_accum_0ulp();
    std::printf("[ALL PASS] test_tp2_prefill_1sweep_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
