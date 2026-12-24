// ============================================================================
// tests/test_tp2_prefill_1sweep_host.cpp — Wave A3 Host Verification:
//   1. Zero-Extra-RAM 1-Sweep 16K/32K/64K Column-Tiled W2 + Arena Stash Planner
//      (`plan_tp2_prefill_w2_tiles`), exact Opus §4.3 byte budgets & non-overlap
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
    std::printf("[Suite 1] plan_tp2_prefill_w2_tiles: M=64..65536, n_cold=0..265, Opus §4.3 exact bytes...\n");
    namespace sp = ds41::tp2_split_moe;

    constexpr size_t kArenaBytes   = 1462590464ull; // 1,394.835 MiB real GB10 16K ScratchArena peak
    constexpr size_t kCsrTailBytes = 16ULL << 20;   // 16,777,216 B
    constexpr int    kH            = sp::kTp2Hidden; // 5120
    constexpr int    kDefaultCap   = 64;             // Mode B dedicated partials cap

    // 1a. Small batch M <= 64 -> dedicated d_tp2_partials_ (zero arena reuse!)
    {
        const auto p = sp::plan_tp2_prefill_w2_tiles(64, kH, kArenaBytes, 158, kDefaultCap);
        CHECK(!p.use_arena);
        CHECK(p.num_tiles == 1);
        CHECK(p.tile_width == 5120);
        CHECK(p.win_cap == 64);
        CHECK(p.num_windows == 1);
    }

    // 1b. Medium batches M = 2048, 8192, 11766 -> T = 1 single-window arena (zero stash copy!)
    for (int M : {2048, 8192, 11766}) {
        const auto p = sp::plan_tp2_prefill_w2_tiles(M, kH, kArenaBytes, 158, kDefaultCap);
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
        const auto p = sp::plan_tp2_prefill_w2_tiles(11767, kH, kArenaBytes, 158, kDefaultCap);
        CHECK(p.use_arena);
        CHECK(p.num_tiles == 2);
        CHECK(p.tile_width == 2560);
        CHECK(p.num_windows == 1);
        CHECK(p.win_cap == 11767);
        verify_arena_non_overlap(p, kArenaBytes);
    }

    // 1d. M = 16,384 across ALL n_cold in 0..192 (exact match to Opus #2 §4.3!)
    for (int n_cold = 0; n_cold <= 192; ++n_cold) {
        const auto p = sp::plan_tp2_prefill_w2_tiles(16384, kH, kArenaBytes, n_cold, kDefaultCap);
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
    // Exact Opus §4.3 slack at M = 16,384, n_cold = 158: 177,077,248 B!
    {
        const auto p158 = sp::plan_tp2_prefill_w2_tiles(16384, kH, kArenaBytes, 158, kDefaultCap);
        CHECK(p158.stash_total_bytes == 262103040ull);
        CHECK(p158.arena_slack_bytes == 177077248ull);
        CHECK(p158.csr_tail_offset == kArenaBytes - kCsrTailBytes);
        std::printf("  16K T=2 (n_cold=158): partials=%zu B, stash=%zu B, slack=%zu B (%.2f MiB)\n",
                    p158.partials_bytes, p158.stash_total_bytes, p158.arena_slack_bytes,
                    static_cast<double>(p158.arena_slack_bytes) / (1024.0 * 1024.0));
    }

    // 1e. M = 32,768 (T = 4) and M = 65,536 (T = 8) exact Opus §4.3 numbers + graceful fallback!
    {
        const auto p32k = sp::plan_tp2_prefill_w2_tiles(32768, kH, kArenaBytes, 158, kDefaultCap);
        CHECK(p32k.use_arena && p32k.num_tiles == 4 && p32k.tile_width == 1280 && p32k.num_windows == 1);
        CHECK(p32k.partials_bytes == 1006632960ull);
        CHECK(p32k.stash_copy_bytes == 2396160ull);
        CHECK(p32k.stash_total_bytes == 378593280ull);
        CHECK(p32k.arena_slack_bytes == 60587008ull);
        verify_arena_non_overlap(p32k, kArenaBytes);

        const auto p64k = sp::plan_tp2_prefill_w2_tiles(65536, kH, kArenaBytes, 158, kDefaultCap);
        CHECK(p64k.use_arena && p64k.num_tiles == 8 && p64k.tile_width == 640 && p64k.num_windows == 1);
        CHECK(p64k.partials_bytes == 1006632960ull);
        CHECK(p64k.stash_copy_bytes == 2764800ull);
        CHECK(p64k.stash_total_bytes == 436838400ull);
        CHECK(p64k.arena_slack_bytes == 2341888ull);
        verify_arena_non_overlap(p64k, kArenaBytes);

        // 159 cold experts at 64K overflows T=8 by ~423 KB -> MUST fall back cleanly to T=1 windowed!
        const auto p64k_fb = sp::plan_tp2_prefill_w2_tiles(65536, kH, kArenaBytes, 159, kDefaultCap);
        CHECK(p64k_fb.use_arena && p64k_fb.num_tiles == 1 && p64k_fb.win_cap == 11766 && p64k_fb.num_windows == 6);
        verify_arena_non_overlap(p64k_fb, kArenaBytes);
    }

    // 1f. DS41_TP2_PREFILL_1SWEEP=0 fallback at M = 16,384 -> existing 2-window T=1 path!
    {
        const auto p_off = sp::plan_tp2_prefill_w2_tiles(
            16384, kH, kArenaBytes, 158, kDefaultCap, /*enable_1sweep=*/false);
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
    constexpr int    kH          = sp::kTp2Hidden; // 5120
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
        const auto plan = sp::plan_tp2_prefill_w2_tiles(test_ms[idx], kH, kArenaBytes, 158, 64);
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

    // Ensure stash copy happens BEFORE cudaEventRecord(tp2_pf_bank_ev_[cur_bank]) in 26_moe.cuh
    const size_t stash_pos = m26.find("launch_tp2_stash_cold_w2_tail(");
    const size_t ev_pos    = m26.find("cudaEventRecord(tp2_pf_bank_ev_[cur_bank]");
    CHECK(stash_pos != std::string::npos && ev_pos != std::string::npos && stash_pos < ev_pos);
    CHECK(m26.find("DS41_TP2_PREFILL_1SWEEP") != std::string::npos);
    CHECK(m26.find("plan_tp2_prefill_w2_tiles(") != std::string::npos);
    CHECK(m26.find("launch_tp2_prefill_w2_tile_slots(") != std::string::npos);

    CHECK(ps.find("live_bytes_bound_overlap(") != std::string::npos);
    CHECK(ps.find("active_decode_chunk_cap = 16384;") != std::string::npos);
    CHECK(s27.find("kTestPoison) != 0") != std::string::npos);
}

} // namespace

int main() {
    test_w2_tile_planner_and_arena_layout();
    test_stash_addressing_exact_parity();
    test_multitile_canonical_combine_0ulp();
    test_parking_overlap_and_tp234_bounds();
    test_staggered_c4_4_sweeps_and_dual_regime();
    test_source_wiring_contracts();
    std::printf("[ALL PASS] test_tp2_prefill_1sweep_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
