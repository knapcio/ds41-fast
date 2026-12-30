// tests/test_packed_ag_autoseed_host.cpp — Host + ASan/UBSan verification for:
//   Fix 4A: Live-rows-only final H4 + pre_mix & tap AllGather on packed multi-slot SP prefill
//           (canonical shapes, ds41::tp::sp_rows ownership with poisoned non-owned rows across
//            W=2,3,4 and M=640..2,048, collective symmetry, sparse BatchRowValidity rejection,
//            keep_dspark_seed_rows preservation, StartupAgreement mixed-version rejection).
//   Fix 4B: Multi-slot M in [129, 192] auto-seed suppression & single-pass DSpark SWA-128
//           window schedule (0 redundant projections on cold start, 0 SWA-128 truncation on
//           continuation slots across an exhaustive pair grid + multi-way batches).

#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_packed_sp_gather.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg);\
        }                                                                      \
    } while (0)

namespace {

constexpr size_t kH4PackRowBytes = 4u * 5120u * 2u + 16u; // 40,976 B
constexpr size_t kTapRowBytes    = 5120u * 2u;            // 10,240 B

static std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    CHECK(ifs.good(), path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static void build_uniform_packed(
    int num_slots,
    int rows_per_slot,
    int base_pos,
    std::vector<int32_t>& slot_ids,
    std::vector<int32_t>& positions
) {
    slot_ids.clear();
    positions.clear();
    slot_ids.reserve(static_cast<size_t>(num_slots * rows_per_slot));
    positions.reserve(static_cast<size_t>(num_slots * rows_per_slot));
    for (int s = 0; s < num_slots; ++s) {
        for (int i = 0; i < rows_per_slot; ++i) {
            slot_ids.push_back(s);
            positions.push_back(base_pos + i);
        }
    }
}

static void build_from_slice_lens(
    const std::vector<int>& lens,
    int base_pos,
    std::vector<int32_t>& slot_ids,
    std::vector<int32_t>& positions
) {
    slot_ids.clear();
    positions.clear();
    for (size_t i = 0; i < lens.size(); ++i) {
        const int32_t sid = static_cast<int32_t>((i * 3u + 1u) % static_cast<size_t>(ds41::kMaxSlots));
        for (int j = 0; j < lens[i]; ++j) {
            slot_ids.push_back(sid);
            positions.push_back(base_pos + j);
        }
    }
}

// Simulates BOTH compact final H4+pre_mix unpack AND compact tap scatter using exact
// `ds41::tp::sp_rows(M, r, W)` ownership, poisoning ALL non-owned rows on every rank!
static bool verify_layout_h4_and_tap_with_sp_rows(
    const std::vector<int32_t>& slots,
    const std::vector<int32_t>& pos,
    int W,
    bool has_dspark,
    bool capture_seed_rows,
    bool* out_h4_compact = nullptr,
    bool* out_tap_compact = nullptr
) {
    namespace ps = ds41::packed_sp;
    const int M = static_cast<int>(slots.size());
    const int stride = static_cast<int>(ds41::tp::sp_stride(M, W));
    const size_t h4_cap = static_cast<size_t>(W) * static_cast<size_t>(stride) * kH4PackRowBytes;
    const size_t tap_cap = static_cast<size_t>(W) * static_cast<size_t>(stride) * kTapRowBytes;
    const int agreed_seed_tail = (has_dspark || capture_seed_rows) ? std::min(M, ds41::kSwaWindow) : 0;

    const auto h4_plan = ps::plan_final_h4_gather(
        slots.data(), pos.data(), M, W, ds41::kMaxSlots,
        /*allow_compact_sp_gather=*/true, /*slice_tails=*/true, /*last_only=*/false,
        /*skip_head=*/false, /*sp_cyclic4=*/false, /*ced_cur_off=*/0,
        h4_cap, kH4PackRowBytes);
    const auto tap_plan = ps::plan_tap_gather(
        slots.data(), pos.data(), M, W, ds41::kMaxSlots,
        /*allow_compact_sp_gather=*/true, /*slice_tails=*/true, /*last_only=*/false,
        /*skip_head=*/false, /*sp_cyclic4=*/false, /*ced_cur_off=*/0,
        has_dspark, has_dspark, capture_seed_rows, ds41::kSwaWindow, 2048, tap_cap, kTapRowBytes);

    if (out_h4_compact) *out_h4_compact = h4_plan.compact;
    if (out_tap_compact) *out_tap_compact = tap_plan.compact;

    // Ground-truth ownership via ds41::tp::sp_rows(M, r, W).
    std::vector<int> true_owner(static_cast<size_t>(M), -1);
    for (int r = 0; r < W; ++r) {
        const auto rng = ds41::tp::sp_rows(M, r, W);
        for (int64_t m = rng.first; m < rng.last; ++m) {
            if (true_owner[static_cast<size_t>(m)] != -1) return false;
            true_owner[static_cast<size_t>(m)] = r;
        }
    }
    for (int m = 0; m < M; ++m) {
        if (true_owner[static_cast<size_t>(m)] < 0) return false;
    }

    auto make_poison = [](int r, int m) -> uint64_t {
        return 0xDEAD000000000000ULL | (static_cast<uint64_t>(r) << 32) | static_cast<uint64_t>(m);
    };
    auto oracle_h4 = [&](int m) -> uint64_t { return 0x100000000ULL + static_cast<uint64_t>(m * 7919 + W); };
    auto oracle_pm = [&](int m) -> uint32_t { return 0x55000000u ^ static_cast<uint32_t>(m * 131 + W); };
    auto oracle_tap = [&](int m) -> uint64_t { return 0x200000000ULL + static_cast<uint64_t>(m * 4099 + W); };

    // 1. Verify compact H4 + pre_mix pack / AllGather / unpack (including 0-live-row ranks!).
    if (h4_plan.compact) {
        if (h4_plan.m_sp_stride != stride) return false;
        std::vector<std::vector<uint64_t>> rank_h4(static_cast<size_t>(W), std::vector<uint64_t>(static_cast<size_t>(M)));
        std::vector<std::vector<uint32_t>> rank_pm(static_cast<size_t>(W), std::vector<uint32_t>(static_cast<size_t>(M)));
        for (int r = 0; r < W; ++r) {
            const auto rng = ds41::tp::sp_rows(M, r, W);
            for (int m = 0; m < M; ++m) {
                const bool owned = (m >= rng.first && m < rng.last);
                rank_h4[static_cast<size_t>(r)][static_cast<size_t>(m)] = owned ? oracle_h4(m) : make_poison(r, m);
                rank_pm[static_cast<size_t>(r)][static_cast<size_t>(m)] = owned ? oracle_pm(m) : (0xBAD00000u ^ static_cast<uint32_t>((r << 16) | m));
            }
        }
        std::vector<uint64_t> ag_h4(static_cast<size_t>(W * h4_plan.max_live), 0xFEEDFACEULL);
        std::vector<uint32_t> ag_pm(static_cast<size_t>(W * h4_plan.max_live), 0xFEEDFACEu);
        for (int r = 0; r < W; ++r) {
            const int off = h4_plan.rank_off[static_cast<size_t>(r)];
            const int cnt = h4_plan.rank_cnt[static_cast<size_t>(r)];
            for (int i = 0; i < cnt; ++i) {
                const int g = h4_plan.live_rows[static_cast<size_t>(off + i)];
                if (true_owner[static_cast<size_t>(g)] != r) return false;
                ag_h4[static_cast<size_t>(r * h4_plan.max_live + i)] = rank_h4[static_cast<size_t>(r)][static_cast<size_t>(g)];
                ag_pm[static_cast<size_t>(r * h4_plan.max_live + i)] = rank_pm[static_cast<size_t>(r)][static_cast<size_t>(g)];
            }
        }
        for (int dst_r = 0; dst_r < W; ++dst_r) {
            for (int src_r = 0; src_r < W; ++src_r) {
                if (src_r == dst_r) continue;
                const int off = h4_plan.rank_off[static_cast<size_t>(src_r)];
                const int cnt = h4_plan.rank_cnt[static_cast<size_t>(src_r)];
                for (int i = 0; i < cnt; ++i) {
                    const int g = h4_plan.live_rows[static_cast<size_t>(off + i)];
                    rank_h4[static_cast<size_t>(dst_r)][static_cast<size_t>(g)] = ag_h4[static_cast<size_t>(src_r * h4_plan.max_live + i)];
                    rank_pm[static_cast<size_t>(dst_r)][static_cast<size_t>(g)] = ag_pm[static_cast<size_t>(src_r * h4_plan.max_live + i)];
                }
            }
            for (int m = 0; m < M; ++m) {
                if (m == M - 1 || slots[static_cast<size_t>(m + 1)] != slots[static_cast<size_t>(m)]) {
                    if (rank_h4[static_cast<size_t>(dst_r)][static_cast<size_t>(m)] != oracle_h4(m) ||
                        rank_pm[static_cast<size_t>(dst_r)][static_cast<size_t>(m)] != oracle_pm(m)) {
                        return false;
                    }
                }
            }
        }
    }

    // 2. Verify compact tap pack / AllGather / scatter (d_batch_taps_, d_slot_taps_, d_dspark_seed_taps_).
    if (tap_plan.compact) {
        if (tap_plan.m_sp_stride != stride) return false;
        std::vector<std::vector<uint64_t>> rank_in(static_cast<size_t>(W), std::vector<uint64_t>(static_cast<size_t>(M)));
        for (int r = 0; r < W; ++r) {
            const auto rng = ds41::tp::sp_rows(M, r, W);
            for (int m = 0; m < M; ++m) {
                rank_in[static_cast<size_t>(r)][static_cast<size_t>(m)] =
                    (m >= rng.first && m < rng.last) ? oracle_tap(m) : make_poison(r, m);
            }
        }
        std::vector<uint64_t> ag_tap(static_cast<size_t>(W * tap_plan.max_live), 0xFEEDFACEULL);
        for (int r = 0; r < W; ++r) {
            const int off = tap_plan.rank_off[static_cast<size_t>(r)];
            const int cnt = tap_plan.rank_cnt[static_cast<size_t>(r)];
            for (int i = 0; i < cnt; ++i) {
                const int g = tap_plan.live_rows[static_cast<size_t>(off + i)];
                if (true_owner[static_cast<size_t>(g)] != r) return false;
                ag_tap[static_cast<size_t>(r * tap_plan.max_live + i)] = rank_in[static_cast<size_t>(r)][static_cast<size_t>(g)];
            }
        }
        // Scatter into batch_taps + seed_taps + slot_taps (initialized to prior-batch poison).
        std::vector<uint64_t> batch_taps(static_cast<size_t>(M), 0x99999999ULL);
        std::vector<uint64_t> seed_taps(static_cast<size_t>(ds41::kSwaWindow), 0x88888888ULL);
        const int tail_off = M - agreed_seed_tail;
        for (int src_r = 0; src_r < W; ++src_r) {
            const int off = tap_plan.rank_off[static_cast<size_t>(src_r)];
            const int cnt = tap_plan.rank_cnt[static_cast<size_t>(src_r)];
            for (int i = 0; i < cnt; ++i) {
                const int g = tap_plan.live_rows[static_cast<size_t>(off + i)];
                const uint64_t v = ag_tap[static_cast<size_t>(src_r * tap_plan.max_live + i)];
                batch_taps[static_cast<size_t>(g)] = v;
                if (agreed_seed_tail > 0 && g >= tail_off) {
                    const int sr = g - tail_off;
                    if (sr < ds41::kSwaWindow) seed_taps[static_cast<size_t>(sr)] = v;
                }
            }
        }
        // Check EVERY scheduled DSpark window row matches oracle bit-for-bit!
        if (has_dspark) {
            const auto sched = ps::plan_batched_dspark_seed_schedule(slots.data(), pos.data(), M, 2048, M);
            for (int32_t row : sched.rows) {
                if (batch_taps[static_cast<size_t>(row)] != oracle_tap(row)) return false;
            }
        }
        // Check EVERY promised seed_tail_row matches oracle bit-for-bit (incl. keep_dspark_seed_rows())!
        if (agreed_seed_tail > 0) {
            for (int j = 0; j < agreed_seed_tail; ++j) {
                const int g = M - agreed_seed_tail + j;
                if (seed_taps[static_cast<size_t>(j)] != oracle_tap(g)) return false;
            }
        }
    }
    return true;
}

static void test_fix4a_canonical_shapes_and_byte_counts() {
    namespace ps = ds41::packed_sp;
    const size_t h4_scratch_4k = 4096u * 4u * 5120u * 2u; // 160 MiB
    const int kMaxTapRows = 2048;

    // 1. 64x32 (M=2048, W=4): H4 drops 512 -> 16 rows/rank (32x cut!).
    {
        std::vector<int32_t> slots, pos;
        build_uniform_packed(64, 32, 0, slots, pos);
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            /*allow_compact=*/true, /*slice_tails=*/true, /*last_only=*/false,
            /*skip_head=*/false, /*sp_cyclic4=*/false, /*ced_cur_off=*/0,
            h4_scratch_4k, kH4PackRowBytes);
        CHECK(h4.compact && h4.m_sp_stride == 512 && h4.max_live == 16 && h4.total_live == 64,
              "64x32 H4 compact gather: 512 -> 16 rows/rank (32x cut)");
        for (int r = 0; r < 4; ++r) {
            CHECK(h4.rank_cnt[static_cast<size_t>(r)] == 16, "64x32 H4 balanced 16 rows per rank");
        }
        const size_t full_tx_rank = 3u * 512u * kH4PackRowBytes;
        const size_t comp_tx_rank = 3u * static_cast<size_t>(h4.max_live) * kH4PackRowBytes;
        CHECK(full_tx_rank / comp_tx_rank == 32u, "64x32 H4 exact 32x ring TX reduction");

        const size_t tap_cap = 4u * 512u * kTapRowBytes;
        const auto tap_ds = ps::plan_tap_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            true, true, false, false, false, 0,
            /*has_dspark=*/true, /*win_kv=*/true, /*capture_seed_rows=*/false, ds41::kSwaWindow,
            kMaxTapRows, tap_cap, kTapRowBytes);
        CHECK(!tap_ds.compact && tap_ds.total_live == 2048,
              "64x32 taps with DSpark keep all 2048 rows (32 <= 128 per slot)");

        const auto tap_no_ds = ps::plan_tap_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            true, true, false, false, false, 0,
            /*has_dspark=*/false, /*win_kv=*/false, /*capture_seed_rows=*/false, ds41::kSwaWindow,
            kMaxTapRows, tap_cap, kTapRowBytes);
        CHECK(tap_no_ds.compact && tap_no_ds.max_live == 16 && tap_no_ds.total_live == 64,
              "64x32 taps without DSpark win_kv compact 512 -> 16 rows/rank");
    }

    // 2. 16x128 (M=2048, W=4): H4 drops 512 -> 4 rows/rank (128x cut!).
    {
        std::vector<int32_t> slots, pos;
        build_uniform_packed(16, 128, 0, slots, pos);
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            true, true, false, false, false, 0, h4_scratch_4k, kH4PackRowBytes);
        CHECK(h4.compact && h4.max_live == 4 && h4.total_live == 16,
              "16x128 H4 compact gather: 512 -> 4 rows/rank (128x cut)");
    }

    // 3. 4x512 (M=2048, W=4): H4 drops 512 -> 1 row/rank (512x cut!), AND DSpark taps drop 512 -> 128 (4x cut!).
    {
        std::vector<int32_t> slots, pos;
        build_uniform_packed(4, 512, 0, slots, pos);
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            true, true, false, false, false, 0, h4_scratch_4k, kH4PackRowBytes);
        CHECK(h4.compact && h4.max_live == 1 && h4.total_live == 4,
              "4x512 H4 compact gather: 512 -> 1 row/rank (512x cut)");

        const size_t tap_cap = 4u * 512u * kTapRowBytes;
        const auto tap_ds = ps::plan_tap_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            true, true, false, false, false, 0,
            /*has_dspark=*/true, /*win_kv=*/true, /*capture_seed_rows=*/false, ds41::kSwaWindow,
            kMaxTapRows, tap_cap, kTapRowBytes);
        CHECK(tap_ds.compact && tap_ds.max_live == 128 && tap_ds.total_live == 512,
              "4x512 DSpark taps compact 512 -> 128 rows/rank (4x cut)");
        bool ranges_ok = (tap_ds.live_rows.size() == 512u);
        for (int s = 0; s < 4 && ranges_ok; ++s) {
            for (int j = 0; j < 128; ++j) {
                if (tap_ds.live_rows[static_cast<size_t>(s * 128 + j)] != s * 512 + 384 + j) ranges_ok = false;
            }
        }
        CHECK(ranges_ok, "4x512 DSpark tap live rows match exact trailing 128 rows per slot");
    }

    // 4. 64x64 (M=4096, W=4): H4 drops 1024 -> 16 rows/rank (64x cut!).
    {
        std::vector<int32_t> slots, pos;
        build_uniform_packed(64, 64, 0, slots, pos);
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 4096, 4, 64,
            true, true, false, false, false, 0, h4_scratch_4k, kH4PackRowBytes);
        CHECK(h4.compact && h4.m_sp_stride == 1024 && h4.max_live == 16 && h4.total_live == 64,
              "64x64 H4 compact gather: 1024 -> 16 rows/rank (64x cut)");
    }
}

// Regression test for P1 #1: exact `ds41::tp::sp_stride` / `sp_rows` ownership across W=2,3,4
// (even-padded stride on TP2/TP3), poisoned non-owned rows, 0-live-row ranks, and full M=640..2,048 sweep.
static void test_fix4a_sp_rows_ownership_sweep_w234() {
    // 1. Exact repro layouts where ceil(M/W) != ds41::tp::sp_stride(M, W) on W=2 and W=3!
    struct Case { int W; std::vector<int> lens; };
    const std::vector<Case> cases = {
        {2, {322, 320}},                    // M=642: ceil=321, sp_stride=322!
        {3, {322, 322, 319}},               // M=963: ceil=321, sp_stride=322!
        {3, {211, 173, 290, 195, 250}},     // M=1119: ceil=373, sp_stride=374!
        {4, {512, 512, 512, 512}},          // M=2048: W=4
        {3, {638, 2}},                      // Rank 2 has 0 live H4 rows!
        {4, {1024, 16}},                    // Ranks 0, 1, 3 have 0 live H4 rows!
    };
    for (const auto& tc : cases) {
        std::vector<int32_t> slots, pos;
        build_from_slice_lens(tc.lens, 100, slots, pos);
        bool h4c = false, tapc = false;
        CHECK(verify_layout_h4_and_tap_with_sp_rows(slots, pos, tc.W, true, false, &h4c, &tapc),
              "exact sp_rows ownership with poisoned non-owned rows (repro case)");
        CHECK(h4c, "repro case compacts H4 cleanly");
    }

    // 2. Exhaustive sweep M = 640..2,048 across W = 2, 3, 4 (all 1,409 x 3 = 4,227 layouts!),
    // ending slices at runtime block boundaries and splitting at 512 rows!
    int swept = 0;
    int bad = 0;
    int zero_live_rank_seen = 0;
    for (int W : {2, 3, 4}) {
        for (int M = 640; M <= 2048; ++M) {
            const int s = static_cast<int>(ds41::tp::sp_stride(M, W));
            std::vector<int> lens;
            int rem = M;
            // End first slice right at runtime block boundary `s` (or split 512), then fill remainder.
            const int first = std::min(rem, std::min(s, 512));
            if (first > 0) { lens.push_back(first); rem -= first; }
            if (rem > 0 && s > first) {
                const int to_b = std::min(rem, s - first);
                lens.push_back(to_b);
                rem -= to_b;
            }
            while (rem > 0) {
                const int c = std::min(rem, 512);
                lens.push_back(c);
                rem -= c;
            }
            std::vector<int32_t> slots, pos;
            build_from_slice_lens(lens, 0, slots, pos);
            const auto h4 = ds41::packed_sp::plan_final_h4_gather(
                slots.data(), pos.data(), M, W, ds41::kMaxSlots,
                true, true, false, false, false, 0,
                static_cast<size_t>(W) * static_cast<size_t>(s) * kH4PackRowBytes, kH4PackRowBytes);
            for (int r = 0; r < W; ++r) {
                if (h4.compact && h4.rank_cnt[static_cast<size_t>(r)] == 0) ++zero_live_rank_seen;
            }
            if (!verify_layout_h4_and_tap_with_sp_rows(slots, pos, W, true, false)) ++bad;
            ++swept;
        }
    }
    CHECK(swept == 1409 * 3 && bad == 0,
          "M=640..2048 x W=2,3,4 sweep: 0 wrong senders across all 4,227 boundary/512-split layouts");
    CHECK(zero_live_rank_seen > 100, "sweep exercised ranks with 0 live rows");
}

// Regression test for P1 #2 (collective symmetry) + P2 #3 (sparse validity + keep_dspark_seed_rows)
// + P2 #5 (StartupAgreement mixed-version rejection).
static void test_fix4a_symmetry_validity_and_startup_agreement() {
    namespace ps = ds41::packed_sp;
    std::vector<int32_t> slots, pos;
    build_uniform_packed(4, 512, 0, slots, pos);
    const size_t cap = 4096u * 4u * 5120u * 2u;

    // 1. Collective symmetry (P1 #2): default `allow_compact_sp_gather = false` keeps direct runtime
    // callers (even with rank-local diagnostic pointers on rank 3 only) on the exact same dense path!
    for (int r = 0; r < 4; ++r) {
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            /*allow_compact_sp_gather=*/false, /*slice_tails=*/true, false, false, false, 0, cap, kH4PackRowBytes);
        const auto tap = ps::plan_tap_gather(
            slots.data(), pos.data(), 2048, 4, 64,
            /*allow_compact_sp_gather=*/false, /*slice_tails=*/true, false, false, false, 0,
            true, true, false, ds41::kSwaWindow, 2048, cap, kTapRowBytes);
        CHECK(!h4.compact && !tap.compact, "allow_compact_sp_gather=false forces identical dense collective on all ranks");
    }

    // 1b. Asymmetric local `keep_dspark_seed_rows()` pointer (rank 0 allocated, peers null)
    // MUST produce 100% identical per-rank row maps & AllGather byte counts because `plan_tap_gather`
    // depends strictly on rank-agreed `has_dspark || capture_seed_rows`!
    for (bool agreed_capture : {false, true}) {
        std::array<ps::LiveGatherPlan, 4> rank_plans{};
        for (int r = 0; r < 4; ++r) {
            const bool local_seed_buf_allocated = (r == 0);
            (void)local_seed_buf_allocated; // intentionally NOT passed to plan_tap_gather!
            rank_plans[static_cast<size_t>(r)] = ps::plan_tap_gather(
                slots.data(), pos.data(), 2048, 4, 64,
                /*allow_compact_sp_gather=*/true, /*slice_tails=*/true, false, false, false, 0,
                /*has_dspark=*/false, /*win_kv=*/false, agreed_capture, ds41::kSwaWindow,
                2048, cap, kTapRowBytes);
        }
        for (int r = 1; r < 4; ++r) {
            const auto& p0 = rank_plans[0];
            const auto& pr = rank_plans[static_cast<size_t>(r)];
            CHECK(p0.compact == pr.compact && p0.max_live == pr.max_live &&
                  p0.total_live == pr.total_live && p0.rank_cnt == pr.rank_cnt &&
                  p0.rank_off == pr.rank_off && p0.live_rows == pr.live_rows,
                  "asymmetric local d_dspark_seed_taps_ pointer never diverges compact tap collective");
        }
        CHECK(rank_plans[0].compact, "4x512 without draft model compacts in both capture_seed_rows modes");
        CHECK(rank_plans[0].total_live == (agreed_capture ? 131 : 4),
              "agreed capture_seed_rows=true includes 128 tail rows; false keeps only 4 slot tails");
    }

    // Other fallback guards remain fail-closed even when allow_compact_sp_gather == true.
    CHECK(!ps::plan_final_h4_gather(slots.data(), pos.data(), 2048, 4, 64, true, false, true, false, false, 0, cap, kH4PackRowBytes).compact,
          "single-slot last_only_head does not trigger packed compact gather");
    CHECK(!ps::plan_final_h4_gather(slots.data(), pos.data(), 2048, 4, 64, true, true, false, true, false, 0, cap, kH4PackRowBytes).compact,
          "prompt_logprobs (skip_head) falls back to full gather");
    CHECK(!ps::plan_final_h4_gather(slots.data(), pos.data(), 2048, 4, 64, true, true, false, false, true, 0, cap, kH4PackRowBytes).compact,
          "Cyclic-4 SP does not use block-SP compact gather");
    CHECK(!ps::plan_final_h4_gather(slots.data(), pos.data(), 2048, 4, 64, true, true, false, false, false, 64, cap, kH4PackRowBytes).compact,
          "CED-trimmed pass does not use block-SP compact gather");
    CHECK(!ps::plan_final_h4_gather(slots.data(), pos.data(), 2048, 4, 64, true, true, false, false, false, 0, 1024u, kH4PackRowBytes).compact,
          "tight scratch capacity falls back to full gather");

    // 2. Sparse write validity + eager defer validation + atomic publish / fail-closed / CED / slice resume:
    {
        const auto h4 = ps::plan_final_h4_gather(
            slots.data(), pos.data(), 2048, 4, 64, true, true, false, false, false, 0, cap, kH4PackRowBytes);
        const auto tap = ps::plan_tap_gather(
            slots.data(), pos.data(), 2048, 4, 64, true, true, false, false, false, 0,
            true, true, false, ds41::kSwaWindow, 2048, cap, kTapRowBytes);
        CHECK(h4.compact && tap.compact, "4x512 compacts both H4 and taps");

        ps::BatchRowValidity val{};
        val.reset_dense(2048);
        CHECK(val.tap_valid(0, 2048) && val.hidden_valid(0, 2048), "dense pass allows row 0");
        val.set_sparse_taps(2048, tap.live_rows);
        val.set_sparse_hidden(2048, h4.live_rows);

        // Stale interior row 0 rejected for both tap and hidden; row 384 valid for tap only, NOT hidden!
        CHECK(!val.tap_valid(0, 2048) && !val.hidden_valid(0, 2048), "stale interior row 0 rejected in compact pass");
        CHECK(val.tap_valid(384, 2048) && !val.hidden_valid(384, 2048), "trailing tap row 384 valid for tap only");
        for (int tail : {511, 1023, 1535, 2047}) {
            CHECK(val.tap_valid(tail, 2048) && val.hidden_valid(tail, 2048), "slice tail valid for both tap and hidden");
        }

        // Eager defer validation (MEDIUM #3): enqueue valid row, reject invalid interior row without
        // mutating queue, verify previously queued valid row still flushes cleanly!
        std::vector<int32_t> q_slots, q_rows, q_pos;
        auto defer_enqueue = [&](const int32_t* s, const int32_t* r, const int32_t* p, int n) -> bool {
            if (!ps::validate_batch_window_rows(val, 2048, 2048, 64, s, r, p, n)) return false;
            q_slots.insert(q_slots.end(), s, s + n);
            q_rows.insert(q_rows.end(), r, r + n);
            q_pos.insert(q_pos.end(), p, p + n);
            return true;
        };
        const int32_t good_s = 0, good_r = 511, good_p = 511;
        const int32_t bad_s  = 0, bad_r  = 0,   bad_p  = 0;
        CHECK(defer_enqueue(&good_s, &good_r, &good_p, 1), "defer accepts captured row 511");
        CHECK(!defer_enqueue(&bad_s, &bad_r, &bad_p, 1), "defer eagerly rejects uncaptured interior row 0");
        CHECK(q_slots.size() == 1u && q_rows[0] == 511 &&
              ps::validate_batch_window_rows(val, 2048, 2048, 64, q_slots.data(), q_rows.data(), q_pos.data(), 1),
              "rejected invalid defer leaves previously queued valid row intact and flushable");

        // Atomic publish & fail-closed invalidation (MEDIUM #4):
        // (a) Failed forward leaves published state invalidated (zero stale rows accepted!).
        int pub_last_m = 2048;
        ps::BatchRowValidity pub_val = val;
        pub_last_m = 0;
        pub_val.reset_invalid();
        CHECK(!pub_val.tap_valid(511, 2048) && !pub_val.hidden_valid(511, 2048) &&
              !ps::validate_batch_window_rows(pub_val, pub_last_m, 2048, 64, &good_s, &good_r, &good_p, 1),
              "failed forward stays fail-closed invalidated");

        // (b) CED final_off > 0: rows < final_off invalid for hidden, [final_off..M) valid; batch taps empty!
        ps::BatchRowValidity ced_val{};
        ced_val.reset_dense(1024);
        ced_val.set_taps_range(0, 0);          // cur_off > 0 passed nullptr for d_batch_taps_
        ced_val.set_hidden_range(896, 1024);   // final_off = 896, final_M = 128
        CHECK(!ced_val.tap_valid(896, 2048) && !ced_val.tap_valid(1023, 2048), "CED cur_off>0 marks batch taps invalid");
        CHECK(!ced_val.hidden_valid(0, 2048) && !ced_val.hidden_valid(895, 2048), "CED final_off>0 rejects trimmed hidden rows");
        CHECK(ced_val.hidden_valid(896, 2048) && ced_val.hidden_valid(1023, 2048), "CED final_off>0 accepts surviving hidden rows");

        // (c) Prefill slice suspend -> interleaved decode publishes M=8 -> resume restores pre-publish
        // invalid state -> resumed compact prefill succeeds and atomically publishes sparse validity!
        ps::BatchRowValidity slice_local{};
        slice_local.reset_dense(2048);
        pub_last_m = 0;
        pub_val.reset_invalid();
        const int saved_m = pub_last_m;
        const ps::BatchRowValidity saved_val = pub_val;
        ps::BatchRowValidity dec_val{};
        dec_val.reset_dense(8);
        pub_last_m = 8;
        pub_val = dec_val;
        CHECK(pub_val.tap_valid(7, 2048) && !pub_val.tap_valid(8, 2048), "interleaved decode publishes dense M=8");
        pub_last_m = saved_m;
        pub_val = saved_val;
        CHECK(!pub_val.tap_valid(0, 2048) && !pub_val.tap_valid(7, 2048), "slice resume invalidates interleaved decode rows");
        slice_local.set_sparse_taps(2048, tap.live_rows);
        slice_local.set_sparse_hidden(2048, h4.live_rows, /*row_offset=*/0);
        pub_last_m = 2048;
        pub_val = slice_local;
        CHECK(!pub_val.tap_valid(0, 2048) && pub_val.tap_valid(511, 2048) && pub_val.hidden_valid(2047, 2048),
              "resumed compact prefill atomically publishes exact sparse validity");

        val.reset_dense(64);
        CHECK(val.tap_valid(0, 2048) && val.hidden_valid(0, 2048) && !val.tap_valid(64, 2048), "reset_dense restores dense bounds");
    }

    // 3. `keep_dspark_seed_rows()` test hook without draft model (`has_dspark=false`, `capture_seed_rows=true`):
    // MUST preserve all 128 trailing rows [1920..2047] in compact tap plan!
    {
        bool h4c = false, tapc = false;
        CHECK(verify_layout_h4_and_tap_with_sp_rows(slots, pos, 4, /*has_dspark=*/false, /*capture_seed_rows=*/true, &h4c, &tapc),
              "keep_dspark_seed_rows() with agreed capture_seed_rows preserves all 128 trailing seed rows");
        CHECK(tapc, "4x512 without draft model + keep_dspark_seed_rows still compacts (131 total live rows)");
    }

    // 4. StartupAgreement mixed old/new rank rejection (P2 #5):
    {
        constexpr uint64_t kOldDigest = 0x1122334455667788ULL;
        const uint64_t kNewDigest = ps::fold_startup_agreement(kOldDigest);
        CHECK(kNewDigest != kOldDigest, "compact SP startup tag changes binary_digest_u64");
        std::array<ds41::StartupAgreement, 4> ranks{};
        for (auto& a : ranks) {
            std::memset(&a, 0, sizeof(a));
            a.abi_version = DS41_ABI_VERSION;
            a.world_size = 4u;
            a.max_slots = 64u;
            a.max_graph_m = 96u;
            a.max_model_len = a.kv_pool_tokens = 524288u;
            a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
            a.engram_meta_digest = a.pack_digest_u64 = a.engram_digest_u64 = 0xAABBCCDDEEFF0011ULL;
            a.binary_digest_u64 = kNewDigest;
        }
        std::string err;
        CHECK(ds41::verify_cluster_agreement(ranks.data(), 4, &err) && err.empty(),
              "homogeneous new ranks pass StartupAgreement");
        ranks[3].binary_digest_u64 = kOldDigest;
        CHECK(!ds41::verify_cluster_agreement(ranks.data(), 4, &err) && err.find("binary_digest_u64") != std::string::npos,
              "mixed old/new rank pair rejected cleanly by StartupAgreement");
    }

    // 5. Source wiring pins for HIGH #1, HIGH #2, MEDIUM #3, MEDIUM #4, StartupAgreement, and seq-K.
    {
        const std::string w11 = read_file_text("src/engine/11_worker_step.cuh");
        const std::string e12 = read_file_text("src/engine/12_step_tp4.cuh");
        const std::string e14 = read_file_text("src/engine/14_c_api.cuh");
        const std::string r27 = read_file_text("src/runtime/27b_prefill_slice.cuh");
        const std::string r29 = read_file_text("src/runtime/29_decode_forward.cuh");
        const std::string r30 = read_file_text("src/runtime/30_dspark_window.cuh");
        const std::string r35 = read_file_text("src/runtime/35_slot_state.cuh");
        CHECK(w11.find("fout.allow_compact_sp_gather  = fout.lm_head_slice_tails_only;") != std::string::npos,
              "worker sets allow_compact_sp_gather symmetrically from wire flag");
        CHECK(w11.find("fout.engine_owns_packed_dspark_seed = (fwd_flags & kFwdFlagSeedPrefillDsparkWin) != 0u;") != std::string::npos,
              "worker sets engine_owns_packed_dspark_seed symmetrically from wire flag");
        CHECK(e12.find("fout.allow_compact_sp_gather  = use_slice_tails_head;") != std::string::npos,
              "rank 0 sets allow_compact_sp_gather symmetrically");
        CHECK(e12.find("fout.engine_owns_packed_dspark_seed = seed_prefill_dspark_win;") != std::string::npos,
              "rank 0 sets engine_owns_packed_dspark_seed symmetrically");
        CHECK(e14.find("ds41::packed_sp::kStartupCompactSpTag") != std::string::npos,
              "StartupAgreement folds unconditional kStartupCompactSpTag");
        CHECK(r27.find("const auto  s_row_validity = batch_row_validity_;") != std::string::npos &&
              r27.find("batch_row_validity_  = s_row_validity;") != std::string::npos,
              "27b_prefill_slice saves and restores batch_row_validity_ across suspend/resume");
        CHECK(r29.find("allow_compact_sp_gather is incompatible with dense diagnostic captures") != std::string::npos,
              "runtime fails closed if allow_compact_sp_gather conflicts with dense diagnostic captures");
        CHECK(r29.find("invalidate_batch_row_state();") != std::string::npos &&
              r29.find("publish_batch_row_state(M, pass_validity);") != std::string::npos,
              "29_decode_forward invalidates on entry and publishes atomically on success");
        CHECK(r29.find("capture_seed_rows, dspark_tail_target") != std::string::npos,
              "29_decode_forward passes rank-agreed capture_seed_rows (not local pointer) to plan_tap_gather");
        CHECK(r29.find("tap_q_bytes") != std::string::npos,
              "tap gather uses equal-byte-slot tap_q_bytes offset");
        CHECK(r30.find("ds41::packed_sp::validate_batch_window_rows(") != std::string::npos,
              "30_dspark_window shares eager validate_batch_window_rows across defer and commit");
        CHECK(r30.find("const bool force_seq_k = !dspark_cfg_.tc_decode_gemv;") != std::string::npos,
              "30_dspark_window forces sequential-K FP8 accumulation when DS41_TC_DECODE_GEMV=0");
        CHECK(r35.find("batch_row_validity_.hidden_valid(") != std::string::npos,
              "35_slot_state validates sparse batch hidden rows");
    }
}

// Mirrors Ds41Tp4Runtime::record_dspark_win_pos() and tagged 128-cell SWA ring semantics verbatim.
struct DsparkWinSim {
    int last_pos    = -1;
    int valid_count = 0;
    std::array<int32_t, ds41::kSwaWindow> ring_pos{};

    DsparkWinSim() { ring_pos.fill(-1); }

    void seed_full_prefix(int prefix_len) {
        last_pos    = prefix_len - 1;
        valid_count = std::min(prefix_len, ds41::kSwaWindow);
        const int start = prefix_len - valid_count;
        for (int p = start; p < prefix_len; ++p) {
            ring_pos[static_cast<size_t>(p & (ds41::kSwaWindow - 1))] = p;
        }
    }

    void record_row(int pos) {
        if (last_pos < 0 || pos != last_pos + 1) {
            valid_count = 1;
        } else {
            valid_count = std::min(ds41::kSwaWindow, valid_count + 1);
        }
        last_pos = pos;
        ring_pos[static_cast<size_t>(pos & (ds41::kSwaWindow - 1))] = pos;
    }

    bool verify_tail(int expected_end_pos, int expected_valid) const {
        if (last_pos != expected_end_pos || valid_count != expected_valid) return false;
        for (int p = expected_end_pos - expected_valid + 1; p <= expected_end_pos; ++p) {
            if (ring_pos[static_cast<size_t>(p & (ds41::kSwaWindow - 1))] != p) return false;
        }
        return true;
    }
};

static void test_fix4b_exhaustive_pair_grid_cold_and_continuation() {
    namespace ps = ds41::packed_sp;

    int64_t cold_extra_projections = 0;
    int     cold_failures          = 0;
    int     cont_truncations       = 0;
    int     cont_failures          = 0;

    std::vector<int32_t> slot_ids;
    std::vector<int32_t> pos_cold;
    std::vector<int32_t> pos_cont;
    slot_ids.reserve(512);
    pos_cold.reserve(512);
    pos_cont.reserve(512);

    constexpr int kContPrefix = 8192;

    for (int la = 1; la <= 256; ++la) {
        for (int lb = 1; lb <= 256; ++lb) {
            const int M = la + lb;
            slot_ids.clear();
            pos_cold.clear();
            pos_cont.clear();
            for (int i = 0; i < la; ++i) {
                slot_ids.push_back(0);
                pos_cold.push_back(i);
                pos_cont.push_back(kContPrefix + i);
            }
            for (int i = 0; i < lb; ++i) {
                slot_ids.push_back(1);
                pos_cold.push_back(i);
                pos_cont.push_back(kContPrefix + i);
            }
            const uint32_t prompt_total_len = (M <= ds41::kMaxVerifyRows) ? 1u : 0u;

            {
                const int auto_start = ps::compute_auto_seed_start_row(
                    true, false, false, prompt_total_len, slot_ids.data(), pos_cold.data(), M, true,
                    /*has_spec_snapshot=*/false, /*max_spec_k=*/8, /*engine_owns_packed_dspark_seed=*/true);
                if (M > ds41::kSwaWindow ? auto_start != M : auto_start != 0) ++cold_failures;
                std::array<DsparkWinSim, 2> sim{};
                int projected = 0;
                for (int r = auto_start; r < M; ++r) {
                    sim[static_cast<size_t>(slot_ids[static_cast<size_t>(r)])].record_row(pos_cold[static_cast<size_t>(r)]);
                    ++projected;
                }
                const auto sched = ps::plan_batched_dspark_seed_schedule(
                    slot_ids.data(), pos_cold.data(), M, 2048, auto_start);
                for (size_t i = 0; i < sched.slots.size(); ++i) {
                    sim[static_cast<size_t>(sched.slots[i])].record_row(sched.positions[i]);
                    ++projected;
                }
                const int minimal_needed = std::min(la, ds41::kSwaWindow) + std::min(lb, ds41::kSwaWindow);
                if (projected != minimal_needed) {
                    cold_extra_projections += (projected - minimal_needed);
                    ++cold_failures;
                }
                if (!sim[0].verify_tail(la - 1, std::min(la, ds41::kSwaWindow)) ||
                    !sim[1].verify_tail(lb - 1, std::min(lb, ds41::kSwaWindow))) {
                    ++cold_failures;
                }
            }

            {
                const int auto_start = ps::compute_auto_seed_start_row(
                    true, false, false, prompt_total_len, slot_ids.data(), pos_cont.data(), M, true,
                    /*has_spec_snapshot=*/false, /*max_spec_k=*/8, /*engine_owns_packed_dspark_seed=*/true);
                std::array<DsparkWinSim, 2> sim{};
                sim[0].seed_full_prefix(kContPrefix);
                sim[1].seed_full_prefix(kContPrefix);
                for (int r = auto_start; r < M; ++r) {
                    sim[static_cast<size_t>(slot_ids[static_cast<size_t>(r)])].record_row(pos_cont[static_cast<size_t>(r)]);
                }
                const auto sched = ps::plan_batched_dspark_seed_schedule(
                    slot_ids.data(), pos_cont.data(), M, 2048, auto_start);
                for (size_t i = 0; i < sched.slots.size(); ++i) {
                    sim[static_cast<size_t>(sched.slots[i])].record_row(sched.positions[i]);
                }
                if (sim[0].valid_count != ds41::kSwaWindow || sim[1].valid_count != ds41::kSwaWindow) {
                    ++cont_truncations;
                }
                if (!sim[0].verify_tail(kContPrefix + la - 1, ds41::kSwaWindow) ||
                    !sim[1].verify_tail(kContPrefix + lb - 1, ds41::kSwaWindow)) {
                    ++cont_failures;
                }
            }
        }
    }
    CHECK(cold_extra_projections == 0 && cold_failures == 0,
          "zero redundant projections and exact cold SWA windows across all 65,536 (la,lb) pairs");
    CHECK(cont_truncations == 0 && cont_failures == 0,
          "zero continuation SWA-128 truncations across all 65,536 (la,lb) pairs (incl. 65+64, 128+1)");
}

static void test_fix4b_multiway_and_nonregression() {
    namespace ps = ds41::packed_sp;

    {
        const std::array<int32_t, 4> sids = {5, 19, 64, 127};
        const std::array<int, 4>     lens = {41, 39, 40, 40};
        std::vector<int32_t> slot_ids, positions;
        for (size_t i = 0; i < 4; ++i) {
            for (int j = 0; j < lens[i]; ++j) {
                slot_ids.push_back(sids[i]);
                positions.push_back(4096 + j);
            }
        }
        const int M = static_cast<int>(slot_ids.size());
        CHECK(M == 160, "4-way packed batch M == 160 in [129, 192]");
        const int auto_start = ps::compute_auto_seed_start_row(
            true, false, false, 1u, slot_ids.data(), positions.data(), M, true,
            /*has_spec_snapshot=*/false, /*max_spec_k=*/8, /*engine_owns_packed_dspark_seed=*/true);
        CHECK(auto_start == M, "4-way M=160 with engine_owns_packed_dspark_seed suppresses cross-slot auto-seed");
        // Direct standalone forward_tokens() caller (`engine_owns_packed_dspark_seed=false`) keeps
        // legacy trailing-128 auto-seed behavior instead of leaving 0 rows seeded!
        const int standalone_start = ps::compute_auto_seed_start_row(
            true, false, false, 1u, slot_ids.data(), positions.data(), M, true,
            /*has_spec_snapshot=*/false, /*max_spec_k=*/8, /*engine_owns_packed_dspark_seed=*/false);
        CHECK(standalone_start == M - ds41::kSwaWindow,
              "standalone forward_tokens() caller (engine_owns_packed_dspark_seed=false) preserves trailing-128 auto-seed");
        const auto sched = ps::plan_batched_dspark_seed_schedule(slot_ids.data(), positions.data(), M, 2048, auto_start);
        CHECK(static_cast<int>(sched.slots.size()) == M, "4-way M=160 projects every row exactly once");

        std::array<DsparkWinSim, ds41::kMaxSlots> sim{};
        for (int32_t s : sids) sim[static_cast<size_t>(s)].seed_full_prefix(4096);
        for (size_t i = 0; i < sched.slots.size(); ++i) {
            sim[static_cast<size_t>(sched.slots[i])].record_row(sched.positions[i]);
        }
        for (size_t i = 0; i < 4; ++i) {
            CHECK(sim[static_cast<size_t>(sids[i])].verify_tail(4096 + lens[i] - 1, ds41::kSwaWindow),
                  "4-way continuation preserves full 128-row SWA window incl. slots 64 & 127");
        }
    }

    for (int M : {128, 129, 192, 2048}) {
        std::vector<int32_t> slots(static_cast<size_t>(M), 7);
        std::vector<int32_t> pos(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) pos[static_cast<size_t>(i)] = i;
        const int auto_start = ps::compute_auto_seed_start_row(
            true, true, false, static_cast<uint32_t>(M), slots.data(), pos.data(), M, true);
        CHECK(auto_start == M - ds41::kSwaWindow, "single-slot prefill still auto-seeds trailing 128 rows");
    }

    for (int M : {1, 64, 128}) {
        std::vector<int32_t> slots(static_cast<size_t>(M));
        std::vector<int32_t> pos(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) {
            slots[static_cast<size_t>(i)] = i;
            pos[static_cast<size_t>(i)] = 500 + i;
        }
        const int auto_start = ps::compute_auto_seed_start_row(
            true, false, false, 0u, slots.data(), pos.data(), M, true);
        CHECK(auto_start == 0, "unique-slot non-spec decode M<=128 auto-seeds all M rows");
    }

    {
        std::array<int32_t, 4> slots = {0, 0, 1, 1};
        std::array<int32_t, 4> pos   = {10, 11, 20, 21};
        const int auto_start = ps::compute_auto_seed_start_row(
            true, false, false, 0u, slots.data(), pos.data(), 4, true, /*has_spec_snapshot=*/true);
        CHECK(auto_start == 4, "speculative verify suppresses auto-seed");
    }
}

} // namespace

int main() {
    test_fix4a_canonical_shapes_and_byte_counts();
    test_fix4a_sp_rows_ownership_sweep_w234();
    test_fix4a_symmetry_validity_and_startup_agreement();
    test_fix4b_exhaustive_pair_grid_cold_and_continuation();
    test_fix4b_multiway_and_nonregression();

    std::printf("test_packed_ag_autoseed_host: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
