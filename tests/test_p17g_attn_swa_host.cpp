#include "ds41_config.h"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

using namespace ds41::p17g;
using namespace ds41::runtime;

static void test_head_split_env_and_dispatch() {
    // 1. Env string parsing
    REQUIRE(parse_head_split_mode_str(nullptr)  == HeadSplitMode::Auto);
    REQUIRE(parse_head_split_mode_str("")       == HeadSplitMode::Auto);
    REQUIRE(parse_head_split_mode_str("auto")   == HeadSplitMode::Auto);
    REQUIRE(parse_head_split_mode_str("AUTO")   == HeadSplitMode::Auto);
    REQUIRE(parse_head_split_mode_str("16")     == HeadSplitMode::Force16);
    REQUIRE(parse_head_split_mode_str("1x16")   == HeadSplitMode::Force16);
    REQUIRE(parse_head_split_mode_str("off")    == HeadSplitMode::Force16);
    REQUIRE(parse_head_split_mode_str("0")      == HeadSplitMode::Force16);
    REQUIRE(parse_head_split_mode_str("8")      == HeadSplitMode::Force8);
    REQUIRE(parse_head_split_mode_str("2x8")    == HeadSplitMode::Force8);
    REQUIRE(parse_head_split_mode_str("4")      == HeadSplitMode::Force4);
    REQUIRE(parse_head_split_mode_str("4x4")    == HeadSplitMode::Force4);
    REQUIRE(parse_head_split_mode_str("bogus")  == HeadSplitMode::Auto);

    // Save/restore env var
    const char* prev = std::getenv("DS41_DECODE_ATTN_HEAD_SPLIT");
    const bool had_prev = (prev != nullptr);
    const std::string saved = prev ? std::string(prev) : std::string();
    unsetenv("DS41_DECODE_ATTN_HEAD_SPLIT");
    REQUIRE(parse_head_split_env() == HeadSplitMode::Auto);
    setenv("DS41_DECODE_ATTN_HEAD_SPLIT", "2x8", 1);
    REQUIRE(parse_head_split_env() == HeadSplitMode::Force8);
    setenv("DS41_DECODE_ATTN_HEAD_SPLIT", "4x4", 1);
    REQUIRE(parse_head_split_env() == HeadSplitMode::Force4);
    setenv("DS41_DECODE_ATTN_HEAD_SPLIT", "1x16", 1);
    REQUIRE(parse_head_split_env() == HeadSplitMode::Force16);
    if (had_prev) setenv("DS41_DECODE_ATTN_HEAD_SPLIT", saved.c_str(), 1);
    else          unsetenv("DS41_DECODE_ATTN_HEAD_SPLIT");

    // 2. Dispatch invariants across M, ratio, splits, ctx
    const int ms[] = {1, 4, 6, 7, 8, 12, 16, 32, 64};
    const int ctxs[] = {256, 2048, 16384, 65536};
    for (int M : ms) {
        for (int ctx : ctxs) {
            for (int ratio : {0, 1, 2}) {
                const int splits = (ratio > 0) ? 3 : 1;
                const int hpc = select_decode_attn_heads_per_cta(M, 16, splits, ratio, ctx, HeadSplitMode::Auto);
                REQUIRE(hpc == 4 || hpc == 8 || hpc == 16);
                REQUIRE((16 % hpc) == 0);
                if (M > 12) {
                    REQUIRE(hpc == 16);
                }
            }
        }
    }

    // Calibrated quiet-GB10 96-CTA wave-aware dispatch checks (zero regressions across ctx=256..65536)
    REQUIRE(select_decode_attn_heads_per_cta(1,  16, 3, 1,  2048, HeadSplitMode::Auto) == 4);  // M<=4 -> 4x4
    REQUIRE(select_decode_attn_heads_per_cta(4,  16, 3, 1,  2048, HeadSplitMode::Auto) == 4);  // M<=4 -> 4x4 (48 CTAs)
    REQUIRE(select_decode_attn_heads_per_cta(4,  16, 6, 1,  2048, HeadSplitMode::Auto) == 4);  // Fast M=4 -> 4x4 (96 CTAs exact wave)
    REQUIRE(select_decode_attn_heads_per_cta(6,  16, 3, 1,  2048, HeadSplitMode::Auto) == 8);  // M=6 -> 2x8 (36 CTAs, zero L2 thrash)
    REQUIRE(select_decode_attn_heads_per_cta(7,  16, 3, 1,  2048, HeadSplitMode::Auto) == 8);  // M=7 -> 2x8 (42 CTAs)
    REQUIRE(select_decode_attn_heads_per_cta(8,  16, 3, 1,  2048, HeadSplitMode::Auto) == 8);  // M=8 -> 2x8 (48 CTAs)
    REQUIRE(select_decode_attn_heads_per_cta(12, 16, 3, 1,  2048, HeadSplitMode::Auto) == 8);  // M=12 -> 2x8 (72 CTAs)
    REQUIRE(select_decode_attn_heads_per_cta(7,  16, 4, 1,  2048, HeadSplitMode::Auto) == 8);  // Fast splits=4: 2x8=56 CTAs (4x4=112 spills!)
    REQUIRE(select_decode_attn_heads_per_cta(8,  16, 4, 1,  2048, HeadSplitMode::Auto) == 8);  // Fast splits=4: 2x8=64 CTAs
    REQUIRE(select_decode_attn_heads_per_cta(4,  16, 3, 1, 65536, HeadSplitMode::Auto) == 4);  // Long-ctx M=4: 4x4
    REQUIRE(select_decode_attn_heads_per_cta(7,  16, 3, 1, 65536, HeadSplitMode::Auto) == 8);  // Long-ctx M=7: 2x8
    REQUIRE(select_decode_attn_heads_per_cta(1,  16, 1, 0,  2048, HeadSplitMode::Auto) == 8);  // SWA splits=1 M=1: 2x8
    REQUIRE(select_decode_attn_heads_per_cta(6,  16, 1, 0,  2048, HeadSplitMode::Auto) == 4);  // SWA splits=1 M=6: 4x4
    REQUIRE(select_decode_attn_heads_per_cta(12, 16, 1, 0,  2048, HeadSplitMode::Auto) == 8);  // SWA splits=1 M=12: 2x8

    // Explicit overrides always respected for H_local == 16
    REQUIRE(select_decode_attn_heads_per_cta(6, 16, 1, 0, 2048, HeadSplitMode::Force16) == 16);
    REQUIRE(select_decode_attn_heads_per_cta(6, 16, 1, 0, 2048, HeadSplitMode::Force8)  == 8);
    REQUIRE(select_decode_attn_heads_per_cta(6, 16, 1, 0, 2048, HeadSplitMode::Force4)  == 4);

    // 24 local heads (ranks 0 and 1 at world_size 3): 16 means the two tail-window CTAs [0,16) and [8,24).
    for (int M : ms) {
        for (int splits : {1, 3, 4, 6}) {
            for (HeadSplitMode mode : {HeadSplitMode::Auto, HeadSplitMode::Force16, HeadSplitMode::Force8, HeadSplitMode::Force4}) {
                const int hpc = select_decode_attn_heads_per_cta(M, 24, splits, 1, 2048, mode);
                REQUIRE(hpc == 4 || hpc == 8 || hpc == 16);
                if (mode == HeadSplitMode::Force16) REQUIRE(hpc == 16);
                if (mode == HeadSplitMode::Force8) REQUIRE(hpc == 8);
                if (mode == HeadSplitMode::Force4) REQUIRE(hpc == 4);
                if (mode == HeadSplitMode::Auto) REQUIRE((hpc == 16) == (M >= 8 && splits * 2 * M >= 48));
                if (mode == HeadSplitMode::Auto && hpc == 4) REQUIRE(M <= 4 && splits * 6 * M <= 96);
            }
        }
    }
    REQUIRE(select_decode_attn_heads_per_cta(1, 24, 3, 1, 2048, HeadSplitMode::Auto) == 4);   // 18 CTAs
    REQUIRE(select_decode_attn_heads_per_cta(4, 24, 6, 1, 2048, HeadSplitMode::Auto) == 8);   // 6x4 would be 144 CTAs
    REQUIRE(select_decode_attn_heads_per_cta(7, 24, 3, 1, 2048, HeadSplitMode::Auto) == 8);   // 42 tail-window CTAs
    REQUIRE(select_decode_attn_heads_per_cta(8, 24, 3, 1, 2048, HeadSplitMode::Auto) == 16);  // 48 fill the 48 SMs
    REQUIRE(select_decode_attn_heads_per_cta(16, 24, 3, 1, 2048, HeadSplitMode::Auto) == 16); // 96 = one wave, 8-head CTAs: 144
    REQUIRE(select_decode_attn_heads_per_cta(16, 24, 1, 0, 2048, HeadSplitMode::Auto) == 8);  // SWA layer, one split
    REQUIRE(select_decode_attn_heads_per_cta(24, 24, 1, 0, 2048, HeadSplitMode::Auto) == 16);
    REQUIRE(decode_attn_tail_window(24) && !decode_attn_tail_window(16) && !decode_attn_tail_window(8) && !decode_attn_tail_window(32));
    // Other widths that 16 does not divide keep 8-head CTAs.
    REQUIRE(select_decode_attn_heads_per_cta(16, 40, 3, 1, 2048, HeadSplitMode::Auto) == 8);
    REQUIRE(select_decode_attn_heads_per_cta(16, 40, 3, 1, 2048, HeadSplitMode::Force16) == 8);

    // SMEM budgets fit cleanly within GB10 2-CTA/SM (<= 49 KiB = 50,176 B) with disjoint tails for 8 and 4
    REQUIRE(decode_attn_smem_bytes(16) == 50176u);
    REQUIRE(decode_attn_smem_bytes(8)  == 41856u);
    REQUIRE(decode_attn_smem_bytes(4)  == 37760u);
    REQUIRE(decode_attn_smem_bytes(8)  < 49152u);
    REQUIRE(decode_attn_smem_bytes(4)  < 49152u);

    std::printf("[PASS] test_head_split_env_and_dispatch (env parser, M=1..64 auto/override dispatch, SMEM bounds)\n");
}

static void test_zero_copy_swa_ring_mapping() {
    constexpr int kSlots = 16;
    int32_t swa_src[kSlots];
    init_slot_swa_src(swa_src, kSlots);
    for (int s = 0; s < kSlots; ++s) {
        REQUIRE(resolve_swa_read_slot(s, swa_src) == s);
        REQUIRE(resolve_swa_read_slot(s, nullptr) == s);
    }

    // Simulate F=2 Topology 2A & 2B with SWA-128 wrap-around at pos=127/128!
    const int src_slot = 2;
    const int fork_slots[2] = {15, 14};
    apply_fork_slot_swa_src(swa_src, kSlots, src_slot, 2, fork_slots);
    REQUIRE(resolve_swa_read_slot(src_slot, swa_src) == src_slot);
    REQUIRE(resolve_swa_read_slot(15, swa_src) == src_slot);
    REQUIRE(resolve_swa_read_slot(14, swa_src) == src_slot);
    REQUIRE(resolve_swa_read_slot(0, swa_src) == 0);
    REQUIRE(resolve_swa_read_slot(7, swa_src) == 7);

    // Functional host simulation of SWA-128 wrap-around at base_pos = 127 (pos_s = 128 & 129)
    constexpr int kWin = ds41::kSwaWindow; // 128
    std::vector<std::vector<int>> ring(kSlots, std::vector<int>(kWin, -999));
    // Populate src_slot with committed tokens 0..126
    for (int p = 0; p < 127; ++p) {
        ring[src_slot][p & (kWin - 1)] = 1000 + p;
    }
    // Primary batch: base_pos = 127, K = 4 -> positions 127..131 (rows 0..4)
    // Fork 0 (slot 15): j_star = 0 -> pos_s = 128 (row 5), token = 9000
    // Fork 1 (slot 14): j_star = 1 -> pos_s = 129 (row 6), token = 9100
    const int base_pos = 127;
    const int M = 7;
    const int batch_slots[M] = {src_slot, src_slot, src_slot, src_slot, src_slot, 15, 14};
    const int batch_pos[M]   = {127, 128, 129, 130, 131, 128, 129};
    const int batch_kv[M]    = {2127, 2128, 2129, 2130, 2131, 9000, 9100};

    // Build exact win_prev (same logic as forward_tokens)
    std::vector<int> win_prev(static_cast<size_t>(M) * kWin, -1);
    for (int m = 0; m < M; ++m) {
        const int ws = std::max(0, batch_pos[m] - kWin + 1);
        for (int j = 0; j < M; ++j) {
            if (batch_slots[j] == batch_slots[m] && batch_pos[j] >= ws && batch_pos[j] <= batch_pos[m]) {
                win_prev[static_cast<size_t>(m) * kWin + (batch_pos[j] - ws)] = j;
            }
        }
    }
    const int j_stars[2] = {0, 1};
    for (int f = 0; f < 2; ++f) {
        for (int m = 0; m < M; ++m) {
            if (batch_slots[m] != fork_slots[f]) continue;
            const int ws = std::max(0, batch_pos[m] - kWin + 1);
            const int p_lo = std::max(ws, base_pos);
            const int p_hi = std::min(batch_pos[m] - 1, base_pos + j_stars[f]);
            for (int j = 0; j < M; ++j) {
                if (batch_slots[j] == src_slot && batch_pos[j] >= p_lo && batch_pos[j] <= p_hi) {
                    win_prev[static_cast<size_t>(m) * kWin + (batch_pos[j] - ws)] = j;
                }
            }
        }
    }

    // Verify Fork 0 (pos=128, win=[1..128]) and Fork 1 (pos=129, win=[2..129]) read EXACT historical + prefix + self
    for (int f = 0; f < 2; ++f) {
        const int m = 5 + f;
        const int pos_m = batch_pos[m];
        const int ws = std::max(0, pos_m - kWin + 1);
        const int rslot = resolve_swa_read_slot(batch_slots[m], swa_src);
        REQUIRE(rslot == src_slot);
        for (int p = ws; p <= pos_m; ++p) {
            const int bm = win_prev[static_cast<size_t>(m) * kWin + (p - ws)];
            const int val = (bm >= 0) ? batch_kv[bm] : ring[rslot][p & (kWin - 1)];
            if (p < base_pos)       REQUIRE(val == 1000 + p);
            else if (p < pos_m)     REQUIRE(val == 2000 + p); // primary prefix!
            else                    REQUIRE(val == batch_kv[m]); // fork sibling token!
        }
    }

    // Snapshot src_slot ring positions 127..131, commit all M rows to their own slots, then force Fork 1 to win!
    int snap[5];
    for (int r = 0; r < 5; ++r) snap[r] = ring[src_slot][(base_pos + r) & (kWin - 1)];
    for (int m = 0; m < M; ++m) ring[batch_slots[m]][batch_pos[m] & (kWin - 1)] = batch_kv[m];
    // Fork 1 wins (pos_s = 129): truncate src_slot to 129 (restore 129..131 from snap), then copy single entry 129 & 127!
    for (int p = 129; p < 132; ++p) ring[src_slot][p & (kWin - 1)] = snap[p - base_pos];
    ring[src_slot][129 & (kWin - 1)] = ring[14][129 & (kWin - 1)];
    clear_fork_slot_swa_src(swa_src, kSlots, 2, fork_slots);
    for (int s = 0; s < kSlots; ++s) REQUIRE(resolve_swa_read_slot(s, swa_src) == s);

    // Check next step (pos=130) window [3..129] in src_slot ring!
    for (int p = 3; p <= 129; ++p) {
        const int val = ring[src_slot][p & (kWin - 1)];
        if (p < 127)      REQUIRE(val == 1000 + p);
        else if (p < 129) REQUIRE(val == 2000 + p);
        else              REQUIRE(val == 9100);
    }

    std::printf("[PASS] test_zero_copy_swa_ring_mapping (F=2 Topology 2A/2B, Fork 1 win, SWA-128 wrap-around pos=127/128/129)\n");
}

static void test_m7_bucket_and_meta_slab() {
    // 1. M=7 is a first-class canonical bucket (captures immediately on 1st call, even under strict_buckets!)
    REQUIRE(is_canonical_decode_bucket(7));
    REQUIRE(next_canonical_decode_bucket(7) == 7);
    REQUIRE(kCanonicalDecodeBuckets.size() == 24u);

    struct NoopDestroy { void operator()(int) const noexcept {} };
    DecodeGraphCacheT<int, NoopDestroy> cache(NoopDestroy{}, /*max_entries=*/96u, /*strict_buckets=*/true);
    DecodeGraphKey k7{};
    k7.M = 7;
    k7.do_head = 1;
    k7.has_spec_snapshot = 2; // F=2 fork active
    k7.generation = cache.generation();
    REQUIRE(cache.should_capture_on_miss(k7));
    cache.insert(k7, 777);
    int out = 0;
    REQUIRE(cache.find(k7, out) && out == 777);

    // Segment key preserves head-split override bits (bits 4..5 of short_idx_skip) while keeping Auto=0 identical!
    DecodeGraphKey k7_f8 = k7;
    k7_f8.short_idx_skip = static_cast<uint8_t>(static_cast<uint8_t>(HeadSplitMode::Force8) << 4);
    const DecodeGraphKey sa_auto = make_decode_graph_segment_key(k7,    kDecodeGraphSegmentA, 0x03u);
    const DecodeGraphKey sa_f8   = make_decode_graph_segment_key(k7_f8, kDecodeGraphSegmentA, 0x03u);
    REQUIRE(sa_auto.short_idx_skip == 0u);
    REQUIRE(sa_f8.short_idx_skip   == 0x20u);
    REQUIRE(!(sa_auto == sa_f8));

    // 2. DecodeMetaSlab layout & dynamic copy_bytes calculation
    REQUIRE(sizeof(DecodeMetaForkPod) == 64u);
    REQUIRE(offsetof(DecodeMetaSlab, batch_win_prev) == 8960u);
    REQUIRE(decode_meta_slab_copy_bytes(0, true)  == 8960u);
    REQUIRE(decode_meta_slab_copy_bytes(6, false) == 8960u);
    REQUIRE(decode_meta_slab_copy_bytes(6, true)  == 8960u + 6u * 128u * 4u);
    REQUIRE(decode_meta_slab_copy_bytes(7, true)  == 8960u + 7u * 128u * 4u);
    REQUIRE(decode_meta_slab_copy_bytes(192, true) == sizeof(DecodeMetaSlab));
    REQUIRE(decode_meta_slab_copy_bytes(200, true) == sizeof(DecodeMetaSlab));

    std::printf("[PASS] test_m7_bucket_and_meta_slab (M=7 canonical 1st-hit capture, segment key bits, DecodeMetaSlab layout)\n");
}

int main() {
    test_head_split_env_and_dispatch();
    test_zero_copy_swa_ring_mapping();
    test_m7_bucket_and_meta_slab();
    std::printf("ALL Pass 17G host tests PASSED!\n");
    return 0;
}
