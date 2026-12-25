// Geometry of the p13c routed W2 kernel at widths 512, 576 and 768, and the scratch rules built on it.
#include "ds41_moe_w2_geom.hpp"
#include "ds41_tp_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ds41;
namespace w2 = ds41::moe_w2;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

template <int K>
static void check_burst() {
    using G = w2::Geom<K>;
    // 128 threads x kBurstIters loads touch every uint4 of a 32-row tile once, at the right place.
    std::vector<int> hits(static_cast<size_t>(32 * G::kBStride), 0);
    int loads = 0;
    for (int it = 0; it < G::kBurstIters; ++it) {
        for (int tid = 0; tid < 128; ++tid) {
            const int u = it * 128 + tid;
            if (!(K == 512 || it < 4 || u < G::kBurstU4)) continue; // same condition as the kernel
            const int r = G::burst_row(u);
            const int kb = u - r * G::kBlks;
            CHECK(u < G::kBurstU4 && r == u / G::kBlks && r < 32 && kb >= 0 && kb < G::kBlks);
            ++hits[static_cast<size_t>(r * G::kBStride + kb)];
            ++loads;
        }
    }
    CHECK(loads == G::kBurstU4 && loads * 16 == 32 * K / 2); // FP4: two weights per byte
    for (int r = 0; r < 32; ++r)
        for (int kb = 0; kb < G::kBlks; ++kb) CHECK(hits[static_cast<size_t>(r * G::kBStride + kb)] == 1);

    // Activation columns stay inside the padded row after the bank swizzle, without collisions.
    for (int row = 0; row < 8; ++row) {
        std::vector<int> col(static_cast<size_t>(G::kAStride), 0);
        for (int c = 0; c < K / 16; ++c) {
            const int s = c ^ row;
            CHECK(s >= 0 && s < G::kAStride);
            CHECK(++col[static_cast<size_t>(s)] == 1);
        }
    }
    CHECK((G::kAStride & 7) == 0 && (G::kBStride & 1) == 1);
    CHECK(G::kSfWords * 4 >= G::kBlks);
}

template <int K>
static void check_residency() {
    using G = w2::Geom<K>;
    CHECK(G::kCtasHalfM * G::smem_bytes(8) <= w2::kSmemPerSm);
    CHECK(G::kCtasSub1 * G::smem_bytes(16) <= w2::kSmemPerSm);
    CHECK(G::kCtasSub2 * G::smem_bytes(32) <= w2::kSmemPerSm);
}

static void test_geometry() {
    check_burst<512>();
    check_burst<576>();
    check_burst<768>();
    std::printf("[PASS] test_geometry\n");
}

static void test_residency() {
    check_residency<512>();
    check_residency<576>();
    check_residency<768>();
    // One more CTA per SM would not be resident at 768, so the TP4 grids must not be reused.
    CHECK(4 * w2::Geom<768>::smem_bytes(16) > w2::kSmemPerSm);
    CHECK(3 * w2::Geom<768>::smem_bytes(32) > w2::kSmemPerSm);
    // TP4 grids and shared memory are unchanged.
    CHECK(w2::Geom<576>::kCtasHalfM == 4 && w2::Geom<576>::kCtasSub1 == 4 && w2::Geom<576>::kCtasSub2 == 3);
    CHECK(w2::Geom<576>::kAStride == 40 && w2::Geom<576>::kBStride == 19 && w2::Geom<576>::kSfWords == 5);
    CHECK(w2::Geom<576>::smem_bytes(8) == 16332 && w2::Geom<576>::smem_bytes(16) == 21652 && w2::Geom<576>::smem_bytes(32) == 32292);
    CHECK(w2::Geom<768>::smem_bytes(8) == 20716 && w2::Geom<768>::smem_bytes(16) == 27092 && w2::Geom<768>::smem_bytes(32) == 39844);
    std::printf("[PASS] test_residency\n");
}

static void test_widths() {
    CHECK(w2::kTp3InterPerRank == 768 && kMoeInterPerRank == 576);
    for (int r = 0; r < 3; ++r) CHECK(tp::moe_inter_range(r, 3).size() == w2::kTp3InterPerRank);
    for (int k : {512, 576, 768, 1152}) CHECK(w2::p13c_width(k));
    for (int k : {0, 21, 2304}) CHECK(!w2::p13c_width(k));
    for (int k : {0, 21, 384, 512, 576, 768, 1152, 2304}) {
        const bool tp2 = k == 1152, tp3 = k == 768, tp4 = k == 576;
        CHECK(w2::lpt_width(k) == (tp2 || tp3 || tp4 || k == 512));
        CHECK(w2::c1_width(k) == (tp3 || tp4));
        CHECK(w2::dspark_width(k) == (k == 2304 || tp2 || tp3 || tp4 || k == 512)); // one node: the drafter only
        CHECK(w2::wormhole_width(k) == (tp4 || k == 512)); // two and four waves need four ranks
        CHECK(w2::one_wave_only(k) == (tp2 || tp3));
        CHECK(w2::has_w2_kernel(w2::W2Path::Lpt, k) == w2::lpt_width(k));
        CHECK(w2::has_w2_kernel(w2::W2Path::Wormhole, k) == w2::wormhole_width(k));
    }
    // The tiled prefill kernels: instances for 576, 768, and 1152, and 576 for every other width.
    for (int k : {0, 192, 512, 576, 672, 768, 1152, 2304}) {
        CHECK(prefill_moe::has_tile_kernels(k) == (k == 576 || k == 768 || k == 1152));
        const int expected_w = (k == 1152) ? 1152 : ((k == 768) ? 768 : 576);
        CHECK(prefill_moe::with_tile_width(k, [](auto w) { return int(w()); }) == expected_w);
        if (prefill_moe::has_tile_kernels(k)) CHECK(prefill_moe::tile_world(k) * k == kMoeInterSize);
    }
    std::printf("[PASS] test_widths\n");
}

// Width 768 runs LPT mode 0 or 1, whatever is asked, and never writes pair rows it does not have.
static void test_lpt_mode_768() {
    for (int M = 1; M <= 1024; ++M) {
        for (int mode = 0; mode <= 5; ++mode) {
            const bool ticket = mode == 1 || mode == 3 || mode == 4;
            CHECK(w2::lpt_mode_768(M, mode, true) == (ticket || M > kMaxVerifyRows ? 1 : 0));
            CHECK(w2::lpt_mode_768(M, mode, false) == (M <= 64 ? 0 : 1)); // what 576 would run does not matter
            for (bool forced : {false, true}) {
                if (w2::lpt_mode_768(M, mode, forced) == 0)
                    CHECK(size_t(M) * kTopK <= w2::pair_out_rows(768, 16388, 8, kHiddenSize));
            }
        }
    }
    std::printf("[PASS] test_lpt_mode_768\n");
}

static void test_scratch_rules() {
    const size_t H = kHiddenSize;
    for (size_t max_m : {size_t(68), size_t(4100), size_t(16388)}) {
        const size_t cap = 2560, slots = 16;
        // One ticket per token row and 64 columns, for every row p13c can see.
        CHECK(w2::ticket_words(768, max_m, cap, H) == max_m * 80u);
        const size_t p13c_rows = max_m < cap ? max_m : cap;
        const size_t legacy = std::max(max_m * 20u, p13c_rows * 80u);
        for (int k : {512, 576, 1152, 2304}) CHECK(w2::ticket_words(k, max_m, cap, H) == legacy);

        const size_t full = max_m * kTopK;
        const size_t capped = std::max<size_t>(std::min<size_t>(max_m, kMaxVerifyRows) * kTopK, slots * kv_layout::kMaxSpecK * 4u);
        CHECK(w2::pair_out_rows(576, max_m, slots, H) == capped);
        CHECK(w2::pair_out_rows(768, max_m, slots, H) == capped);
        CHECK(w2::pair_out_rows(1152, max_m, slots, H) == capped);
        CHECK(w2::pair_out_rows(2304, max_m, slots, H) == capped);
        CHECK(w2::pair_out_rows(2304, max_m, slots, H, /*fit_2304=*/false) == full);
        CHECK(w2::pair_out_rows(576, max_m, slots, H, false) == capped && w2::pair_out_rows(1152, max_m, slots, H, false) == capped);
        CHECK(w2::pair_out_rows(768, max_m, slots, 5000) == full);
        // DSpark still writes pair rows at 768: slots x drafts x top-3.
        CHECK(slots * kv_layout::kMaxSpecK * kDsparkTopK <= capped);
    }
    const double saved = double(w2::pair_out_rows(2304, 16388, 16, H, false) - w2::pair_out_rows(768, 16388, 16, H)) * H * 4 / (1 << 30);
    std::printf("  pair rows at 16K batch: cap saves %.2f GiB without the scratch arena\n", saved);
    std::printf("[PASS] test_scratch_rules\n");
}

// The largest verify pass must fit the pair rows for every slot count, at world_size 3 and 4.
static void test_pair_rows_fit_verify() {
    for (size_t slots : {size_t(8), size_t(16), size_t(35), size_t(36), size_t(64)}) {
        for (int width : {int(kMoeInterPerRank), w2::kTp3InterPerRank, w2::kTp1InterPerRank}) {
            const size_t spec = slots * kv_layout::kMaxSpecK * 4u;
            for (size_t max_m : {size_t(kMaxVerifyRows), size_t(4100), size_t(16388)}) {
                const size_t rows = w2::pair_out_rows(width, max_m, slots, kHiddenSize);
                CHECK(rows >= size_t(kMaxVerifyRows) * kTopK && rows >= spec);
                CHECK(rows == std::max(size_t(kMaxVerifyRows) * kTopK, spec)); // and no more than that
            }
        }
    }
    CHECK(kMaxVerifyRows == 192);
    // From 37 slots the draft rows are the larger term, so a cap of 128 verify rows would only show below.
    CHECK(size_t(36) * kv_layout::kMaxSpecK * 4u == size_t(192) * kTopK);
    CHECK(w2::pair_out_rows(768, 16388, 16, kHiddenSize) > size_t(128) * kTopK);
    std::printf("[PASS] test_pair_rows_fit_verify\n");
}

int main() {
    test_geometry();
    test_residency();
    test_widths();
    test_lpt_mode_768();
    test_scratch_rules();
    test_pair_rows_fit_verify();
    std::printf("[ALL PASS] test_moe_w2_geom_host\n");
    return 0;
}
