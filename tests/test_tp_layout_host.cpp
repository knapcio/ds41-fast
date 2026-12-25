#include "ds41_l2pf_windows.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_tp_weight_check.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace ds41;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

using RangeFn = tp::Range (*)(int, int);

// Ranges must tile [0, total) in rank order, on block boundaries.
static void check_tiling(RangeFn fn, int64_t total, int64_t block, int world) {
    int64_t next = 0;
    for (int r = 0; r < world; ++r) {
        const tp::Range x = fn(r, world);
        CHECK(x.begin() == next && x.size() > 0 && x.begin() % block == 0);
        next = x.end();
    }
    CHECK(next == total);
}

static void test_tiling() {
    for (int w = 1; w <= 4; ++w) {
        check_tiling(tp::group_range, kOGroups, 1, w);
        check_tiling(tp::head_range, kNumHeads, tp::kHeadsPerGroup, w);
        check_tiling(tp::wq_b_rows, 32768, 4096, w);
        check_tiling(tp::o_mid_range, 8192, 1024, w);
        check_tiling(tp::moe_inter_range, kMoeInterSize, 32, w);
        check_tiling(tp::vocab_range, kVocabSize, 32, w);
        check_tiling(tp::hidden_range, kHiddenSize, 32, w);
        check_tiling(tp::q_lora_range, kQLoraRank, 32, w);
        check_tiling(tp::kv_latent_range, kHeadDim, 32, w);
        check_tiling(tp::engram_wkv_range, tp::kEngramWkvRows, 32, w);
    }
    std::printf("[PASS] test_tiling\n");
}

static void check_sizes(RangeFn fn, std::initializer_list<int64_t> want) {
    int r = 0;
    for (int64_t w : want) CHECK(fn(r++, 3).size() == w);
}

static void test_tp3_sizes() {
    check_sizes(tp::group_range, {3, 3, 2});
    check_sizes(tp::head_range, {24, 24, 16});
    check_sizes(tp::moe_inter_range, {768, 768, 768});
    check_sizes(tp::vocab_range, {43104, 43104, 43072});
    check_sizes(tp::hidden_range, {1728, 1696, 1696});
    check_sizes(tp::q_lora_range, {448, 416, 416});
    check_sizes(tp::kv_latent_range, {192, 160, 160});
    check_sizes(tp::engram_wkv_range, {8544, 8544, 8512});
    // `rank * local_size` is wrong for the short last rank: 2 * 16 != 48.
    CHECK(tp::head_range(2, 3).begin() == 48 && tp::wq_b_rows(2, 3).begin() == 24576);
    std::printf("[PASS] test_tp3_sizes\n");
}

static void test_split_edge_cases() {
    CHECK(tp::split_blocks(100, 32, 0, 3).size() == 32);
    CHECK(tp::split_blocks(100, 32, 2, 3) == (tp::Range{64, 100})); // short tail to the last rank
    CHECK(tp::split_blocks(10, 32, 0, 3).size() == 0 && tp::split_blocks(10, 32, 2, 3).size() == 10);
    CHECK(tp::split_blocks(100, 32, 3, 3).size() == 0);
    CHECK(tp::split_blocks(100, 32, -1, 3).size() == 0);
    CHECK(tp::split_blocks(100, 0, 0, 3).size() == 0);
    CHECK(tp::split_blocks(-4, 32, 0, 3).size() == 0);
    CHECK(tp::split_blocks(100, 32, 0, 5).size() == 0);
    std::printf("[PASS] test_split_edge_cases\n");
}

static void test_owners() {
    for (int w = 1; w <= 4; ++w) {
        for (int r = 0; r < w; ++r) {
            const tp::Range v = tp::vocab_range(r, w);
            CHECK(tp::vocab_owner(v.begin(), w) == r && tp::vocab_owner(v.end() - 1, w) == r);
        }
        CHECK(tp::vocab_owner(-1, w) == -1 && tp::vocab_owner(kVocabSize, w) == -1);
    }
    int cols[3] = {};
    int per_order[3][3] = {};
    for (int h = 0; h < tp::kEngramHashCols; ++h) {
        const int o = tp::engram_owner(h, 3);
        ++cols[o];
        ++per_order[h / 8][o];
    }
    for (int r = 0; r < 3; ++r) {
        CHECK(cols[r] == 8); // 24 columns divide evenly by 3
        for (int n = 0; n < 3; ++n) CHECK(per_order[n][r] == 2 || per_order[n][r] == 3);
    }
    CHECK(tp::engram_owner(24, 3) == -1 && tp::engram_owner(-1, 3) == -1);
    std::printf("[PASS] test_owners\n");
}

static void test_sp_rows() {
    for (int64_t m : {1, 2, 3, 4, 5, 7, 640, 4117, 5461, 16383, 16384, 32768}) {
        for (int w = 1; w <= 4; ++w) {
            int64_t next = 0;
            for (int r = 0; r < w; ++r) {
                const tp::Range x = tp::sp_rows(m, r, w);
                CHECK(x.begin() == next && x.size() >= 0 && x.size() <= tp::sp_stride(m, w));
                if (w == 3 && x.end() != m) CHECK(x.end() % 2 == 0);
                next = x.end();
            }
            CHECK(next == m);
        }
        CHECK(tp::sp_stride(m, 4) == (m + 3) / 4);
    }
    CHECK(tp::sp_stride(16384, 3) == 5462);
    CHECK(tp::sp_stride(0, 3) == 0 && tp::sp_rows(0, 0, 3).size() == 0);
    CHECK(!tp::sp_capable(1) && tp::sp_capable(2) && tp::sp_capable(3) && tp::sp_capable(4));
    CHECK(tp::sp_layout_world(1) == 4 && tp::sp_layout_world(2) == 2 && tp::sp_layout_world(3) == 3);
    CHECK(tp::sp_pad_rows(16384, 3) == 16386 && tp::sp_pad_rows(16384, 4) == 16384);
    // The runtime allocates `alloc` rows for a chunk limit of `max_tokens`. No padded chunk needs more,
    // and one rank's rows fit in sp_stride(alloc).
    for (int max_tokens : {64, 1000, 4096, 8191, 8192, 16384, 32768}) {
        for (int w : {3, 4}) {
            const int alloc = static_cast<int>(tp::sp_alloc_rows(max_tokens, w));
            for (int m = std::max(1, max_tokens - 40); m <= max_tokens; ++m) {
                CHECK(tp::sp_pad_rows(m, w) <= alloc && tp::sp_stride(m, w) <= tp::sp_stride(alloc, w));
            }
            CHECK(tp::sp_pad_rows(1, w) <= alloc);
        }
    }
    // Half A starts half B on a rank-aligned row: no gather of B needs more rows than the chunk's own.
    for (int w : {3, 4}) {
        const int q = tp::sp_half_align(w);
        for (int m = 4 * q; m <= 4 * q + 24; ++m) {
            for (int a = q; a < m; a += q) CHECK(tp::sp_pad_rows(a, w) == a && a + tp::sp_pad_rows(m - a, w) == tp::sp_pad_rows(m, w));
        }
    }
    std::printf("[PASS] test_sp_rows\n");
}

// The CED tail drops the first `off` rows of a chunk, and the gathers of the rest write whole strides from row `off` on.
static void test_ced_gathers_fit() {
    const auto end = [](int64_t off, int64_t m, int w) { return off + w * tp::sp_stride(m - off, w); };
    const auto fits = [&](int m, int w) {
        const int64_t alloc = tp::sp_alloc_rows(m, w);
        CHECK(alloc % 4 == 0); // the runtime also uses it as its four-row padded size
        for (int layer = 0; layer < kNumLayers; ++layer) { // exact and coarse window of every layer
            const int exact = layer < 20 ? m : kSwaWindow + (kSwaWindow - 1) * (kNumLayers - 1 - layer);
            const int coarse = layer < 20 ? m : 512 * (5 - (layer - 20) / 4);
            for (const int win : {exact, coarse}) CHECK(end(m - std::min(win, m), m, w) <= alloc);
        }
        // The prompt may end in the next chunk, so any number of rows can be left.
        for (int off = 0; off < m; ++off) CHECK(end(off, m, w) <= alloc);
    };
    for (int w : {3, 4}) {
        for (int m = 1; m <= 2048; ++m) fits(m, w);
        for (int m : {8192, 16384}) fits(m, w);
        // Any chunk limit: the padding depends on the remaining rows modulo 12 only.
        for (int m = 1; m <= 32768; ++m) {
            CHECK(tp::sp_alloc_rows(m, w) >= m + (w == 3 ? 5 : 3));
            for (int left = 1; left <= std::min(m, 12); ++left) CHECK(end(m - left, m, w) <= tp::sp_alloc_rows(m, w));
        }
    }
    // Layer 28 at the end of a full chunk keeps 1,525 rows. The size of four ranks is one row short for three.
    for (int m : {8192, 16384}) CHECK(end(m - 1525, m, 3) == m + 5 && tp::sp_alloc_rows(m, 4) == m + 4);
    for (int m = 1; m <= 32768; ++m) CHECK(tp::sp_alloc_rows(m, 4) == ((m + 3) & ~3) + 4 && tp::sp_alloc_rows(m, 1) == tp::sp_alloc_rows(m, 4));
    std::printf("[PASS] test_ced_gathers_fit\n");
}

static void test_peers() {
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < 3; ++k) {
            CHECK(tp::peer_rank(s, k, 4) == (s ^ (k + 1)));
            CHECK(tp::peer_index(s, s ^ (k + 1), 4) == k);
        }
    }
    for (int s = 0; s < 3; ++s) {
        CHECK(tp::peer_rank(s, 0, 3) == (s + 1) % 3 && tp::peer_rank(s, 1, 3) == (s + 2) % 3);
        CHECK(tp::peer_rank(s, 2, 3) == -1 && tp::peer_index(s, s, 3) == -1 && tp::peer_index(s, 3, 3) == -1);
        for (int k = 0; k < 2; ++k) {
            const int p = tp::peer_rank(s, k, 3);
            CHECK(tp::peer_index(s, p, 3) == k);
            CHECK(tp::peer_index(p, s, 3) == 1 - k); // my "next" cable is the peer's "previous"
        }
    }
    CHECK(tp::num_peers(3) == 2 && tp::num_peers(4) == 3 && tp::num_peers(0) == 0 && tp::num_peers(5) == 0);
    std::printf("[PASS] test_peers\n");
}

static void test_canonical_sum() {
    const float a = 1.0e8f, b = -1.0e8f, c = 0.25f, d = 3.0f;
    CHECK(tp::canonical_sum(a, b, c, d, 4) == (a + b) + (c + d));
    CHECK(tp::canonical_sum(a, b, c, 99.0f, 3) == 0.25f);
    CHECK(tp::canonical_sum(a, c, b, 99.0f, 3) == 0.0f); // the rank order is observable
    CHECK(tp::canonical_sum(a, b, 99.0f, 99.0f, 2) == 0.0f && tp::canonical_sum(d, a, a, a, 1) == d);
    std::printf("[PASS] test_canonical_sum\n");
}

static double gib(uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); }

static void test_weight_bytes() {
    // Independent TP4 anchor: sim/ds41sim/hardware.py records 4.48 MB per expert per rank.
    const double e4 = static_cast<double>(tp::routed_expert_bytes(0, 4)) / 1e6;
    CHECK(e4 > 4.42 && e4 < 4.55);
    uint64_t attn = 0, head = 0;
    for (int r = 0; r < 3; ++r) {
        const auto b = tp::rank_weight_bytes(r, 3);
        attn += b.attn_sharded;
        head += b.lm_head;
        std::printf("  TP3 rank %d GiB: experts %.2f shared %.2f attn(sharded %.2f / full %.2f) head %.2f cert %.2f\n",
                    r, gib(b.experts), gib(b.shared_experts), gib(b.attn_sharded), gib(b.attn_full),
                    gib(b.lm_head), gib(b.cert_head));
    }
    const auto t3 = tp::rank_weight_bytes(0, 3), t4 = tp::rank_weight_bytes(0, 4);
    CHECK(attn == t3.attn_full && t3.attn_full == t4.attn_full);
    CHECK(head == uint64_t{kVocabSize} * kHiddenSize * 2u);
    const uint64_t n3 = t3.experts + t3.shared_experts + t3.lm_head + t3.cert_head;
    const uint64_t n4 = t4.experts + t4.shared_experts + t4.lm_head + t4.cert_head;
    const auto r2 = tp::rank_weight_bytes(2, 3);
    std::printf("  TP4 rank 0 GiB: experts %.2f shared %.2f attn full %.2f head %.2f cert %.2f\n",
                gib(t4.experts), gib(t4.shared_experts), gib(t4.attn_full), gib(t4.lm_head), gib(t4.cert_head));
    std::printf("  TP3 - TP4 = +%.2f GiB/rank; attention presharding saves %.2f (r0,r1) / %.2f (r2)\n",
                gib(n3 - n4), gib(t3.attn_full - t3.attn_sharded), gib(r2.attn_full - r2.attn_sharded));
    CHECK(gib(n3 - n4) > 21.0 && gib(n3 - n4) < 23.0);
    std::printf("[PASS] test_weight_bytes\n");
}

static void test_attn_shard() {
    // Full tensors: every rank reads [first, first + size) and the ranks cover all rows once.
    for (int w = 1; w <= 4; ++w) {
        int head = 0, group = 0, mid = 0, q = 0;
        for (int r = 0; r < w; ++r) {
            const tp::AttnShard s = tp::attn_shard(r, w);
            CHECK(s.head_first == head && s.group_first == group && s.o_mid_first == mid && s.q_first == q);
            CHECK(s.heads == s.groups * tp::kHeadsPerGroup && s.o_mid == s.groups * kOLoraRank);
            CHECK(s.q_rows == s.heads * kHeadDim && s.groups * tp::kGroupInDim == s.q_rows);
            CHECK((s.heads & 7) == 0 && (s.q_rows & 31) == 0 && (s.o_mid & 31) == 0 && (s.o_mid_first & 31) == 0);
            // No rank is wider than the scratch buffers.
            const tp::AttnShard m = tp::max_attn_shard(w);
            CHECK(s.heads <= m.heads && s.groups <= m.groups && s.o_mid <= m.o_mid && s.q_rows <= m.q_rows);
            // Replicated tensors use the global offset, presharded ones start at 0.
            CHECK(s.wq_b_off(false) == s.q_first && s.wq_b_off(true) == 0);
            CHECK(s.head_off(false) == s.head_first && s.head_off(true) == 0);
            CHECK(s.group_off(false) == s.group_first && s.group_off(true) == 0);
            CHECK(s.wo_a_off(false) == s.o_mid_first && s.wo_a_off(true) == 0);
            CHECK(s.wo_b_col_off(s.o_mid) == 0);
            if (w > 1) CHECK(s.wo_b_col_off(tp::kOMidDim) == s.o_mid_first);
            // Sliced reads stay inside the full tensors.
            CHECK(s.q_first + s.q_rows <= kNumHeads * kHeadDim && s.o_mid_first + s.o_mid <= tp::kOMidDim);
            head += s.heads; group += s.groups; mid += s.o_mid; q += s.q_rows;
        }
        CHECK(head == kNumHeads && group == kOGroups && mid == tp::kOMidDim && q == kNumHeads * kHeadDim);
    }
    // world_size 1, 2 and 4 keep the historical `rank * local_size` offsets.
    for (int w : {1, 2, 4}) {
        for (int r = 0; r < w; ++r) {
            const tp::AttnShard s = tp::attn_shard(r, w);
            CHECK(s.heads == kNumHeads / w && s.head_first == r * (kNumHeads / w));
            CHECK(s.groups == kOGroups / w && s.group_first == r * (kOGroups / w));
            CHECK(tp::vocab_range(r, w).size() == kVocabSize / w && tp::vocab_range(r, w).begin() == r * (kVocabSize / w));
        }
    }
    // The bug this replaces: rank 2 has 16 heads, and 2 * 16 is not where its heads start.
    const tp::AttnShard last = tp::attn_shard(2, 3);
    CHECK(last.heads == 16 && last.head_first == 48 && last.head_first != 2 * last.heads);
    CHECK(tp::vocab_range(2, 3).begin() == 86208 && tp::vocab_range(2, 3).begin() != 2 * tp::vocab_range(2, 3).size());
    CHECK(tp::max_attn_shard(3).heads == 24 && tp::max_attn_shard(3).o_mid == 3072 && kNumHeads / 3 == 21);
    CHECK(tp::attn_shard(3, 3).heads == 0 && tp::attn_shard(0, 5).heads == 0);
    std::printf("[PASS] test_attn_shard\n");
}

static void test_head16_windows() {
    for (int heads : {16, 24, 32, 64}) {
        const int n = tp::num_head16_windows(heads);
        CHECK(n == (heads == 24 ? 2 : 1));
        std::vector<int> hits(static_cast<size_t>(heads), 0);
        for (int i = 0; i < n; ++i) {
            const tp::HeadWindow w = tp::head16_window(heads, i);
            CHECK(w.heads == (i == 0 ? 16 : 8)); // the two kernel instances
            CHECK(w.first >= 0 && w.tiles > 0 && w.first + w.tiles * w.heads <= heads);
            for (int h = w.first; h < w.first + w.tiles * w.heads; ++h) ++hits[static_cast<size_t>(h)];
        }
        // Every head is produced exactly once, also the 24 of ranks 0 and 1 at world_size 3.
        for (int h = 0; h < heads; ++h) CHECK(hits[static_cast<size_t>(h)] == 1);
        // Launching with the default arguments must stay one launch at offset 0 for TP1/2/4.
        if (heads != 24) CHECK(tp::head16_window(heads, 0).first == 0 && tp::head16_window(heads, 0).tiles == heads / 16);
        CHECK(tp::head16_window(heads, n).tiles == 0 && tp::head16_window(heads, -1).tiles == 0);
    }
    CHECK(tp::num_head16_windows(8) == 0 && tp::num_head16_windows(0) == 0 && tp::num_head16_windows(20) == 0);
    std::printf("[PASS] test_head16_windows\n");
}

static void test_runtime_gate() {
    for (int w : {1, 2, 4}) CHECK(tp::runtime_supports_world(w) && tp::runtime_supports_world(w, true));
    CHECK(!tp::runtime_supports_world(3) && tp::runtime_supports_world(3, true));
    for (int w : {-1, 0, 5}) CHECK(!tp::runtime_supports_world(w) && !tp::runtime_supports_world(w, true));
    CHECK(tp::parse_enable_tp3("1"));
    for (const char* v : {"", "0", "2", "10", "true", "yes", " 1", "1 "}) CHECK(!tp::parse_enable_tp3(v));
    CHECK(!tp::parse_enable_tp3(nullptr));
    CHECK(std::strcmp(tp::kEnableTp3Env, "DS41_ENABLE_TP3") == 0);
    std::printf("[PASS] test_runtime_gate\n");
}

static void test_head_vocab_offset() {
    for (int w = 1; w <= 4; ++w) {
        for (int r = 0; r < w; ++r) {
            const tp::Range v = tp::vocab_range(r, w);
            CHECK(tp::head_vocab_offset(v.size(), r, w) == v.begin());
            CHECK(tp::head_vocab_offset(kVocabSize, r, w) == 0); // replicated head
            CHECK(tp::head_shard_is_complete(v.size(), v.begin(), r, w));
            CHECK(!tp::head_shard_is_complete(v.size() - 32, v.begin(), r, w));
            if (w > 1) CHECK(!tp::head_shard_is_complete(kVocabSize, 0, r, w));
        }
    }
    CHECK(tp::head_vocab_offset(43072, 2, 3) == 86208); // not 2 * 43072
    // Another rank's slice, or a TP4 slice, is refused instead of read at a wrong offset.
    CHECK(tp::head_vocab_offset(43104, 2, 3) == -1 && tp::head_vocab_offset(43072, 0, 3) == -1);
    CHECK(tp::head_vocab_offset(kVocabSize / 4, 1, 3) == -1);
    CHECK(tp::head_vocab_offset(0, 0, 3) == -1 && tp::head_vocab_offset(kVocabSize + 32, 0, 4) == -1);
    CHECK(tp::head_vocab_offset(43104, 3, 3) == -1);
    CHECK(tp::head_vocab_offset(1024, 3, 4) == 3 * 1024); // partial bring-up packs still bind
    std::printf("[PASS] test_head_vocab_offset\n");
}

static tp::Fp8Dims fp8(int64_t rows, int64_t cols) { return {rows, cols, rows / 32, cols / 32, true}; }

static void set_shared(tp::LayerShardDims& d, int64_t inter) {
    d.shared_w1 = d.shared_w3 = fp8(inter, kHiddenSize);
    d.shared_w2 = fp8(kHiddenSize, inter);
}

static tp::LayerShardDims packed_layer(int rank, int world, bool attn_presharded, bool shared_full) {
    const tp::AttnShard a = tp::attn_shard(rank, world);
    tp::LayerShardDims d{};
    d.wq_b_rows    = attn_presharded ? a.q_rows : kNumHeads * kHeadDim;
    d.wo_a_rows    = attn_presharded ? a.o_mid : tp::kOMidDim;
    d.wo_b_cols    = attn_presharded ? a.o_mid : tp::kOMidDim;
    d.sink_elems   = attn_presharded ? a.heads : kNumHeads;
    d.expert_inter = tp::moe_inter_range(rank, world).size();
    set_shared(d, shared_full ? kMoeInterSize : d.expert_inter);
    return d;
}

template <class Edit>
static bool rejected(tp::LayerShardDims d, int rank, int world, Edit&& edit) {
    edit(d);
    return tp::check_layer_shards(d, rank, world) != nullptr;
}

static void test_layer_shards() {
    using D = tp::LayerShardDims;
    for (int r = 0; r < 3; ++r) {
        for (bool presharded : {false, true}) {
            for (bool shared_full : {false, true}) {
                const D ok = packed_layer(r, 3, presharded, shared_full);
                CHECK(tp::check_layer_shards(ok, r, 3) == nullptr);
                CHECK(rejected(ok, r, 3, [](D& d) { d.wq_b_rows -= 512; }));
                CHECK(rejected(ok, r, 3, [](D& d) { d.wo_a_rows -= 1024; }));
                CHECK(rejected(ok, r, 3, [](D& d) { d.wo_b_cols -= 1024; }));
                CHECK(rejected(ok, r, 3, [](D& d) { d.sink_elems -= 1; }));
                CHECK(rejected(ok, r, 3, [](D& d) { d.expert_inter = 576; })); // TP4 pack
            }
        }
    }
    // Rank 0's 24 presharded heads must not be accepted by rank 2, and the reverse.
    CHECK(tp::check_layer_shards(packed_layer(0, 3, true, false), 2, 3) != nullptr);
    CHECK(tp::check_layer_shards(packed_layer(2, 3, true, false), 0, 3) != nullptr);
    CHECK(tp::check_layer_shards(packed_layer(0, 3, true, false), 3, 3) != nullptr);
    // world_size 2 validates its 1152-wide expert and 32-head shards; 1 and 4 keep their previous rules.
    for (int r = 0; r < 2; ++r) {
        for (bool presharded : {false, true}) {
            for (bool shared_full : {false, true}) {
                CHECK(tp::check_layer_shards(packed_layer(r, 2, presharded, shared_full), r, 2) == nullptr);
            }
        }
    }
    CHECK(tp::check_layer_shards(D{}, 0, 2) != nullptr);
    for (int w : {1, 4}) CHECK(tp::check_layer_shards(D{}, 0, w) == nullptr);
    std::printf("[PASS] test_layer_shards\n");
}

// The sink is indexed with the head offset of wq_b, so both must be full or both must be sharded.
static void test_sink_layout() {
    CHECK(tp::attn_shard(2, 3).head_off(false) == 48 && tp::attn_shard(2, 3).head_off(true) == 0);
    for (int r = 0; r < 3; ++r) {
        const int heads = tp::attn_shard(r, 3).heads;
        const auto sink = [](int n) { return [n](tp::LayerShardDims& d) { d.sink_elems = n; }; };
        const auto sharded = packed_layer(r, 3, true, false), full = packed_layer(r, 3, false, false);
        CHECK(!rejected(sharded, r, 3, sink(heads)) && !rejected(full, r, 3, sink(kNumHeads)));
        CHECK(rejected(sharded, r, 3, sink(kNumHeads))); // offset 0 into a full sink: heads 0..15 on rank 2
        CHECK(rejected(full, r, 3, sink(heads)));        // offset 48 into 16 elements
        CHECK(rejected(sharded, r, 3, sink(heads + 1)) && rejected(sharded, r, 3, sink(0)));
    }
    std::printf("[PASS] test_sink_layout\n");
}

static void test_shared_experts() {
    using D = tp::LayerShardDims;
    for (int r = 0; r < 3; ++r) {
        for (int64_t inter : {int64_t{768}, int64_t{kMoeInterSize}}) {
            const D ok = packed_layer(r, 3, false, inter == kMoeInterSize);
            CHECK(ok.shared_w1.rows == inter && tp::check_layer_shards(ok, r, 3) == nullptr);
            const int64_t other = inter == 768 ? kMoeInterSize : 768;
            // One matrix of the other layout, or a width that no rank owns.
            CHECK(rejected(ok, r, 3, [&](D& d) { d.shared_w1 = fp8(other, kHiddenSize); }));
            CHECK(rejected(ok, r, 3, [&](D& d) { d.shared_w3 = fp8(other, kHiddenSize); }));
            CHECK(rejected(ok, r, 3, [&](D& d) { d.shared_w2 = fp8(kHiddenSize, other); }));
            for (int64_t bad : {0, 576, 1152, 736, 800}) CHECK(rejected(ok, r, 3, [&](D& d) { set_shared(d, bad); }));
            for (tp::Fp8Dims D::*m : {&D::shared_w1, &D::shared_w3, &D::shared_w2}) {
                CHECK(rejected(ok, r, 3, [&](D& d) { d.*m = tp::Fp8Dims{}; }));
                CHECK(rejected(ok, r, 3, [&](D& d) { std::swap((d.*m).rows, (d.*m).cols); }));
                CHECK(rejected(ok, r, 3, [&](D& d) { (d.*m).scale_rows += 1; }));
                CHECK(rejected(ok, r, 3, [&](D& d) { (d.*m).scale_cols -= 1; }));
                CHECK(rejected(ok, r, 3, [&](D& d) { (d.*m).scale_rows = (d.*m).rows; })); // one scale per row, as in MXFP4
                CHECK(rejected(ok, r, 3, [&](D& d) { (d.*m).bytes_ok = false; }));
            }
        }
    }
    // Layers of one model must agree with each other.
    CHECK(tp::check_same_shared_layout(768, 768, 3) == nullptr && tp::check_same_shared_layout(2304, 2304, 3) == nullptr);
    CHECK(tp::check_same_shared_layout(768, 2304, 3) != nullptr && tp::check_same_shared_layout(2304, 768, 3) != nullptr);
    CHECK(tp::check_same_shared_layout(1152, 1152, 2) == nullptr && tp::check_same_shared_layout(2304, 2304, 2) == nullptr);
    CHECK(tp::check_same_shared_layout(1152, 2304, 2) != nullptr && tp::check_same_shared_layout(576, 2304, 2) != nullptr);
    for (int w : {1, 4}) CHECK(tp::check_same_shared_layout(576, 2304, w) == nullptr);
    std::printf("[PASS] test_shared_experts\n");
}

// Sum over ranks of the shared-expert parts that run. It must be the full width, whatever the main model does.
static void test_dspark_shared_layout() {
    for (int w = 2; w <= 4; ++w) {
        for (bool dspark_full : {false, true}) {
            int64_t covered = 0;
            for (int r = 0; r < w; ++r) {
                const int64_t rows = dspark_full ? int64_t{kMoeInterSize} : tp::moe_inter_range(r, w).size();
                CHECK(tp::shared_is_replicated(rows, w) == dspark_full);
                if (!tp::shared_is_replicated(rows, w) || r == 0) covered += rows;
            }
            CHECK(covered == kMoeInterSize);
        }
    }
    CHECK(!tp::shared_is_replicated(kMoeInterSize, 1));
    // A DSpark layer goes through the same check as a main layer: a TP4 slice is refused.
    CHECK(rejected(packed_layer(0, 3, false, false), 0, 3, [](tp::LayerShardDims& d) { set_shared(d, 576); }));
    std::printf("[PASS] test_dspark_shared_layout\n");
}

// world_size 4 must not take the 768-wide kernels, routing and scratch sizes of world_size 3.
static void test_tp4_expert_width() {
    for (int r = 0; r < 4; ++r) {
        CHECK(tp::check_layer_shards(packed_layer(r, 4, false, false), r, 4) == nullptr);
        CHECK(rejected(packed_layer(r, 4, false, false), r, 4, [](tp::LayerShardDims& d) { d.expert_inter = 768; }));
        CHECK(!rejected(packed_layer(r, 4, false, false), r, 4, [](tp::LayerShardDims& d) { d.expert_inter = 512; }));
    }
    std::printf("[PASS] test_tp4_expert_width\n");
}

// Columns of wo_b that Z2B encodes: this rank's own, not the widest rank's.
static void test_wo_b_slice() {
    for (int w = 1; w <= 4; ++w) {
        for (int r = 0; r < w; ++r) {
            const tp::AttnShard a = tp::attn_shard(r, w);
            CHECK(a.has_wo_b(tp::kOMidDim) && a.wo_b_col_off(tp::kOMidDim) == a.o_mid_first);
            CHECK(a.has_wo_b(a.o_mid) && a.wo_b_col_off(a.o_mid) == 0);
            if (w > 1) CHECK(!a.has_wo_b(a.o_mid - 1024));
        }
    }
    const tp::AttnShard a = tp::attn_shard(2, 3);
    CHECK(a.o_mid == 2048 && a.wo_b_col_off(8192) == 6144 && a.has_wo_b(8192));
    CHECK(6144 + tp::max_attn_shard(3).o_mid > 8192); // the old width, which left rank 2 without Z2B
    CHECK(!a.has_wo_b(3072) && !tp::AttnShard{}.has_wo_b(0));
    std::printf("[PASS] test_wo_b_slice\n");
}

static void test_cert_header() {
    for (int r = 0; r < 3; ++r) {
        const tp::Range v = tp::vocab_range(r, 3);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), r, 3, r, 3) == nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), (r + 1) % 3, 3, r, 3) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin(), r, 4, r, 3) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size(), v.begin() + 32, r, 3, r, 3) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize, v.size() - 32, v.begin(), r, 3, r, 3) != nullptr);
        CHECK(tp::check_cert_header(kVocabSize - 32, v.size(), v.begin(), r, 3, r, 3) != nullptr);
    }
    // The offset the old `rank * rows` formula would have given rank 2.
    CHECK(tp::check_cert_header(kVocabSize, 43072, 2 * 43072, 2, 3, 2, 3) != nullptr);
    CHECK(tp::check_cert_header(0, 0, 0, 9, 9, 0, 4) == nullptr);
    std::printf("[PASS] test_cert_header\n");
}

// The L2 prefetch of wq_b must warm the rows that the rank reads.
static void test_wq_b_prefetch_span() {
    constexpr int rows = kNumHeads * kHeadDim, cols = kQLoraRank;
    static uint8_t base[1]; // only its address is used
    const auto first_row = [&](const l2pf_windows::Span& s) {
        return (reinterpret_cast<uintptr_t>(s.ptr) - reinterpret_cast<uintptr_t>(base)) / static_cast<uintptr_t>(cols);
    };
    for (int w = 1; w <= 4; ++w) {
        for (int r = 0; r < w; ++r) {
            const tp::AttnShard a = tp::attn_shard(r, w);
            const auto full = l2pf_windows::wq_b_shard_span(base, rows, cols, r, w, false, SIZE_MAX);
            CHECK(full.valid() && first_row(full) == static_cast<uintptr_t>(a.head_first) * kHeadDim);
            CHECK(full.bytes == static_cast<size_t>(a.q_rows) * cols);
            // A pack with only the rank's rows starts at row 0.
            const auto own = l2pf_windows::wq_b_shard_span(base, a.q_rows, cols, r, w, true, SIZE_MAX);
            CHECK(own.valid() && first_row(own) == 0 && own.bytes == full.bytes);
        }
    }
    // Rank 2 of 3 starts at head 48, not at 2 * 16 = 32. Four ranks keep rank * 8192.
    CHECK(first_row(l2pf_windows::wq_b_shard_span(base, rows, cols, 2, 3, false)) == 48u * kHeadDim);
    for (int r = 0; r < 4; ++r) {
        CHECK(first_row(l2pf_windows::wq_b_shard_span(base, rows, cols, r, 4, false)) == static_cast<uintptr_t>(r) * 8192u);
    }
    CHECK(!l2pf_windows::wq_b_shard_span(nullptr, rows, cols, 2, 3, false).valid());
    CHECK(!l2pf_windows::wq_b_shard_span(base, rows / 2, cols, 2, 3, false).valid()); // rows missing
    std::printf("[PASS] test_wq_b_prefetch_span\n");
}

static std::vector<std::string> split_names(const std::string& list) {
    std::vector<std::string> out;
    for (size_t at = 0; at < list.size();) {
        const size_t end = std::min(list.find(", ", at), list.size());
        out.push_back(list.substr(at, end - at));
        at = end + 2;
    }
    return out;
}

// The boot log lists exactly the fields that are off, whatever the policy is.
static void check_log_matches(const tp::TpFeaturePolicy& p) {
    const auto names = split_names(tp::features_off(p));
    CHECK(static_cast<int>(names.size()) == tp::num_features_off(p));
    const std::set<std::string> listed(names.begin(), names.end());
    CHECK(listed.size() == names.size());
#define CHECK_FIELD(field, runs, name) CHECK((listed.count(name) == 1) == !p.field);
    DS41_TP_FEATURES(CHECK_FIELD)
#undef CHECK_FIELD
}

static void test_feature_policy() {
    using P = tp::TpFeaturePolicy;
    const P four = tp::tp_feature_policy(4), three = tp::tp_feature_policy(3);
    CHECK(tp::num_features_off(four) == 0 && tp::features_off(four).empty() && four.sharded_reads());
    for (int w = 0; w <= 5; ++w) check_log_matches(tp::tp_feature_policy(w));

    // Turning a field on removes its name from the log and nothing else.
    const int off3 = tp::num_features_off(three);
#define FLIP_FIELD(field, runs, name) \
    if (!three.field) {                \
        P p     = three;               \
        p.field = true;                \
        CHECK(tp::num_features_off(p) == off3 - 1); \
        check_log_matches(p);          \
    }
    DS41_TP_FEATURES(FLIP_FIELD)
#undef FLIP_FIELD

    // What three ranks run. A row that goes back to four ranks makes them slower and breaks nothing else.
    CHECK(three.sp_prefill && three.split_prefill && three.sparse_engram && three.w1w3_pipe);
    CHECK(three.gpu_ring && three.direct_mr && three.fused_mhc_epilogue && three.mhc_behind_ar && three.gpu_merge);
    CHECK(three.sharded_qkv && three.sharded_engram && three.sharded_main_proj && three.sharded_indexer && three.sharded_mhc);
    CHECK(three.lpt_moe && three.dspark_fast_moe && three.lmhead_g16 && three.sampled_tree && three.rdma_ctrl);
    // What has code for four ranks only. Switching one of these on needs that code first.
    CHECK(!three.wormhole && !three.c1_t1 && !three.shortlist_1ag && !three.compact_engram && !three.cyclic4_tail);
    CHECK(!three.even_sp_a2a && !three.prefill_indexer && !three.cqsp64_gather && !three.joint_w2);
    CHECK(!three.vision_tp && !three.gumbel_1ag);
    CHECK(three.l20_ckpt); // opt-in on both: its shards and gathers follow tp::sp_rows
    CHECK(three.vision_roce_bcast); // opt-in on both: DS41_TP3_VISION_ROCE, one hop to both workers
    CHECK(off3 == 11);

    // Width rules follow the loaded pack, not only the world size.
    CHECK(tp::tp_feature_policy({4, 512}).lpt_moe && !tp::tp_feature_policy({4, 512}).w1w3_pipe);
    CHECK(tp::tp_feature_policy({4, 576}).w1w3_pipe && tp::tp_feature_policy({4, 576}).dspark_fast_moe);
    CHECK(tp::tp_feature_policy({3, 768}).split_prefill && !tp::tp_feature_policy({3, 512}).split_prefill);
    for (const int width : {0, 768}) {
        const P p = tp::tp_feature_policy({3, width});
        CHECK(p.lpt_moe == moe_w2::lpt_width(768) && p.dspark_fast_moe == moe_w2::dspark_width(768) &&
              p.w1w3_pipe == prefill_moe::has_tile_kernels(768));
    }
    // wo_b writes into the send slot up to two row tiles with three ranks, and as before with any other count.
    for (int w = 0; w <= 5; ++w) CHECK(tp::wo_b_direct_mr_max_rows(w) == ((w == 3 || w == 2) ? 64 : 32));

    // One rank never had the multi-rank features, and still starts when one is requested.
    {
        const P one = tp::tp_feature_policy(1);
        CHECK(!one.sp_prefill && !one.gpu_ring && !one.direct_mr && !one.gpu_merge && !one.sharded_reads() && !one.vision_tp);
        CHECK(!one.lpt_moe && one.dspark_fast_moe && !one.w1w3_pipe); // the drafter has kernels of width 2304
        CHECK(!tp::request_rejected(true, &P::vision_tp, 1) && !tp::request_rejected(true, &P::lmhead_g16, 1));
    }
    {
        const P two = tp::tp_feature_policy(2);
        CHECK(two.sp_prefill && two.gpu_ring && two.direct_mr && two.gpu_merge && two.sharded_reads() && !two.vision_tp);
        CHECK(two.even_sp_a2a && two.c1_t1 && two.gumbel_1ag && two.vision_roce_bcast && !two.cqsp64_gather && !two.wormhole);
        CHECK(two.split_prefill == prefill_moe::has_tile_kernels(1152) &&
              two.w1w3_pipe == prefill_moe::has_tile_kernels(1152) &&
              two.lpt_moe == moe_w2::lpt_width(1152) &&
              two.dspark_fast_moe == moe_w2::dspark_width(1152));
        CHECK(!tp::request_rejected(false, &P::vision_tp, 2) && !tp::request_rejected(true, &P::lmhead_g16, 2));
    }
    CHECK(tp::request_rejected(true, &P::vision_tp, 3) == !three.vision_tp && !tp::request_rejected(false, &P::vision_tp, 3));
    CHECK(!tp::request_rejected(true, &P::vision_tp, 4));
    std::printf("[PASS] test_feature_policy (three ranks: %d of %d off)\n", off3, tp::num_features_off(P{}));
}

int main() {
    test_tiling();
    test_tp3_sizes();
    test_split_edge_cases();
    test_owners();
    test_sp_rows();
    test_ced_gathers_fit();
    test_peers();
    test_canonical_sum();
    test_weight_bytes();
    test_attn_shard();
    test_head16_windows();
    test_runtime_gate();
    test_head_vocab_offset();
    test_layer_shards();
    test_sink_layout();
    test_shared_experts();
    test_dspark_shared_layout();
    test_tp4_expert_width();
    test_wo_b_slice();
    test_cert_header();
    test_wq_b_prefetch_span();
    test_feature_policy();
    std::printf("[ALL PASS] test_tp_layout_host\n");
    return 0;
}
