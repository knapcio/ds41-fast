#include "ds41_tp_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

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
    std::printf("[PASS] test_sp_rows\n");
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

static void test_runtime_gate() {
    CHECK(tp::runtime_supports_world(1) && tp::runtime_supports_world(2) && tp::runtime_supports_world(4));
    CHECK(!tp::runtime_supports_world(3) && !tp::runtime_supports_world(0) && !tp::runtime_supports_world(5));
    std::printf("[PASS] test_runtime_gate\n");
}

int main() {
    test_tiling();
    test_tp3_sizes();
    test_split_edge_cases();
    test_owners();
    test_sp_rows();
    test_peers();
    test_canonical_sum();
    test_weight_bytes();
    test_runtime_gate();
    std::printf("[ALL PASS] test_tp_layout_host\n");
    return 0;
}
