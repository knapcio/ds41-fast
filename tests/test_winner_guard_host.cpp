// tests/test_winner_guard_host.cpp
//
// Host regression suite for distributed argmax winner integrity guards:
//   1. Valid winner selection and ascending token_id tie-breaking (W = 2, 3, 4).
//   2. Legitimate empty-shard sentinels (-1e300 / -inf with token_id = -1 / 0 / shard_off)
//      lose cleanly to valid remote winners and stay <= -1e299 when all shards are empty.
//   3. Raw NaN scores (qNaN, -qNaN, sNaN) on any rank fail closed to {+inf, 0} across
//      sanitize_argmax_cand, merge_argmax_cand, p36a::prompt_winner, ring3_host_argmax,
//      dspark_reduce4_argmax_host, and 2-hop hypercube merges (0 rank divergence).
//   4. Out-of-vocabulary and out-of-shard finite token_ids fail closed to {+inf, 0} at exact
//      shard boundaries for W = 2, 3, 4 (including hop-0 and hop-1 wire corruption checks).
//   5. Already-faulted scores (+inf with pad witness, 1e300) and non-vocab scalar callers
//      (token_id = 0 without shard enforcement) are preserved without regression.
#include "ds41_config.h"
#include "ds41_decode_graph.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define REQUIRE(...)                                                                          \
    do {                                                                                      \
        if (!(__VA_ARGS__)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__);      \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace ds41;
using ds41::numeric_guard::fault_score;
using ds41::numeric_guard::is_empty_shard_score;
using ds41::numeric_guard::merge_argmax_cand;
using ds41::numeric_guard::sanitize_argmax_cand;
using ds41::numeric_guard::score_faulted;
using ds41::numeric_guard::token_id_in_range;

struct Cand {
    double  score = -1e300;
    int32_t token_id = -1;
    int32_t pad = 0;
};
static_assert(sizeof(Cand) == 16);

struct FakeLink {
    std::vector<uint8_t> tx;
    std::vector<uint8_t> rx;
    explicit FakeLink(size_t cap = 4096) : tx(cap, 0), rx(cap, 0) {}
    void* direct_wire_send_ptr() noexcept { return tx.data(); }
    const void* direct_wire_recv_ptr() const noexcept { return rx.data(); }
    size_t direct_wire_capacity_bytes() const noexcept { return tx.size(); }
};

bool is_pos_inf(double x) noexcept {
    return std::isinf(x) && x > 0.0;
}

// Reference 2-hop hypercube reduction matching ClusterMesh::hypercube_allreduce_argmax,
// with optional per-hop wire corruption injection for adversarial testing.
std::array<Cand, 4> run_hypercube_4(
    const std::array<Cand, 4>& input,
    bool enforce_shards,
    int corrupt_hop = -1,
    int corrupt_dst_rank = -1,
    Cand corrupt_pkt = {}
) {
    std::array<Cand, 4> cur = input;
    for (int r = 0; r < 4; ++r) {
        const tp::Range rng = enforce_shards ? tp::vocab_range(r, 4) : tp::Range{0, 0};
        cur[r] = sanitize_argmax_cand(cur[r], static_cast<int32_t>(rng.begin()), static_cast<int32_t>(rng.end()));
    }
    for (int hop = 0; hop < 2; ++hop) {
        const std::array<Cand, 4> sent = cur;
        for (int r = 0; r < 4; ++r) {
            const int peer = r ^ (1 << hop);
            Cand rem = sent[peer];
            if (hop == corrupt_hop && r == corrupt_dst_rank) {
                rem = corrupt_pkt;
            }
            tp::Range peer_rng{0, 0};
            if (enforce_shards) {
                if (hop == 0) {
                    peer_rng = tp::vocab_range(peer, 4);
                } else {
                    const int r_lo = std::min(peer, peer ^ 1);
                    const int r_hi = std::max(peer, peer ^ 1);
                    peer_rng = tp::Range{tp::vocab_range(r_lo, 4).begin(), tp::vocab_range(r_hi, 4).end()};
                }
            }
            rem = sanitize_argmax_cand(rem, static_cast<int32_t>(peer_rng.begin()), static_cast<int32_t>(peer_rng.end()));
            cur[r] = merge_argmax_cand(cur[r], rem);
        }
    }
    return cur;
}

void test_valid_ties_and_empty_sentinels() {
    // Valid tie-breaking across all world sizes: higher score wins, equal scores break to lowest token_id.
    for (const int W : {2, 3, 4}) {
        std::array<Cand, 4> cands{};
        for (int r = 0; r < W; ++r) {
            const tp::Range rng = tp::vocab_range(r, W);
            cands[r] = {3.5, static_cast<int32_t>(rng.begin() + 7), 0};
        }
        // Equal scores -> rank 0's lowest token_id wins everywhere.
        for (int self = 0; self < W; ++self) {
            const Cand w = p36a::prompt_winner(cands.data(), self, W, kVocabSize);
            REQUIRE(!score_faulted(w.score));
            REQUIRE(w.score == 3.5);
            REQUIRE(w.token_id == 7);
        }
        // Highest score on last rank -> last rank wins.
        const tp::Range last_rng = tp::vocab_range(W - 1, W);
        cands[W - 1] = {4.25, static_cast<int32_t>(last_rng.end() - 1), 0};
        for (int self = 0; self < W; ++self) {
            const Cand w = p36a::prompt_winner(cands.data(), self, W, kVocabSize);
            REQUIRE(!score_faulted(w.score));
            REQUIRE(w.score == 4.25);
            REQUIRE(w.token_id == static_cast<int32_t>(last_rng.end() - 1));
        }
    }

    // Legitimate empty-shard sentinels (-1e300 and -inf with token_id = -1 / 0 / shard_off).
    const double ninf = -std::numeric_limits<double>::infinity();
    for (double empty_s : {-1e300, ninf}) {
        REQUIRE(is_empty_shard_score(empty_s));
        for (int32_t sentinel_id : {-1, 0, 999999}) {
            const Cand g[4] = {
                {empty_s, sentinel_id, 0},
                {empty_s, sentinel_id, 0},
                {-12.5, static_cast<int32_t>(tp::vocab_range(2, 4).begin() + 13), 0},
                {empty_s, sentinel_id, 0},
            };
            for (int self = 0; self < 4; ++self) {
                const Cand w = p36a::prompt_winner(g, self, 4, kVocabSize);
                REQUIRE(!score_faulted(w.score));
                REQUIRE(w.score == -12.5);
                REQUIRE(w.token_id == static_cast<int32_t>(tp::vocab_range(2, 4).begin() + 13));
            }
        }
    }

    // All-empty grammar shards stay finite -1e300 (so rank 0 classifies kGrammar, not kNonFinite).
    {
        const Cand all_empty[4] = {
            {-1e300, -1, 0}, {-1e300, -1, 0}, {-1e300, -1, 0}, {-1e300, -1, 0}
        };
        for (int self = 0; self < 4; ++self) {
            const Cand w = p36a::prompt_winner(all_empty, self, 4, kVocabSize);
            REQUIRE(score_faulted(w.score));
            REQUIRE(std::isfinite(w.score) && w.score <= -1e299);
            REQUIRE(w.token_id == -1);
        }
    }

    // Already-faulted candidate preserves fault-witness pad flag and beats all finite/empty ranks.
    {
        const Cand g[4] = {
            {5.0, 10, 0},
            {fault_score(), static_cast<int32_t>(tp::vocab_range(1, 4).begin() + 1), 1},
            {-1e300, -1, 0},
            {9.0, static_cast<int32_t>(tp::vocab_range(3, 4).begin() + 2), 0},
        };
        for (int self = 0; self < 4; ++self) {
            const Cand w = p36a::prompt_winner(g, self, 4, kVocabSize);
            REQUIRE(is_pos_inf(w.score));
            REQUIRE(w.pad == 1);
        }
    }
}

void test_raw_nan_fails_closed() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double nnan = -std::numeric_limits<double>::quiet_NaN();
    const double snan = std::numeric_limits<double>::signaling_NaN();

    for (double bad_nan : {qnan, nnan, snan}) {
        // Every rank position 0..3 with NaN must promote to {+inf, 0} across every world size and rank.
        for (const int W : {2, 3, 4}) {
            for (int bad_r = 0; bad_r < W; ++bad_r) {
                std::array<Cand, 4> g{};
                for (int r = 0; r < W; ++r) {
                    const tp::Range rng = tp::vocab_range(r, W);
                    g[r] = {(r == bad_r) ? bad_nan : (20.0 + r), static_cast<int32_t>(rng.begin() + 5), 0};
                }
                for (int self = 0; self < W; ++self) {
                    const Cand w_plain = p36a::prompt_winner(g.data(), self, W, 0);
                    const Cand w_shard = p36a::prompt_winner(g.data(), self, W, kVocabSize);
                    REQUIRE(is_pos_inf(w_plain.score) && w_plain.token_id == 0);
                    REQUIRE(is_pos_inf(w_shard.score) && w_shard.token_id == 0);
                }
                if (W == 4) {
                    const auto hc_plain = run_hypercube_4(g, false);
                    const auto hc_shard = run_hypercube_4(g, true);
                    for (int r = 0; r < 4; ++r) {
                        REQUIRE(is_pos_inf(hc_plain[r].score) && hc_plain[r].token_id == 0);
                        REQUIRE(is_pos_inf(hc_shard[r].score) && hc_shard[r].token_id == 0);
                    }
                }
            }
        }
    }

    // DSpark host twin also promotes NaN fail-closed across W=2,3,4.
    {
        using ds41::runtime::DsparkArgmaxPackHost;
        using ds41::runtime::dspark_reduce4_argmax_host;
        const DsparkArgmaxPackHost g4[4] = {
            {8.0, 10, 0.9f},
            {qnan, static_cast<int32_t>(tp::vocab_range(1, 4).begin() + 1), 0.8f},
            {9.0, static_cast<int32_t>(tp::vocab_range(2, 4).begin() + 2), 0.7f},
            {7.0, static_cast<int32_t>(tp::vocab_range(3, 4).begin() + 3), 0.6f},
        };
        const auto w4 = dspark_reduce4_argmax_host<4>(g4, 1, 0, 2, kVocabSize);
        REQUIRE(is_pos_inf(w4.score) && w4.token_id == 0 && w4.conf == 0.7f);

        const DsparkArgmaxPackHost g3[3] = {
            {8.0, 10, 0.5f},
            {9.0, static_cast<int32_t>(tp::vocab_range(1, 3).begin() + 1), 0.4f},
            {nnan, static_cast<int32_t>(tp::vocab_range(2, 3).begin() + 2), 0.3f},
        };
        const auto w3 = dspark_reduce4_argmax_host<3>(g3, 1, 0, 1, kVocabSize);
        REQUIRE(is_pos_inf(w3.score) && w3.token_id == 0 && w3.conf == 0.4f);

        const DsparkArgmaxPackHost g2[2] = {
            {qnan, 10, 0.2f},
            {12.0, static_cast<int32_t>(tp::vocab_range(1, 2).begin() + 1), 0.1f},
        };
        const auto w2 = dspark_reduce4_argmax_host<2>(g2, 1, 0, 0, kVocabSize);
        REQUIRE(is_pos_inf(w2.score) && w2.token_id == 0 && w2.conf == 0.2f);
    }
}

void test_out_of_vocab_and_out_of_shard_rejection() {
    // Out-of-vocab IDs with finite score must fail closed even without per-shard bounds.
    for (int32_t bad_id : {std::numeric_limits<int32_t>::min(), -7, -1, kVocabSize, kVocabSize + 1,
                           std::numeric_limits<int32_t>::max()}) {
        const Cand c = sanitize_argmax_cand(Cand{1.25, bad_id, 0}, 0, kVocabSize);
        REQUIRE(is_pos_inf(c.score) && c.token_id == 0);
    }
    // Valid boundary tokens 0 and kVocabSize - 1 pass global vocab check.
    for (int32_t ok_id : {0, 1, kVocabSize - 1}) {
        const Cand c = sanitize_argmax_cand(Cand{1.25, ok_id, 0}, 0, kVocabSize);
        REQUIRE(!score_faulted(c.score) && c.score == 1.25 && c.token_id == ok_id);
    }

    // Per-shard boundary checks across W = 2, 3, 4 and every rank r = 0..W-1.
    for (const int W : {2, 3, 4}) {
        for (int bad_r = 0; bad_r < W; ++bad_r) {
            const tp::Range bad_rng = tp::vocab_range(bad_r, W);
            // Valid first & last token of bad_r's shard pass cleanly.
            for (int32_t ok_id : {static_cast<int32_t>(bad_rng.begin()), static_cast<int32_t>(bad_rng.end() - 1)}) {
                std::array<Cand, 4> g{};
                for (int r = 0; r < W; ++r) {
                    const tp::Range rr = tp::vocab_range(r, W);
                    g[r] = {(r == bad_r) ? 10.0 : 1.0, (r == bad_r) ? ok_id : static_cast<int32_t>(rr.begin()), 0};
                }
                for (int self = 0; self < W; ++self) {
                    const Cand w = p36a::prompt_winner(g.data(), self, W, kVocabSize);
                    REQUIRE(!score_faulted(w.score) && w.score == 10.0 && w.token_id == ok_id);
                }
            }
            // Out-of-shard tokens (just before begin, at end, and another rank's token) fail closed.
            const int other_r = (bad_r + 1) % W;
            const int32_t other_tok = static_cast<int32_t>(tp::vocab_range(other_r, W).begin() + 3);
            for (int32_t bad_id : {static_cast<int32_t>(bad_rng.begin() - 1),
                                   static_cast<int32_t>(bad_rng.end()),
                                   other_tok}) {
                std::array<Cand, 4> g{};
                for (int r = 0; r < W; ++r) {
                    const tp::Range rr = tp::vocab_range(r, W);
                    g[r] = {(r == bad_r) ? 10.0 : 1.0, (r == bad_r) ? bad_id : static_cast<int32_t>(rr.begin()), 0};
                }
                for (int self = 0; self < W; ++self) {
                    const Cand w = p36a::prompt_winner(g.data(), self, W, kVocabSize);
                    REQUIRE(is_pos_inf(w.score) && w.token_id == 0);
                }
                if (W == 4) {
                    const auto hc = run_hypercube_4(g, true);
                    for (int r = 0; r < 4; ++r) {
                        REQUIRE(is_pos_inf(hc[r].score) && hc[r].token_id == 0);
                    }
                }
            }
        }
    }

    // Hypercube W=4 adversarial wire corruption on hop 0 and hop 1:
    //   - Hop 0: peer 1 injects rank 2's token into rank 0 -> rank 0 catches it against shard 1.
    //   - Hop 1: peer 2 (half {2,3}) injects rank 0's token into rank 0 -> rank 0 catches it against [64640, 129280).
    {
        const std::array<Cand, 4> clean = {{
            {1.0, static_cast<int32_t>(tp::vocab_range(0, 4).begin() + 5), 0},
            {2.0, static_cast<int32_t>(tp::vocab_range(1, 4).begin() + 5), 0},
            {3.0, static_cast<int32_t>(tp::vocab_range(2, 4).begin() + 5), 0},
            {4.0, static_cast<int32_t>(tp::vocab_range(3, 4).begin() + 5), 0},
        }};
        const auto hop0_bad = run_hypercube_4(
            clean, /*enforce_shards=*/true, /*corrupt_hop=*/0, /*corrupt_dst_rank=*/0,
            Cand{50.0, static_cast<int32_t>(tp::vocab_range(2, 4).begin() + 9), 0});
        REQUIRE(is_pos_inf(hop0_bad[0].score) && hop0_bad[0].token_id == 0);

        const auto hop1_bad = run_hypercube_4(
            clean, /*enforce_shards=*/true, /*corrupt_hop=*/1, /*corrupt_dst_rank=*/0,
            Cand{50.0, static_cast<int32_t>(tp::vocab_range(0, 4).begin() + 9), 0});
        REQUIRE(is_pos_inf(hop1_bad[0].score) && hop1_bad[0].token_id == 0);

        // Hop 1 with a valid token from the remote half {2,3} passes cleanly.
        const auto hop1_ok = run_hypercube_4(
            clean, /*enforce_shards=*/true, /*corrupt_hop=*/1, /*corrupt_dst_rank=*/0,
            Cand{50.0, static_cast<int32_t>(tp::vocab_range(3, 4).end() - 1), 0});
        REQUIRE(!score_faulted(hop1_ok[0].score) && hop1_ok[0].score == 50.0);
        REQUIRE(hop1_ok[0].token_id == static_cast<int32_t>(tp::vocab_range(3, 4).end() - 1));
    }
}

void test_ring3_host_argmax_guards() {
    // Test actual production ds41::comm::ring3_host_argmax with FakeLink pairs.
    const auto run_ring3 = [](std::array<std::array<Cand, 4>, 3> per_rank, bool enforce_shards,
                              int wire_corrupt_rank = -1, int wire_corrupt_row = -1, Cand wire_corrupt_cand = {}) {
        std::array<FakeLink, 3> next_links, prev_links;
        // Pre-populate each rank's send buffers by running sanitize+send, then deliver across links.
        auto exchange_for = [&](int r) {
            return [&, r](FakeLink& next, FakeLink& prev, size_t bytes, uint32_t) -> bool {
                const int next_r = (r + 1) % 3;
                const int prev_r = (r + 2) % 3;
                // Deliver what next_r and prev_r would send (already sanitized by their own shards).
                auto build_peer_buf = [&](int pr) {
                    std::array<Cand, 4> buf = per_rank[pr];
                    const tp::Range pr_rng = enforce_shards ? tp::vocab_range(pr, 3) : tp::Range{0, 0};
                    for (int m = 0; m < 4; ++m) {
                        buf[m] = sanitize_argmax_cand(buf[m], static_cast<int32_t>(pr_rng.begin()),
                                                      static_cast<int32_t>(pr_rng.end()));
                    }
                    if (pr == wire_corrupt_rank && wire_corrupt_row >= 0) {
                        buf[wire_corrupt_row] = wire_corrupt_cand;
                    }
                    return buf;
                };
                const auto next_buf = build_peer_buf(next_r);
                const auto prev_buf = build_peer_buf(prev_r);
                std::memcpy(next.rx.data(), next_buf.data(), bytes);
                std::memcpy(prev.rx.data(), prev_buf.data(), bytes);
                return true;
            };
        };

        std::array<std::array<Cand, 4>, 3> out = per_rank;
        for (int r = 0; r < 3; ++r) {
            REQUIRE(ds41::comm::ring3_host_argmax(
                next_links[r], prev_links[r], out[r].data(), 4, 1u, exchange_for(r), r, enforce_shards));
        }
        return out;
    };

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const tp::Range r0 = tp::vocab_range(0, 3);
    const tp::Range r1 = tp::vocab_range(1, 3);
    const tp::Range r2 = tp::vocab_range(2, 3);

    std::array<std::array<Cand, 4>, 3> rows{};
    // Row 0: valid tie -> lowest token_id (rank 0) wins.
    rows[0][0] = {5.0, static_cast<int32_t>(r0.begin() + 10), 0};
    rows[1][0] = {5.0, static_cast<int32_t>(r1.begin() + 10), 0};
    rows[2][0] = {5.0, static_cast<int32_t>(r2.begin() + 10), 0};
    // Row 1: empty sentinels on ranks 0 & 2, valid winner on rank 1.
    rows[0][1] = {-1e300, -1, 0};
    rows[1][1] = {-3.0, static_cast<int32_t>(r1.end() - 1), 0};
    rows[2][1] = {-std::numeric_limits<double>::infinity(), -1, 0};
    // Row 2: raw NaN on rank 2 -> all 3 ranks must fail closed to {+inf, 0}.
    rows[0][2] = {7.0, static_cast<int32_t>(r0.begin() + 2), 0};
    rows[1][2] = {8.0, static_cast<int32_t>(r1.begin() + 2), 0};
    rows[2][2] = {qnan, static_cast<int32_t>(r2.begin() + 2), 0};
    // Row 3: out-of-shard token on rank 1 (claims rank 0's token) -> fails closed when enforce_shards=true.
    rows[0][3] = {2.0, static_cast<int32_t>(r0.begin() + 3), 0};
    rows[1][3] = {9.0, static_cast<int32_t>(r0.begin() + 4), 0};
    rows[2][3] = {3.0, static_cast<int32_t>(r2.begin() + 3), 0};

    const auto out_sharded = run_ring3(rows, /*enforce_shards=*/true);
    for (int r = 0; r < 3; ++r) {
        REQUIRE(!score_faulted(out_sharded[r][0].score) && out_sharded[r][0].token_id == static_cast<int32_t>(r0.begin() + 10));
        REQUIRE(!score_faulted(out_sharded[r][1].score) && out_sharded[r][1].token_id == static_cast<int32_t>(r1.end() - 1));
        REQUIRE(is_pos_inf(out_sharded[r][2].score) && out_sharded[r][2].token_id == 0);
        REQUIRE(is_pos_inf(out_sharded[r][3].score) && out_sharded[r][3].token_id == 0);
    }

    // Wire-injected out-of-shard corruption from peer rank 2 on row 0 is caught by ranks 0 and 1.
    const auto out_wire_bad = run_ring3(
        rows, /*enforce_shards=*/true, /*wire_corrupt_rank=*/2, /*wire_corrupt_row=*/0,
        Cand{99.0, static_cast<int32_t>(r0.begin() + 1), 0});
    REQUIRE(is_pos_inf(out_wire_bad[0][0].score) && out_wire_bad[0][0].token_id == 0);
    REQUIRE(is_pos_inf(out_wire_bad[1][0].score) && out_wire_bad[1][0].token_id == 0);

    // Non-vocab scalar/position callers (enforce_shards=false):
    //   - verify_dspark_block_distributed uses {0.0, 0x7FFFFFFF} for healthy slots and row positions
    //     that can exceed kVocabSize (e.g. 200000) for long-context fault coordinates.
    //   - All such IDs must pass through unchanged while raw NaN still fails closed to {+inf, 0}.
    std::array<std::array<Cand, 4>, 3> scalar{};
    for (int r = 0; r < 3; ++r) {
        scalar[r][0] = {0.0, 0x7FFFFFFF, 0};                                 // healthy block-verify sentinel
        scalar[r][1] = {(r == 1) ? 1.5 : 0.0, (r == 1) ? 200000 : 0x7FFFFFFF, 0}; // long-ctx position ID > kVocabSize
        scalar[r][2] = {static_cast<double>(-1000 - r * 100), 0, 0};         // min free MiB vote
        scalar[r][3] = {(r == 2) ? qnan : 0.0, 0x7FFFFFFF, 0};               // raw NaN still fails closed
    }
    const auto out_scalar = run_ring3(scalar, /*enforce_shards=*/false);
    for (int r = 0; r < 3; ++r) {
        REQUIRE(!score_faulted(out_scalar[r][0].score) && out_scalar[r][0].score == 0.0 && out_scalar[r][0].token_id == 0x7FFFFFFF);
        REQUIRE(!score_faulted(out_scalar[r][1].score) && out_scalar[r][1].score == 1.5 && out_scalar[r][1].token_id == 200000);
        REQUIRE(out_scalar[r][2].score == -1000.0 && out_scalar[r][2].token_id == 0);
        REQUIRE(is_pos_inf(out_scalar[r][3].score) && out_scalar[r][3].token_id == 0);
    }

    // Same non-vocab contract over 4-rank hypercube with enforce_shards=false.
    {
        const std::array<Cand, 4> bv_healthy = {{
            {0.0, 0x7FFFFFFF, 0}, {0.0, 0x7FFFFFFF, 0}, {0.0, 0x7FFFFFFF, 0}, {0.0, 0x7FFFFFFF, 0}
        }};
        const auto hc_healthy = run_hypercube_4(bv_healthy, /*enforce_shards=*/false);
        for (int r = 0; r < 4; ++r) {
            REQUIRE(!score_faulted(hc_healthy[r].score) && hc_healthy[r].score == 0.0 && hc_healthy[r].token_id == 0x7FFFFFFF);
        }

        const std::array<Cand, 4> bv_longpos = {{
            {0.0, 0x7FFFFFFF, 0}, {1.5, 200000, 0}, {1.5, 250000, 0}, {0.0, 0x7FFFFFFF, 0}
        }};
        const auto hc_longpos = run_hypercube_4(bv_longpos, /*enforce_shards=*/false);
        for (int r = 0; r < 4; ++r) {
            REQUIRE(!score_faulted(hc_longpos[r].score) && hc_longpos[r].score == 1.5 && hc_longpos[r].token_id == 200000);
        }
    }
}

void test_prepublication_token_sample_guard() {
    auto sample_faulted = [](int32_t token_id, double best_score) noexcept {
        return score_faulted(best_score) || !token_id_in_range(token_id, 0, kVocabSize);
    };
    REQUIRE(!sample_faulted(0, 0.0));
    REQUIRE(!sample_faulted(kVocabSize - 1, -15.5));
    REQUIRE(sample_faulted(-1, 2.0));
    REQUIRE(sample_faulted(kVocabSize, 2.0));
    REQUIRE(sample_faulted(42, std::numeric_limits<double>::quiet_NaN()));
    REQUIRE(sample_faulted(42, fault_score()));
    REQUIRE(sample_faulted(-1, -1e300));
}

} // namespace

int main() {
    test_valid_ties_and_empty_sentinels();
    test_raw_nan_fails_closed();
    test_out_of_vocab_and_out_of_shard_rejection();
    test_ring3_host_argmax_guards();
    test_prepublication_token_sample_guard();
    std::printf("[PASS] test_winner_guard_host\n");
    return 0;
}
