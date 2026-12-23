#include "ds41_ctrl_fastpath.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_sampler.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct TestArgmaxCand {
    double  score;
    int32_t global_token_id;
};

// Reference snapshot_toks4 matching ExternalEngramStore::snapshot_toks4 bit-for-bit:
//   toks4 = [t_p, t_{p-1}, t_{p-2}, t_{p-3}] with ds41::kEngramPadTokenId for pos < 0.
void ref_snapshot_toks4(
    const std::vector<int32_t>& history,
    int32_t pos,
    int32_t cur_tok,
    int64_t out_toks4[4]
) {
    out_toks4[0] = static_cast<int64_t>(cur_tok);
    for (int sh = 1; sh < 4; ++sh) {
        const int32_t p = pos - sh;
        if (p >= 0 && static_cast<size_t>(p) < history.size()) {
            out_toks4[sh] = static_cast<int64_t>(history[static_cast<size_t>(p)]);
        } else {
            out_toks4[sh] = static_cast<int64_t>(ds41::kEngramPadTokenId);
        }
    }
}

// Reference 4-rank argmax tie-break matching rt_lm_head_reduce4_argmax_kernel & hypercube_allreduce_argmax.
TestArgmaxCand reduce4_argmax_exact(const TestArgmaxCand c[4]) {
    auto better = [](const TestArgmaxCand& a, const TestArgmaxCand& b) noexcept -> bool {
        const bool a_nan = std::isnan(a.score);
        const bool b_nan = std::isnan(b.score);
        if (a_nan != b_nan) return !a_nan;
        if (a.score != b.score) return a.score > b.score;
        return a.global_token_id < b.global_token_id;
    };
    TestArgmaxCand best = c[0];
    for (int r = 1; r < 4; ++r) {
        if (better(c[r], best)) best = c[r];
    }
    return best;
}

void test_engram_draft_prefetch_primitives() {
    using namespace ds41::engram_dpf;

    // 1. Env parser
    REQUIRE(parse_engram_draft_prefetch_str(nullptr));
    REQUIRE(parse_engram_draft_prefetch_str(""));
    REQUIRE(parse_engram_draft_prefetch_str("1"));
    REQUIRE(parse_engram_draft_prefetch_str("on"));
    REQUIRE(parse_engram_draft_prefetch_str("true"));
    REQUIRE(!parse_engram_draft_prefetch_str("0"));
    REQUIRE(!parse_engram_draft_prefetch_str("off"));
    REQUIRE(!parse_engram_draft_prefetch_str("FALSE"));

    // 2. StepPrefetchCache O(1) epoch reset & 264 B exact round-trip
    StepPrefetchCache cache;
    cache.begin_step();
    uint8_t row[kRawRowBytes]{};
    uint8_t got[kRawRowBytes]{};

    for (uint64_t k = 0; k < 400; ++k) {
        const uint64_t gid = (k * 2654435761ULL) ^ 0xABCDEFULL;
        for (size_t b = 0; b < kRawRowBytes; ++b) {
            row[b] = static_cast<uint8_t>((k * 37u + b * 13u) & 0xFFu);
        }
        REQUIRE(cache.insert(1u, gid, row));
    }
    REQUIRE(cache.has_entries());
    REQUIRE(cache.size() == 400u);
    for (uint64_t k = 0; k < 400; ++k) {
        const uint64_t gid = (k * 2654435761ULL) ^ 0xABCDEFULL;
        std::memset(got, 0, sizeof(got));
        REQUIRE(cache.contains(1u, gid));
        REQUIRE(!cache.contains(14u, gid));
        REQUIRE(cache.lookup(1u, gid, got));
        for (size_t b = 0; b < kRawRowBytes; ++b) {
            REQUIRE(got[b] == static_cast<uint8_t>((k * 37u + b * 13u) & 0xFFu));
        }
    }
    // O(1) epoch reset invalidates all prior entries instantly
    cache.begin_step();
    REQUIRE(!cache.has_entries());
    REQUIRE(!cache.lookup(1u, 0xABCDEFULL, got));

    // 3. build_incremental_toks4 bit-exact parity with snapshot_toks4 across positions & depths
    for (int32_t base_pos : {0, 1, 2, 3, 4, 17, 128, 500}) {
        std::vector<int32_t> hist(static_cast<size_t>(base_pos + 16), 0);
        for (size_t i = 0; i < hist.size(); ++i) {
            hist[i] = static_cast<int32_t>(1000 + i * 7);
        }
        const int32_t cur_tok = 90001 + base_pos;
        hist[static_cast<size_t>(base_pos)] = cur_tok;

        // hist3 = [hist[base_pos - 1], hist[base_pos - 2], hist[base_pos - 3]]
        int64_t hist3[3]{
            static_cast<int64_t>(ds41::kEngramPadTokenId),
            static_cast<int64_t>(ds41::kEngramPadTokenId),
            static_cast<int64_t>(ds41::kEngramPadTokenId),
        };
        if (base_pos >= 1) hist3[0] = static_cast<int64_t>(hist[static_cast<size_t>(base_pos - 1)]);
        if (base_pos >= 2) hist3[1] = static_cast<int64_t>(hist[static_cast<size_t>(base_pos - 2)]);
        if (base_pos >= 3) hist3[2] = static_cast<int64_t>(hist[static_cast<size_t>(base_pos - 3)]);

        constexpr int K = 7;
        constexpr int B = 3;
        constexpr int bi = 1;
        int32_t draft_grid[K * B]{};
        for (int j = 0; j < K; ++j) {
            const int32_t d_tok = 50000 + base_pos * 10 + j;
            draft_grid[j * B + bi] = d_tok;
            hist[static_cast<size_t>(base_pos + 1 + j)] = d_tok;
        }

        // Phase 0 (root token at base_pos): depth == -1
        int64_t got4[4]{}, exp4[4]{};
        build_incremental_toks4(hist3, cur_tok, draft_grid, B, bi, -1, got4);
        ref_snapshot_toks4(hist, base_pos, cur_tok, exp4);
        for (int i = 0; i < 4; ++i) REQUIRE(got4[i] == exp4[i]);

        // Depths j = 0..K-1 (at base_pos + 1 + j)
        for (int j = 0; j < K; ++j) {
            build_incremental_toks4(hist3, cur_tok, draft_grid, B, bi, j, got4);
            ref_snapshot_toks4(hist, base_pos + 1 + j, draft_grid[j * B + bi], exp4);
            for (int i = 0; i < 4; ++i) REQUIRE(got4[i] == exp4[i]);
        }
    }

    // 4. Multi-threaded DsparkStreamMailbox acquire/release streaming visibility
    DsparkStreamMailbox mb{};
    constexpr int B = 8;
    constexpr int K = 6;
    mb.arm_host(42u, B, K);
    REQUIRE(mb.load_published_acquire() == 0u);

    std::thread producer([&]() {
        int32_t step_toks[B]{};
        for (int j = 0; j < K; ++j) {
            for (int b = 0; b < B; ++b) {
                step_toks[b] = (b + 1) * 1000 + j;
            }
            mb.publish_step_host(j, step_toks, B);
        }
    });

    uint32_t seen = 0u;
    while (seen < static_cast<uint32_t>(K)) {
        const uint32_t pub = mb.load_published_acquire();
        REQUIRE(pub >= seen && pub <= static_cast<uint32_t>(K));
        for (uint32_t j = seen; j < pub; ++j) {
            for (int b = 0; b < B; ++b) {
                REQUIRE(mb.tokens[static_cast<size_t>(j) * static_cast<size_t>(B) + static_cast<size_t>(b)] ==
                        (b + 1) * 1000 + static_cast<int>(j));
            }
        }
        seen = pub;
    }
    producer.join();
    REQUIRE(mb.load_published_acquire() == static_cast<uint32_t>(K));
}

void test_ctrl_fastpath_and_fifo_sync() {
    using namespace ds41::ctrl;

    // 1. Env parser & ring slot arithmetic
    REQUIRE(parse_rdma_ctrl_str(nullptr));
    REQUIRE(parse_rdma_ctrl_str("1"));
    REQUIRE(!parse_rdma_ctrl_str("0"));
    REQUIRE(!parse_rdma_ctrl_str("off"));
    REQUIRE(rdma_ctrl_slot_index(0u) == 0u);
    REQUIRE(rdma_ctrl_slot_index(63u) == 63u);
    REQUIRE(rdma_ctrl_slot_index(64u) == 0u);
    REQUIRE(rdma_ctrl_slot_offset(65u) == kRdmaCtrlSlotBytes);

    // 2. Wrap-safe seq comparison
    REQUIRE(seq_is_behind(0u, 1u));
    REQUIRE(!seq_is_behind(1u, 1u));
    REQUIRE(!seq_is_behind(2u, 1u));
    REQUIRE(seq_is_behind(0xFFFFFFFEu, 0x00000002u));
    REQUIRE(!seq_is_behind(0x00000002u, 0xFFFFFFFEu));

    // 3. SliceByteReader & CtrlRxBuffer
    std::array<uint8_t, 64> raw{};
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(i * 3u + 1u);
    SliceByteReader sr(raw.data(), raw.size());
    uint32_t w0 = 0, w1 = 0;
    REQUIRE(sr.read_exact(&w0, sizeof(w0)));
    REQUIRE(sr.read_exact(&w1, sizeof(w1)));
    REQUIRE(sr.consumed() == 8u);
    REQUIRE(sr.remaining() == 56u);
    std::array<uint8_t, 60> too_big{};
    REQUIRE(!sr.read_exact(too_big.data(), too_big.size()));

    CtrlRxBuffer rx;
    REQUIRE(!rx.has_buffered());
    REQUIRE(rx.feed_bytes(raw.data(), raw.size()));
    REQUIRE(rx.available() == 64u);
    uint8_t out_a[20]{}, out_b[44]{};
    REQUIRE(rx.read_buffered_only(out_a, sizeof(out_a)));
    REQUIRE(rx.available() == 44u);
    REQUIRE(rx.read_buffered_only(out_b, sizeof(out_b)));
    REQUIRE(!rx.has_buffered());
    REQUIRE(std::memcmp(out_a, raw.data(), 20u) == 0);
    REQUIRE(std::memcmp(out_b, raw.data() + 20u, 44u) == 0);

    // 4. Send plan & strict FIFO ordering state machine
    constexpr RdmaCtrlState kHealthy = RdmaCtrlState::ActiveHealthy;
    auto p1 = plan_ctrl_send(kHealthy, 248u, 0u, false);
    REQUIRE(p1.use_rdma && !p1.need_credit_sync_ack && !p1.prepend_tcp_sync);

    auto p2 = plan_ctrl_send(kHealthy, 64u, kRdmaCtrlCreditWindow, false);
    REQUIRE(p2.use_rdma && p2.need_credit_sync_ack && !p2.prepend_tcp_sync);

    for (size_t m : {96u, 128u, 160u, 192u})
        REQUIRE(plan_ctrl_send(kHealthy, 20 + 36 * m + 516 + 1284, 3u, false).use_rdma);
    REQUIRE(plan_ctrl_send(kHealthy, kRdmaCtrlMaxPayloadBytes, 3u, false).use_rdma);
    auto p3 = plan_ctrl_send(kHealthy, kRdmaCtrlMaxPayloadBytes + 1, 3u, false);
    REQUIRE(!p3.use_rdma && !p3.need_credit_sync_ack && p3.prepend_tcp_sync);

    auto p4 = plan_ctrl_send(kHealthy, kRdmaCtrlMaxPayloadBytes + 1, 0u, false);
    REQUIRE(!p4.use_rdma && !p4.prepend_tcp_sync);

    // Issue #54: sparknet's control slot holds 4,080 bytes. Larger commands must use TCP behind a sync marker.
    constexpr size_t kSparknetCtrlMax = 4080u;
    auto prefill_cmd = [](size_t rows, size_t lookahead) {
        return 20u + 36u * rows + (lookahead ? 24u + 4u * lookahead : 0u);
    };
    REQUIRE(plan_ctrl_send(kHealthy, prefill_cmd(112u, 0u), 0u, false, kSparknetCtrlMax).use_rdma);
    for (size_t rows : {113u, 2000u, 3616u, 8192u, 9101u, 9102u, 16384u}) {
        const auto idle = plan_ctrl_send(kHealthy, prefill_cmd(rows, 0u), 0u, false, kSparknetCtrlMax);
        REQUIRE(!idle.use_rdma && !idle.prepend_tcp_sync);
        const auto behind_rdma = plan_ctrl_send(kHealthy, prefill_cmd(rows, 0u), 3u, false, kSparknetCtrlMax);
        REQUIRE(!behind_rdma.use_rdma && behind_rdma.prepend_tcp_sync);
    }
    REQUIRE(!plan_ctrl_send(kHealthy, prefill_cmd(8192u, 7308u), 0u, false, kSparknetCtrlMax).use_rdma);
    REQUIRE(plan_ctrl_send(kHealthy, kSparknetCtrlMax, 0u, false, kSparknetCtrlMax).use_rdma);
    REQUIRE(!plan_ctrl_send(kHealthy, kSparknetCtrlMax + 1u, 0u, false, kSparknetCtrlMax).use_rdma);
    REQUIRE(!plan_ctrl_send(kHealthy, kRdmaCtrlMaxPayloadBytes + 1u, 0u, false, SIZE_MAX).use_rdma);

    // Worker FIFO state machine: TCP sync arrives BEFORE 2 in-flight RDMA commands!
    RdmaCtrlSyncState st{};
    st.rdma_rx_seq = 10u;
    bool ack_now = false;
    REQUIRE(!st.on_tcp_sync_marker(12u, true, &ack_now));
    REQUIRE(!ack_now);
    REQUIRE(!st.can_read_tcp());

    st.on_rdma_consumed(&ack_now);
    REQUIRE(st.rdma_rx_seq == 11u);
    REQUIRE(!ack_now);
    REQUIRE(!st.can_read_tcp());

    st.on_rdma_consumed(&ack_now);
    REQUIRE(st.rdma_rx_seq == 12u);
    REQUIRE(ack_now);
    REQUIRE(st.can_read_tcp());

    REQUIRE(st.on_tcp_sync_marker(12u, false, &ack_now));
    REQUIRE(!ack_now);
    REQUIRE(st.can_read_tcp());

    // 5. ClusterCollectiveCaps kClusterCapRdmaCtrl negotiation
    ds41::comm::ClusterCollectiveCaps caps[4]{};
    for (int r = 0; r < 4; ++r) {
        caps[r].flags = ds41::comm::kClusterCapRdmaCtrl | ds41::comm::kClusterCapRingDirect;
        caps[r].ring_max_elems = 1024u * 5120u;
    }
    ds41::comm::ClusterCollectiveCaps agreed{};
    bool mismatch = false;
    REQUIRE(ds41::comm::agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    REQUIRE(!mismatch);
    REQUIRE((agreed.flags & ds41::comm::kClusterCapRdmaCtrl) != 0u);

    caps[3].flags &= ~ds41::comm::kClusterCapRdmaCtrl;
    REQUIRE(ds41::comm::agree_cluster_collective_caps(caps, 4, &agreed, &mismatch));
    REQUIRE(mismatch);
    REQUIRE((agreed.flags & ds41::comm::kClusterCapRdmaCtrl) == 0u);
}

void test_distributed_argmax_4rank_tiebreak() {
    TestArgmaxCand ties[4]{
        {5.0, 90000},
        {5.0, 12345},
        {5.0, 45678},
        {5.0, 12345},
    };
    TestArgmaxCand best = reduce4_argmax_exact(ties);
    REQUIRE(best.score == 5.0 && best.global_token_id == 12345);

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double ninf = -std::numeric_limits<double>::infinity();
    TestArgmaxCand nans[4]{
        {qnan, 0},
        {ninf, 777},
        {qnan, 1},
        {-1e9, 42},
    };
    best = reduce4_argmax_exact(nans);
    REQUIRE(best.score == -1e9 && best.global_token_id == 42);

    TestArgmaxCand mixed[4]{
        {-3.25, 100},
        {-3.25, 50},
        {-3.25, 200},
        {-3.25, 50},
    };
    auto pick = [](const TestArgmaxCand& a, const TestArgmaxCand& b) {
        const bool an = std::isnan(a.score), bn = std::isnan(b.score);
        if (an != bn) return an ? b : a;
        if (a.score != b.score) return (a.score > b.score) ? a : b;
        return (a.global_token_id < b.global_token_id) ? a : b;
    };
    TestArgmaxCand h01 = pick(mixed[0], mixed[1]);
    TestArgmaxCand h23 = pick(mixed[2], mixed[3]);
    TestArgmaxCand hc = pick(h01, h23);
    TestArgmaxCand flat = reduce4_argmax_exact(mixed);
    REQUIRE(hc.score == flat.score && hc.global_token_id == flat.global_token_id);
}

} // namespace

int main() {
    test_engram_draft_prefetch_primitives();
    test_ctrl_fastpath_and_fifo_sync();
    test_distributed_argmax_4rank_tiebreak();
    std::printf("[PASS] test_p16j_decode_latency_host (engram draft-pf + rdma ctrl fifo + 4-rank argmax)\n");
    return 0;
}
