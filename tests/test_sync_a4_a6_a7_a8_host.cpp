// tests/test_sync_a4_a6_a7_a8_host.cpp — Host unit tests for opt-in sync optimizations A6, A7, A8 & A4 parity

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_vision_roce_bcast.hpp"

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

int g_checks = 0;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct WireSampleParamsHost {
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  draft_k;
};
static_assert(sizeof(WireSampleParamsHost) == 24u);

void test_env_opt_in_defaults() {
    using namespace ds41::sync_opt;
    CHECK(!parse_opt_in_flag(nullptr));
    CHECK(!parse_opt_in_flag(""));
    CHECK(!parse_opt_in_flag("0"));
    CHECK(!parse_opt_in_flag("true"));
    CHECK(!parse_opt_in_flag("2"));
    CHECK(parse_opt_in_flag("1"));

    // Unset env defaults strictly to 0 (off) for v0.8.0 parity.
    unsetenv("DS41_SYNC_OVERLAP_AUTOSEED");
    unsetenv("DS41_SYNC_ASYNC_CKPT");
    unsetenv("DS41_SYNC_BATCH_PREFIX_SAMPLE");
    unsetenv("DS41_VISION_ROCE_BCAST");
    CHECK(!env_sync_overlap_autoseed());
    CHECK(!env_sync_async_ckpt());
    CHECK(!env_sync_batch_prefix_sample());
    CHECK(!ds41::vision_roce::env_vision_roce_bcast());
}

void test_a6_overlap_autoseed_predicate() {
    using ds41::sync_opt::should_overlap_auto_seed;

    // C=48..64 (K=0) TP4 Direct-MR with all prerequisites met -> ON.
    for (int m : {1, 16, 48, 64, 128}) {
        CHECK(should_overlap_auto_seed(
            /*env_enabled=*/true, /*auto_seed=*/true, m, /*max_seed_rows=*/128,
            /*do_head=*/true, /*skip_target_sample=*/false, /*queue_c1=*/false,
            /*stage_seed=*/false, /*has_events_and_pinned=*/true,
            /*world_size=*/4, /*ring_decode_ag=*/true, /*decode_direct_mr=*/true,
            /*has_check_queued_fault=*/true));
    }

    // Disabled by env -> OFF.
    CHECK(!should_overlap_auto_seed(false, true, 64, 128, true, false, false, false, true, 4, true, true, true));
    // auto_seed false (spec verify) -> OFF.
    CHECK(!should_overlap_auto_seed(true, false, 64, 128, true, false, false, false, true, 4, true, true, true));
    // Bounds M <= 0 or M > max_seed_rows -> OFF.
    CHECK(!should_overlap_auto_seed(true, true, 0, 128, true, false, false, false, true, 4, true, true, true));
    CHECK(!should_overlap_auto_seed(true, true, 129, 128, true, false, false, false, true, 4, true, true, true));
    // No head or skipped target sample -> OFF.
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, false, false, false, false, true, 4, true, true, true));
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, true, false, false, true, 4, true, true, true));
    // Mutually exclusive with queue_c1 and stage_seed -> OFF.
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, true, false, true, 4, true, true, true));
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, false, true, true, 4, true, true, true));
    // Missing events/pinned buffers -> OFF.
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, false, false, false, 4, true, true, true));
    // TP4 without Direct-MR or without check_queued_fault -> OFF (prevents silent stall/legacy QP race).
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, false, false, true, 4, false, true, true));
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, false, false, true, 4, true, false, true));
    CHECK(!should_overlap_auto_seed(true, true, 64, 128, true, false, false, false, true, 4, true, true, false));
    // TP1 works without ring hooks.
    CHECK(should_overlap_auto_seed(true, true, 64, 128, true, false, false, false, true, 1, false, false, false));
}

void test_a7_async_ckpt_layout_and_fsm() {
    using namespace ds41::sync_opt;

    // Real 40-layer DeepSeek-V4.1-Flash-1214 geometry:
    //   n_layers=40, swa=128, head_dim=512, hidden=5120, taps=3, dspark_layers=3
    const auto lay = compute_async_ckpt_layout(40, 128, 512, 5120, 3, 3);
    CHECK(lay.valid);
    CHECK(lay.ring_elems == 40u * 128u * 512u);
    CHECK(lay.carry_elems == 3u * 512u);
    CHECK(lay.hidden_elems == 5120u);
    CHECK(lay.tap_elems == 3u * 5120u);
    CHECK(lay.dspark_elems == 3u * 128u * 512u);

    // Every offset must be 64-byte aligned and strictly non-overlapping.
    CHECK((lay.off_ring & 63u) == 0u);
    CHECK((lay.off_carry_ckv & 63u) == 0u);
    CHECK((lay.off_carry_cscore & 63u) == 0u);
    CHECK((lay.off_carry_pos & 63u) == 0u);
    CHECK((lay.off_last_hidden & 63u) == 0u);
    CHECK((lay.off_taps & 63u) == 0u);
    CHECK((lay.off_dspark_win & 63u) == 0u);
    CHECK((lay.total_bytes & 63u) == 0u);

    CHECK(lay.off_ring + lay.ring_elems * sizeof(uint16_t) <= lay.off_carry_ckv);
    CHECK(lay.off_carry_ckv + lay.carry_elems * sizeof(float) <= lay.off_carry_cscore);
    CHECK(lay.off_carry_cscore + lay.carry_elems * sizeof(float) <= lay.off_carry_pos);
    CHECK(lay.off_carry_pos + 3u * sizeof(int32_t) <= lay.off_last_hidden);
    CHECK(lay.off_last_hidden + lay.hidden_elems * sizeof(uint16_t) <= lay.off_taps);
    CHECK(lay.off_taps + lay.tap_elems * sizeof(uint16_t) <= lay.off_dspark_win);
    CHECK(lay.off_dspark_win + lay.dspark_elems * sizeof(uint16_t) <= lay.total_bytes);

    // Zero taps and zero DSpark layers still valid.
    const auto lay_nodsp = compute_async_ckpt_layout(40, 128, 512, 5120, 0, 0);
    CHECK(lay_nodsp.valid);
    CHECK(lay_nodsp.tap_elems == 0u);
    CHECK(lay_nodsp.dspark_elems == 0u);

    // Invalid inputs fail closed.
    CHECK(!compute_async_ckpt_layout(0, 128, 512, 5120, 3, 3).valid);
    CHECK(!compute_async_ckpt_layout(40, 0, 512, 5120, 3, 3).valid);
    CHECK(!compute_async_ckpt_layout(40, 128, 512, 5120, -1, 3).valid);
    CHECK(!compute_async_ckpt_layout(40, 128, 512, 5120, 3, -1).valid);
    CHECK(!compute_async_ckpt_layout(100000, 128, 512, 5120, 3, 3).valid); // exceeds 256 MiB ceiling

    // FSM lifecycle + simulated Step #1 draft cache-miss repair race protection test.
    AsyncCkptFsm fsm{};
    CHECK(!fsm.active);
    CHECK(!fsm.needs_drain_before_begin());
    CHECK(!fsm.finish());
    CHECK(!fsm.begin(-1, 512, true));
    CHECK(!fsm.begin(0, 0, true));

    // Simulate live d_dspark_win_kv_ and private d_ckpt_dspark_stage_ snapshot before ev_ckpt_ready_.
    std::vector<uint16_t> live_dspark_win(1024u, 0x1234u);
    std::vector<uint16_t> private_dspark_stage(1024u, 0u);
    std::vector<uint16_t> host_staged_dspark(1024u, 0u);

    // 1. Serialize D2D on stream_ BEFORE ev_ckpt_ready_.
    std::memcpy(private_dspark_stage.data(), live_dspark_win.data(), live_dspark_win.size() * sizeof(uint16_t));
    CHECK(fsm.begin(/*slot=*/3, /*seq=*/1024, /*snapped_dspark=*/true));
    CHECK(fsm.active && fsm.slot_id == 3 && fsm.dspark_snapped_before_ready);
    CHECK(fsm.needs_drain_before_begin());
    // Double begin without draining must fail closed.
    CHECK(!fsm.begin(4, 512, true));

    // 2. Step #1 draft_dspark_block triggers cache-miss repair mutating live_dspark_win concurrently!
    std::fill(live_dspark_win.begin(), live_dspark_win.end(), 0xBEEFu);

    // 3. Dedicated s_ckpt_ copies ONLY private_dspark_stage (NOT live_dspark_win).
    std::memcpy(host_staged_dspark.data(), private_dspark_stage.data(), host_staged_dspark.size() * sizeof(uint16_t));

    // 4. Finish before target forward_tokens mutates immutable target state.
    CHECK(fsm.finish());
    CHECK(!fsm.active && fsm.completed_count == 1u);
    for (uint16_t v : host_staged_dspark) CHECK(v == 0x1234u); // 0 corruption from miss repair!

    // 5. Cancel on matching slot reset vs non-matching slot reset.
    CHECK(fsm.begin(7, 2048, false));
    CHECK(!fsm.cancel_if_matching(6)); // non-matching leaves slot 7 active
    CHECK(fsm.active && fsm.slot_id == 7);
    CHECK(fsm.cancel_if_matching(7));  // matching slot cancels cleanly
    CHECK(!fsm.active && fsm.cancelled_count == 1u);
}

void test_a8_batch_prefix_sample_bounds_agreement_and_wire() {
    using namespace ds41::sync_opt;

    CHECK(!validate_batch_prefix_sample_count(0u, 64));
    CHECK(validate_batch_prefix_sample_count(1u, 64));
    CHECK(validate_batch_prefix_sample_count(16u, 64));
    CHECK(validate_batch_prefix_sample_count(64u, 64));
    CHECK(!validate_batch_prefix_sample_count(65u, 64));
    CHECK(!validate_batch_prefix_sample_count(9u, 8));
    CHECK(!validate_batch_prefix_sample_count(1u, 0));

    CHECK(batch_prefix_sample_chunk_size(0, 2048, 128, 96) == 0);
    CHECK(batch_prefix_sample_chunk_size(12, 2048, 128, 96) == 12);
    CHECK(batch_prefix_sample_chunk_size(64, 2048, 128, 96) == 64);
    CHECK(batch_prefix_sample_chunk_size(80, 2048, 128, 96) == 64);
    CHECK(batch_prefix_sample_chunk_size(40, 2048, 32, 96) == 32);
    CHECK(batch_prefix_sample_chunk_size(40, 16, 128, 96) == 16);

    CHECK(batch_prefix_sample_payload_bytes(1u) == 32u);
    CHECK(batch_prefix_sample_payload_bytes(64u) == 2048u);

    // Startup agreement fold: off leaves incoming digest unchanged; on diverges & catches rank skew!
    const uint64_t base_digest = 0x123456789ABCDEF0ULL;
    CHECK(fold_batch_prefix_sample_startup_agreement(base_digest, false) == base_digest);
    const uint64_t on_digest = fold_batch_prefix_sample_startup_agreement(base_digest, true);
    CHECK(on_digest != base_digest);

    ds41::StartupAgreement ranks[4]{};
    for (int r = 0; r < 4; ++r) {
        ranks[r].abi_version = 1u;
        ranks[r].world_size = 4u;
        ranks[r].max_slots = 64u;
        ranks[r].max_graph_m = 96u;
        ranks[r].max_model_len = 0u;
        ranks[r].kv_pool_tokens = 131072u;
        ranks[r].binary_digest_u64 = on_digest;
    }
    std::string err;
    CHECK(ds41::verify_cluster_agreement(ranks, 4, &err));
    // Skew rank 2 to OFF -> must fail closed!
    ranks[2].binary_digest_u64 = base_digest;
    CHECK(!ds41::verify_cluster_agreement(ranks, 4, &err));
    CHECK(err.find("binary_digest_u64") != std::string::npos);

    // Real SliceByteReader wire round-trip for B = 1, 2, 16, 64 + truncated rejection.
    for (uint32_t B : {1u, 2u, 16u, 64u}) {
        std::vector<int32_t> in_slots(B), in_pos(B);
        std::vector<WireSampleParamsHost> in_sp(B);
        for (uint32_t i = 0u; i < B; ++i) {
            in_slots[i] = static_cast<int32_t>(i);
            in_pos[i] = static_cast<int32_t>(512u + i * 17u);
            in_sp[i] = {1000ULL + i, (i & 1u) ? 0.6f : 0.0f, 0.95f, static_cast<int32_t>(i * 2u), 0};
        }
        std::vector<uint8_t> pkt(batch_prefix_sample_payload_bytes(B));
        uint8_t* p = pkt.data();
        std::memcpy(p, in_slots.data(), B * sizeof(int32_t));
        p += B * sizeof(int32_t);
        std::memcpy(p, in_pos.data(), B * sizeof(int32_t));
        p += B * sizeof(int32_t);
        std::memcpy(p, in_sp.data(), B * sizeof(WireSampleParamsHost));

        ds41::ctrl::SliceByteReader reader(pkt.data(), pkt.size());
        std::vector<int32_t> out_slots(B), out_pos(B);
        std::vector<WireSampleParamsHost> out_sp(B);
        CHECK(reader.read_exact(out_slots.data(), B * sizeof(int32_t)));
        CHECK(reader.read_exact(out_pos.data(), B * sizeof(int32_t)));
        CHECK(reader.read_exact(out_sp.data(), B * sizeof(WireSampleParamsHost)));
        CHECK(reader.remaining() == 0u);
        CHECK(reader.exhausted());
        for (uint32_t i = 0u; i < B; ++i) {
            CHECK(out_slots[i] == in_slots[i]);
            CHECK(out_pos[i] == in_pos[i]);
            CHECK(out_sp[i].seed == in_sp[i].seed);
            CHECK(out_sp[i].temperature == in_sp[i].temperature);
            CHECK(out_sp[i].top_p == in_sp[i].top_p);
            CHECK(out_sp[i].top_k == in_sp[i].top_k);
        }

        // Trailing garbage byte must fail exhausted() check (P2-3).
        std::vector<uint8_t> oversized = pkt;
        oversized.push_back(0xAAu);
        ds41::ctrl::SliceByteReader over_reader(oversized.data(), oversized.size());
        CHECK(over_reader.read_exact(out_slots.data(), B * sizeof(int32_t)));
        CHECK(over_reader.read_exact(out_pos.data(), B * sizeof(int32_t)));
        CHECK(over_reader.read_exact(out_sp.data(), B * sizeof(WireSampleParamsHost)));
        CHECK(!over_reader.exhausted());

        // Truncated packet must fail closed.
        ds41::ctrl::SliceByteReader trunc(pkt.data(), pkt.size() - 1u);
        const bool ok_trunc =
            trunc.read_exact(out_slots.data(), B * sizeof(int32_t)) &&
            trunc.read_exact(out_pos.data(), B * sizeof(int32_t)) &&
            trunc.read_exact(out_sp.data(), B * sizeof(WireSampleParamsHost));
        CHECK(!ok_trunc);
    }
}

void test_a4_tcp_read_deadline_on_partial_frame() {
#if defined(__linux__) || defined(__APPLE__)
    int sv[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

    // 1. Send only 8 bytes of a 20-byte header, then stall: must time out within deadline!
    const uint8_t partial[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(::send(sv[1], partial, sizeof(partial), 0) == static_cast<ssize_t>(sizeof(partial)));
    ds41::ctrl::CtrlRxBuffer rx;
    const auto t0 = std::chrono::steady_clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(40);
    ds41::ctrl::TcpBufferedByteReader reader(rx, sv[0], deadline);
    uint8_t hdr_buf[20]{};
    CHECK(!reader.read_exact(hdr_buf, sizeof(hdr_buf)));
    CHECK(reader.timed_out());
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(elapsed_ms >= 30 && elapsed_ms < 2000);

    // 2. Complete frame before deadline succeeds cleanly.
    const uint8_t rest[12] = {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    CHECK(::send(sv[1], rest, sizeof(rest), 0) == static_cast<ssize_t>(sizeof(rest)));
    ds41::ctrl::TcpBufferedByteReader reader2(rx, sv[0], std::chrono::steady_clock::now() + std::chrono::milliseconds(200));
    uint8_t rest_buf[12]{};
    CHECK(reader2.read_exact(rest_buf, sizeof(rest_buf)));
    CHECK(!reader2.timed_out());
    CHECK(std::memcmp(rest_buf, rest, sizeof(rest)) == 0);

    // 3. Initial partial TCP header (no prior staged/suspended deadline) via production
    //    `make_framed_tcp_reader(..., has_abs_deadline=false, ...)` must STILL time out cleanly
    //    when a peer writes 8 bytes of a 20-byte header and stalls, anchored to buffered arrival!
    {
        const uint8_t partial_hdr[8] = {0x44, 0x53, 0x34, 0x31, 0x10, 0x00, 0x00, 0x00};
        CHECK(::send(sv[1], partial_hdr, sizeof(partial_hdr), 0) == static_cast<ssize_t>(sizeof(partial_hdr)));
        CHECK(rx.try_fill_nonblocking(sv[0]) == static_cast<int>(sizeof(partial_hdr)));
        CHECK(rx.has_buffered());
        // Simulate 120 ms delay between first buffered byte arrival and reader construction:
        // with default_frame_deadline_ms = 80, the budget anchored to `buffered_since_` is
        // already expired so read_exact() times out immediately (< 50 ms) instead of sleeping 80 ms!
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        auto reader_hdr = ds41::ctrl::make_framed_tcp_reader(
            rx, sv[0], /*has_abs_deadline=*/false, std::chrono::steady_clock::time_point::max(), 80u);
        uint8_t full_hdr[20]{};
        const auto t_hdr0 = std::chrono::steady_clock::now();
        CHECK(!reader_hdr.read_exact(full_hdr, sizeof(full_hdr)));
        const auto elapsed_hdr = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_hdr0).count();
        CHECK(reader_hdr.timed_out());
        CHECK(elapsed_hdr < 50);
    }

    // 4. Peer EOF returns false with timed_out() == false (after clearing partial-frame residue from step 3).
    rx.reset();
    ::close(sv[1]);
    ds41::ctrl::TcpBufferedByteReader reader3(rx, sv[0], std::chrono::steady_clock::now() + std::chrono::milliseconds(200));
    uint8_t eof_buf[4]{};
    CHECK(!reader3.read_exact(eof_buf, sizeof(eof_buf)));
    CHECK(!reader3.timed_out());
    ::close(sv[0]);

    // 5. Stage 2 cross-feature wire validation: CMD_EVICT_PARKED disjoint flag matrix + deadline tightening/clearing.
    {
        using ds41::ctrl::EvictParkedMode;
        using ds41::ctrl::kEvictFlagVmmAck;
        using ds41::ctrl::kEvictFlagVerifiedVote;
        using ds41::ctrl::validate_evict_parked_wire;

        CHECK(validate_evict_parked_wire(0u, 0u, 0u) == EvictParkedMode::Ordinary);
        CHECK(validate_evict_parked_wire(0u, 1u, 0u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck, 1u, 0u) == EvictParkedMode::VmmAck);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck, 2u, 1u) == EvictParkedMode::VmmAck);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck, 0u, 0u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck, 1u, 1u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck, 1u, 2u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(kEvictFlagVerifiedVote, 0u, 5u) == EvictParkedMode::VerifiedVote);
        CHECK(validate_evict_parked_wire(kEvictFlagVerifiedVote, 6u, 5u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(kEvictFlagVmmAck | kEvictFlagVerifiedVote, 6u, 5u) == EvictParkedMode::Invalid);
        CHECK(validate_evict_parked_wire(1u << 2, 0u, 0u) == EvictParkedMode::Invalid);

        // Tighten a 15s VMM deadline down to 40ms (RoCE metadata tightening) and confirm timeout fires promptly.
        int sv2[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv2) == 0);
        ds41::ctrl::CtrlRxBuffer rx2;
        ds41::ctrl::TcpBufferedByteReader reader_t(
            rx2, sv2[0], std::chrono::steady_clock::now() + std::chrono::seconds(15));
        reader_t.tighten_deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(40));
        uint8_t b4[4]{};
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!reader_t.read_exact(b4, sizeof(b4)));
        CHECK(reader_t.timed_out());
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(dt < 500);
        // Clearing deadline restores unbounded read after header completion.
        ds41::ctrl::TcpBufferedByteReader reader_c(
            rx2, sv2[0], std::chrono::steady_clock::now() - std::chrono::milliseconds(10));
        reader_c.clear_deadline();
        const uint8_t ok4[4] = {9, 8, 7, 6};
        CHECK(::send(sv2[1], ok4, sizeof(ok4), 0) == 4);
        CHECK(reader_c.read_exact(b4, sizeof(b4)));
        CHECK(std::memcmp(b4, ok4, 4) == 0);
        // P0-02: SliceByteReader supports tighten_deadline / clear_deadline cleanly.
        {
            ds41::ctrl::SliceByteReader sr(ok4, sizeof(ok4));
            sr.tighten_deadline(std::chrono::steady_clock::now());
            sr.clear_deadline();
            uint8_t s4[4]{};
            CHECK(sr.read_exact(s4, sizeof(s4)));
            CHECK(std::memcmp(s4, ok4, 4) == 0);
        }
        // P2-09: Complete >=20-byte buffered second header succeeds even after >120ms delay,
        // while an incomplete <20-byte header still expires on buffered_since_ + default_frame_deadline_ms.
        {
            ds41::ctrl::CtrlRxBuffer rx_pipe;
            const uint8_t full_hdr[20] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20};
            CHECK(rx_pipe.feed_bytes(full_hdr, sizeof(full_hdr)));
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            auto r_complete = ds41::ctrl::make_framed_tcp_reader(
                rx_pipe, sv2[0], /*has_abs_deadline=*/false,
                std::chrono::steady_clock::time_point::max(), 40u, sizeof(full_hdr));
            uint8_t got_hdr[20]{};
            CHECK(r_complete.read_exact(got_hdr, sizeof(got_hdr)));
            CHECK(!r_complete.timed_out());
            CHECK(std::memcmp(got_hdr, full_hdr, sizeof(full_hdr)) == 0);
        }
        ::close(sv2[0]);
        ::close(sv2[1]);
    }
#endif
}

void test_decode_blocking_sync_opt_in() {
    ::unsetenv("DS41_DECODE_BLOCKING_SYNC");
    CHECK(!ds41::sync_opt::env_decode_blocking_sync());
    ::setenv("DS41_DECODE_BLOCKING_SYNC", "", 1);
    CHECK(!ds41::sync_opt::env_decode_blocking_sync());
    ::setenv("DS41_DECODE_BLOCKING_SYNC", "0", 1);
    CHECK(!ds41::sync_opt::env_decode_blocking_sync());
    ::setenv("DS41_DECODE_BLOCKING_SYNC", "true", 1);
    CHECK(!ds41::sync_opt::env_decode_blocking_sync());
    ::setenv("DS41_DECODE_BLOCKING_SYNC", "2", 1);
    CHECK(!ds41::sync_opt::env_decode_blocking_sync());
    ::setenv("DS41_DECODE_BLOCKING_SYNC", "1", 1);
    CHECK(ds41::sync_opt::env_decode_blocking_sync());
    ::unsetenv("DS41_DECODE_BLOCKING_SYNC");

    constexpr unsigned kDisableTiming = 0x2u;
    constexpr unsigned kBlockingSync  = 0x1u;
    CHECK(ds41::sync_opt::decode_output_event_flags(false, kDisableTiming, kBlockingSync) == kDisableTiming);
    CHECK(ds41::sync_opt::decode_output_event_flags(true,  kDisableTiming, kBlockingSync) == (kDisableTiming | kBlockingSync));
}

} // namespace

int main() {
    test_env_opt_in_defaults();
    test_decode_blocking_sync_opt_in();
    test_a6_overlap_autoseed_predicate();
    test_a7_async_ckpt_layout_and_fsm();
    test_a8_batch_prefix_sample_bounds_agreement_and_wire();
    test_a4_tcp_read_deadline_on_partial_frame();
    std::printf("[PASS] test_sync_a4_a6_a7_a8_host (%d checks)\n", g_checks);
    return 0;
}
