// ============================================================================
// tests/test_paired_32k_w1w3_host.cpp — Mac Host + ASan Verification Suite for
//   TP4 Paired 32K W1/W3 (`DS41_PREFILL_PAIRED_32K_W1W3=1`, 0-ULP Exact)
// ============================================================================

#include "ds41_config.h"
#include "ds41_pp_profile_stages.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_prefill_w2_reuse_policy.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace ds41::paired_32k;

void test_env_parsing() {
    assert(!parse_paired_32k_env(nullptr, false));
    assert(!parse_paired_32k_env("", false));
    assert(parse_paired_32k_env(nullptr, true));
    assert(parse_paired_32k_env("", true));
    assert(!parse_paired_32k_env("0", true));
    assert(!parse_paired_32k_env("false", true));
    assert(!parse_paired_32k_env("no", true));
    assert(!parse_paired_32k_env("off", true));
    assert(parse_paired_32k_env("1", false));
    assert(parse_paired_32k_env("true", false));
    assert(parse_paired_32k_env("yes", false));
    assert(parse_paired_32k_env("on", false));
    assert(!parse_paired_32k_env("2", true));
    assert(!parse_paired_32k_env("truejunk", true));
    std::printf("[PASS] test_env_parsing\n");
}

Paired32kPlanInput make_valid_input(int32_t prompt_len = 32768, int32_t prefill_done = 0) {
    Paired32kPlanInput in{};
    in.feature_enabled       = true;
    in.cluster_agreed_ready  = true;
    in.world_size            = 4;
    in.sp_prefill_enabled    = true;
    in.max_prefill_chunk     = 16384;
    in.resident_decoders     = 0;
    in.slice_active          = false;
    in.has_vision_chunk0     = false;
    in.has_vision_chunk1     = false;
    in.is_resume_first_chunk = false;
    in.prefill_done          = prefill_done;
    in.prompt_len            = prompt_len;
    in.first_chunk_planned   = std::min<int32_t>(16384, std::max<int32_t>(0, prompt_len - prefill_done));
    in.pingpong_min_rows     = ds41::pingpong::kAutoPingPongMinTokens;
    in.hybrid_min_rows       = kMinSecondChunkTokens;
    in.ced_prefill_enabled   = true;
    in.cdfp16_enabled        = false;
    in.mode4_allowed         = true;
    in.batch_prefill_multi   = false;
    return in;
}

void test_planner_and_odd_tail_fallback() {
    // 1. Exact full 32K pair.
    {
        auto in = make_valid_input(32768, 0);
        const auto p = plan_paired_32k(in);
        assert(p.eligible);
        assert(p.chunk0_tokens == 16384);
        assert(p.chunk1_tokens == 16384);
        assert(p.total_tokens == 32768);
        assert(p.chunk1_is_final);
        assert(std::strcmp(p.reject_reason, "ok") == 0);
    }

    // 2. Single-chunk 16K MUST NOT pair (0.00 ms overhead on 16K!).
    {
        auto in = make_valid_input(16384, 0);
        const auto p = plan_paired_32k(in);
        assert(!p.eligible);
        assert(std::strcmp(p.reject_reason, "single_chunk_only") == 0);
    }

    // 3. Exact second-chunk boundary: 16384 + 8192 = 24576 -> ineligible; 24577 -> eligible.
    {
        auto p = plan_paired_32k(make_valid_input(24576, 0));
        assert(!p.eligible);
        assert(std::strcmp(p.reject_reason, "chunk1_below_min_rows") == 0);

        p = plan_paired_32k(make_valid_input(24577, 0));
        assert(p.eligible);
        assert(p.chunk0_tokens == 16384);
        assert(p.chunk1_tokens == 8193);
        assert(p.total_tokens == 24577);
        assert(p.chunk1_is_final);
    }

    // 4. Multi-step 40K odd-tail simulation: Step 0 pairs (16384, 16384), Step 1 falls back to 7232 single chunk.
    {
        const int32_t total = 40000;
        int32_t done = 0;
        auto p0 = plan_paired_32k(make_valid_input(total, done));
        assert(p0.eligible && p0.chunk0_tokens == 16384 && p0.chunk1_tokens == 16384 && !p0.chunk1_is_final);
        done += p0.total_tokens;

        auto p1 = plan_paired_32k(make_valid_input(total, done));
        assert(!p1.eligible);
        assert(std::strcmp(p1.reject_reason, "chunk0_not_full_16k") == 0);
    }

    // 5. 64K (2 full pairs) and 128K (4 full pairs) simulation.
    for (int num_pairs : {2, 4}) {
        const int32_t total = num_pairs * 32768;
        int32_t done = 0;
        for (int s = 0; s < num_pairs; ++s) {
            auto p = plan_paired_32k(make_valid_input(total, done));
            assert(p.eligible && p.chunk0_tokens == 16384 && p.chunk1_tokens == 16384);
            assert(p.chunk1_is_final == (s == num_pairs - 1));
            done += p.total_tokens;
        }
        assert(done == total);
    }

    // 6. 90,113 tokens (2 full pairs + (16384, 8193) tail pair) vs 90,112 (2 full pairs + 16384 + 8192).
    {
        assert(!plan_paired_32k(make_valid_input(90112, 65536)).eligible);
        auto p = plan_paired_32k(make_valid_input(90113, 65536));
        assert(p.eligible && p.chunk0_tokens == 16384 && p.chunk1_tokens == 8193 && p.chunk1_is_final);
    }

    // 7. Exhaustive fail-closed guard matrix.
    {
        auto check_reject = [](auto mutator, const char* expected) {
            auto in = make_valid_input(32768, 0);
            mutator(in);
            auto p = plan_paired_32k(in);
            assert(!p.eligible);
            assert(std::strcmp(p.reject_reason, expected) == 0);
        };
        check_reject([](auto& x) { x.feature_enabled = false; }, "flag_off");
        check_reject([](auto& x) { x.cluster_agreed_ready = false; }, "scratch_not_ready");
        check_reject([](auto& x) { x.world_size = 1; }, "world_size");
        check_reject([](auto& x) { x.sp_prefill_enabled = false; }, "sp_prefill_off");
        check_reject([](auto& x) { x.max_prefill_chunk = 8192; }, "chunk_not_16k");
        check_reject([](auto& x) { x.resident_decoders = 1; }, "decoders_active");
        check_reject([](auto& x) { x.other_prefill_queued = true; }, "prefill_queue_nonempty");
        check_reject([](auto& x) { x.slice_active = true; }, "slice_active");
        check_reject([](auto& x) { x.batch_prefill_multi = true; }, "batched_multi_req");
        check_reject([](auto& x) { x.is_resume_first_chunk = true; }, "resume_first_chunk");
        check_reject([](auto& x) { x.ced_prefill_enabled = false; }, "ced_off");
        check_reject([](auto& x) { x.cdfp16_enabled = true; }, "cdfp16_on");
        check_reject([](auto& x) { x.mode4_allowed = false; }, "mode4_disallowed");
        check_reject([](auto& x) { x.prefill_done = 4096; x.prompt_len = 65536; }, "unaligned_chunk_boundary");
        check_reject([](auto& x) { x.first_chunk_planned = 8192; }, "chunk0_not_full_16k");
        check_reject([](auto& x) { x.has_vision_chunk0 = true; }, "vision_chunk");
        check_reject([](auto& x) { x.has_vision_chunk1 = true; }, "vision_chunk");
    }

    std::printf("[PASS] test_planner_and_odd_tail_fallback\n");
}

void test_cluster_vote_p0_3_hardening() {
    const uint64_t tag = step_agreement_tag(8192, 8192, 8192, 8192, 11ULL, 22ULL, 33ULL, 44ULL, 55ULL);
    assert(tag != 0ULL);
    // Collision-free FNV-1a folding: extra_agree and w2_fallback changes never cancel.
    assert(step_agreement_tag(8192, 8192, 8192, 8192, 11ULL, 22ULL, 33ULL, 44ULL, 56ULL) != tag);
    assert(step_agreement_tag(8192, 8192, 8192, 8192, 11ULL, 22ULL, 44ULL, 33ULL, 55ULL) != tag);

    // 1. Unanimous acceptance with matching geometry.
    {
        const uint64_t recv[4] = {tag, tag, tag, tag};
        const auto res = evaluate_cluster_vote(recv, 4, true, tag, true);
        assert(res.accepted && res.transport_ok);
    }

    // 2. P0-3 REGRESSION: Unanimous rejection (all 4 ranks send 0ULL) MUST NEVER authorize!
    {
        const uint64_t recv_zero[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        const auto r1 = evaluate_cluster_vote(recv_zero, 4, false, 0ULL, true);
        assert(!r1.accepted && r1.transport_ok);
        const auto r2 = evaluate_cluster_vote(recv_zero, 4, false, kBootAgreeTag, true);
        assert(!r2.accepted && r2.transport_ok);
        const auto r3 = evaluate_cluster_vote(recv_zero, 4, true, 0ULL, true);
        assert(!r3.accepted && std::strcmp(r3.reason, "zero_tag_forbidden") == 0);
    }

    // 3. Every individual rejecting rank (r = 0, 1, 2, 3).
    for (int bad_r = 0; bad_r < 4; ++bad_r) {
        uint64_t recv[4] = {tag, tag, tag, tag};
        recv[bad_r] = 0ULL;
        const auto res = evaluate_cluster_vote(recv, 4, true, tag, true);
        assert(!res.accepted && res.transport_ok && std::strcmp(res.reason, "peer_rejected") == 0);
    }

    // 4. Mismatched geometry on any rank (r = 0, 1, 2, 3).
    for (int bad_r = 0; bad_r < 4; ++bad_r) {
        uint64_t recv[4] = {tag, tag, tag, tag};
        recv[bad_r] = tag ^ 1ULL;
        const auto res = evaluate_cluster_vote(recv, 4, true, tag, true);
        assert(!res.accepted && res.transport_ok && std::strcmp(res.reason, "geometry_mismatch") == 0);
    }

    // 5. Transport failure.
    {
        const uint64_t recv[4] = {tag, tag, tag, tag};
        const auto res = evaluate_cluster_vote(recv, 4, true, tag, false);
        assert(!res.accepted && !res.transport_ok && std::strcmp(res.reason, "transport_fault") == 0);
    }

    // 6. Startup protocol tag bumped to v3 for FNV-1a vote + agreed decoupled W2 TX plan.
    static_assert(kStartupProtoTag == 0x5033324B00000003ULL, "P32K startup proto tag must be v3");
    assert(kStartupProtoTag != 0x5033324B00000002ULL);

    std::printf("[PASS] test_cluster_vote_p0_3_hardening\n");
}

void test_scratch_budget_and_ram_floor() {
    // 1. Actual DS-4.1 TP4 encoder dimensions: inter_rank=576, enc_shared_inter_max=576 (streamed 2x16K Engram).
    static_assert(kEngramHeadsPerLayer == 24, "DS-4.1 Engram uses 24 heads/layer");
    const auto sb = compute_scratch_bytes(kFullChunkTokens, ds41::kMoeInterPerRank, ds41::kMoeInterPerRank);

    const uint64_t dev_mib  = sb.total_device_mib();
    const uint64_t tot_mib  = sb.total_mib();
    const uint64_t peak_mib = sb.boot_peak_mib();
    std::printf("[INFO] paired_32k scratch (enc_sh=576, streamed 2x16K Engram [24 heads/L, 0 extra pinned slab]):\n"
                "       device=%llu MiB (%.2f MiB), host_meta=%.2f MiB, steady_total=%llu MiB (%.2f MiB), "
                "boot_peak=%llu MiB (transient=%llu MiB), hard_cap=%llu MiB\n",
                static_cast<unsigned long long>(dev_mib),
                static_cast<double>(sb.total_device_bytes) / (1024.0 * 1024.0),
                static_cast<double>(sb.engram_host_extra) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(tot_mib),
                static_cast<double>(sb.total_with_host_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(peak_mib),
                static_cast<unsigned long long>(sb.transient_swap_mib()),
                static_cast<unsigned long long>(kMaxExtraScratchBudgetMiB));

    // Steady total MUST be well below 190 MiB design target AND 200 MiB hard cap!
    assert(dev_mib >= 150ULL && dev_mib <= 170ULL);
    assert(tot_mib >= 165ULL && tot_mib <= 175ULL);
    assert(sb.within_hard_cap());
    assert(tot_mib <= kMaxExtraScratchBudgetMiB);
    assert(peak_mib == sb.bytes_to_ceil_mib(sb.total_with_host_bytes + sb.transient_swap_bytes));

    // 2. P0-5 runtime-derived dimension check: wide shared width (e.g. hypothetical 3072) MUST fail hard cap!
    {
        const auto sb_wide = compute_scratch_bytes(kFullChunkTokens, ds41::kMoeInterPerRank, 3072);
        assert(!sb_wide.within_hard_cap());
        assert(!sb_wide.fits_ram_floor(65536ULL, 3072ULL, true));
    }

    // 3. P1-2: Zero agreed MemAvailable (transport/probe failure) MUST ALWAYS reject!
    assert(!sb.fits_ram_floor(0ULL, 0ULL, false));
    assert(!sb.fits_ram_floor(0ULL, 3072ULL, true));

    // 4. Exact steady AND transactional boot-peak RAM floor boundaries.
    assert(!sb.fits_ram_floor(kHardMinFreeRamMiB + tot_mib - 1ULL, 0ULL, false));
    assert(sb.fits_ram_floor(kHardMinFreeRamMiB + tot_mib, 0ULL, false));
    assert(!sb.fits_ram_floor(kHardMinFreeRamMiB + peak_mib - 1ULL, 2048ULL, true)); // hard floor 3072 overrides 2048!
    assert(sb.fits_ram_floor(kHardMinFreeRamMiB + peak_mib, 2048ULL, true));
    assert(!sb.fits_ram_floor(4096ULL + peak_mib - 1ULL, 4096ULL, true));
    assert(sb.fits_ram_floor(4096ULL + peak_mib, 4096ULL, true));

    std::printf("[PASS] test_scratch_budget_and_ram_floor\n");
}

void test_ag_split4_resolution() {
    constexpr int32_t stride = ds41::pingpong::kSpMoeAgRowBytes; // 5376 B
    for (int32_t m2 : {8193, 12287, 16384}) {
        const int32_t m1 = 16384;
        const int32_t ma1 = 8192;
        const int32_t ma2 = ((m2 / 2) & ~3);

        const uint8_t* base = reinterpret_cast<const uint8_t*>(0x10000000ULL);
        AgSplit4 s{};
        s.ptr[0] = base + 0x00000000ULL;
        s.ptr[1] = base + 0x08000000ULL;
        s.ptr[2] = base + 0x10000000ULL;
        s.ptr[3] = base + 0x18000000ULL;
        s.off[0] = ma1;
        s.off[1] = m1;
        s.off[2] = m1 + ma2;
        s.stride = stride;

        std::set<const uint8_t*> seen;
        for (int32_t tok = 0; tok < m1 + m2; ++tok) {
            const uint8_t* p = s.resolve(tok);
            const uint8_t* expect = nullptr;
            if (tok < ma1) expect = s.ptr[0] + static_cast<size_t>(tok) * stride;
            else if (tok < m1) expect = s.ptr[1] + static_cast<size_t>(tok - ma1) * stride;
            else if (tok < m1 + ma2) expect = s.ptr[2] + static_cast<size_t>(tok - m1) * stride;
            else expect = s.ptr[3] + static_cast<size_t>(tok - (m1 + ma2)) * stride;
            assert(p == expect);
            assert(seen.insert(p).second);
        }
        assert(static_cast<int32_t>(seen.size()) == m1 + m2);
    }
    std::printf("[PASS] test_ag_split4_resolution\n");
}

void test_w1w3_pipe_gate() {
    using namespace ds41::prefill_w1w3_p24d;
    // On by default since v0.14.0. Anything but "1" turns it off.
    for (const char* v : {static_cast<const char*>(nullptr), "", "1"}) assert(parse_w1w3_pipe(v));
    for (const char* v : {"0", "2", "1x", "true"}) assert(!parse_w1w3_pipe(v));

    constexpr int kCap = 4096 * 6; // p16a_work_cap_ at I_rank = 576
    for (int m : {24577, 32767, 32768}) {
        assert(use_p43a(m, 5120, 576, false, 1, -1));
        assert(use_w1w3_pipe(m, true, false, true, true, kCap, 48));
        // The ticket needs a slot past the longest queue the scan can emit.
        const int longest = compute_max_work_items(m, 576);
        assert(!use_w1w3_pipe(m, true, false, true, true, longest, 48));
        assert(use_w1w3_pipe(m, true, false, true, true, longest + 1, 48));
    }
    assert(!use_w1w3_pipe(32768, false, false, true, true, kCap, 48)); // not the P43A queue
    assert(!use_w1w3_pipe(32768, true, true, true, true, kCap, 48));   // sized tail queues
    assert(!use_w1w3_pipe(32768, true, false, true, false, kCap, 48)); // no K64 maps
    assert(!use_w1w3_pipe(32768, true, false, true, true, kCap, 0));
    assert(!use_w1w3_pipe(32768, true, false, false, true, kCap, 48)); // kernel not configured

    // Width 768: four N panels, so a longer queue. p16a_work_cap_ grows with the width.
    constexpr int kCap768 = 4096 * 8;
    for (int m : {24577, 32767, 32768}) {
        const int longest = compute_max_work_items(m, 768);
        assert(longest == compute_max_work_items(m, 576) / 3 * 4);
        assert(use_w1w3_pipe(m, true, false, true, true, kCap768, 48, 768));
        assert(!use_w1w3_pipe(m, true, false, true, true, longest, 48, 768));
        assert(use_w1w3_pipe(m, true, false, true, true, longest + 1, 48, 768));
    }
    assert(use_w1w3_pipe(32768, true, false, true, true, 1 << 20, 48, 1152));
    for (int other : {512, 672, 2304}) assert(!use_w1w3_pipe(32768, true, false, true, true, 1 << 20, 48, other));
    std::printf("[PASS] test_w1w3_pipe_gate\n");
}

// Eligible single-chunk sizes (M >= kPipeSingleMinRows = 14,336) and odd tails.
constexpr int kSingleRows[] = {14336, 14337, 15463, 16383, 16384};

void test_w1w3_pipe_single_gate() {
    using namespace ds41::prefill_w1w3_p24d;
    // On by default since v0.15.0. Anything but "1" turns it off.
    for (const char* v : {static_cast<const char*>(nullptr), "", "1"}) assert(parse_w1w3_pipe_single(v));
    for (const char* v : {"0", "2", "1x", "true"}) assert(!parse_w1w3_pipe_single(v));
    // The switch of the paired path keeps its meaning.
    assert(!parse_w1w3_pipe("2"));

    constexpr int kCap = 4096 * 6;
    for (int m : kSingleRows) {
        assert(use_p43a(m, 5120, 576, false, 1, -1));
        // Unsized queues only: sized ones end far below the smallest chunk.
        assert(!ds41::p41h::encoder_sized(m, true, -1, ds41::p41h::sized_max_m(nullptr)));
        assert(use_w1w3_pipe_single(true, m, true, true, false, true, true, kCap, 48));
        assert(!use_w1w3_pipe_single(false, m, true, true, false, true, true, kCap, 48)); // not requested
        assert(!use_w1w3_pipe_single(true, m, false, true, false, true, true, kCap, 48)); // no ready queue
        assert(!use_w1w3_pipe_single(true, m, true, false, false, true, true, kCap, 48)); // not the P43A queue
        assert(!use_w1w3_pipe_single(true, m, true, true, true, true, true, kCap, 48));   // sized tail queues
        assert(!use_w1w3_pipe_single(true, m, true, true, false, false, true, kCap, 48)); // kernel not configured
        assert(!use_w1w3_pipe_single(true, m, true, true, false, true, false, kCap, 48)); // no K64 maps
        assert(!use_w1w3_pipe_single(true, m, true, true, false, true, true, kCap, 0));
        // The ticket needs a slot past the longest queue.
        const int longest = compute_max_work_items(m, 576);
        assert(!use_w1w3_pipe_single(true, m, true, true, false, true, true, longest, 48));
        assert(use_w1w3_pipe_single(true, m, true, true, false, true, true, longest + 1, 48));
        assert(use_w1w3_pipe_single(true, m, true, true, false, true, true, 4096 * 8, 48, 768));
        assert(!use_w1w3_pipe_single(true, m, true, true, false, true, true, compute_max_work_items(m, 768), 48, 768));
        assert(!use_w1w3_pipe_single(true, m, true, true, false, true, true, 1 << 20, 48, 2304)); // no such kernel
    }
    assert(compute_max_work_items(16384, 576) == 4224);
    for (int m : {128, 4096, 7168, 8192, 12288, 14335}) assert(!use_w1w3_pipe_single(true, m, true, true, false, true, true, kCap, 48));

    // Every eligible single-chunk size runs under Mode 4 (Hybrid16kW1W3).
    ds41::pingpong::PingPongConfig cfg;
    cfg.worst_rank_free_mib = 65536;
    for (int m : {14336, 15463, 16384}) {
        cfg.total_tokens = m;
        const auto mode = ds41::pingpong::select_pingpong_mode(cfg).selected_mode;
        assert(mode == ds41::pingpong::PingPongMode::kHybrid16kW1W3);
    }
    std::printf("[PASS] test_w1w3_pipe_single_gate\n");
}

// One chunk through AgSplit4: every row resolves to the address that P24D reads, once, inside its half.
void test_single_chunk_split() {
    using ds41::prefill_w1w3_p24d::single_chunk_split;
    constexpr int kStride = 5376;
    const auto* a = reinterpret_cast<const uint8_t*>(uintptr_t{1} << 32);
    const auto* b = reinterpret_cast<const uint8_t*>(uintptr_t{1} << 36);
    for (int m : kSingleRows) {
        const auto sym = ds41::pingpong::compute_microbatch_split(m), asym = ds41::pingpong::compute_h16_asymmetric_split(m);
        assert(sym.valid && asym.valid);
        for (int ma : {sym.a_tokens, asym.a_tokens, 128, m - 128}) {
            const AgSplit4 s = single_chunk_split(a, b, ma, m, kStride);
            assert(s.stride == kStride && s.off[0] == ma && s.off[1] == m && s.off[2] == m);
            for (int r = 0; r < m; ++r) {
                const uint8_t* p = s.resolve(r);
                assert(p == ds41::prefill_moe_tma::split_ag_row(a, b, r, ma, kStride));
                assert(p == (r < ma ? a + size_t(r) * kStride : b + size_t(r - ma) * kStride)); // so each row once
            }
            assert(s.resolve(ma - 1) + kStride == a + size_t(ma) * kStride);
            assert(s.resolve(m - 1) + kStride == b + size_t(m - ma) * kStride);
        }
    }
    std::printf("[PASS] test_single_chunk_split\n");
}

// The kernel holds all SMs, so nothing of comm_stream_ may run beside it. Before the pass, stream_
// waits for the last AllGather. After the launch, comm_stream_ waits for the pass, ahead of the TX
// reservation that Mode 1 and the coupled Mode 4 paths queue next.
void test_w1w3_pipe_single_comm_fence() {
    std::ifstream in("src/runtime/28_prefill_pingpong.cuh");
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto need = [&](const std::string& what, size_t from, size_t to) {
        const size_t at = src.find(what, from);
        if (at == std::string::npos || at >= to) {
            std::fprintf(stderr, "FAIL: 28_prefill_pingpong.cuh: '%s' is missing or out of order\n", what.c_str());
            std::exit(1);
        }
        return at;
    };
    const std::string launch = "p24d::launch_prefill_moe_w1w3_pipe(", call = "launch_unified_tma_w1w3(max_tiles, a4_mt)";
    const size_t at = need(launch, 0, src.size());
    assert(src.find(launch, at + 1) == std::string::npos); // the only launch in this file
    const size_t end = need("launch_prefill_moe_w1w3_p24d(", at, src.size());
    const size_t rec = need("cudaEventRecord(mbB.ev_ready, stream_)", at, end);
    need("cudaStreamWaitEvent(comm_stream_, mbB.ev_ready, 0)", rec, end);
    int calls = 0;
    for (size_t c = src.find(call); c != std::string::npos; c = src.find(call, c + 1), ++calls) {
        // Nothing enters comm_stream_ between the wait for AllGather B and the launch.
        const size_t wait = src.rfind("cudaStreamWaitEvent(stream_, mbB.ev_comm, 0)", c);
        assert(wait != std::string::npos && wait > end);
        const size_t comm = src.find("comm_stream_", wait);
        assert(comm == std::string::npos || comm > c);
        need("w2_direct_mr_reserve_tx(", c, src.size());
        assert(src.compare(c - 5, 5, "if (!") == 0); // a failed launch or fence ends the prefill
    }
    assert(calls == 2);
    std::printf("[PASS] test_w1w3_pipe_single_comm_fence\n");
}

// All warps of a warpgroup must execute the same setmaxnreg instruction. The
// scout and the loaders are one warpgroup, so there is one release, ahead of
// the branch that separates them.
void test_w1w3_pipe_setmaxnreg() {
    std::ifstream in("include/ds41_prefill_w1w3_pipe.cuh");
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string dec = "p24d_setmaxnreg_dec<", scout = "if (tid >= 384 + 32 * kPipeLoaders) {";
    const size_t at = src.find("if (tid >= 384) detail::" + dec), split = src.find(scout);
    if (at == std::string::npos || split == std::string::npos || at > split || src.find(dec) != src.rfind(dec)) {
        std::fprintf(stderr, "FAIL: scout and loaders need one common setmaxnreg.dec\n");
        std::exit(1);
    }
    std::printf("[PASS] test_w1w3_pipe_setmaxnreg\n");
}

void test_engram_4way_bijection_and_validation() {
    // Reject invalid splits (P1-5).
    assert(!(Paired32kEngramSplit{8192, 4096, 16384, 8192}.valid()));   // m1 != 16384
    assert(!(Paired32kEngramSplit{16384, 8190, 16384, 8192}.valid()));  // ma1 % 4 != 0
    assert(!(Paired32kEngramSplit{16384, 8192, 8192, 4096}.valid()));   // m2 < 8193
    assert(!(Paired32kEngramSplit{16384, 8192, 16385, 8192}.valid()));  // m2 > 16384
    assert(!(Paired32kEngramSplit{16384, 8192, 16384, 8190}.valid()));  // ma2 % 4 != 0
    assert(!(Paired32kEngramSplit{16384, 8192, 16384, 16384}.valid())); // ma2 >= m2

    for (int32_t m2 : {8193, 9001, 12287, 12288, 16383, 16384}) {
        const int32_t m1 = 16384;
        const int32_t ma1 = 8192;
        const int32_t ma2 = ((m2 / 2) & ~3);
        const int32_t m_total = m1 + m2;
        const int32_t m_sp_stride = (m_total + 3) / 4;

        Paired32kEngramSplit sp{m1, ma1, m2, ma2};
        assert(sp.valid());
        assert(sp.total_tokens() == m_total);

        int32_t sum_rows = 0;
        for (int32_t r = 0; r < 4; ++r) {
            const int32_t sr = sp.sp_rows_for_rank(r);
            assert(sr >= 0 && sr <= m_sp_stride);
            sum_rows += sr;
        }
        assert(sum_rows == m_total);

        std::array<std::vector<int32_t>, 4> rank_to_tok;
        for (int32_t r = 0; r < 4; ++r) {
            rank_to_tok[static_cast<size_t>(r)].assign(static_cast<size_t>(sp.sp_rows_for_rank(r)), -1);
        }
        for (int32_t tok = 0; tok < m_total; ++tok) {
            uint32_t q = 99u, lm = 999999u;
            sp.map_tok(static_cast<uint32_t>(tok), q, lm);
            assert(q < 4u);
            assert(static_cast<int32_t>(lm) < sp.sp_rows_for_rank(static_cast<int32_t>(q)));
            assert(rank_to_tok[q][lm] == -1);
            rank_to_tok[q][lm] = tok;
        }
        const std::array<std::pair<int32_t, int32_t>, 4> halves = {{
            {0, ma1}, {ma1, m1 - ma1}, {m1, ma2}, {m1 + ma2, m2 - ma2},
        }};
        for (int32_t r = 0; r < 4; ++r) {
            int32_t covered = 0;
            for (const auto& [m0, mc] : halves) {
                const auto sl = sp.fetch_slice(m0, mc, r);
                assert(sl.eff_sp_row_off >= m0 && sl.eff_sp_row_off + sl.eff_sp_rows <= m0 + mc);
                for (int32_t i = 0; i < sl.eff_sp_rows; ++i) {
                    const int32_t tok = sl.eff_sp_row_off + i;
                    const size_t lm = sl.sparse_buf_row_base + static_cast<size_t>(i);
                    assert(rank_to_tok[static_cast<size_t>(r)][lm] == tok);
                }
                covered += sl.eff_sp_rows;
            }
            assert(covered == sp.sp_rows_for_rank(r));
        }
    }
    std::printf("[PASS] test_engram_4way_bijection_and_validation\n");
}

template <int32_t I_rank>
void verify_csr4_and_w1w3_worklist(int32_t m1, int32_t m2, bool skewed_hotspot) {
    constexpr int32_t E = ds41::kNumRoutedExperts; // 384
    constexpr int32_t K = ds41::kTopK;             // 6
    const int32_t ma1 = 8192;
    const int32_t mb1 = m1 - ma1;
    const int32_t ma2 = ((m2 / 2) & ~3);
    const int32_t mb2 = m2 - ma2;
    const int32_t m_total = m1 + m2;

    std::vector<int32_t> topk_idx(static_cast<size_t>(m_total) * K);
    std::vector<float>   topk_w(static_cast<size_t>(m_total) * K);

    uint64_t rng = skewed_hotspot ? 0x123456789ABCDEF1ULL : 0xCAFEBABE00001337ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };
    for (int32_t t = 0; t < m_total; ++t) {
        std::array<int32_t, K> picked{};
        for (int32_t k = 0; k < K; ++k) {
            int32_t e = 0;
            if (skewed_hotspot && k == 0 && (t % 3 != 0)) {
                e = 7;
            } else {
                for (;;) {
                    e = static_cast<int32_t>(next_u64() % E);
                    bool dup = false;
                    for (int32_t j = 0; j < k; ++j) if (picked[static_cast<size_t>(j)] == e) dup = true;
                    if (!dup) break;
                }
            }
            picked[static_cast<size_t>(k)] = e;
            topk_idx[static_cast<size_t>(t) * K + static_cast<size_t>(k)] = e;
            topk_w[static_cast<size_t>(t) * K + static_cast<size_t>(k)] =
                static_cast<float>(k + 1) * 0.1f + static_cast<float>(t & 7) * 0.001f;
        }
    }

    const int32_t* e_a1 = topk_idx.data();
    const int32_t* e_b1 = topk_idx.data() + static_cast<size_t>(ma1) * K;
    const int32_t* e_a2 = topk_idx.data() + static_cast<size_t>(m1) * K;
    const int32_t* e_b2 = topk_idx.data() + static_cast<size_t>(m1 + ma2) * K;
    const float*   w_a1 = topk_w.data();
    const float*   w_b1 = topk_w.data() + static_cast<size_t>(ma1) * K;
    const float*   w_a2 = topk_w.data() + static_cast<size_t>(m1) * K;
    const float*   w_b2 = topk_w.data() + static_cast<size_t>(m1 + ma2) * K;

    const auto csr4 = build_csr4_reference(e_a1, w_a1, ma1, e_b1, w_b1, mb1, e_a2, w_a2, ma2, e_b2, w_b2, mb2);
    assert(csr4.num_active > 0 && csr4.num_active <= E);
    assert(csr4.offs[static_cast<size_t>(csr4.num_active)] == m_total * K);

    using Entry = std::tuple<int32_t, float, uint8_t>;
    std::vector<std::vector<Entry>> ref_a1(E), ref_b1(E), ref_a2(E), ref_b2(E);
    for (int32_t t = 0; t < m_total; ++t) {
        for (int32_t s = 0; s < K; ++s) {
            const int32_t e = topk_idx[static_cast<size_t>(t) * K + static_cast<size_t>(s)];
            const float w = topk_w[static_cast<size_t>(t) * K + static_cast<size_t>(s)];
            if (t < ma1) ref_a1[static_cast<size_t>(e)].emplace_back(t, w, static_cast<uint8_t>(s));
            else if (t < m1) ref_b1[static_cast<size_t>(e)].emplace_back(t, w, static_cast<uint8_t>(s));
            else if (t < m1 + ma2) ref_a2[static_cast<size_t>(e)].emplace_back(t - m1, w, static_cast<uint8_t>(s));
            else ref_b2[static_cast<size_t>(e)].emplace_back(t - m1, w, static_cast<uint8_t>(s));
        }
    }

    int32_t prev_e = -1;
    for (int32_t ei = 0; ei < csr4.num_active; ++ei) {
        const int32_t e = csr4.active_exp[static_cast<size_t>(ei)];
        assert(e > prev_e && e < E);
        prev_e = e;

        const int32_t s0 = csr4.offs[static_cast<size_t>(ei)];
        const int32_t b1 = csr4.b1[static_cast<size_t>(ei)];
        const int32_t a2 = csr4.a2[static_cast<size_t>(ei)];
        const int32_t b2 = csr4.b2[static_cast<size_t>(ei)];
        const int32_t s1 = csr4.offs[static_cast<size_t>(ei + 1)];
        assert(s0 <= b1 && b1 <= a2 && a2 <= b2 && b2 <= s1);

        auto check_seg = [&](int32_t lo, int32_t hi, int32_t tok_sub, const std::vector<Entry>& ref) {
            assert(hi - lo == static_cast<int32_t>(ref.size()));
            for (int32_t i = 0; i < hi - lo; ++i) {
                const int32_t idx = lo + i;
                const Entry got{csr4.expert_rows[static_cast<size_t>(idx)] - tok_sub,
                                csr4.pair_rw[static_cast<size_t>(idx)],
                                csr4.pair_slot[static_cast<size_t>(idx)]};
                assert(got == ref[static_cast<size_t>(i)]);
            }
        };
        check_seg(s0, b1, 0,  ref_a1[static_cast<size_t>(e)]);
        check_seg(b1, a2, 0,  ref_b1[static_cast<size_t>(e)]);
        check_seg(a2, b2, m1, ref_a2[static_cast<size_t>(e)]);
        check_seg(b2, s1, m1, ref_b2[static_cast<size_t>(e)]);
    }

    namespace p24d = ds41::prefill_w1w3_p24d;
    constexpr int32_t kWorkCap = 4096 * (I_rank / 96);
    constexpr int32_t kPanels = p24d::compute_n_tiles_192(I_rank);
    assert(p24d::kP43aMaxM == 32768);
    assert(p24d::use_p43a(m_total, ds41::kHiddenSize, I_rank, false, 1, -1));
    assert(p24d::can_use_w1w3_p24d(
        m_total, ds41::kHiddenSize, I_rank, true, false, -1, 0x1000u, 0x2000u, true, kWorkCap));
    assert(p24d::compute_max_work_items(m_total, I_rank) <= kWorkCap);

    int32_t total_m_tiles = 0;
    int32_t p43_total_packed = 0;
    std::vector<int32_t> p43_begin(static_cast<size_t>(csr4.num_active), 0);
    for (int32_t ei = 0; ei < csr4.num_active; ++ei) {
        const int32_t cnt = csr4.offs[static_cast<size_t>(ei + 1)] - csr4.offs[static_cast<size_t>(ei)];
        total_m_tiles += (cnt + 95) / 96;
        p43_begin[static_cast<size_t>(ei)] = p43_total_packed;
        p43_total_packed += p24d::p43a_count(cnt);
    }
    assert((p43_total_packed & 65535) + (p43_total_packed >> 16) == total_m_tiles);
    const int32_t p43_blocks = p24d::p43a_blocks<I_rank>(p43_total_packed);
    assert(p43_blocks == total_m_tiles * kPanels && p43_blocks <= kWorkCap);

    std::vector<p24d::P24dWorkItem> p43_items(static_cast<size_t>(p43_blocks), p24d::P24dWorkItem{-999, 0xFFFF, 0xFFFF});
    for (int32_t ei = 0; ei < csr4.num_active; ++ei) {
        const int32_t cnt = csr4.offs[static_cast<size_t>(ei + 1)] - csr4.offs[static_cast<size_t>(ei)];
        p24d::emit_p43a<I_rank>(ei, cnt, p43_begin[static_cast<size_t>(ei)], p43_total_packed, p43_blocks, p43_items.data());
    }
    std::set<std::tuple<int32_t, int32_t, int32_t>> covered_p43;
    for (int32_t i = 0; i < p43_blocks; ++i) {
        const auto& it = p43_items[static_cast<size_t>(i)];
        assert(it.ei < csr4.num_active && it.nt < kPanels);
        const int32_t cnt = csr4.offs[static_cast<size_t>(it.ei + 1)] - csr4.offs[static_cast<size_t>(it.ei)];
        assert(it.m_off >= 0 && it.m_off < cnt && (it.m_off % 96) == 0);
        assert(covered_p43.insert({it.ei, it.m_off, it.nt}).second);
    }
    assert(static_cast<int32_t>(covered_p43.size()) == p43_blocks);

    std::vector<p24d::P24dWorkItem> w96_items(static_cast<size_t>(kWorkCap));
    const int32_t w96_count = p24d::build_work_96(
        csr4.offs.data(), csr4.num_active, p24d::compute_n_tiles_192(I_rank),
        kWorkCap, false, w96_items.data(), 1);
    assert(w96_count == total_m_tiles * kPanels);
    std::set<std::tuple<int32_t, int32_t, int32_t>> covered_w96;
    for (int32_t i = 0; i < w96_count; ++i) {
        const auto& it = w96_items[static_cast<size_t>(i)];
        assert(covered_w96.insert({it.ei, it.m_off & ~3, it.nt}).second);
    }
    assert(covered_w96 == covered_p43);
}

void test_csr4_and_worklists() {
    for (int32_t m2 : {16384, 8193})
        for (bool skewed : {false, true}) {
            verify_csr4_and_w1w3_worklist<576>(16384, m2, skewed); // world_size 4
            verify_csr4_and_w1w3_worklist<768>(16384, m2, skewed); // world_size 3
        }
    std::printf("[PASS] test_csr4_and_worklists\n");
}

void test_step_agreement_tag_p1_5() {
    const uint64_t g1 = pack_w2_half_transport(true, 10, 2048, 0u, false);
    const uint64_t g2 = pack_w2_half_transport(true, 10, 1025, 8u, false);
    const uint64_t base = step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL, g1, g2);
    assert(base != 0ULL);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL, g1, g2) == base);
    assert(step_agreement_tag(8188, 8196, 4096, 4097, 0x11223344ULL, 0x55667788ULL, g1, g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4098, 0x11223344ULL, 0x55667788ULL, g1, g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223345ULL, 0x55667788ULL, g1, g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667789ULL, g1, g2) != base);
    // Any W2 transport fallback difference (dmr_valid, bands, q_rows, pad_mask, resw2) changes agreement!
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL,
                              pack_w2_half_transport(false, 10, 2048, 0u, false), g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL,
                              pack_w2_half_transport(true, 20, 2048, 0u, false), g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL,
                              pack_w2_half_transport(true, 10, 2048, 0u, true), g2) != base);
    assert(step_agreement_tag(8192, 8192, 4096, 4097, 0x11223344ULL, 0x55667788ULL,
                              g1, pack_w2_half_transport(true, 10, 1025, 0u, false)) != base);
    std::printf("[PASS] test_step_agreement_tag_p1_5\n");
}

void test_monotonic_layer_gen_p0_5() {
    MonotonicLayerGen gen{};
    uint64_t seen[2] = {0ULL, 0ULL};

    // Exact Round-2 deadlock reproduction: C0 (both) -> C1_L1 -> C1_L14 -> next_lookahead (both)!
    const uint64_t g_c0 = gen.publish_both();
    assert(g_c0 == 1ULL);
    assert(gen.layer[0] != seen[0] && gen.layer[1] != seen[1]);
    seen[0] = gen.layer[0];
    seen[1] = gen.layer[1];

    const uint64_t g_c1_l1 = gen.publish_layer(0);
    assert(g_c1_l1 == 2ULL);
    assert(gen.layer[0] != seen[0] && gen.layer[1] == seen[1]);
    seen[0] = gen.layer[0];

    const uint64_t g_c1_l14 = gen.publish_layer(1);
    assert(g_c1_l14 == 3ULL);
    assert(gen.layer[0] == seen[0] && gen.layer[1] != seen[1]);
    seen[1] = gen.layer[1];

    // Next lookahead (40K tail / 64K second pair) MUST wake BOTH workers (strictly > seen[0] and seen[1])!
    const uint64_t g_la = gen.publish_both();
    assert(g_la == 4ULL);
    assert(gen.layer[0] != seen[0] && gen.layer[1] != seen[1]);
    assert(gen.layer[0] > seen[0] && gen.layer[1] > seen[1]);
    seen[0] = gen.layer[0];
    seen[1] = gen.layer[1];

    // Abort after C1_L1 (L14 never relaunched), followed by next batch (both): BOTH workers MUST wake!
    const uint64_t g_l1_only = gen.publish_layer(0);
    assert(g_l1_only == 5ULL);
    assert(gen.layer[0] != seen[0] && gen.layer[1] == seen[1]);
    seen[0] = gen.layer[0];

    const uint64_t g_next = gen.publish_both();
    assert(g_next == 6ULL);
    assert(gen.layer[0] != seen[0] && gen.layer[1] != seen[1]);
    seen[0] = gen.layer[0];
    seen[1] = gen.layer[1];

    // 10,000 random interleaved joint/single publications: ZERO collisions ever!
    std::mt19937 rng(20261220u);
    for (int step = 0; step < 10000; ++step) {
        const int op = static_cast<int>(rng() % 3u);
        if (op == 0) {
            const uint64_t g = gen.publish_both();
            assert(g > seen[0] && g > seen[1]);
            assert(gen.layer[0] != seen[0] && gen.layer[1] != seen[1]);
            seen[0] = gen.layer[0];
            seen[1] = gen.layer[1];
        } else {
            const int li = op - 1;
            const uint64_t g = gen.publish_layer(li);
            assert(g > seen[li]);
            assert(gen.layer[li] != seen[li] && gen.layer[1 - li] == seen[1 - li]);
            seen[li] = gen.layer[li];
        }
    }
    std::printf("[PASS] test_monotonic_layer_gen_p0_5\n");
}

void test_wire_lookahead_validation_p1_5() {
    constexpr int32_t kSlots = ds41::kMaxSlots;
    constexpr int32_t kBatch = 16384;
    constexpr int32_t kCtx   = ds41::kMaxCtx;

    // Valid single-chunk lookahead (split & non-split).
    assert(validate_lookahead_hdr(0, 16384, 16384, 1u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(validate_lookahead_hdr(0, 16384,  2048, 0u,    0, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 18432u));

    // Valid paired-32K lookahead (40K tail and 64K second pair).
    assert(validate_lookahead_hdr(2, 32768,  7232, 1u, 3584, 0u, kSlots, kBatch, kCtx, true, 4u, 2, 0, 32768, 40000u));
    assert(validate_lookahead_hdr(2, 32768, 16384, 1u, 9344, 0u, kSlots, kBatch, kCtx, true, 4u, 2, 0, 32768, 65536u));

    // Reject reserved != 0, bad slot, bad pos, bad next_m, context overflow.
    assert(!validate_lookahead_hdr(0, 32768, 16384, 1u, 9344, 1u, kSlots, kBatch, kCtx, true, 4u, 0, 0, 32768, 65536u));
    assert(!validate_lookahead_hdr(-1, 32768, 16384, 1u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(kSlots, 32768, 16384, 1u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, -1, 16384, 1u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384, 0, 0u, 0, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384, 16385, 1u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, kCtx - 100, 101, 0u, 0, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 0u));

    // Reject inconsistent split metadata.
    assert(!validate_lookahead_hdr(0, 16384, 16384, 2u, 9344, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384, 16384, 1u,    0, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384, 16384, 1u, 16384, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384, 16384, 1u, 9345, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 65536u));
    assert(!validate_lookahead_hdr(0, 16384,  2048, 0u, 1024, 0u, kSlots, kBatch, kCtx, false, 4u, 0, 0, 16384, 18432u));

    // Reject paired-32K lookahead inconsistencies (final pair missing skip_lm_head, slot mismatch, pos mismatch, > prompt_len).
    assert(!validate_lookahead_hdr(2, 32768, 7232, 1u, 3584, 0u, kSlots, kBatch, kCtx, true, 2u, 2, 0, 32768, 40000u));
    assert(!validate_lookahead_hdr(3, 32768, 7232, 1u, 3584, 0u, kSlots, kBatch, kCtx, true, 4u, 2, 0, 32768, 40000u));
    assert(!validate_lookahead_hdr(2, 32760, 7232, 1u, 3584, 0u, kSlots, kBatch, kCtx, true, 4u, 2, 0, 32768, 40000u));
    assert(!validate_lookahead_hdr(2, 32768, 7233, 1u, 3584, 0u, kSlots, kBatch, kCtx, true, 4u, 2, 0, 32768, 40000u));
    std::printf("[PASS] test_wire_lookahead_validation_p1_5\n");
}

void test_c0_coupled_to_c1_decoupled_25088_case() {
    // P0-1 regression: M=25,088 (C0=16,384 -> 8192+8192, C1=8,704 -> 4352+4352)
    // with DS41_W2_DECOUPLED_TX=2, symmetric split, and 4 MiB pairwise threshold:
    // C0 quarter bytes = 4,194,304 (<= 4 MiB -> coupled), C1 quarter bytes = 4,456,448
    // (> 4 MiB -> decoupled). Confirms C0 and C1 can legitimately take mixed coupled ->
    // decoupled TX modes, requiring C1 to wait on C0's ev_w2_rs on stream_ whenever
    // EITHER chunk uses decoupled TX.
    constexpr size_t kMaxQBytes = 12ULL << 20;
    constexpr size_t kPairwise4MiB = 4ULL << 20;
    const auto c0_a = ds41::prefill_p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kMaxQBytes, 0, 0, 0);
    const auto c0_b = ds41::prefill_p16b::plan_w2_direct_mr_bands(8192, ds41::kHiddenSize, kMaxQBytes, 0, 0, 0);
    const auto c1_a = ds41::prefill_p16b::plan_w2_direct_mr_bands(4352, ds41::kHiddenSize, kMaxQBytes, 0, 0, 0);
    const auto c1_b = ds41::prefill_p16b::plan_w2_direct_mr_bands(4352, ds41::kHiddenSize, kMaxQBytes, 0, 0, 0);
    assert(c0_a.valid && c0_b.valid && c1_a.valid && c1_b.valid);
    const bool c0_dec = ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
        2, false, c0_a.valid, c0_a.num_bands, c0_a.q_elems * sizeof(float),
        c0_b.valid, c0_b.num_bands, c0_b.q_elems * sizeof(float),
        kPairwise4MiB, true, 3u);
    const bool c1_dec = ds41::prefill_p24a::can_use_w2_decoupled_tx_split_ab(
        2, false, c1_a.valid, c1_a.num_bands, c1_a.q_elems * sizeof(float),
        c1_b.valid, c1_b.num_bands, c1_b.q_elems * sizeof(float),
        kPairwise4MiB, true, 3u);
    assert(!c0_dec && c1_dec);
    std::printf("[PASS] test_c0_coupled_to_c1_decoupled_25088_case (C0_q=%zu coupled, C1_q=%zu decoupled)\n",
                c0_a.q_elems * sizeof(float), c1_a.q_elems * sizeof(float));
}

void test_28b_unblocked_c1_policies() {
    // 1. Env parser (default ON = 1, explicit 0/false/no/off rolls back, unrecognized fails closed)
    assert(parse_unblocked_c1_env(nullptr));
    assert(parse_unblocked_c1_env(""));
    assert(parse_unblocked_c1_env("1"));
    assert(parse_unblocked_c1_env("true"));
    assert(!parse_unblocked_c1_env("0"));
    assert(!parse_unblocked_c1_env("false"));
    assert(!parse_unblocked_c1_env("off"));

    // 2. Startup agreement digest: distinct for off vs on
    const uint64_t seed = 0x123456789ABCDEF0ULL;
    const uint64_t d0 = mix_28b_unblocked_c1_startup_digest(seed, false);
    const uint64_t d1 = mix_28b_unblocked_c1_startup_digest(seed, true);
    assert(d0 == seed);
    assert(d1 != d0);

    // 3. Disjoint quarter-packed local-Q layout inside d_sub_out_ (0 extra VRAM, <= 8192 rows <= 16384)
    {
        const auto l_full = plan_disjoint_local_q_layout(9344, 7040, 9344, 7040, 16384);
        assert(l_full.valid);
        assert(l_full.a1_row_off == 0u);
        assert(l_full.b1_row_off == 2336u);
        assert(l_full.a2_row_off == 4096u);
        assert(l_full.b2_row_off == 6432u);
        assert(l_full.total_rows == 8192u);
        assert(l_full.total_rows <= 16384u);

        const auto l_odd = plan_disjoint_local_q_layout(9344, 7040, 4096, 4097, 16384);
        assert(l_odd.valid);
        assert(l_odd.a2_row_off == 4096u);
        assert(l_odd.b2_row_off == 5120u);
        assert(l_odd.total_rows == 6145u);

        // Fail-closed when backing d_sub_out_ capacity is too small
        assert(!plan_disjoint_local_q_layout(9344, 7040, 9344, 7040, 8191).valid);
        assert(plan_disjoint_local_q_layout(9344, 7040, 9344, 7040, 8192).valid);
        assert(!plan_disjoint_local_q_layout(0, 7040, 9344, 7040, 16384).valid);
    }

    // 4. Continuous 40-band C0+C1 decoupled schedule & P0-1 2 MiB Staged-RS regression
    {
        for (bool late : {false, true}) {
            for (uint32_t sl : {3u, 4u, 5u, 8u}) {
                assert(ds41::prefill_p24a::verify_w2_decoupled_tx_schedule(20, 20, sl, 0ull, 17ull, late));
            }
        }

        // P0-1 regression: at 2 MiB max_q_bytes with M1=16384 (8192+8192), M2=8193 (4096+4097),
        // wire_a2 is valid while wire_b2 is invalid (Staged RS fallback).
        // Verify chunk_dmr_eligible / can_use_disjoint_local_q reject packed local-Q!
        constexpr size_t kMaxQ2MiB = 2ULL << 20;
        const auto wa2_2m = ds41::prefill_p16b::plan_w2_direct_mr_bands(4096, ds41::kHiddenSize, kMaxQ2MiB, 0, 0, 10);
        const auto wb2_2m = ds41::prefill_p16b::plan_w2_direct_mr_bands(4097, ds41::kHiddenSize, kMaxQ2MiB, 0, 0, 10);
        assert(wa2_2m.valid && !wb2_2m.valid);
        const bool c1_dmr_ok_2m = chunk_dmr_eligible(wa2_2m.valid, wb2_2m.valid);
        assert(!c1_dmr_ok_2m);
        const bool layout_ok_2m = plan_disjoint_local_q_layout(8192, 8192, 4096, 4097, 16384).valid;
        assert(layout_ok_2m);
        assert(!can_use_disjoint_local_q(true,  layout_ok_2m, true, c1_dmr_ok_2m));
        assert( can_use_disjoint_local_q(true,  layout_ok_2m, true, true));
        assert(!can_use_disjoint_local_q(false, layout_ok_2m, true, true));
    }

    std::printf("[PASS] test_28b_unblocked_c1_policies\n");
}

// DS41_PROFILE_PREFILL markers: off by default, one switch under two names, and every stage lands
// in exactly one of wall / compute / wait / comm so the report's sums cover the layer wall.
void test_prefill_profile_stages() {
    using namespace ds41::pp_prof;
    ::unsetenv("DS41_PP_PROFILE");
    ::unsetenv("DS41_PROFILE_PREFILL");
    assert(env_pp_profile_level() == 0);
    ::setenv("DS41_PROFILE_PREFILL", "1", 1);
    assert(env_pp_profile_level() == 1);
    ::setenv("DS41_PP_PROFILE", "3", 1);
    assert(env_pp_profile_level() == 3);
    ::setenv("DS41_PROFILE_PREFILL", "0", 1);
    ::setenv("DS41_PP_PROFILE", "", 1);
    assert(env_pp_profile_level() == 0);
    ::unsetenv("DS41_PP_PROFILE");
    ::unsetenv("DS41_PROFILE_PREFILL");
    assert(profile_level_from_str("-2") == 0 && profile_level_from_str("junk") == 0);

    std::set<std::string> names;
    int waits = 0, comms = 0;
    for (int i = 0; i < kNumStages; ++i) {
        const Stage s = static_cast<Stage>(i);
        const std::string name = stage_name(s);
        assert(name != "unknown" && name != "count" && name.size() <= 16u);
        assert(names.insert(name).second);
        assert(is_wait_stage(s) == (name.rfind("WAIT_", 0) == 0));
        assert(is_comm_stage(s) == (name.rfind("COMM_", 0) == 0));
        waits += is_wait_stage(s);
        comms += is_comm_stage(s);
    }
    assert(waits == 8 && comms == 4);
    assert(!is_wait_stage(Stage::kLayerWall) && !is_comm_stage(Stage::kLayerWall));
    // The report sums [1, kCommKvAg) into the wall, so comm stages have to stay last.
    for (int i = 0; i < kNumStages; ++i) {
        assert(is_comm_stage(static_cast<Stage>(i)) == (i >= static_cast<int>(Stage::kCommKvAg)));
    }
    std::printf("[PASS] test_prefill_profile_stages\n");
}

} // namespace

int main() {
    test_env_parsing();
    test_prefill_profile_stages();
    test_planner_and_odd_tail_fallback();
    test_cluster_vote_p0_3_hardening();
    test_scratch_budget_and_ram_floor();
    test_ag_split4_resolution();
    test_w1w3_pipe_gate();
    test_w1w3_pipe_single_gate();
    test_single_chunk_split();
    test_w1w3_pipe_single_comm_fence();
    test_w1w3_pipe_setmaxnreg();
    test_engram_4way_bijection_and_validation();
    test_csr4_and_worklists();
    test_step_agreement_tag_p1_5();
    test_monotonic_layer_gen_p0_5();
    test_wire_lookahead_validation_p1_5();
    test_c0_coupled_to_c1_decoupled_25088_case();
    test_28b_unblocked_c1_policies();
    std::printf("ALL paired_32k_w1w3 host tests PASSED!\n");
    return 0;
}
