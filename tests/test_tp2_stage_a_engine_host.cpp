// ============================================================================
// tests/test_tp2_stage_a_engine_host.cpp — Host Unit Tests for TP=2 Stage A
//   Engine Control Loop, Dynamic-K Integration, Rank-Symmetric Post-Step NVMe
//   Fault Vote, NVMe KV L2 Decode-Pause Gate & Startup Agreement
//
// Zero CUDA dependency; compiles cleanly under -O2 -Wall -Wextra -Werror and
// -fsanitize=address,undefined.
// ============================================================================

#include "ds41_startup_agree.hpp"
#include "ds41_tp2_dynamic_k.hpp"
#include "ds41_tp2_experts_format.hpp"
#include "ds41_tp2_memory_budget.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static int g_pass = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

// ============================================================================
// Mock Runtime & Engine Harness Mirroring Exact Stage A Runtime/Engine Contract
// ============================================================================

struct MockTp2Runtime {
    bool     offload_enabled      = false;
    uint64_t residency_digest     = 0ULL;
    bool     faulted              = false;
    float    ewma_cold_miss_rate  = 0.02f;
    uint32_t min_layer_cap        = 192u;
    bool     decode_active        = false;
    uint64_t last_completed_step  = 0ULL;
    uint64_t step_complete_calls  = 0ULL;
    std::vector<bool> decode_active_trace;

    bool     is_nvme_offload() const noexcept { return offload_enabled; }
    uint64_t tp2_residency_digest_u64() const noexcept { return residency_digest; }
    bool     nvme_offload_is_faulted() const noexcept { return faulted; }
    float    tp2_ewma_cold_miss_rate() const noexcept { return ewma_cold_miss_rate; }
    uint32_t tp2_min_layer_cap() const noexcept { return min_layer_cap; }
    void     tp2_set_decode_active(bool active) noexcept {
        decode_active = active;
        decode_active_trace.push_back(active);
    }
    void     nvme_offload_on_step_complete(uint64_t step_id) noexcept {
        last_completed_step = step_id;
        ++step_complete_calls;
    }
};

struct MockNvmeKvWriter {
    bool paused = false;
    uint32_t pause_calls = 0u;
    uint32_t spills_started = 0u;
    std::vector<bool> pause_trace;

    void pause(bool on) noexcept {
        paused = on;
        ++pause_calls;
        pause_trace.push_back(on);
    }
};

struct MockReq {
    int32_t prompt_len   = 16;
    int32_t prefill_done = 0;
};

struct MockEngineRank {
    uint32_t rank = 0u;
    uint32_t world_size = 2u;
    bool cluster_active = true;
    bool cluster_poisoned = false;
    bool fatal_faulted = false;
    bool terminal_fault = false;
    bool has_nvme_kv = true;
    bool tp2_decode_active = false;
    bool nvme_kv_tp2_decode_paused = false;
    bool tp2_dynamic_k_active = false;
    uint64_t nvme_offload_step_seq = 0ULL;
    uint64_t tp2_subpass_rr_cursor = 0ULL;
    uint32_t vote_calls = 0u;

    MockTp2Runtime rt{};
    MockNvmeKvWriter nvme_kv_writer{};
    ds41::tp2::DynamicKGovernor tp2_dynamic_k{};
    std::vector<MockReq> reqs;
    std::vector<int32_t> produced_tokens;

    bool nvme_offload_active() const noexcept {
        return world_size == 2u && rt.is_nvme_offload();
    }

    bool nvme_kv_should_pause_for_tp2_decode(bool in_decode_step = false) const noexcept {
        if (!nvme_offload_active()) return false;
        if (in_decode_step || tp2_decode_active) return true;
        if (rank == 0u) {
            for (const auto& r : reqs) {
                if (r.prefill_done > 0 && r.prefill_done >= r.prompt_len) return true;
            }
        }
        return false;
    }

    void nvme_kv_sync_tp2_decode_pause(bool in_decode_step = false) noexcept {
        const bool want_pause = nvme_kv_should_pause_for_tp2_decode(in_decode_step);
        if (want_pause == nvme_kv_tp2_decode_paused) return;
        nvme_kv_tp2_decode_paused = want_pause;
        if (has_nvme_kv) {
            nvme_kv_writer.pause(want_pause);
        }
    }

    bool nvme_kv_try_spill_one(bool flush) noexcept {
        if (!has_nvme_kv) return false;
        if (!flush && nvme_kv_should_pause_for_tp2_decode(false)) {
            nvme_kv_sync_tp2_decode_pause(true);
            return false;
        }
        if (!nvme_kv_writer.paused) {
            ++nvme_kv_writer.spills_started;
            return true;
        }
        return false;
    }

    void nvme_kv_close_flush() noexcept {
        nvme_kv_tp2_decode_paused = false;
        if (has_nvme_kv) {
            nvme_kv_writer.pause(false);
            (void)nvme_kv_try_spill_one(/*flush=*/true);
        }
    }
};

struct MockDecodeScopeGuard {
    MockEngineRank* eng = nullptr;
    bool active = false;

    MockDecodeScopeGuard(MockEngineRank* e, bool is_decode) noexcept : eng(e) {
        if (!is_decode || !eng || !eng->nvme_offload_active()) return;
        active = true;
        eng->tp2_decode_active = true;
        eng->rt.tp2_set_decode_active(true);
        eng->nvme_kv_sync_tp2_decode_pause(true);
    }
    ~MockDecodeScopeGuard() noexcept {
        if (!active || !eng) return;
        eng->tp2_decode_active = false;
        eng->rt.tp2_set_decode_active(false);
        eng->nvme_kv_sync_tp2_decode_pause(false);
    }
};

// Mirrors `plan_nvme_offload_dynamic_k_step` in `src/engine/10_step_common.cuh`
static ds41::tp2::DynamicKDecision plan_nvme_offload_dynamic_k_step(
    ds41::tp2::DynamicKGovernor& gov,
    uint32_t active_reqs,
    uint32_t req_max_k,
    float rt_ewma_cold_miss_rate,
    uint32_t rt_min_layer_cap,
    uint32_t rt_split_row_limit = 0u
) noexcept {
    gov.update_split_row_limit(rt_split_row_limit);
    if (rt_min_layer_cap >= ds41::tp2::kTopK) {
        gov.update_min_layer_cap(rt_min_layer_cap);
    }
    if (std::isfinite(rt_ewma_cold_miss_rate) && rt_ewma_cold_miss_rate >= 0.0f) {
        gov.set_observed_p_cold(static_cast<double>(rt_ewma_cold_miss_rate));
    }
    return gov.choose_k(active_reqs, req_max_k);
}

// Mirrors `slice_nvme_offload_subpass_batch` in `src/engine/10_step_common.cuh`
static void slice_nvme_offload_subpass_batch(
    std::vector<uint64_t>& elig_ids,
    uint32_t max_reqs_per_pass,
    uint64_t& rr_cursor
) noexcept {
    if (max_reqs_per_pass == 0u || elig_ids.size() <= static_cast<size_t>(max_reqs_per_pass)) {
        return;
    }
    const size_t n = elig_ids.size();
    const size_t cap = static_cast<size_t>(max_reqs_per_pass);
    const size_t start = static_cast<size_t>(rr_cursor % static_cast<uint64_t>(n));
    std::rotate(elig_ids.begin(), elig_ids.begin() + static_cast<std::ptrdiff_t>(start), elig_ids.end());
    elig_ids.resize(cap);
    rr_cursor += static_cast<uint64_t>(cap);
}

// Mirrors `nvme_offload_fault_vote_locked` across a 2-rank cluster.
static bool run_symmetric_post_step_fault_vote(
    MockEngineRank& r0,
    MockEngineRank& r1,
    bool fwd_ok_r0,
    bool fwd_ok_r1,
    bool transport_ok
) noexcept {
    auto apply_one = [](MockEngineRank& r, bool fwd_ok, bool vote_ok, bool all_ok) noexcept -> bool {
        if (!r.nvme_offload_active()) return true;
        const uint32_t local_fault = (!fwd_ok || r.rt.nvme_offload_is_faulted()) ? 1u : 0u;
        if (r.cluster_active) ++r.vote_calls;
        if (!vote_ok || !all_ok || local_fault != 0u) {
            r.fatal_faulted = true;
            r.terminal_fault = true;
            if (r.cluster_active) r.cluster_poisoned = true;
            r.produced_tokens.clear();
            return false;
        }
        r.rt.nvme_offload_on_step_complete(++r.nvme_offload_step_seq);
        return true;
    };

    const bool active_r0 = r0.nvme_offload_active();
    const bool active_r1 = r1.nvme_offload_active();
    if (!active_r0 && !active_r1) {
        return true;
    }
    const uint32_t f0 = (!fwd_ok_r0 || r0.rt.nvme_offload_is_faulted()) ? 1u : 0u;
    const uint32_t f1 = (!fwd_ok_r1 || r1.rt.nvme_offload_is_faulted()) ? 1u : 0u;
    const bool all_ok = transport_ok && (f0 == 0u) && (f1 == 0u);
    const bool ok0 = apply_one(r0, fwd_ok_r0, transport_ok, all_ok);
    const bool ok1 = apply_one(r1, fwd_ok_r1, transport_ok, all_ok);
    CHECK(ok0 == ok1);
    return ok0 && ok1;
}

// ============================================================================
// Test 1: WORLD=2 Support, Policy & WORLD=3/4 Zero-Regression
// ============================================================================
static void test_world2_support_and_policy() {
    CHECK(ds41::tp::runtime_supports_world(1, false));
    CHECK(ds41::tp::runtime_supports_world(2, false));
    CHECK(ds41::tp::runtime_supports_world(4, false));
    CHECK(!ds41::tp::runtime_supports_world(3, false));
    CHECK(ds41::tp::runtime_supports_world(3, true));
    CHECK(!ds41::tp::runtime_supports_world(0, true));
    CHECK(!ds41::tp::runtime_supports_world(5, true));

    const auto p4 = ds41::tp::tp_feature_policy(4);
    const auto p3 = ds41::tp::tp_feature_policy(3);
    const auto p2 = ds41::tp::tp_feature_policy(2);
    CHECK(ds41::tp::num_features_off(p4) == 0);
    CHECK(p2.gpu_ring && p2.direct_mr && p2.sp_prefill && p2.split_prefill && p2.w1w3_pipe);
    CHECK(p2.lpt_moe && p2.dspark_fast_moe && p2.lmhead_g16 && p2.rdma_ctrl && p2.even_sp_a2a);
    CHECK(!p2.wormhole && !p2.vision_tp && !p2.cqsp64_gather);
    CHECK(p3.gpu_ring && p3.sp_prefill && !p3.wormhole);

    ++g_pass;
}

// ============================================================================
// Test 2: Dynamic-K Governor Integration, Sub-Pass Slicing & Hysteresis
// ============================================================================
static void test_dynamic_k_governor_integration() {
    ds41::tp2::DynamicKConfig cfg{};
    cfg.base_max_k = 5u;
    cfg.min_layer_cap = 192u; // max_reqs_per_pass = 192 / 6 = 32
    ds41::tp2::DynamicKGovernor gov_r0(cfg);
    ds41::tp2::DynamicKGovernor gov_r1(cfg);

    // 1) Warm C=1..2 keeps full K=5
    const auto d_c1_warm = plan_nvme_offload_dynamic_k_step(gov_r0, 1u, 5u, 0.01f, 192u);
    const auto d_c1_warm_r1 = plan_nvme_offload_dynamic_k_step(gov_r1, 1u, 5u, 0.01f, 192u);
    CHECK(d_c1_warm.chosen_k == 5u);
    CHECK(!d_c1_warm.needs_scratch_subpass);
    CHECK(d_c1_warm.max_reqs_per_pass == 32u);
    CHECK(d_c1_warm.chosen_k == d_c1_warm_r1.chosen_k);
    CHECK(gov_r0.digest_u64() == gov_r1.digest_u64());

    // 2) C=8 with elevated cold-miss rate throttles K down below 5 (killing the C=8 NVMe cliff!)
    const auto d_c8_warm = plan_nvme_offload_dynamic_k_step(gov_r0, 8u, 5u, 0.02f, 192u);
    const auto d_c8_cold = plan_nvme_offload_dynamic_k_step(gov_r0, 8u, 5u, 0.25f, 192u);
    CHECK(d_c8_warm.verify_rows_m * ds41::tp2::kTopK <= 192u);
    CHECK(d_c8_cold.chosen_k <= d_c8_warm.chosen_k);
    CHECK(d_c8_cold.chosen_k <= 1u);
    CHECK(d_c8_cold.verify_rows_m * ds41::tp2::kTopK <= 192u);

    // 3) Single-pass cap enforcement: min_layer_cap = 192 -> max_m = 32;
    //    at C=8, M = 8 * (K + 1) <= 32 => K <= 3 strictly!
    const auto d_c8_cap = plan_nvme_offload_dynamic_k_step(gov_r0, 8u, 5u, 0.0f, 192u);
    CHECK(d_c8_cap.chosen_k <= 3u);
    CHECK(d_c8_cap.clamped_by_layer_cap);
    CHECK(!d_c8_cap.needs_scratch_subpass);

    // 4) Sub-pass slicing when active_reqs > max_reqs_per_pass (e.g., C=48 > 32)
    std::vector<uint64_t> all_48;
    for (uint64_t id = 100u; id < 148u; ++id) all_48.push_back(id);
    const auto d_over = plan_nvme_offload_dynamic_k_step(gov_r0, 48u, 5u, 0.05f, 192u);
    CHECK(d_over.needs_scratch_subpass);
    CHECK(d_over.chosen_k == 0u);
    CHECK(d_over.max_reqs_per_pass == 32u);

    uint64_t rr_cursor = 0ULL;
    std::set<uint64_t> seen;
    for (int step = 0; step < 3; ++step) {
        auto batch = all_48;
        slice_nvme_offload_subpass_batch(batch, d_over.max_reqs_per_pass, rr_cursor);
        CHECK(batch.size() == 32u);
        std::set<uint64_t> uniq(batch.begin(), batch.end());
        CHECK(uniq.size() == 32u); // zero duplicates within a sub-pass
        const auto d_sub = plan_nvme_offload_dynamic_k_step(
            gov_r0, static_cast<uint32_t>(batch.size()), 5u, 0.05f, 192u);
        CHECK(!d_sub.needs_scratch_subpass);
        CHECK(d_sub.verify_rows_m * ds41::tp2::kTopK <= 192u);
        seen.insert(batch.begin(), batch.end());
    }
    CHECK(seen.size() == 48u); // every single request served across sub-passes

    // 5) Step-up cooldown advances cleanly via observe_step(0, 0, accepted, proposed)
    ds41::tp2::DynamicKGovernor gov_hyst(cfg);
    const auto h0 = plan_nvme_offload_dynamic_k_step(gov_hyst, 4u, 5u, 0.005f, 192u);
    const auto h1 = plan_nvme_offload_dynamic_k_step(gov_hyst, 4u, 5u, 0.30f, 192u);
    CHECK(h1.chosen_k < h0.chosen_k);
    // Immediately after drop, cooldown blocks stepping back up even if miss rate drops
    const auto h2 = plan_nvme_offload_dynamic_k_step(gov_hyst, 4u, 5u, 0.005f, 192u);
    CHECK(h2.chosen_k == h1.chosen_k);
    CHECK(h2.held_by_hysteresis);
    // Advance cooldown steps via observe_step(0, 0, acc, prop)
    for (uint32_t s = 0u; s < cfg.step_up_cooldown_steps + 1u; ++s) {
        gov_hyst.observe_step(0ULL, 0ULL, 4u, 4u);
    }
    const auto h3 = plan_nvme_offload_dynamic_k_step(gov_hyst, 4u, 5u, 0.005f, 192u);
    CHECK(h3.chosen_k > h1.chosen_k);

    ++g_pass;
}

// ============================================================================
// Test 3: Rank-Symmetric Post-Step NVMe Fault Vote (Fail-Closed)
// ============================================================================
static void test_rank_symmetric_post_step_fault_vote() {
    auto make_pair = []() {
        std::array<MockEngineRank, 2> ranks{};
        for (uint32_t r = 0u; r < 2u; ++r) {
            ranks[r].rank = r;
            ranks[r].world_size = 2u;
            ranks[r].cluster_active = true;
            ranks[r].rt.offload_enabled = true;
            ranks[r].rt.residency_digest = 0x123456789ABCDEF0ULL;
            ranks[r].produced_tokens = {42, 43};
        }
        return ranks;
    };

    // Case 1: Both ranks healthy -> succeeds, advances step_id identically on both ranks!
    {
        auto r = make_pair();
        CHECK(run_symmetric_post_step_fault_vote(r[0], r[1], true, true, true));
        CHECK(!r[0].fatal_faulted && !r[1].fatal_faulted);
        CHECK(!r[0].terminal_fault && !r[1].terminal_fault);
        CHECK(!r[0].cluster_poisoned && !r[1].cluster_poisoned);
        CHECK(r[0].vote_calls == 1u && r[1].vote_calls == 1u);
        CHECK(r[0].rt.last_completed_step == 1ULL && r[1].rt.last_completed_step == 1ULL);
        CHECK(r[0].produced_tokens.size() == 2u);
    }

    // Case 2: Rank 1 hits NVMe EIO / timeout while Rank 0 is healthy -> BOTH fail closed, 0 corrupt tokens!
    {
        auto r = make_pair();
        r[1].rt.faulted = true;
        CHECK(!run_symmetric_post_step_fault_vote(r[0], r[1], true, true, true));
        CHECK(r[0].fatal_faulted && r[1].fatal_faulted);
        CHECK(r[0].terminal_fault && r[1].terminal_fault);
        CHECK(r[0].cluster_poisoned && r[1].cluster_poisoned);
        CHECK(r[0].produced_tokens.empty()); // ZERO corrupt tokens emitted!
        CHECK(r[0].rt.step_complete_calls == 0ULL && r[1].rt.step_complete_calls == 0ULL);
    }

    // Case 3: Rank 0 hits NVMe EIO while Rank 1 is healthy -> symmetric fail-closed!
    {
        auto r = make_pair();
        r[0].rt.faulted = true;
        CHECK(!run_symmetric_post_step_fault_vote(r[0], r[1], true, true, true));
        CHECK(r[0].fatal_faulted && r[1].fatal_faulted);
        CHECK(r[0].terminal_fault && r[1].terminal_fault);
        CHECK(r[0].cluster_poisoned && r[1].cluster_poisoned);
        CHECK(r[0].produced_tokens.empty());
    }

    // Case 4: Rank 1 forward_tokens returned false even before nvme_offload_is_faulted() set -> symmetric fail-closed!
    {
        auto r = make_pair();
        CHECK(!run_symmetric_post_step_fault_vote(r[0], r[1], true, false, true));
        CHECK(r[0].fatal_faulted && r[1].fatal_faulted);
        CHECK(r[0].produced_tokens.empty());
    }

    // Case 5: Host vote transport fails -> BOTH ranks fail closed!
    {
        auto r = make_pair();
        CHECK(!run_symmetric_post_step_fault_vote(r[0], r[1], true, true, false));
        CHECK(r[0].fatal_faulted && r[1].fatal_faulted);
        CHECK(r[0].produced_tokens.empty());
    }

    // Case 6: WORLD=3 and WORLD=4 bypass TP=2 fault vote completely (0 extra collectives!)
    for (uint32_t w : {3u, 4u}) {
        auto r = make_pair();
        r[0].world_size = w;
        r[1].world_size = w;
        r[0].rt.offload_enabled = false;
        r[1].rt.offload_enabled = false;
        CHECK(run_symmetric_post_step_fault_vote(r[0], r[1], true, true, true));
        CHECK(r[0].vote_calls == 0u && r[1].vote_calls == 0u);
        CHECK(r[0].rt.step_complete_calls == 0ULL && r[1].rt.step_complete_calls == 0ULL);
    }

    ++g_pass;
}

// ============================================================================
// Test 4: NVMe KV L2 Co-Tenancy Decode-Pause Gate
// ============================================================================
static void test_nvme_kv_l2_decode_pause_gate() {
    // 1) WORLD=2 with offload active: pauses writer during decode, blocks spills, resumes on prefill/idle
    MockEngineRank eng{};
    eng.rank = 0u;
    eng.world_size = 2u;
    eng.rt.offload_enabled = true;
    eng.has_nvme_kv = true;

    // Idle initially: spill is allowed
    eng.nvme_kv_sync_tp2_decode_pause(false);
    CHECK(!eng.nvme_kv_tp2_decode_paused);
    CHECK(!eng.nvme_kv_writer.paused);
    CHECK(eng.nvme_kv_try_spill_one(false));
    CHECK(eng.nvme_kv_writer.spills_started == 1u);

    // Prefill-only request queued: spill still allowed during prefill gap
    eng.reqs.push_back(MockReq{/*prompt_len=*/1024, /*prefill_done=*/256});
    eng.nvme_kv_sync_tp2_decode_pause(false);
    CHECK(!eng.nvme_kv_tp2_decode_paused);
    CHECK(!eng.nvme_kv_writer.paused);

    // Active decode step: guard sets decode_active=true and pauses nvme_kv writer
    eng.reqs[0].prefill_done = 1024;
    {
        MockDecodeScopeGuard guard(&eng, /*is_decode=*/true);
        CHECK(eng.rt.decode_active);
        CHECK(eng.nvme_kv_tp2_decode_paused);
        CHECK(eng.nvme_kv_writer.paused);
        CHECK(!eng.nvme_kv_try_spill_one(false)); // background spill blocked during decode!
        CHECK(eng.nvme_kv_writer.spills_started == 1u);

        // Simulated nested restore InFlight guard must preserve TP=2 decode pause on exit!
        const bool keep_paused = eng.nvme_kv_tp2_decode_paused;
        eng.nvme_kv_writer.pause(true);
        eng.nvme_kv_writer.pause(keep_paused);
        CHECK(eng.nvme_kv_writer.paused);
    }
    // After guard exits, runtime decode_active=false, but while active decoding req stays in queue,
    // nvme_kv remains paused to prevent inter-step SSD write bursts!
    CHECK(!eng.rt.decode_active);
    CHECK(eng.nvme_kv_tp2_decode_paused);
    CHECK(eng.nvme_kv_writer.paused);
    CHECK(!eng.nvme_kv_try_spill_one(false));

    // Request finishes -> engine becomes idle -> nvme_kv resumes cleanly!
    eng.reqs.clear();
    eng.nvme_kv_sync_tp2_decode_pause(false);
    CHECK(!eng.nvme_kv_tp2_decode_paused);
    CHECK(!eng.nvme_kv_writer.paused);
    CHECK(eng.nvme_kv_try_spill_one(false));
    CHECK(eng.nvme_kv_writer.spills_started == 2u);

    // Clean shutdown unconditionally releases pause before flush
    eng.reqs.push_back(MockReq{64, 64});
    eng.nvme_kv_sync_tp2_decode_pause(false);
    CHECK(eng.nvme_kv_writer.paused);
    eng.nvme_kv_close_flush();
    CHECK(!eng.nvme_kv_tp2_decode_paused);
    CHECK(!eng.nvme_kv_writer.paused);
    CHECK(eng.nvme_kv_writer.spills_started == 3u);

    // 2) WORLD=3 and WORLD=4: decode-pause gate NEVER fires (0 pauses, 0 decode_active calls)
    for (uint32_t w : {3u, 4u}) {
        MockEngineRank legacy{};
        legacy.rank = 0u;
        legacy.world_size = w;
        legacy.rt.offload_enabled = false;
        legacy.has_nvme_kv = true;
        legacy.reqs.push_back(MockReq{64, 64});
        {
            MockDecodeScopeGuard guard(&legacy, /*is_decode=*/true);
            CHECK(!legacy.nvme_kv_writer.paused);
            CHECK(legacy.nvme_kv_try_spill_one(false));
        }
        CHECK(legacy.nvme_kv_writer.pause_calls == 0u);
        CHECK(legacy.rt.decode_active_trace.empty());
    }

    ++g_pass;
}

// ============================================================================
// Test 5: StartupAgreement TP=2 Residency Digest Fail-Closed Parity
// ============================================================================
static ds41::StartupAgreement make_base_agree(uint8_t world_size, uint64_t tp2_res_digest) noexcept {
    ds41::StartupAgreement a{};
    a.abi_version        = 7u;
    a.world_size         = world_size;
    a.max_slots          = (world_size == 2u) ? 16u : 64u;
    a.max_graph_m        = 64u;
    a.max_model_len      = (world_size == 2u) ? 327680u : 1048576u;
    a.kv_pool_tokens     = 2097152u;
    a.reserved           = 0u;
    a.flags              = ds41::STARTUP_FLAG_EMBED_REPLICATED | ds41::STARTUP_FLAG_KV_PACKED_ONLY;
    a.engram_meta_digest = 0xAA55AA55AA55AA55ULL;
    a.pack_digest_u64    = 0x1122334455667788ULL;
    a.glp_digest_u64     = 0ULL;
    a.binary_digest_u64  = 0x9988776655443322ULL;
    a.engram_digest_u64  = 0xCAFEBABECAFEBABEULL;
    ds41::apply_tp2_residency_startup_agreement(a, tp2_res_digest);
    return a;
}

static void test_startup_agreement_tp2_residency_digest() {
    // 0) Verify canonical apply_tp2_residency_startup_agreement leaves W=2 digest untouched when 0ULL
    {
        const auto zero_folded = make_base_agree(2u, 0ULL);
        CHECK(zero_folded.binary_digest_u64 == 0x9988776655443322ULL);
        const auto nonzero_folded = make_base_agree(2u, 0xFEEDFACECAFEBEEFULL);
        CHECK(nonzero_folded.binary_digest_u64 != 0x9988776655443322ULL);
    }
    // 1) Matching TP=2 residency digest passes cleanly
    {
        ds41::StartupAgreement ranks[2] = {
            make_base_agree(2u, 0xABCD0123456789EFULL),
            make_base_agree(2u, 0xABCD0123456789EFULL),
        };
        std::string err;
        CHECK(ds41::verify_cluster_agreement(ranks, 2, &err));
        CHECK(err.empty());
    }

    // 2) Divergent TP=2 residency digest between rank 0 and rank 1 fails closed!
    {
        ds41::StartupAgreement ranks[2] = {
            make_base_agree(2u, 0xABCD0123456789EFULL),
            make_base_agree(2u, 0xABCD0123456789EEULL),
        };
        std::string err;
        CHECK(!ds41::verify_cluster_agreement(ranks, 2, &err));
        CHECK(!err.empty());
    }

    // 3) WORLD=3 and WORLD=4 digests are completely unaffected by tp2_residency_digest
    for (uint8_t w : {uint8_t(3u), uint8_t(4u)}) {
        const auto a = make_base_agree(w, 0x1111111111111111ULL);
        const auto b = make_base_agree(w, 0x2222222222222222ULL);
        CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
        ds41::StartupAgreement ranks[4] = {a, a, a, a};
        std::string err;
        CHECK(ds41::verify_cluster_agreement(ranks, static_cast<int>(w), &err));
    }

    ++g_pass;
}

// ============================================================================
// Test 6: DS41EXPB Pre-Flight Format Validation & Engine Contract Wiring Scan
// ============================================================================
static std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    CHECK(f.is_open());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static void test_expb_preflight_and_engine_wiring() {
    // 1) Verify DS41EXPB magic / header validation via canonical ds41_tp2_experts_format.hpp
    ds41::tp2::Ds41ExpbHeader hdr{};
    std::memcpy(hdr.magic, ds41::tp2::kExpbMagic, 8u);
    hdr.version           = ds41::tp2::kExpbVersion;
    hdr.rank              = 0u;
    hdr.world_size        = 2u;
    hdr.flags             = ds41::tp2::kExpbFlagSorted | ds41::tp2::kExpbFlagRoleMajor;
    hdr.num_layers        = 1u;
    hdr.experts_per_layer = 2u;
    hdr.hidden_size       = ds41::tp2::kExpbTp2HiddenSize;
    hdr.inter_rank        = ds41::tp2::kExpbTp2InterRank;
    hdr.blob_stride_bytes = ds41::tp2::kExpbTp2BlobStrideBytes;
    hdr.payload_bytes     = ds41::tp2::kExpbTp2PayloadBytes;
    hdr.off_w1_weight     = ds41::tp2::kExpbTp2OffW1Weight;
    hdr.off_w3_weight     = ds41::tp2::kExpbTp2OffW3Weight;
    hdr.off_w2_weight     = ds41::tp2::kExpbTp2OffW2Weight;
    hdr.off_w1_scale      = ds41::tp2::kExpbTp2OffW1Scale;
    hdr.off_w3_scale      = ds41::tp2::kExpbTp2OffW3Scale;
    hdr.off_w2_scale      = ds41::tp2::kExpbTp2OffW2Scale;
    hdr.table_offset      = ds41::tp2::kExpbHeaderBytes;
    hdr.data_offset       = ds41::tp2::kExpbMdtsBytes; // align_up(256 + 2*64, 131072) = 131072
    hdr.total_file_bytes  = hdr.data_offset + 2ULL * hdr.blob_stride_bytes;

    ds41::tp2::ExpbValidateOptions opts{};
    opts.expected_world_size = 2u;
    opts.expected_rank = 0u;
    opts.require_tp2_9mib_geometry = true;
    std::string verr;
    CHECK(ds41::tp2::validate_expb_header(hdr, hdr.total_file_bytes, opts, nullptr, nullptr, &verr));

    // Corrupt magic must fail closed
    auto bad_hdr = hdr;
    bad_hdr.magic[7] = '1'; // DS41EXP1
    CHECK(!ds41::tp2::validate_expb_header(bad_hdr, bad_hdr.total_file_bytes, opts, nullptr, nullptr, &verr));
    CHECK(!verr.empty());

    // Missing kExpbFlagRoleMajor must fail closed
    auto legacy_hdr = hdr;
    legacy_hdr.flags = ds41::tp2::kExpbFlagSorted;
    CHECK(!ds41::tp2::validate_expb_header(legacy_hdr, legacy_hdr.total_file_bytes, opts, nullptr, nullptr, &verr));
    CHECK(!verr.empty());

    // Uninitialized EWMA (-1.0f) preserves DynamicKConfig::init_p_cold prior on step 1
    {
        ds41::tp2::DynamicKConfig dcfg{};
        dcfg.min_layer_cap = 192u;
        dcfg.init_p_cold   = 0.02;
        ds41::tp2::DynamicKGovernor gov(dcfg);
        (void)plan_nvme_offload_dynamic_k_step(gov, 1u, 6u, -1.0f, 192u);
        CHECK(std::fabs(gov.p_cold_ewma() - 0.02) < 1e-9);
    }

    // 2) Verify every runtime contract symbol is wired into src/engine/*.cuh
    const std::string s09  = read_text_file("src/engine/09_engine_state.cuh");
    const std::string s10  = read_text_file("src/engine/10_step_common.cuh");
    const std::string s10b = read_text_file("src/engine/10b_nvme_kv.cuh");
    const std::string s11  = read_text_file("src/engine/11_worker_step.cuh");
    const std::string s12  = read_text_file("src/engine/12_step_tp4.cuh");
    const std::string s14  = read_text_file("src/engine/14_c_api.cuh");
    const std::string sh   = read_text_file("scripts/cluster_start.sh");

    CHECK(s09.find("ds41_tp2_dynamic_k.hpp") != std::string::npos);
    CHECK(s09.find("DynamicKGovernor tp2_dynamic_k") != std::string::npos);
    CHECK(s10.find("is_nvme_offload()") != std::string::npos);
    CHECK(s10.find("nvme_offload_is_faulted()") != std::string::npos);
    CHECK(s10.find("nvme_offload_on_step_complete(") != std::string::npos);
    CHECK(s10.find("vote_all_ranks(") != std::string::npos);
    CHECK(s10b.find("tp2_set_decode_active(true)") != std::string::npos);
    CHECK(s10b.find("tp2_set_decode_active(false)") != std::string::npos);
    CHECK(s10b.find("nvme_kv_sync_offload_decode_pause_locked") != std::string::npos);
    CHECK(s11.find("Tp2DecodeActiveScopeGuard") != std::string::npos);
    CHECK(s11.find("nvme_offload_fault_vote_locked") != std::string::npos);
    CHECK(s12.find("tp2_ewma_cold_miss_rate()") != std::string::npos);
    CHECK(s12.find("tp2_min_layer_cap()") != std::string::npos);
    CHECK(s12.find("plan_nvme_offload_dynamic_k_step(") != std::string::npos);
    CHECK(s12.find("slice_nvme_offload_subpass_batch(") != std::string::npos);
    CHECK(s12.find("Tp2DecodeActiveScopeGuard") != std::string::npos);
    CHECK(s12.find("nvme_offload_fault_vote_locked") != std::string::npos);
    // Decode votes do not wait for the seed or the draft queued behind the tokens. Prefill votes still drain.
    CHECK(s10.find("&all_ok, /*work_queued=*/decode_step)") != std::string::npos);
    CHECK(s11.find("fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/!is_prefill)") != std::string::npos);
    CHECK(s12.find("spec_fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/true)") != std::string::npos);
    CHECK(s12.find("dec_fwd_ok, /*advance_step_counter=*/true, /*decode_step=*/true)") != std::string::npos);
    for (const char* prefill : {"engine, pf_fwd_ok)", "engine, bpf_fwd_ok)", "engine, pf_p32k_ok)"})
        CHECK(s12.find(prefill) != std::string::npos);
    // Every shutdown of a cluster with a live runtime first stops the NVMe proxy, which writes to the ring memory.
    for (const std::string* src : {&s10, &s14}) {
        size_t closes = 0u;
        for (size_t at = src->find("cluster.shutdown_and_close("); at != std::string::npos;
             at = src->find("cluster.shutdown_and_close(", at + 1u)) {
            const size_t rel = src->rfind("tp4_runtime.release_tp2_ring_borrows(", at);
            CHECK(rel != std::string::npos && at - rel < 200u);
            ++closes;
        }
        CHECK(closes == (src == &s10 ? 1u : 2u));
    }
    CHECK(s14.find("tp2_residency_digest_u64()") != std::string::npos);
    CHECK(s14.find("apply_tp2_residency_startup_agreement") != std::string::npos);
    CHECK(s14.find("resolve_tp2_experts_bin_path") != std::string::npos);
    CHECK(s14.find("fcfg.tp2_experts_bin_path") != std::string::npos);
    CHECK(s14.find("nvme_offload_fault_vote_locked") != std::string::npos);
    CHECK(s14.find("tp_topo.engine_name") != std::string::npos);
    CHECK(std::strcmp(ds41::tp::TpTopologySpec::for_world(1).engine_name, "ds41-fast-sm121a-v0.6-tp1") == 0);
    CHECK(std::strcmp(ds41::tp::TpTopologySpec::for_world(2).engine_name, "ds41-fast-sm121a-v0.6-tp2") == 0);
    CHECK(std::strcmp(ds41::tp::TpTopologySpec::for_world(3).engine_name, "ds41-fast-sm121a-v0.6-tp3") == 0);
    CHECK(std::strcmp(ds41::tp::TpTopologySpec::for_world(4).engine_name, "ds41-fast-sm121a-v0.6-tp4") == 0);
    CHECK(sh.find("rank$RANK.experts.bin") != std::string::npos);
    CHECK(sh.find("DS41EXPB") != std::string::npos);

    ++g_pass;
}

} // namespace

int main() {
    test_world2_support_and_policy();
    test_dynamic_k_governor_integration();
    test_rank_symmetric_post_step_fault_vote();
    test_nvme_kv_l2_decode_pause_gate();
    test_startup_agreement_tp2_residency_digest();
    test_expb_preflight_and_engine_wiring();
    std::printf("[ALL PASS] test_tp2_stage_a_engine_host (%d/6 suites)\n", g_pass);
    return 0;
}
