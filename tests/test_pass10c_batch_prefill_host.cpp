// ============================================================================
// tests/test_pass10c_batch_prefill_host.cpp — Pass 10C Host Unit Tests
//   1. Multi-request prefill slice grouping (`plan_interleaved_prefill` + packing)
//   2. `RingDispatchConfig` default `ring_max_elems == 512 * 5120` (M=97..512 on ring!)
//   3. `GpuDirectRingProxyConfig` default `idle_spin_ns == 50 ms`
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

void test_batch_invariant_boundaries() {
    const std::vector<ds41::PrefillSlicePlan> plan{{1,512,true}, {2,512,true}, {3,1,true}};
    auto groups = ds41::group_prefill_slices(plan, 4096, true, 2048, 512, nullptr, true);
    // BINV runs one kernel class up to kPrefillBatchMaxRows rows, so 1,025 is no boundary.
    CHECK(groups.size() == 1 && groups[0].count == 3 && groups[0].total_tokens == 1025 && groups[0].is_batched,
          "BINV must pack across 1,024 rows");
    const std::vector<ds41::PrefillSlicePlan> full{
        {1,512,true}, {2,512,true}, {3,512,true}, {4,512,true}, {5,1,true}};
    for (int cap : {2048, 4096}) {
        const auto g = ds41::group_prefill_slices(full, 4096, true, cap, 512, nullptr, true);
        CHECK(g.size() == 2 && g[0].total_tokens == ds41::kPrefillBatchMaxRows && g[1].total_tokens == 1,
              "BINV must split before 2,049 whatever the configured cap");
    }
    CHECK(ds41::group_prefill_slices(full, 4096, true, 4096, 512, nullptr, false).size() == 1,
          "relaxed packing preserves configured cap");
    CHECK(ds41::group_prefill_slices(plan, 4096, true, 1024, 512, nullptr, true).size() == 2,
          "a lower configured cap (DSpark tap rows) still holds under BINV");
    for (int rows = 128; rows <= 192; ++rows) {
        CHECK(!ds41::worker_is_prefill(0, false), "decode never depends on row count");
        CHECK(ds41::worker_is_prefill(rows, false), "explicit prompt");
        CHECK(ds41::worker_is_prefill(0, true), "mixed prefill head");
    }
}

// DS41_PREFIX_MICRO_CONT: a solo slice is never batched and splits the slices around it.
void test_solo_slices_stay_single() {
    std::vector<ds41::PrefillSlicePlan> plan(5);
    for (size_t i = 0; i < plan.size(); ++i) {
        plan[i].request_id = i + 1u;
        plan[i].chunk_tokens = 100;
    }
    const std::vector<uint8_t> solo = {0, 0, 1, 0, 0};
    const auto g = group_prefill_slices(plan, 4096, true, 1024, 512, &solo);
    CHECK(g.size() == 3u, "a solo slice splits the batch in two");
    CHECK(g[0].count == 2u && g[0].is_batched, "slices before it stay batched");
    CHECK(g[1].start_idx == 2u && g[1].count == 1u && !g[1].is_batched, "the solo slice runs alone");
    CHECK(g[2].start_idx == 3u && g[2].count == 2u && g[2].is_batched, "slices after it stay batched");
    const std::vector<uint8_t> none;
    CHECK(group_prefill_slices(plan, 4096, true, 1024, 512, &none).size() == 1u, "an empty list changes nothing");
    // Together with the row cap: slices of 512 tokens around a solo slice.
    for (auto& s : plan) s.chunk_tokens = 512;
    const auto split = group_prefill_slices(plan, 4096, true, 2048, 512, &solo, true);
    CHECK(split.size() == 3u && split[0].total_tokens == 1024 && split[1].count == 1u && split[2].total_tokens == 1024,
          "a solo slice splits full slices too");
    const std::vector<uint8_t> last = {0, 0, 0, 0, 1};
    const auto four = group_prefill_slices(plan, 4096, true, 2048, 512, &last, true);
    CHECK(four.size() == 2u && four[0].count == 4u && four[0].total_tokens == 2048 && !four[1].is_batched,
          "4 + solo under the batch-invariant cap");
    CHECK(group_prefill_slices(plan, 4096, true, 1024, 512, &last, true).size() == 3u, "2 + 2 + solo under 1,024 rows");
}

void test_c16_short_burst_packs_into_one_batch() {
    std::vector<ds41::PrefillQueueItem> q;
    for (uint64_t id = 1; id <= 16; ++id) {
        q.push_back({id, 35, 35});
    }
    auto plan = ds41::plan_interleaved_prefill(q, /*fixed_long_chunk=*/4096, /*short_thresh=*/512, /*max_short=*/16);
    CHECK(plan.size() == 16u, "C16 short burst should admit all 16 short prompts");

    auto groups = group_prefill_slices(plan, 4096, /*batch_prefill_enabled=*/true, 1024, 512);
    CHECK(groups.size() == 1u, "C16 x 35 = 560 tokens must pack into 1 single forward call");
    CHECK(groups[0].start_idx == 0u && groups[0].count == 16u, "group 0 must cover all 16 slices");
    CHECK(groups[0].total_tokens == 560 && groups[0].is_batched, "group 0 must be batched with 560 tokens");

    // Verify DS41_BATCH_PREFILL=0 toggle keeps legacy single-slot behavior
    auto groups_off = group_prefill_slices(plan, 4096, /*batch_prefill_enabled=*/false, 1024, 512);
    CHECK(groups_off.size() == 16u, "batch_prefill=0 must keep 16 individual slices");
    for (size_t i = 0; i < 16u; ++i) {
        CHECK(!groups_off[i].is_batched && groups_off[i].count == 1u && groups_off[i].total_tokens == 35,
              "batch_prefill=0 slice mismatch");
    }
    std::printf("[PASS] test_c16_short_burst_packs_into_one_batch\n");
}

void test_large_prompts_stay_on_single_slot_ced() {
    std::vector<ds41::PrefillQueueItem> q;
    q.push_back({10, 4096, 8192});
    q.push_back({11, 2048, 4096});
    auto plan = ds41::plan_interleaved_prefill(q, 4096, 512, 16);
    CHECK(plan.size() == 1u && plan[0].request_id == 10u && plan[0].chunk_tokens == 4096,
          "long prompts must run single-slot fixed chunk");
    auto groups = group_prefill_slices(plan, 4096, true, 1024, 512);
    CHECK(groups.size() == 1u && !groups[0].is_batched && groups[0].total_tokens == 4096,
          "single long prompt must stay on single-slot CED path");
    std::printf("[PASS] test_large_prompts_stay_on_single_slot_ced\n");
}

void test_c16_200tok_splits_at_1024_cap() {
    std::vector<ds41::PrefillQueueItem> q;
    for (uint64_t id = 1; id <= 16; ++id) {
        q.push_back({id, 200, 200});
    }
    auto plan = ds41::plan_interleaved_prefill(q, 4096, 512, 16);
    CHECK(plan.size() == 16u, "all 16 x 200-token prompts admitted");
    auto groups = group_prefill_slices(plan, 4096, true, 1024, 512);
    // 5*200=1000, 5*200=1000, 5*200=1000, 1*200=200
    CHECK(groups.size() == 4u, "16 x 200 should pack into 3 batched groups + 1 single-slot");
    CHECK(groups[0].count == 5u && groups[0].total_tokens == 1000 && groups[0].is_batched, "group 0 mismatch");
    CHECK(groups[1].count == 5u && groups[1].total_tokens == 1000 && groups[1].is_batched, "group 1 mismatch");
    CHECK(groups[2].count == 5u && groups[2].total_tokens == 1000 && groups[2].is_batched, "group 2 mismatch");
    CHECK(groups[3].count == 1u && groups[3].total_tokens == 200 && !groups[3].is_batched, "group 3 must be single-slot");

    // Also test clamping when max_prefill_chunk < 1024 (e.g. 256)
    std::vector<ds41::PrefillSlicePlan> small_plan;
    for (uint64_t id = 1; id <= 16; ++id) small_plan.push_back({id, 35, true});
    auto clamped = group_prefill_slices(small_plan, /*max_prefill_chunk=*/256, true, 1024, 512);
    CHECK(clamped.size() == 3u, "16 x 35 clamped to 256 should produce 7+7+2 = 3 groups");
    CHECK(clamped[0].total_tokens == 245 && clamped[1].total_tokens == 245 && clamped[2].total_tokens == 70,
          "clamped group token totals mismatch");
    std::printf("[PASS] test_c16_200tok_splits_at_1024_cap\n");
}

void test_ring_defaults_512_and_50ms_spin() {
    using namespace ds41::comm;
    CHECK(kGpuDirectRingEngineIdleSpinNs == 50000000ull, "engine idle spin must default to 50 ms");
    GpuDirectRingProxyConfig pcfg{};
    CHECK(pcfg.idle_spin_ns == 50000000ull, "GpuDirectRingProxyConfig default idle_spin_ns must be 50 ms");

    RingDispatchConfig rcfg{};
    rcfg.ring_proxy_running = true;
    CHECK(rcfg.ring_max_elems == 512u * 5120u, "RingDispatchConfig default ring_max_elems must be 512 * 5120");
    CHECK(select_ring_direct_mode(rcfg, 97u * 5120u, true) == RingDispatchMode::RING_RS_F32_AG_BF16,
          "M=97 must stay on Direct-MR Ring");
    CHECK(select_ring_direct_mode(rcfg, 512u * 5120u, true) == RingDispatchMode::RING_RS_F32_AG_BF16,
          "M=512 must stay on Direct-MR Ring");
    CHECK(select_ring_direct_mode(rcfg, 513u * 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC,
          "M=513 must fall back to host-sync");
    std::printf("[PASS] test_ring_defaults_512_and_50ms_spin\n");
}

} // namespace

int main() {
    test_batch_invariant_boundaries();
    test_c16_short_burst_packs_into_one_batch();
    test_solo_slices_stay_single();
    test_large_prompts_stay_on_single_slot_ced();
    test_c16_200tok_splits_at_1024_cap();
    test_ring_defaults_512_and_50ms_spin();
    std::printf("[ALL PASS] test_pass10c_batch_prefill_host\n");
    return 0;
}
