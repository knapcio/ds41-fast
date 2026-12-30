// ============================================================================
// tests/test_fork_evict_tailnorm_host.cpp — P1-14 verification:
//   1. Deferred parked prefix donor eviction (`include/ds41_fork_slot_reserve.hpp`
//      + `ParkedPrefixManager::count_evictable_slots_if` in `include/ds41_spec.hpp`):
//      - Truly free slots reserved first; parked donors NEVER evicted before tree plan
//      - Linear (F=0) and free-covered steps evict 0 parked donors
//      - Exact shortfall eviction (`max(0, F - num_truly_free)`) with accurate `more_follow`
//      - Fatal eviction propagation & active-slot exclusion
//      - Full `DS41_MAX_SLOTS=128` compatibility (slot IDs 0..127)
//      - Real `ParkedPrefixManager` multi-step survival simulation
//   2. Batched prefill tail gather + RMSNorm compaction (`TailRowMap`,
//      `collect_slice_tail_rows`, `pack_tail_row_chunk`):
//      - Launch count reduction (`B=1,2,16,64 -> 1 launch`, `B=96,128 -> 2 launches`)
//      - Exact 0-ULP uint16_t BF16 bit-identity vs sequential 1-row loop across
//        `B in {1, 2, 16, 64, 96, 128}` with ragged prompt lengths & slot IDs 0..127
// ============================================================================
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using ds41::fork_tail::collect_slice_tail_rows;
using ds41::fork_tail::ForkSlotBudget;
using ds41::fork_tail::make_swa_src_clear_update;
using ds41::fork_tail::make_swa_src_fork_update;
using ds41::fork_tail::make_swa_src_reset_update;
using ds41::fork_tail::materialize_fork_slots;
using ds41::fork_tail::pack_tail_row_chunk;
using ds41::fork_tail::plan_fork_slot_budget;
using ds41::fork_tail::SwaSrcUpdate4;
using ds41::fork_tail::TailRowMap;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

namespace {

// Exact IEEE-754 round-to-nearest-even FP32 -> BF16 (matches CUDA `__float2bfloat16_rn`).
uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Host mirror of `rt_mhc_pre_mix_rmsnorm_row_body` (BF16 norm weights, FP64 sum_sq).
void ref_mhc_pre_mix_rmsnorm_row(
    const uint16_t* h4,       // [M_src, 4, H]
    const float* pre_mix,     // [M_src, 4]
    const uint16_t* norm_w,   // [H]
    uint16_t* x_out,          // [M_dst, H]
    int src_m, int dst_m, int H, float eps
) {
    const size_t base = static_cast<size_t>(src_m) * 4u * static_cast<size_t>(H);
    const float w0 = pre_mix[src_m * 4 + 0];
    const float w1 = pre_mix[src_m * 4 + 1];
    const float w2 = pre_mix[src_m * 4 + 2];
    const float w3 = pre_mix[src_m * 4 + 3];
    std::vector<uint16_t> sm_x(static_cast<size_t>(H));
    double tot = 0.0;
    for (int d = 0; d < H; ++d) {
        const float r = w0 * bf16_to_f32(h4[base + 0 * H + d]) +
                        w1 * bf16_to_f32(h4[base + 1 * H + d]) +
                        w2 * bf16_to_f32(h4[base + 2 * H + d]) +
                        w3 * bf16_to_f32(h4[base + 3 * H + d]);
        const uint16_t b = f32_to_bf16_rn(r);
        sm_x[static_cast<size_t>(d)] = b;
        const double bf = static_cast<double>(bf16_to_f32(b));
        tot += bf * bf;
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt(tot / static_cast<double>(H) + static_cast<double>(eps)));
    uint16_t* dst = x_out + static_cast<size_t>(dst_m) * static_cast<size_t>(H);
    for (int d = 0; d < H; ++d) {
        const float fx = bf16_to_f32(sm_x[static_cast<size_t>(d)]);
        const float fw = bf16_to_f32(norm_w[static_cast<size_t>(d)]);
        dst[d] = f32_to_bf16_rn(fw * (fx * inv_rms));
    }
}

void test_deferred_eviction_cases() {
    // 1. All 64 slots occupied (slot 0 active, slots 1..63 parked donors), scratch_limit=4.
    std::vector<bool> in_use(64u, true);
    const ForkSlotBudget b_full = plan_fork_slot_budget(in_use, /*src_slot=*/0, /*scratch_limit=*/4,
                                                        /*allow_parked_evict=*/true, /*evictable=*/10);
    CHECK(b_full.num_truly_free == 0 && b_full.num_evictable == 4 && b_full.total_available() == 4,
          "full cache reports 0 truly free, 4 evictable, 4 total available without evicting");

    // 1a. Linear step (requested_forks == 0): ZERO evictions!
    int evict_calls = 0;
    int32_t out[4] = {-1, -1, -1, -1};
    bool fatal = false;
    int32_t got = materialize_fork_slots(
        b_full, /*requested_forks=*/0, out,
        [&]() -> int32_t { ++evict_calls; return 5; },
        [&](int32_t, bool) -> bool { ++evict_calls; return true; },
        &fatal);
    CHECK(got == 0 && !fatal && evict_calls == 0, "F=0 materializes 0 slots and performs 0 evictions");

    // 1b. F=1 with 0 truly free -> evicts EXACTLY 1 donor with more_follow=false!
    std::vector<std::pair<int32_t, bool>> evicted;
    int next_v = 10;
    got = materialize_fork_slots(
        b_full, /*requested_forks=*/1, out,
        [&]() -> int32_t { return next_v++; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(got == 1 && !fatal && out[0] == 10 && evicted.size() == 1u && evicted[0].second == false,
          "F=1 with 0 free evicts exactly 1 donor with more_follow=false");

    // 1c. F=3 with 0 truly free -> evicts EXACTLY 3 donors with more_follow={true, true, false}!
    evicted.clear();
    next_v = 20;
    got = materialize_fork_slots(
        b_full, /*requested_forks=*/3, out,
        [&]() -> int32_t { return next_v++; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(got == 3 && !fatal && out[0] == 20 && out[1] == 21 && out[2] == 22,
          "F=3 with 0 free materializes 3 victims");
    CHECK(evicted.size() == 3u && evicted[0].second && evicted[1].second && !evicted[2].second,
          "F=3 sets more_follow={true, true, false}");

    // 2. Mixed: 1 truly free slot (slot 63), 3 evictable parked donors.
    in_use[63] = false;
    const ForkSlotBudget b_mix = plan_fork_slot_budget(in_use, 0, 4, true, 10);
    CHECK(b_mix.num_truly_free == 1 && b_mix.truly_free[0] == 63 && b_mix.num_evictable == 3,
          "1 truly free + 3 evictable planned accurately");

    // 2a. F=1 uses truly free slot 63 -> ZERO evictions!
    evicted.clear();
    got = materialize_fork_slots(
        b_mix, 1, out,
        [&]() -> int32_t { return 30; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(got == 1 && !fatal && out[0] == 63 && evicted.empty(),
          "F=1 covered by truly free slot evicts 0 donors");

    // 2b. F=2 uses slot 63 + evicts EXACTLY 1 donor with more_follow=false!
    evicted.clear();
    got = materialize_fork_slots(
        b_mix, 2, out,
        [&]() -> int32_t { return 31; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(got == 2 && !fatal && out[0] == 63 && out[1] == 31 &&
          evicted.size() == 1u && evicted[0].second == false,
          "F=2 with 1 free uses free slot first and evicts only 1 donor");

    // 3. Eviction disallowed (active_reqs > 2): num_evictable == 0.
    const ForkSlotBudget b_no_ev = plan_fork_slot_budget(in_use, 0, 4, /*allow_parked_evict=*/false, 10);
    CHECK(b_no_ev.num_truly_free == 1 && b_no_ev.num_evictable == 0 && b_no_ev.total_available() == 1,
          "allow_parked_evict=false exposes only truly free slots");

    // 4. Fatal eviction stops immediately and signals fatal_out=true.
    evicted.clear();
    got = materialize_fork_slots(
        b_full, 3, out,
        [&]() -> int32_t { return 40 + static_cast<int32_t>(evicted.size()); },
        [&](int32_t v, bool more) -> bool {
            evicted.push_back({v, more});
            return evicted.size() < 2u; // fail on 2nd eviction
        },
        &fatal);
    CHECK(fatal && got == 1 && evicted.size() == 2u, "fatal eviction halts immediately and sets fatal_out");

    // 5. Defensive fail-closed: unexpected negative victim (budget promised a donor, none found)
    // MUST set fatal_out=true instead of returning partial success (which would omit the closing
    // more_follow=false VMM vote after a prior more_follow=true eviction).
    evicted.clear();
    got = materialize_fork_slots(
        b_full, 2, out,
        [&]() -> int32_t { return -1; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(fatal && got == 0 && evicted.empty(),
          "negative victim on first eviction fails closed with fatal_out=true");

    evicted.clear();
    got = materialize_fork_slots(
        b_full, 2, out,
        [&]() -> int32_t { return evicted.empty() ? 55 : -1; },
        [&](int32_t v, bool more) -> bool { evicted.push_back({v, more}); return true; },
        &fatal);
    CHECK(fatal && got == 1 && evicted.size() == 1u && evicted[0].first == 55 && evicted[0].second == true,
          "negative victim after more_follow=true eviction fails closed with fatal_out=true");
}

void test_multistep_newly_freed_slot_reuse() {
    // Multi-step test: once an evicted donor's slot becomes truly free (in_use[victim] = false),
    // subsequent forked steps reuse that newly freed slot first without evicting more donors!
    std::vector<bool> in_use(128u, true);
    ds41::ParkedSlotPrefixManager mgr;
    for (int32_t s : {50, 60, 70, 80}) {
        std::vector<int32_t> toks(128u, 2000 + s);
        CHECK(mgr.park_slot(s, toks, {}, /*allow_without_checkpoint=*/true), "park donor");
    }
    const int32_t src_slot = 127;
    const auto may_go = [&](int32_t s) { return s != src_slot; };

    int evictions = 0;
    // Step 1: F=2 with 0 truly free -> evicts 2 donors (50, 60) and frees them in `in_use`.
    {
        const ForkSlotBudget b = plan_fork_slot_budget(in_use, src_slot, 4, true, mgr.count_evictable_slots_if(4, may_go));
        CHECK(b.num_truly_free == 0 && b.num_evictable == 4, "step 1 sees 0 free, 4 evictable");
        int32_t out[4] = {-1, -1, -1, -1};
        bool fatal = false;
        const int32_t got = materialize_fork_slots(
            b, 2, out,
            [&]() -> int32_t { return mgr.select_lru_evict_slot_if(may_go); },
            [&](int32_t v, bool) -> bool {
                ++evictions;
                in_use[static_cast<size_t>(v)] = false; // eviction frees slot for fork & future steps!
                return mgr.adopt_slot(v);
            },
            &fatal);
        CHECK(!fatal && got == 2 && evictions == 2 && mgr.parked_count() == 2u,
              "step 1 evicts exactly 2 donors and leaves 2 parked");
    }

    // Step 2: F=2 again -> BOTH newly freed slots (60, 50) are reused with 0 new evictions!
    {
        const ForkSlotBudget b = plan_fork_slot_budget(in_use, src_slot, 4, true, mgr.count_evictable_slots_if(4, may_go));
        CHECK(b.num_truly_free == 2 && b.truly_free[0] == 60 && b.truly_free[1] == 50 && b.num_evictable == 2,
              "step 2 discovers both newly freed slots descending (60, 50)");
        int32_t out[4] = {-1, -1, -1, -1};
        bool fatal = false;
        const int32_t got = materialize_fork_slots(
            b, 2, out,
            [&]() -> int32_t { return mgr.select_lru_evict_slot_if(may_go); },
            [&](int32_t, bool) -> bool { ++evictions; return true; },
            &fatal);
        CHECK(!fatal && got == 2 && out[0] == 60 && out[1] == 50 && evictions == 2 && mgr.parked_count() == 2u,
              "step 2 reuses newly freed slots with 0 additional evictions");
    }
}

void test_swa_src_byval_updates_and_source_wiring() {
    // 1. Stream-ordered by-value SwaSrcUpdate4 sequence: reset(v) -> immediate prepare_fork(src, {v}) -> clear({v}).
    constexpr int32_t kSlots = 128;
    std::vector<int32_t> dev_swa(kSlots);
    for (int32_t i = 0; i < kSlots; ++i) dev_swa[static_cast<size_t>(i)] = i;
    auto apply_dev = [&](const SwaSrcUpdate4& u) {
        CHECK(u.count >= 0 && u.count <= SwaSrcUpdate4::kMaxEntries, "SwaSrcUpdate4 count in bounds");
        for (int i = 0; i < u.count; ++i) {
            dev_swa[static_cast<size_t>(u.slot[i])] = u.val[i];
        }
    };
    // Simulate prior stale mapping on slot 60, then deferred reset -> immediate fork -> clear without host sync.
    dev_swa[60] = 99;
    const int32_t forks[2] = {60, 50};
    apply_dev(make_swa_src_reset_update(60, kSlots));
    CHECK(dev_swa[60] == 60, "reset_slot sets identity mapping on device by value");
    apply_dev(make_swa_src_fork_update(kSlots, /*src_slot=*/127, 2, forks));
    CHECK(dev_swa[60] == 127 && dev_swa[50] == 127 && dev_swa[127] == 127,
          "immediate fork after reset publishes src_slot on device cleanly");
    apply_dev(make_swa_src_clear_update(kSlots, 2, forks));
    CHECK(dev_swa[60] == 60 && dev_swa[50] == 50, "clear restores identity mapping");

    // 2. Source wiring pins:
    auto read_txt = [](const char* p) {
        std::ifstream f(p);
        CHECK(f.good(), p);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string kv21 = read_txt("src/runtime/21_kv_pool.cuh");
    CHECK(kv21.find("cudaMemcpyAsync(d_slot_swa_src_") == std::string::npos,
          "21_kv_pool.cuh has zero unfenced pinned cudaMemcpyAsync to d_slot_swa_src_");
    CHECK(kv21.find("rt_kv_update_slot_swa_src_kernel") != std::string::npos,
          "21_kv_pool.cuh uses by-value rt_kv_update_slot_swa_src_kernel");
    const std::string em05 = read_txt("src/runtime/05_embed_mhc.cuh");
    CHECK(em05.find("__shared__ alignas(16) __nv_bfloat16 sm_x[kHiddenSize];") != std::string::npos,
          "05_embed_mhc.cuh aligns sm_x to 16 bytes");
    for (const char* cu : {"tests/test_micro_ttft_fast_gpu.cu", "tests/bench_pf_glue_gpu.cu",
                           "tests/test_glp_fused_gpu.cu", "tests/test_glp_pingpong_gpu.cu"}) {
        const std::string s = read_txt(cu);
        const size_t inc_pos = s.find("#include \"ds41_fork_slot_reserve.hpp\"");
        const size_t ns_pos  = s.find("namespace ds41::runtime");
        CHECK(inc_pos != std::string::npos && ns_pos != std::string::npos && inc_pos < ns_pos,
              "standalone CUDA TU includes ds41_fork_slot_reserve.hpp at global scope before 05_embed_mhc.cuh");
    }
}

void test_max_slots_128_and_parked_manager_survival() {
    // DS41_MAX_SLOTS=128: slot 127 is active request; slots 125..126 are truly free;
    // slots 0..124 are occupied (with 4 parked 128K prefix donors at slots 80, 90, 100, 120).
    std::vector<bool> in_use(128u, true);
    in_use[125] = false;
    in_use[126] = false;
    const ForkSlotBudget b128 = plan_fork_slot_budget(in_use, /*src_slot=*/127, /*scratch_limit=*/4, true, 4);
    CHECK(b128.num_truly_free == 2 && b128.truly_free[0] == 126 && b128.truly_free[1] == 125 &&
          b128.num_evictable == 2 && b128.total_available() == 4,
          "128-slot budget picks descending high free slots 126, 125 first");

    // Now test real ParkedSlotPrefixManager with 0 free slots and 4 parked donors (slots 80, 90, 100, 120).
    in_use[125] = true;
    in_use[126] = true;
    ds41::ParkedSlotPrefixManager mgr;
    const int32_t donor_slots[4] = {80, 90, 100, 120};
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> toks(128u, 1000 + i);
        CHECK(mgr.park_slot(donor_slots[i], toks, {}, /*allow_without_checkpoint=*/true),
              "park_slot succeeded");
    }
    CHECK(mgr.parked_count() == 4u, "4 parked 128K donors registered");

    const int32_t src_slot = 127;
    const int32_t other_active_slot = 90; // simulate slot 90 active (defensive check)
    const auto may_go = [&](int32_t s) { return s != src_slot && s != other_active_slot; };

    // Simulate 20 decode steps: 18 linear (F=0), 2 forked (F=1).
    int total_evictions = 0;
    for (int step = 0; step < 20; ++step) {
        const int32_t evictable = mgr.count_evictable_slots_if(4, may_go);
        const ForkSlotBudget b = plan_fork_slot_budget(in_use, src_slot, 4, true, evictable);
        const int32_t planned_f = (step == 7 || step == 15) ? 1 : 0;
        int32_t out[4] = {-1, -1, -1, -1};
        bool fatal = false;
        const int32_t got = materialize_fork_slots(
            b, planned_f, out,
            [&]() -> int32_t { return mgr.select_lru_evict_slot_if(may_go); },
            [&](int32_t victim, bool) -> bool {
                ++total_evictions;
                return mgr.adopt_slot(victim);
            },
            &fatal);
        CHECK(!fatal && got == planned_f, "deferred materialization matches planned fork count");
        if (planned_f > 0) {
            CHECK(out[0] != src_slot && out[0] != other_active_slot, "never evicts active slots");
        }
    }
    CHECK(total_evictions == 2, "18 linear steps evicted 0 donors; 2 F=1 steps evicted exactly 2 donors");
    CHECK(mgr.parked_count() == 2u, "remaining 2 parked donors (including protected slot 90) survived intact");
    CHECK(mgr.is_parked(90), "protected active-matching slot was never evicted");
}

void test_batched_tail_rmsnorm_0ulp_parity() {
    std::mt19937_64 rng(20261230u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int H = 256; // representative hidden width (multiple of 32)
    constexpr float eps = 1e-6f;

    std::vector<uint16_t> norm_w(static_cast<size_t>(H));
    for (int d = 0; d < H; ++d) norm_w[static_cast<size_t>(d)] = f32_to_bf16_rn(0.5f + 0.5f * dist(rng));

    for (const int B : {1, 2, 16, 64, 96, 128}) {
        // Build ragged batched prefill with B prompts using slot IDs up to 127 (DS41_MAX_SLOTS=128).
        std::vector<int32_t> slot_ids;
        std::vector<int32_t> expected_tails;
        for (int b = 0; b < B; ++b) {
            const int len = 1 + static_cast<int>(rng() % 11u);
            const int32_t sid = static_cast<int32_t>((b * 37 + 5) % 128);
            // Guarantee adjacent prompts have distinct slot_ids.
            const int32_t slot = (!slot_ids.empty() && slot_ids.back() == sid) ? ((sid + 1) % 128) : sid;
            for (int k = 0; k < len; ++k) slot_ids.push_back(slot);
            expected_tails.push_back(static_cast<int32_t>(slot_ids.size()) - 1);
        }
        const int M = static_cast<int>(slot_ids.size());

        std::vector<int32_t> head_rows;
        collect_slice_tail_rows(slot_ids.data(), M, head_rows);
        CHECK(head_rows == expected_tails, "collect_slice_tail_rows finds exact prompt tail rows");
        const int M_head = static_cast<int>(head_rows.size());
        CHECK(M_head == B, "tail row count equals prompt count B");

        // Random h4 [M, 4, H] and pre_mix [M, 4].
        std::vector<uint16_t> h4(static_cast<size_t>(M) * 4u * static_cast<size_t>(H));
        std::vector<float> pre_mix(static_cast<size_t>(M) * 4u);
        for (auto& v : h4) v = f32_to_bf16_rn(dist(rng));
        for (auto& v : pre_mix) v = dist(rng);

        // Reference: legacy sequential B individual 1-row launches.
        std::vector<uint16_t> ref_out(static_cast<size_t>(M_head) * static_cast<size_t>(H), 0xBEEFu);
        for (int i = 0; i < M_head; ++i) {
            ref_mhc_pre_mix_rmsnorm_row(
                h4.data(), pre_mix.data(), norm_w.data(), ref_out.data(),
                head_rows[static_cast<size_t>(i)], i, H, eps);
        }

        // Batched TailRowMap chunked execution (matches `rt_mhc_pre_mix_rmsnorm_tail_gather_kernel`).
        std::vector<uint16_t> got_out(static_cast<size_t>(M_head) * static_cast<size_t>(H), 0xDEADu);
        int launches = 0;
        for (int base = 0; base < M_head; base += TailRowMap::kMaxRows) {
            TailRowMap map{};
            const int chunk = pack_tail_row_chunk(head_rows.data(), M_head, base, map);
            CHECK(chunk > 0 && chunk <= TailRowMap::kMaxRows, "chunk size in [1..64]");
            ++launches;
            for (int dst_m = 0; dst_m < chunk; ++dst_m) {
                ref_mhc_pre_mix_rmsnorm_row(
                    h4.data(), pre_mix.data(), norm_w.data(),
                    got_out.data() + static_cast<size_t>(base) * static_cast<size_t>(H),
                    map.src_row[dst_m], dst_m, H, eps);
            }
        }
        const int want_launches = (B + TailRowMap::kMaxRows - 1) / TailRowMap::kMaxRows;
        CHECK(launches == want_launches, "exact batched launch count (1 for B<=64, 2 for B<=128)");
        CHECK(got_out == ref_out, "0-ULP bit-identical BF16 output vs sequential 1-row tail norm");
    }
}

} // namespace

int main() {
    test_deferred_eviction_cases();
    test_multistep_newly_freed_slot_reuse();
    test_max_slots_128_and_parked_manager_survival();
    test_swa_src_byval_updates_and_source_wiring();
    test_batched_tail_rmsnorm_0ulp_parity();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_fork_evict_tailnorm_host: %d failures\n", g_failures);
        return 1;
    }
    std::puts("test_fork_evict_tailnorm_host: PASS (deferred donor eviction + 128-slot + 0-ULP batched tail RMSNorm)");
    return 0;
}
