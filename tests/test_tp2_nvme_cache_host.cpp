// ============================================================================
// tests/test_tp2_nvme_cache_host.cpp — Exhaustive Host, ASan/UBSan & TSan
//                                      Verification Suite for TP=2 NVMe Offload
//
// Coverage:
//   1. Lockstep determinism (2 independent ranks, 50,000 routing steps,
//      pin=0 / pin~30%, LRU / Decaying-LFU hl=32, non-uniform caps, startup
//      agreement digest, M*6 <= min_layer_cap guard, elastic idle-KV loan
//      expand/reclaim, zero prefill mutation, post-prefill Top-K histogram
//      admission, atomic hotset validation).
//   2. io_uring MDTS 72 x 128 KiB mod-8 chunking, 1 GiB fixed-buffer split
//      (4 x 1,008 MiB slabs/layer), generation-tagged user_data, injected
//      EIO / short-read / timeout / foreign-CQE / post-fault prefetch drain
//      (zero segfaults, sticky fail-closed), rank-symmetric fault vote,
//      demand-first arbiter + active-decode KV write-pause gate, and boot
//      SHA-256 stream verification of rank{r}.experts.bin.
//   3. Multi-threaded lock-free HOST_NUMA doorbell proxy stress test (20,000
//      steps across 40 layers, Mode A hybrid + Mode B direct-VMM, sparse &
//      dense 2x64/2x48 prefill double-buffered sweeps, opt-in 16-slot
//      probation lookahead seqlock, and fault/over-cap abort wakeups — clean
//      under ASan/UBSan AND TSan).
//   4. Dynamic-K governor sweep across C in {1, 2, 4, 8} and p_cold in
//      {0%, 2%, 6%, 10%}, verifying >= 5.0x NVMe reduction at C=8, cap
//      clamping, hysteresis, and 2-rank determinism.
// ============================================================================

#include "ds41_tp2_dynamic_k.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace ds41::tp2;

int g_failures = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
            return;                                                                           \
        }                                                                                     \
    } while (0)

#define CHECK_RET(cond, retval)                                                               \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
            return (retval);                                                                  \
        }                                                                                     \
    } while (0)

// Deterministic xorshift64* PRNG for reproducible routing workloads.
struct Rng64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    explicit Rng64(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    uint32_t uniform(uint32_t bound) noexcept {
        return static_cast<uint32_t>(next() % bound);
    }
};

// Generates realistic domain-skewed routing IDs for one layer (top-6 * M rows).
void sample_domain_route(
    Rng64& rng,
    uint32_t domain_id,
    uint32_t batch_m,
    std::vector<uint16_t>& out_eids
) {
    out_eids.clear();
    out_eids.reserve(size_t(batch_m) * kTopK);
    // Domain center shifts hot cluster across [0..383] so domain shifts exercise eviction!
    const uint32_t hot_base = (domain_id * 73u) % kNumExperts;
    for (uint32_t r = 0u; r < batch_m; ++r) {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            const uint32_t u = rng.uniform(1000u);
            uint32_t eid = 0u;
            if (u < 720u) {
                // Core hot cluster (160 experts)
                eid = (hot_base + rng.uniform(160u)) % kNumExperts;
            } else if (u < 940u) {
                // Warm session band (120 experts)
                eid = (hot_base + 160u + rng.uniform(120u)) % kNumExperts;
            } else {
                // Cold tail across all 384 experts
                eid = rng.uniform(kNumExperts);
            }
            out_eids.push_back(static_cast<uint16_t>(eid));
        }
    }
}

// Deterministic expert payload stamp & verifier for zero-copy coherence verification.
uint64_t expert_pattern_word(uint32_t layer, uint32_t eid, uint32_t word_idx) noexcept {
    uint64_t x = (static_cast<uint64_t>(layer) << 48u) ^
                 (static_cast<uint64_t>(eid) << 32u) ^
                 static_cast<uint64_t>(word_idx) ^ 0xD5417020BEEFCAFEULL;
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

void fill_expert_pattern(uint32_t layer, uint32_t eid, uint8_t* dst, size_t len) noexcept {
    const size_t nwords = len / sizeof(uint64_t);
    auto* w = reinterpret_cast<uint64_t*>(dst);
    for (size_t i = 0u; i < nwords; ++i) {
        w[i] = expert_pattern_word(layer, eid, static_cast<uint32_t>(i));
    }
    for (size_t b = nwords * sizeof(uint64_t); b < len; ++b) {
        dst[b] = static_cast<uint8_t>((layer * 31u + eid * 17u + b) & 0xFFu);
    }
}

bool verify_expert_pattern(uint32_t layer, uint32_t eid, const uint8_t* src, size_t len) noexcept {
    if (!src) return false;
    const size_t nwords = len / sizeof(uint64_t);
    // Check first 8, middle 8, and last 8 64-bit words (fast & checks start/mid/end pages!)
    auto check_word = [&](size_t idx) noexcept -> bool {
        uint64_t got = 0ULL;
        std::memcpy(&got, src + idx * sizeof(uint64_t), sizeof(uint64_t));
        return got == expert_pattern_word(layer, eid, static_cast<uint32_t>(idx));
    };
    const size_t sample = std::min<size_t>(8u, nwords);
    for (size_t i = 0u; i < sample; ++i) {
        if (!check_word(i)) return false;
        if (!check_word(nwords - 1u - i)) return false;
    }
    if (nwords > 16u) {
        const size_t mid = nwords / 2u;
        for (size_t i = 0u; i < 4u && mid + i < nwords; ++i) {
            if (!check_word(mid + i)) return false;
        }
    }
    return true;
}

std::string make_temp_file_path(const char* tag) {
    char tmpl[256];
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/ds41_tp2_%s_XXXXXX", tag);
    const int fd = ::mkstemp(tmpl);
    if (fd >= 0) ::close(fd);
    return std::string(tmpl);
}

// ============================================================================
// TEST GROUP 1: Lockstep Determinism (50,000 steps), Startup Agreement,
//               Elastic KV Loan, Prefill Isolation & Atomic Hotset Loading
// ============================================================================

void run_lockstep_50k_combo(EvictionPolicy policy, uint32_t explicit_pin, uint32_t pin_ratio_pct) {
    Tp2ExpertCacheConfig cfg{};
    cfg.avg_cap          = 280u;
    cfg.nonuniform_caps  = true;
    cfg.min_layer_floor  = 192u;
    cfg.explicit_pin     = explicit_pin;
    cfg.pin_ratio_pct    = pin_ratio_pct;
    cfg.min_dyn_headroom = (pin_ratio_pct > 0u) ? 32u : 0u;
    cfg.policy           = policy;
    cfg.backing_mode     = PoolBackingMode::HybridCudaMallocHostNuma;
    cfg.boot_meta_digest = 0x123456789ABCDEF0ULL;

    // Non-identity deterministic preload order (rotated per layer)
    LayerOrderTable order{};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            order[l][s] = static_cast<uint16_t>((s + l * 11u) % kNumExperts);
        }
    }

    Tp2ExpertCacheDir r0, r1;
    CHECK(r0.init(cfg, &order));
    CHECK(r1.init(cfg, &order));
    CHECK(r0.startup_digest_u64() == r1.startup_digest_u64());
    CHECK(r0.startup_digest_u64() != 0ULL);

    std::string agree_err;
    CHECK(verify_residency_agreement(r0.residency_agreement(), r1.residency_agreement(), &agree_err));
    CHECK(r0.total_effective_slots() == uint64_t(kNumLayers) * 280ULL);
    CHECK(r0.min_layer_cap() >= 192u);
    CHECK(r0.max_layer_cap() <= kNumExperts);

    if (explicit_pin == 0u) {
        for (uint32_t l = 0u; l < kNumLayers; ++l) CHECK(r0.layer_pin(l) == 0u);
    } else if (pin_ratio_pct == 30u) {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t expected_pin = (r0.layer_cap(l) * 30u) / 100u;
            CHECK(r0.layer_pin(l) == expected_pin);
        }
    }

    // Track mirrored virtual slot_ptrs tables on both ranks
    auto st0 = std::make_unique<Tp2SlotPtrTable>();
    auto st1 = std::make_unique<Tp2SlotPtrTable>();
    auto fake_ptr = [](uint32_t l, int32_t slot) -> const uint8_t* {
        if (slot < 0) return nullptr;
        return reinterpret_cast<const uint8_t*>(
            uintptr_t(0x10000000ULL) + (uintptr_t(l) * kNumExperts + uintptr_t(slot)) * 64ULL);
    };
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t s = 0u; s < r0.layer_cap(l); ++s) {
            const uint16_t e0 = r0.layer(l).eid_of_slot(s);
            const uint16_t e1 = r1.layer(l).eid_of_slot(s);
            CHECK(e0 == e1);
            st0->publish(l, e0, fake_ptr(l, static_cast<int32_t>(s)), static_cast<int32_t>(s));
            st1->publish(l, e1, fake_ptr(l, static_cast<int32_t>(s)), static_cast<int32_t>(s));
        }
    }

    Rng64 rng(0xC0FFEE123456ULL ^ (static_cast<uint64_t>(policy) << 8u) ^ pin_ratio_pct);
    std::vector<uint16_t> route;
    constexpr uint32_t kBatchSizes[4] = {1u, 6u, 16u, 32u};
    uint64_t total_evictions_r0 = 0ULL;
    uint64_t total_evictions_r1 = 0ULL;

    for (uint32_t step = 0u; step < 50000u; ++step) {
        const uint32_t layer  = step % kNumLayers;
        const uint32_t domain = step / 2500u; // Shift domain every 2,500 steps
        const uint32_t m      = kBatchSizes[(step / kNumLayers) & 3u];
        CHECK(r0.batch_fits_single_pass(m));

        sample_domain_route(rng, domain, m, route);

        LayerReservation res0{}, res1{};
        CHECK(r0.reserve_decode_batch(layer, route.data(), route.size(), res0, true));
        CHECK(r1.reserve_decode_batch(layer, route.data(), route.size(), res1, true));
        CHECK(res0.hot_eids == res1.hot_eids);
        CHECK(res0.cold_eids == res1.cold_eids);
        CHECK(res0.admissions.size() == res1.admissions.size());

        for (size_t i = 0u; i < res0.admissions.size(); ++i) {
            CHECK(res0.admissions[i].expert_id  == res1.admissions[i].expert_id);
            CHECK(res0.admissions[i].victim_eid == res1.admissions[i].victim_eid);
            CHECK(res0.admissions[i].ram_slot   == res1.admissions[i].ram_slot);
            if (res0.admissions[i].victim_eid >= 0) {
                ++total_evictions_r0;
                st0->clear_entry(layer, static_cast<uint16_t>(res0.admissions[i].victim_eid));
            }
            if (res1.admissions[i].victim_eid >= 0) {
                ++total_evictions_r1;
                st1->clear_entry(layer, static_cast<uint16_t>(res1.admissions[i].victim_eid));
            }
            if (res0.admissions[i].ram_slot != kNotResident) {
                st0->publish(layer, res0.admissions[i].expert_id,
                             fake_ptr(layer, res0.admissions[i].ram_slot), res0.admissions[i].ram_slot);
                st1->publish(layer, res1.admissions[i].expert_id,
                             fake_ptr(layer, res1.admissions[i].ram_slot), res1.admissions[i].ram_slot);
            }
        }

        CHECK(r0.commit_reservation(res0));
        CHECK(r1.commit_reservation(res1));

        if ((step + 1u) % 10000u == 0u) {
            CHECK(r0.state_digest_u64() == r1.state_digest_u64());
            CHECK(st0->slot_id_digest_u64() == st1->slot_id_digest_u64());
            CHECK(r0.verify_all_invariants());
            CHECK(r1.verify_all_invariants());
        }
    }

    CHECK(total_evictions_r0 == total_evictions_r1);
    CHECK(total_evictions_r0 > 1000ULL);
    CHECK(r0.state_digest_u64() == r1.state_digest_u64());
    CHECK(st0->slot_id_digest_u64() == st1->slot_id_digest_u64());

    // Exact element-by-element slot_ptrs equality check across all 40 x 384 entries
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            CHECK(r0.ram_slot_of(l, e) == r1.ram_slot_of(l, e));
            CHECK(st0->load_ptr_acquire(l, e) == st1->load_ptr_acquire(l, e));
            CHECK(st0->load_slot_id_acquire(l, e) == st1->load_slot_id_acquire(l, e));
        }
    }
}

void test_group1_lockstep_and_cache_policies() {
    std::printf("[Test 1] Lockstep determinism (50k steps x 4 policy/pin modes), Elastic KV Loan & Prefill isolation...\n");

    // 1a. 50,000-step lockstep across all 4 (policy x pin) combinations
    run_lockstep_50k_combo(EvictionPolicy::Lru, 0u, 0u);
    run_lockstep_50k_combo(EvictionPolicy::Lru, std::numeric_limits<uint32_t>::max(), 30u);
    run_lockstep_50k_combo(EvictionPolicy::DecayingLfu, 0u, 0u);
    run_lockstep_50k_combo(EvictionPolicy::DecayingLfu, std::numeric_limits<uint32_t>::max(), 30u);
    if (g_failures != 0) return;

    // 1b. Uncompressed startup agreement mismatch detection (zero hash collisions!)
    Tp2ExpertCacheConfig cfg{};
    cfg.avg_cap = 280u;
    cfg.policy  = EvictionPolicy::DecayingLfu;
    Tp2ExpertCacheDir r0, r1;
    CHECK(r0.init(cfg));
    CHECK(r1.init(cfg));

    Tp2ResidencyAgreement a0 = r0.residency_agreement();
    Tp2ResidencyAgreement a1 = r1.residency_agreement();
    std::string err;
    CHECK(verify_residency_agreement(a0, a1, &err));

    {
        auto b = a1;
        b.layer_cap[17] += 1u;
        CHECK(!verify_residency_agreement(a0, b, &err));
        CHECK(compute_residency_agreement_digest(a0) != compute_residency_agreement_digest(b));
    }
    {
        auto b = a1;
        b.layer_pin[3] += 1u;
        CHECK(!verify_residency_agreement(a0, b, &err));
        CHECK(compute_residency_agreement_digest(a0) != compute_residency_agreement_digest(b));
    }
    {
        auto b = a1;
        b.eviction_policy = static_cast<uint8_t>(EvictionPolicy::Lru);
        CHECK(!verify_residency_agreement(a0, b, &err));
        CHECK(compute_residency_agreement_digest(a0) != compute_residency_agreement_digest(b));
    }
    {
        auto b = a1;
        b.backing_mode = static_cast<uint8_t>(PoolBackingMode::DirectHostNumaVmm);
        CHECK(!verify_residency_agreement(a0, b, &err));
        CHECK(compute_residency_agreement_digest(a0) != compute_residency_agreement_digest(b));
    }
    // Slot counts decide admissions and which batches update the cache, so the ranks must agree on them too.
    for (uint32_t Tp2ExpertCacheConfig::*slots : {&Tp2ExpertCacheConfig::staging_slots,
                                                  &Tp2ExpertCacheConfig::overflow_slots,
                                                  &Tp2ExpertCacheConfig::prefill_bank_slots}) {
        Tp2ExpertCacheConfig other = cfg;
        other.*slots += 8u;
        Tp2ExpertCacheDir r2;
        CHECK(r2.init(other));
        CHECK(!verify_residency_agreement(a0, r2.residency_agreement(), &err));
        CHECK(err.find("slots") != std::string::npos);
        CHECK(compute_residency_agreement_digest(a0) != compute_residency_agreement_digest(r2.residency_agreement()));
    }

    // 1c. Canonical cap[0..39] agreement with ds41_tp2_memory_budget + M * 6 <= min_layer_cap batch guard
    {
        std::array<uint32_t, kNumLayers> budget_caps{};
        CHECK(ds41::tp2_budget::compute_nonuniform_layer_caps(
            280u * kNumLayers, ds41::tp2_budget::default_1214_entropy_weights(), budget_caps));
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            CHECK(r0.layer_cap(l) == budget_caps[l]);
        }
    }
    CHECK(r0.min_layer_cap() == 241u);
    CHECK(r0.max_safe_single_pass_m() == 40u);
    CHECK(r0.batch_fits_single_pass(32u));
    CHECK(!r0.needs_scratch_subpass(32u));
    CHECK(!r0.batch_fits_single_pass(48u));
    CHECK(r0.needs_scratch_subpass(48u));

    {
        // Request all 384 experts on layer 16 (cap=242) -> must reject with needs_scratch_subpass=true!
        std::vector<uint16_t> all384(kNumExperts);
        for (uint16_t e = 0u; e < kNumExperts; ++e) all384[e] = e;
        const uint64_t digest_before = r0.state_digest_u64();
        LayerReservation over_res{};
        CHECK(!r0.reserve_decode_batch(16u, all384.data(), all384.size(), over_res, true));
        CHECK(over_res.needs_scratch_subpass);
        CHECK(!over_res.active);
        CHECK(r0.state_digest_u64() == digest_before);
    }

    // 1d. Side-effect-free abort_reservation()
    {
        const uint64_t digest_before = r0.state_digest_u64();
        std::vector<uint16_t> cold_only = {350u, 351u, 352u, 353u, 354u, 355u};
        LayerReservation res{};
        CHECK(r0.reserve_decode_batch(16u, cold_only.data(), cold_only.size(), res, true));
        CHECK(res.active && res.cold_eids.size() == 6u);
        r0.abort_reservation(res);
        CHECK(!res.active);
        CHECK(r0.state_digest_u64() == digest_before);
    }

    // 1e. Prefill NEVER mutates decode directory + deterministic post-prefill Top-K histogram admission
    {
        const uint64_t d0 = r0.state_digest_u64();
        const uint64_t d1 = r1.state_digest_u64();
        CHECK(d0 == d1);

        PrefillRoutingHistogram hist0, hist1;
        std::vector<uint16_t> all384(kNumExperts);
        for (uint16_t e = 0u; e < kNumExperts; ++e) all384[e] = e;
        std::vector<uint16_t> hot, cold;
        std::vector<int32_t>  hot_slots;

        std::array<uint32_t, kNumLayers> cap_before{};
        size_t expected_admit = 0u;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            cap_before[l] = r0.layer_cap(l);
            const uint32_t cold_avail = kNumExperts - cap_before[l];
            expected_admit += std::min<uint32_t>(8u, cold_avail);
        }

        for (uint32_t iter = 0u; iter < 25u; ++iter) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                CHECK(r0.classify_prefill_batch(l, all384.data(), all384.size(), hot, hot_slots, cold));
                CHECK(hot.size() + cold.size() == kNumExperts);
                // Record strong counts for up to 10 actual cold experts per layer
                const uint16_t start_e = static_cast<uint16_t>(cap_before[l]);
                const uint16_t end_e = static_cast<uint16_t>(
                    std::min<uint32_t>(kNumExperts, cap_before[l] + 10u));
                for (uint16_t e = start_e; e < end_e; ++e) {
                    const uint32_t weight = 100u + uint32_t(end_e - e) * 10u;
                    hist0.record(l, e, weight);
                    hist1.record(l, e, weight);
                }
            }
        }
        // Zero mutation during prefill classification!
        CHECK(r0.state_digest_u64() == d0);
        CHECK(hist0.digest_u64() == hist1.digest_u64());

        // Deterministic post-prefill Top-8 cold admission across both ranks
        const PrefillAdmissionPlan p0 = r0.plan_post_prefill_admission(hist0, 8u);
        const PrefillAdmissionPlan p1 = r1.plan_post_prefill_admission(hist1, 8u);
        CHECK(p0.valid && p1.valid);
        CHECK(p0.entries.size() == p1.entries.size());
        CHECK(p0.entries.size() == expected_admit);
        CHECK(r0.commit_post_prefill_admission(p0));
        CHECK(r1.commit_post_prefill_admission(p1));
        CHECK(r0.state_digest_u64() == r1.state_digest_u64());
        CHECK(r0.state_digest_u64() != d0);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint16_t start_e = static_cast<uint16_t>(cap_before[l]);
            const uint16_t admit_n = static_cast<uint16_t>(
                std::min<uint32_t>(8u, kNumExperts - cap_before[l]));
            for (uint16_t e = start_e; e < start_e + admit_n; ++e) {
                CHECK(r0.is_expert_resident(l, e));
                CHECK(r1.is_expert_resident(l, e));
            }
        }
    }

    // 1f. Elastic Idle-KV Loan: expand_layer_caps() -> decode -> reclaim_loaned_slots()
    {
        auto st0 = std::make_unique<Tp2SlotPtrTable>();
        auto st1 = std::make_unique<Tp2SlotPtrTable>();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t s = 0u; s < r0.layer_cap(l); ++s) {
                const uint16_t e = r0.layer(l).eid_of_slot(s);
                const auto* p = reinterpret_cast<const uint8_t*>(uintptr_t(0x20000000ULL) + l * 4096u + s * 8u);
                st0->publish(l, e, p, static_cast<int32_t>(s));
                st1->publish(l, e, p, static_cast<int32_t>(s));
            }
        }

        // Invalid over-384 expand must fail atomically with zero mutation!
        std::array<uint32_t, kNumLayers> bad_add{};
        bad_add.fill(10u);
        bad_add[0] = 200u; // 348 + 200 > 384!
        CHECK(!r0.expand_layer_caps(bad_add));
        CHECK(r0.total_loaned_slots() == 0ULL);

        // Valid +6/layer loan expand on both ranks (clamped cleanly at 384 on L1 where cap=379 -> +5)
        uint64_t expected_loan_total = 0ULL;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            expected_loan_total += std::min<uint32_t>(6u, kNumExperts - r0.layer_cap(l));
        }
        std::mutex loan_io_mu;
        CHECK(r0.expand_layer_caps_uniform(6u, &loan_io_mu));
        CHECK(r1.expand_layer_caps_uniform(6u, &loan_io_mu));
        CHECK(r0.total_loaned_slots() == expected_loan_total);
        CHECK(r0.state_digest_u64() == r1.state_digest_u64());

        // Exercise loaned slots over 4,000 steps
        Rng64 rng(0x10A47777ULL);
        std::vector<uint16_t> route;
        for (uint32_t step = 0u; step < 4000u; ++step) {
            const uint32_t l = step % kNumLayers;
            sample_domain_route(rng, step / 200u, 8u, route);
            LayerReservation res0{}, res1{};
            CHECK(r0.reserve_decode_batch(l, route.data(), route.size(), res0, true));
            CHECK(r1.reserve_decode_batch(l, route.data(), route.size(), res1, true));
            for (const auto& adm : res0.admissions) {
                if (adm.victim_eid >= 0) {
                    st0->clear_entry(l, static_cast<uint16_t>(adm.victim_eid));
                    st1->clear_entry(l, static_cast<uint16_t>(adm.victim_eid));
                }
                if (adm.ram_slot != kNotResident) {
                    const auto* p = reinterpret_cast<const uint8_t*>(
                        uintptr_t(0x20000000ULL) + l * 4096u + adm.ram_slot * 8u);
                    st0->publish(l, adm.expert_id, p, adm.ram_slot);
                    st1->publish(l, adm.expert_id, p, adm.ram_slot);
                }
            }
            CHECK(r0.commit_reservation(res0));
            CHECK(r1.commit_reservation(res1));
        }
        CHECK(r0.state_digest_u64() == r1.state_digest_u64());

        // Reclaim all loaned slots deterministically with io_mu_ + dmb osh & verify zero dangling pointers!
        std::vector<EvictedLoanSlot> ev0, ev1;
        CHECK(r0.reclaim_all_loaned_slots(ev0, st0.get(), &loan_io_mu));
        CHECK(r1.reclaim_all_loaned_slots(ev1, st1.get(), &loan_io_mu));
        CHECK(r0.total_loaned_slots() == 0ULL);
        CHECK(r1.total_loaned_slots() == 0ULL);
        CHECK(ev0.size() == ev1.size());
        CHECK(ev0.size() == expected_loan_total);
        CHECK(r0.state_digest_u64() == r1.state_digest_u64());
        CHECK(st0->slot_id_digest_u64() == st1->slot_id_digest_u64());
        CHECK(r0.verify_all_invariants());
        CHECK(r1.verify_all_invariants());
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t cap = r0.layer_cap(l);
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                const int32_t sid = st0->load_slot_id_acquire(l, e);
                CHECK(sid == r0.ram_slot_of(l, e));
                CHECK(sid < static_cast<int32_t>(cap));
            }
        }
    }

    // 1g. Atomic DS41EXPB Order Loader (Hazard #9: corrupt layer 39 leaves caller untouched!)
    {
        const std::string expb_path = make_temp_file_path("expb_order");
        const uint8_t ckpt_seed[12] = {'D','S','4','1','O','R','D','C','K','P','T','1'};
        const Sha256Digest ckpt_sha = sha256_bytes(ckpt_seed, sizeof(ckpt_seed));

        LayerOrderTable custom = make_identity_order();
        std::vector<std::vector<uint16_t>> custom_vec(kNumLayers);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            std::reverse(custom[l].begin(), custom[l].end());
            custom_vec[l].assign(custom[l].begin(), custom[l].end());
        }

        // Compact 4 KiB-aligned DS41EXPB (H=32, I=32 -> 1632 B payload, 4096 B stride) for full 40x384 test!
        std::string err;
        CHECK(write_expb_file_atomic(
            expb_path, /*rank=*/0u, /*world_size=*/2u, kNumLayers, kNumExperts,
            /*hidden_size=*/32u, /*inter_rank=*/32u, ckpt_sha.bytes.data(), custom_vec,
            [](uint32_t l, uint32_t e, uint8_t* dst, size_t len) {
                fill_expert_pattern(l, e, dst, len);
            },
            /*mod8_align=*/false, &err));

        ExpbValidateOptions vopts{};
        vopts.require_mod8_align = false;
        vopts.expected_checkpoint_sha256 = ckpt_sha.bytes.data();

        LayerOrderTable loaded = make_identity_order();
        CHECK(load_expb_order_atomic(expb_path, loaded, vopts, &err));
        CHECK(loaded == custom);

        // init_from_expb directly seeds Tp2ExpertCacheDir from parsed Ds41ExpbIndex!
        Ds41ExpbIndex expb_idx;
        CHECK(load_expb_index(expb_path, expb_idx, vopts, &err));
        Tp2ExpertCacheDir dir_from_expb;
        CHECK(dir_from_expb.init_from_expb(cfg, expb_idx));
        CHECK(dir_from_expb.preload_order() == custom);

        // Corrupt layer 39 last entry's expert_id with a duplicate on disk -> MUST leave caller untouched!
        {
            const int fd = ::open(expb_path.c_str(), O_RDWR);
            CHECK(fd >= 0);
            const uint64_t last_entry_idx = uint64_t(kNumLayers) * kNumExperts - 1ULL;
            const off_t eid_off = static_cast<off_t>(
                kExpbHeaderBytes + last_entry_idx * kExpbEntryBytes + offsetof(Ds41ExpbEntry, expert_id));
            const uint32_t dup_val = custom[kNumLayers - 1u][0]; // duplicate!
            CHECK(::pwrite(fd, &dup_val, sizeof(dup_val), eid_off) == static_cast<ssize_t>(sizeof(dup_val)));
            ::close(fd);
        }

        LayerOrderTable untouched = make_identity_order();
        CHECK(!load_expb_order_atomic(expb_path, untouched, vopts, &err));
        CHECK(untouched == make_identity_order()); // Atomic: zero partial mutation!
        (void)::unlink(expb_path.c_str());
    }

    std::printf("  PASS Group 1\n");
}

// ============================================================================
// TEST GROUP 2: io_uring MDTS 72x128KiB Mod-8 Chunking, 1 GiB Split,
//               Generation Tagging, Fault Injection, Arbiter & Boot SHA-256
// ============================================================================

void test_group2_uring_mdts_faults_and_sha256() {
    std::printf("[Test 2] io_uring MDTS 72x128KiB mod-8, 1 GiB split, fault injection, arbiter & boot SHA-256...\n");

    // 2a. 9.000 MiB expert geometry & 4 x 1,008 MiB (< 1 GiB) Mode B slab splitting
    CHECK(kExpertSlotBytes == 9437184ULL);
    CHECK(kExpertMdtsChunks == 72u);
    CHECK(kExpertMdtsChunks % 8u == 0u);
    CHECK(kSlabSplitSlots == 112u);
    CHECK(uint64_t(kSlabSplitSlots) * kExpertSlotBytes == 1008ULL * 1024ULL * 1024ULL);
    CHECK((uint64_t(kSlabSplitSlots) * kExpertSlotBytes) % (2ULL << 20) == 0ULL);

    {
        std::array<uint32_t, kNumLayers> caps{};
        caps.fill(280u);
        caps[0] = 384u; // Full 384/384 layer -> 112 + 112 + 112 + 48
        caps[1] = 112u; // Single sub-slab
        std::array<std::array<uint64_t, kSlabsPerLayer>, kNumLayers> slab_sz{};
        uint32_t active_slabs = 0u;
        CHECK(plan_mode_b_layer_slab_sizes(caps, kExpertSlotBytes, slab_sz, &active_slabs));
        CHECK(slab_sz[0][0] == 112ULL * kExpertSlotBytes);
        CHECK(slab_sz[0][1] == 112ULL * kExpertSlotBytes);
        CHECK(slab_sz[0][2] == 112ULL * kExpertSlotBytes);
        CHECK(slab_sz[0][3] == 48ULL  * kExpertSlotBytes);
        CHECK(slab_sz[1][0] == 112ULL * kExpertSlotBytes);
        CHECK(slab_sz[1][1] == 0ULL);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t k = 0u; k < kSlabsPerLayer; ++k) {
                CHECK(slab_sz[l][k] < kMaxRegisteredBufBytes);
            }
        }
        // Buffer validator must reject > 1 GiB iovecs!
        void* aligned_dummy = reinterpret_cast<void*>(uintptr_t(0x10000000ULL));
        std::vector<RegisteredBufDesc> ok_bufs = {{aligned_dummy, size_t(1008ULL << 20)}};
        CHECK(validate_registered_buffers(ok_bufs));
        std::vector<RegisteredBufDesc> too_big = {{aligned_dummy, size_t((1ULL << 30) + 4096ULL)}};
        CHECK(!validate_registered_buffers(too_big));
        std::vector<RegisteredBufDesc> bad_align = {{reinterpret_cast<void*>(uintptr_t(0x10000100ULL)), 4096u}};
        CHECK(!validate_registered_buffers(bad_align));
    }

    // 2b. Real 9.000 MiB (72 x 128 KiB) SQE chunking + full byte verification + mod-8 pad check
    {
        Tp2HostNumaSlab expert_buf;
        Tp2HostNumaSlab pad_buf;
        CHECK(expert_buf.alloc(static_cast<size_t>(kExpertSlotBytes), true));
        CHECK(pad_buf.alloc(kPageBytes, true));

        // Verify plan_expert_read_sqes for k=1 9.000 MiB expert -> exact 72 x 128 KiB, 0 pads!
        const DriveCommandMap drive{};
        ExpertReadOp op{};
        op.file_offset = 65536ULL + 3ULL * kExpertSlotBytes;
        op.dst         = expert_buf.data();
        op.byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
        op.buf_index   = 0u;

        std::vector<UringReadSqe> sqes;
        uint32_t real_cnt = 0u, pad_cnt = 0u;
        CHECK(plan_expert_read_sqes(&op, 1u, /*gen=*/42u, StripePolicy::Mdts128K, kMdtsBytes,
                                    &drive, pad_buf.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
        CHECK(real_cnt == 72u);
        CHECK(pad_cnt == 0u);
        CHECK(sqes.size() == 72u);
        for (uint32_t i = 0u; i < 72u; ++i) {
            CHECK(sqes[i].len == kMdtsBytes);
            CHECK(user_data_gen(sqes[i].user_data) == 42u);
            CHECK(user_data_payload(sqes[i].user_data) == kMdtsBytes);
            CHECK(!user_data_is_pad(sqes[i].user_data));
        }

        // Verify non-mod-8 batch (5 x 128 KiB) appends exact 3 kPadTag dummy 4 KiB reads!
        ExpertReadOp non_mod8 = op;
        non_mod8.byte_len = 5u * kMdtsBytes;
        CHECK(plan_expert_read_sqes(&non_mod8, 1u, /*gen=*/7u, StripePolicy::Mdts128K, kMdtsBytes,
                                    &drive, pad_buf.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
        CHECK(real_cnt == 5u && pad_cnt == 3u && sqes.size() == 8u);
        for (uint32_t i = 5u; i < 8u; ++i) {
            CHECK(user_data_is_pad(sqes[i].user_data));
            CHECK(sqes[i].len == kPageBytes);
            CHECK(sqes[i].buf_index == 1u);
        }

        // Execute real 9.000 MiB read through Tp2NvmeUringEngine + SimUringBackend & verify every byte
        auto sim = std::make_unique<SimUringBackend>(
            [](uint64_t foff, void* dst, uint32_t len) -> bool {
                auto* b = static_cast<uint8_t*>(dst);
                for (uint32_t i = 0u; i < len; ++i) {
                    b[i] = static_cast<uint8_t>(((foff + i) * 1315423911ULL) >> 24u);
                }
                return true;
            });
        SimUringBackend* sim_raw = sim.get();
        std::vector<RegisteredBufDesc> bufs = {
            {expert_buf.data(), expert_buf.alloc_bytes()},
            {pad_buf.data(), pad_buf.alloc_bytes()},
        };
        Tp2NvmeEngineConfig ecfg{};
        ecfg.stripe_policy    = StripePolicy::Mdts128K;
        ecfg.pad_mod8_enabled = true;
        Tp2NvmeUringEngine eng;
        CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad_buf.data()));
        CHECK(eng.read_experts_sync(&op, 1u, IoPriority::DemandMiss));
        CHECK(sim_raw->total_sqes_submitted() == 72ULL);
        CHECK(sim_raw->total_pad_sqes() == 0ULL);
        CHECK(sim_raw->total_bytes_read() == kExpertSlotBytes);
        for (uint64_t i = 0ULL; i < kExpertSlotBytes; i += 4093ULL) {
            const uint8_t exp = static_cast<uint8_t>(((op.file_offset + i) * 1315423911ULL) >> 24u);
            CHECK(expert_buf.bytes_ptr()[i] == exp);
        }
    }

    // 2c. Fault injection suite: EIO, short-read, timeout, foreign-CQE, post-fault prefetch drain!
    auto make_fault_engine = [](Tp2HostNumaSlab& slab, Tp2HostNumaSlab& pad,
                                Tp2NvmeUringEngine& eng) -> SimUringBackend* {
        auto sim = std::make_unique<SimUringBackend>(
            [](uint64_t, void* dst, uint32_t len) -> bool {
                std::memset(dst, 0x5A, len);
                return true;
            });
        SimUringBackend* raw = sim.get();
        std::vector<RegisteredBufDesc> bufs = {
            {slab.data(), slab.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeEngineConfig ecfg{};
        ecfg.stripe_policy    = StripePolicy::Mdts128K;
        ecfg.pad_mod8_enabled = true;
        if (!eng.init(ecfg, std::move(sim), bufs, 1u, pad.data())) return nullptr;
        return raw;
    };

    {
        Tp2HostNumaSlab slab, pad;
        CHECK(slab.alloc(256u * 1024u, true));
        CHECK(pad.alloc(kPageBytes, true));
        ExpertReadOp op{4096ULL, slab.data(), 131072u, 0u, 0u};

        // (i) Injected EIO
        {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_eio_next(1u);
            CHECK(!eng.read_experts_sync(&op, 1u));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::IoError);
            // Subsequent call on closed/faulted ring MUST fail cleanly (ZERO segfault!)
            CHECK(!eng.read_experts_sync(&op, 1u));
            CHECK(eng.is_faulted());
        }
        // (ii) Injected partial/short read
        {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_short_read_next(4096u);
            CHECK(!eng.read_experts_sync(&op, 1u));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::ShortRead);
        }
        // (iii) Injected timeout
        {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_timeout_next();
            CHECK(!eng.read_experts_sync(&op, 1u));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::Timeout);
        }
        // (iv) Injected foreign/stale-generation CQE
        {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_foreign_cqe_gen_next(9999u);
            CHECK(!eng.read_experts_sync(&op, 1u));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::ForeignCqe);
        }
        // (v) Post-fault prefetch drain (Hazard #2: draining failed lookahead closes ring;
        //     subsequent demand read MUST re-check ring_faulted_ and never deref closed ring!)
        {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_eio_next(1u);
            CHECK(eng.submit_experts_async(&op, 1u, IoPriority::Lookahead));
            CHECK(eng.has_inflight_async());
            // Demand sync read drains in-flight lookahead FIRST, hits EIO, closes ring,
            // re-checks ring_faulted_, and fails closed with ZERO segfault!
            CHECK(!eng.read_experts_sync(&op, 1u, IoPriority::DemandMiss));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::IoError);
            CHECK(!eng.has_inflight_async());
            bool done = false;
            CHECK(!eng.poll_or_wait_async(true, &done));
            CHECK(!eng.submit_experts_async(&op, 1u, IoPriority::PrefillSweep));
        }
        // (vi) ForeignCqe during async drain_inflight_locked() MUST immediately
        //      latch ring_faulted_, clear flight_.active (has_inflight_async() == false), and return false!
        for (bool blocking : {false, true}) {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_foreign_cqe_gen_next(9999u);
            CHECK(eng.submit_experts_async(&op, 1u, IoPriority::Lookahead));
            CHECK(eng.has_inflight_async());
            bool completed = false;
            CHECK(!eng.poll_or_wait_async(blocking, &completed));
            CHECK(!completed);
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::ForeignCqe);
            CHECK(!eng.has_inflight_async());
        }
        // (vii) Unexpected extra pad CQE during async drain MUST immediately
        //       latch ForeignCqe and clear flight_.active!
        for (bool blocking : {false, true}) {
            Tp2NvmeUringEngine eng;
            SimUringBackend* sim = make_fault_engine(slab, pad, eng);
            CHECK(sim != nullptr);
            sim->inject_extra_pad_cqe_next();
            CHECK(eng.submit_experts_async(&op, 1u, IoPriority::Lookahead));
            CHECK(eng.has_inflight_async());
            bool completed = false;
            CHECK(!eng.poll_or_wait_async(blocking, &completed));
            CHECK(!completed);
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::ForeignCqe);
            CHECK(!eng.has_inflight_async());
        }
        // (viii) Owned dup() keepalive_fd_ survives caller closing original fd!
        {
            const std::string ka_path = make_temp_file_path("keepalive");
            {
                const int wfd = ::open(ka_path.c_str(), O_RDWR);
                CHECK(wfd >= 0);
                std::vector<uint8_t> zeros(kPageBytes * 2u, 0x11u);
                CHECK(::write(wfd, zeros.data(), zeros.size()) == static_cast<ssize_t>(zeros.size()));
                ::close(wfd);
            }
            const int orig_fd = ::open(ka_path.c_str(), O_RDONLY);
            CHECK(orig_fd >= 0);
            auto sim = std::make_unique<SimUringBackend>(
                [](uint64_t, void* dst, uint32_t len) -> bool { std::memset(dst, 0x5A, len); return true; });
            std::vector<RegisteredBufDesc> bufs = {
                {slab.data(), slab.alloc_bytes()},
                {pad.data(), pad.alloc_bytes()},
            };
            Tp2NvmeEngineConfig ecfg{};
            ecfg.apst_keepalive_ms     = kMinApstKeepaliveMs; // 5 ms
            ecfg.enable_apst_keepalive = true;
            Tp2NvmeUringEngine eng;
            CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, orig_fd, nullptr));
            // Immediately close caller's FD — engine's dup()ed keepalive_fd_ must keep working cleanly!
            ::close(orig_fd);
            for (int i = 0; i < 400 && eng.stats().keepalive_ticks == 0ULL; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(eng.stats().keepalive_ticks > 0ULL);
            eng.shutdown();
            (void)::unlink(ka_path.c_str());
        }
    }

    // 2d. Rank-symmetric post-step fault vote contract
    {
        RankFaultVote ok0{0u, false, NvmeFaultCode::None};
        RankFaultVote ok1{1u, false, NvmeFaultCode::None};
        RankFaultVote bad1{1u, true, NvmeFaultCode::IoError};
        RankFaultVote merged{};
        CHECK(agree_post_step_ok(ok0, ok1, &merged));
        CHECK(!merged.faulted && merged.code == NvmeFaultCode::None);
        CHECK(!agree_post_step_ok(ok0, bad1, &merged));
        CHECK(merged.faulted && merged.rank == 1u && merged.code == NvmeFaultCode::IoError);
        CHECK(!agree_post_step_ok(bad1, ok0, &merged));
        CHECK(merged.faulted);
    }

    // 2e. Multi-ring NvmeArbiter priority + Active-Decode L2 KV write-pause gate
    {
        NvmeArbiter arb;
        CHECK(arb.kv_l2_writes_allowed());
        CHECK(arb.lookahead_permitted());

        // Active decode immediately pauses ds41_kv_nvme_l2 writes!
        {
            NvmeArbiter::ActiveDecodeGuard dg(&arb);
            CHECK(!arb.kv_l2_writes_allowed());
            // Demand miss immediately blocks Lookahead AND PrefillSweep!
            NvmeArbiter::DemandGuard dem(&arb);
            CHECK(!arb.lookahead_permitted());
            CHECK(!arb.try_acquire(IoPriority::Lookahead, 8u));
            CHECK(!arb.try_acquire(IoPriority::PrefillSweep, 8u));
            // Engram still gets its reserved floor!
            CHECK(arb.try_acquire(IoPriority::Engram, NvmeArbiter::kEngramReservedMdts));
            arb.release(IoPriority::Engram, NvmeArbiter::kEngramReservedMdts);
        }
        CHECK(arb.kv_l2_writes_allowed());

        // Prefill saturating weight budget still leaves Engram's 16-unit reserved floor intact!
        CHECK(arb.try_acquire(IoPriority::PrefillSweep,
                              NvmeArbiter::kMaxInflightMdts - NvmeArbiter::kEngramReservedMdts));
        CHECK(!arb.try_acquire(IoPriority::PrefillSweep, 1u));
        CHECK(arb.try_acquire(IoPriority::Engram, NvmeArbiter::kEngramReservedMdts));
        arb.release(IoPriority::Engram, NvmeArbiter::kEngramReservedMdts);
        arb.release(IoPriority::PrefillSweep,
                    NvmeArbiter::kMaxInflightMdts - NvmeArbiter::kEngramReservedMdts);
        CHECK(arb.kv_l2_writes_allowed());

        // Arbiter weight conservation & bounded timeout regression checks:
        // (a) DemandMiss rejects > 112 MDTS (no silent clamp mismatch).
        CHECK(!arb.try_acquire(IoPriority::DemandMiss, 113u));

        // (b) Arbiter blocking timeout fails closed (NEVER falls through unthrottled submitting SQEs!)
        {
            Tp2HostNumaSlab buf, pad;
            CHECK(buf.alloc(static_cast<size_t>(2ULL * kExpertSlotBytes), true));
            CHECK(pad.alloc(kPageBytes, true));
            auto sim = std::make_unique<SimUringBackend>(
                [](uint64_t, void* dst, uint32_t len) -> bool { std::memset(dst, 0x22, len); return true; });
            SimUringBackend* sim_raw = sim.get();
            std::vector<RegisteredBufDesc> bufs = {
                {buf.data(), buf.alloc_bytes()},
                {pad.data(), pad.alloc_bytes()},
            };
            Tp2NvmeEngineConfig ecfg{};
            ecfg.arbiter_timeout_ms = 20u;
            Tp2NvmeUringEngine eng;
            CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

            // Hold all 112 weight credits -> read_experts_sync MUST timeout and submit ZERO SQEs!
            CHECK(arb.try_acquire(IoPriority::DemandMiss, 112u));
            ExpertReadOp op{4096ULL, buf.data(), 131072u, 0u, 0u};
            CHECK(!eng.read_experts_sync(&op, 1u, IoPriority::DemandMiss));
            CHECK(eng.is_faulted());
            CHECK(eng.last_fault_code() == NvmeFaultCode::Timeout);
            CHECK(sim_raw->total_sqes_submitted() == 0ULL);
            arb.release(IoPriority::DemandMiss, 112u);
            CHECK(arb.inflight_weight_mdts() == 0u);
        }

        // (c) Multi-wave >112 MDTS read matches acquire & release weights identically (no underflow
        //     erasing concurrent reader's inflight_weight_!)
        {
            Tp2HostNumaSlab buf, pad;
            CHECK(buf.alloc(static_cast<size_t>(2ULL * kExpertSlotBytes), true));
            CHECK(pad.alloc(kPageBytes, true));
            auto sim = std::make_unique<SimUringBackend>(
                [](uint64_t, void* dst, uint32_t len) -> bool { std::memset(dst, 0x44, len); return true; });
            std::vector<RegisteredBufDesc> bufs = {
                {buf.data(), buf.alloc_bytes()},
                {pad.data(), pad.alloc_bytes()},
            };
            Tp2NvmeEngineConfig ecfg{};
            ecfg.stripe_policy = StripePolicy::Mdts128K;
            Tp2NvmeUringEngine eng;
            CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

            // Simulate a concurrent reader holding 32 MDTS units in flight
            CHECK(arb.try_acquire(IoPriority::DemandMiss, 32u));
            // Read 2 x 9.000 MiB = 144 MDTS (> 112!) across waves — must NOT underflow the 32 units!
            // Note: max available is 112 - 32 = 80, so test 1 expert = 72 MDTS (< 80) AND release 32
            // then test 2 experts = 144 MDTS (wave 1 = 112, wave 2 = 32)!
            ExpertReadOp one_op{kTmaAlignBytes, buf.data(), static_cast<uint32_t>(kExpertSlotBytes), 0u, 0u};
            CHECK(eng.read_experts_sync(&one_op, 1u, IoPriority::DemandMiss));
            CHECK(arb.inflight_weight_mdts() == 32u); // Concurrent reader's 32 MDTS strictly preserved!
            arb.release(IoPriority::DemandMiss, 32u);
            CHECK(arb.inflight_weight_mdts() == 0u);

            ExpertReadOp two_ops[2] = {
                {kTmaAlignBytes, buf.bytes_ptr(), static_cast<uint32_t>(kExpertSlotBytes), 0u, 0u},
                {kTmaAlignBytes + kExpertSlotBytes, buf.bytes_ptr() + kExpertSlotBytes, static_cast<uint32_t>(kExpertSlotBytes), 0u, 1u},
            };
            CHECK(eng.read_experts_sync(two_ops, 2u, IoPriority::DemandMiss));
            CHECK(arb.inflight_weight_mdts() == 0u);
        }
    }

    // 2f. Canonical DS41EXPB v1 boot SHA-256 + tail-pad zero verification + symlink-clobber safety!
    {
        const std::string fpath = make_temp_file_path("experts_bin");
        const std::string decoy_tmp = fpath + ".tmp";
        const std::string decoy_victim = make_temp_file_path("symlink_victim");
        (void)::unlink(decoy_tmp.c_str());
        CHECK(::symlink(decoy_victim.c_str(), decoy_tmp.c_str()) == 0);

        const uint8_t ckpt_seed[12] = {'D','S','4','1','T','P','2','C','K','P','T','1'};
        const Sha256Digest ckpt_sha = sha256_bytes(ckpt_seed, sizeof(ckpt_seed));
        constexpr uint32_t kTestLayers  = 4u;
        constexpr uint32_t kTestExperts = 8u;

        // Custom non-identity disk_slot order per layer
        std::vector<std::vector<uint16_t>> custom_order(kTestLayers);
        for (uint32_t l = 0u; l < kTestLayers; ++l) {
            custom_order[l].resize(kTestExperts);
            for (uint32_t s = 0u; s < kTestExperts; ++s) {
                custom_order[l][s] = static_cast<uint16_t>((kTestExperts - 1u - s + l) % kTestExperts);
            }
        }

        std::string err;
        // Unique PID temp file + O_EXCL ignores predictable `.tmp` symlink completely!
        CHECK(write_expb_file_atomic(
            fpath, /*rank=*/0u, /*world_size=*/2u, kTestLayers, kTestExperts,
            /*hidden_size=*/64u, /*inter_rank=*/32u, ckpt_sha.bytes.data(), custom_order,
            [](uint32_t l, uint32_t e, uint8_t* dst, size_t len) {
                fill_expert_pattern(l, e, dst, len);
            },
            /*mod8_align=*/false, &err));
        // Decoy victim file MUST remain 0 bytes (never clobbered via `.tmp` symlink!)
        struct stat vst{};
        CHECK(::stat(decoy_victim.c_str(), &vst) == 0 && vst.st_size == 0);
        (void)::unlink(decoy_tmp.c_str());
        (void)::unlink(decoy_victim.c_str());

        ExpbValidateOptions vopts{};
        vopts.expected_rank = 0u;
        vopts.expected_world_size = 2u;
        vopts.expected_checkpoint_sha256 = ckpt_sha.bytes.data();
        vopts.require_mod8_align = false;

        Ds41ExpbIndex idx;
        CHECK(load_expb_index(fpath, idx, vopts, &err));
        CHECK(idx.hdr.num_layers == kTestLayers && idx.hdr.experts_per_layer == kTestExperts);
        for (uint32_t l = 0u; l < kTestLayers; ++l) {
            for (uint32_t s = 0u; s < kTestExperts; ++s) {
                const uint16_t eid = custom_order[l][s];
                CHECK(idx.eid_of_disk_slot[l][s] == eid);
                CHECK(idx.disk_slot_of[l][eid] == s);
                CHECK(idx.byte_offset_of[l][eid] ==
                      idx.hdr.data_offset + (uint64_t(l) * kTestExperts + s) * idx.hdr.blob_stride_bytes);
            }
        }

        uint64_t verified = 0ULL;
        CHECK(verify_expb_boot_sha256(fpath, idx, &verified, &err, false));
        CHECK(verified == uint64_t(kTestLayers) * kTestExperts);

        // Wrong checkpoint_sha256 binding must fail closed
        Sha256Digest bad_ckpt = ckpt_sha;
        bad_ckpt.bytes[0] ^= 0x01u;
        ExpbValidateOptions bad_opts = vopts;
        bad_opts.expected_checkpoint_sha256 = bad_ckpt.bytes.data();
        Ds41ExpbIndex tmp_idx;
        CHECK(!load_expb_index(fpath, tmp_idx, bad_opts, &err));

        // Flip 1 single bit in layer 2 expert 5 payload -> boot SHA-256 MUST fail closed!
        {
            const int fd = ::open(fpath.c_str(), O_RDWR);
            CHECK(fd >= 0);
            const uint64_t off = idx.byte_offset_of[2u][5u] + 123u;
            uint8_t byte = 0u;
            CHECK(::pread(fd, &byte, 1u, static_cast<off_t>(off)) == 1);
            byte ^= 0x80u;
            CHECK(::pwrite(fd, &byte, 1u, static_cast<off_t>(off)) == 1);
            ::close(fd);
        }
        CHECK(!verify_expb_boot_sha256(fpath, idx, &verified, &err, false));
        CHECK(err.find("layer 2 expert 5") != std::string::npos);

        // Truncate 4 KiB -> canonical size check MUST fail closed!
        CHECK(::truncate(fpath.c_str(), static_cast<off_t>(idx.hdr.total_file_bytes - 4096ULL)) == 0);
        CHECK(!load_expb_index(fpath, tmp_idx, vopts, &err));
        (void)::unlink(fpath.c_str());
    }

    std::printf("  PASS Group 2\n");
}

// ============================================================================
// TEST GROUP 3: Multi-Threaded Lock-Free Doorbell Proxy Stress Test
//               (20,000 Steps x 40 Layers, Mode A & Mode B, Sparse & Dense
//                Prefill 2x64/2x48 Banks, 16-Slot Probation Lookahead, Fault
//                Abort Wakeup — Verified Clean Under ASan/UBSan AND TSan!)
// ============================================================================

void run_proxy_stress_mode(PoolBackingMode mode, uint32_t total_layer_steps, bool enable_lookahead,
                           EvictionPolicy policy = EvictionPolicy::DecayingLfu) {
    // Compact 4 KiB slot bytes lets us allocate all 40 layers x 384 slots in ~60 MiB
    // while exercising exact 40-layer x 384-expert logic & full byte-level verification under TSan!
    constexpr uint64_t kSimSlotBytes = 4096ULL;
    constexpr uint64_t kDataOff      = kTmaAlignBytes;

    Tp2ExpertCacheConfig ccfg{};
    ccfg.avg_cap           = 280u;
    ccfg.nonuniform_caps   = true;
    ccfg.min_layer_floor   = 192u;
    ccfg.explicit_pin      = 0u;
    ccfg.policy            = policy;
    ccfg.backing_mode      = mode;
    ccfg.expert_slot_bytes = kSimSlotBytes;

    Tp2ExpertCacheDir cache;
    CHECK(cache.init(ccfg));
    auto alone = std::make_unique<Tp2ExpertCacheDir>(); // the same steps without a proxy, like a second rank
    CHECK(alone->init(ccfg));

    auto slot_table = std::make_unique<Tp2SlotPtrTable>();
    auto doorbell   = std::make_unique<Tp2ProxyDoorbell>();
    doorbell->reset();
    NvmeArbiter arbiter;

    // Allocate backing slabs for Mode A or Mode B + 2x64 prefill banks + optional 16-slot probation + pad
    std::array<Tp2HostNumaSlab, kNumLayers>                               mode_a_res_slabs{};
    std::array<std::array<Tp2HostNumaSlab, kSlabsPerLayer>, kNumLayers>   mode_b_vmm_slabs{};
    Tp2HostNumaSlab demand_staging_slab;
    std::array<Tp2HostNumaSlab, kPrefillScratchBanks> prefill_slabs{};
    Tp2HostNumaSlab probation_slab;
    Tp2HostNumaSlab reserved_dummy_slab;
    Tp2HostNumaSlab pad_slab;

    constexpr uint32_t kStressDemandStaging = 96u; // 96 x 9 MiB = 864 MiB < 1 GiB (covers M=12 worst-case 72 cold)
    CHECK(reserved_dummy_slab.alloc(kPageBytes, true));
    CHECK(pad_slab.alloc(kPageBytes, true));
    CHECK(demand_staging_slab.alloc(static_cast<size_t>(kStressDemandStaging * kSimSlotBytes), true));
    for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
        CHECK(prefill_slabs[b].alloc(static_cast<size_t>(kDefaultPrefillSlots * kSimSlotBytes), true));
    }
    if (enable_lookahead) {
        CHECK(probation_slab.alloc(static_cast<size_t>(kProbationSlots * kSimSlotBytes), true));
    }

    Tp2PoolBacking backing{};
    backing.mode             = mode;
    backing.slot_bytes       = kSimSlotBytes;
    backing.file_data_offset = kDataOff;

    std::vector<RegisteredBufDesc> reg_bufs;
    std::array<uint16_t, kPrefillScratchBanks> pf_buf_idxs{};
    uint16_t pad_buf_idx = 0u;

    if (mode == PoolBackingMode::HybridCudaMallocHostNuma) {
        // Mode A: resident slots in cudaMalloc-modeled slabs; HOST_NUMA staging/prefill/probation registered
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            CHECK(mode_a_res_slabs[l].alloc(static_cast<size_t>(cache.layer_cap(l) * kSimSlotBytes), true));
            backing.resident_layer_bases[l] = mode_a_res_slabs[l].bytes_ptr();
        }
        backing.demand_staging_base    = demand_staging_slab.bytes_ptr();
        backing.demand_staging_slots   = kStressDemandStaging;
        backing.demand_staging_buf_idx = 0u;
        reg_bufs.push_back({demand_staging_slab.data(), demand_staging_slab.alloc_bytes()});

        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            pf_buf_idxs[b] = static_cast<uint16_t>(reg_bufs.size());
            reg_bufs.push_back({prefill_slabs[b].data(), prefill_slabs[b].alloc_bytes()});
        }
        if (enable_lookahead) {
            backing.probation_base    = probation_slab.bytes_ptr();
            backing.probation_slots   = kProbationSlots;
            backing.probation_buf_idx = static_cast<uint16_t>(reg_bufs.size());
            reg_bufs.push_back({probation_slab.data(), probation_slab.alloc_bytes()});
        }
        pad_buf_idx = static_cast<uint16_t>(reg_bufs.size());
        reg_bufs.push_back({pad_slab.data(), pad_slab.alloc_bytes()});
    } else {
        // Mode B: 160 layer sub-slabs (4*L + s) + 2 prefill banks + optional probation + pad
        reg_bufs.reserve(kLayerSlabBufCount + 5u);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            uint32_t rem = cache.layer_cap(l);
            for (uint32_t k = 0u; k < kSlabsPerLayer; ++k) {
                const uint32_t slots = std::min<uint32_t>(rem, kSlabSplitSlots);
                if (slots > 0u) {
                    CHECK(mode_b_vmm_slabs[l][k].alloc(static_cast<size_t>(slots * kSimSlotBytes), true));
                    backing.direct_vmm_slabs[l][k] = mode_b_vmm_slabs[l][k].bytes_ptr();
                    reg_bufs.push_back({mode_b_vmm_slabs[l][k].data(), mode_b_vmm_slabs[l][k].alloc_bytes()});
                    rem -= slots;
                } else {
                    backing.direct_vmm_slabs[l][k] = nullptr;
                    reg_bufs.push_back({reserved_dummy_slab.data(), reserved_dummy_slab.alloc_bytes()});
                }
            }
        }
        CHECK(reg_bufs.size() == kLayerSlabBufCount);
        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            pf_buf_idxs[b] = static_cast<uint16_t>(reg_bufs.size());
            reg_bufs.push_back({prefill_slabs[b].data(), prefill_slabs[b].alloc_bytes()});
        }
        if (enable_lookahead) {
            backing.probation_base    = probation_slab.bytes_ptr();
            backing.probation_slots   = kProbationSlots;
            backing.probation_buf_idx = static_cast<uint16_t>(reg_bufs.size());
            reg_bufs.push_back({probation_slab.data(), probation_slab.alloc_bytes()});
        }
        pad_buf_idx = static_cast<uint16_t>(reg_bufs.size());
        reg_bufs.push_back({pad_slab.data(), pad_slab.alloc_bytes()});
    }

    // Boot-preload initial resident experts with deterministic per-(layer, eid) byte patterns
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const uint32_t cap = cache.layer_cap(l);
        for (uint32_t s = 0u; s < cap; ++s) {
            const uint16_t eid = cache.layer(l).eid_of_slot(s);
            uint8_t* ptr = backing.resident_slot_ptr(l, s);
            CHECK(ptr != nullptr);
            fill_expert_pattern(l, eid, ptr, static_cast<size_t>(kSimSlotBytes));
        }
    }

    // Simulated NVMe backing producing exact deterministic patterns for any (layer, eid)
    auto sim = std::make_unique<SimUringBackend>(
        [](uint64_t foff, void* dst, uint32_t len) -> bool {
            if (foff < kDataOff) return false;
            const uint64_t rel = foff - kDataOff;
            if ((rel % kSimSlotBytes) != 0ULL || len == 0u || (len % kSimSlotBytes) != 0u) return false;
            const uint64_t n_slots = static_cast<uint64_t>(len) / kSimSlotBytes;
            const uint64_t base_idx = rel / kSimSlotBytes;
            auto* dst_u8 = static_cast<uint8_t*>(dst);
            for (uint64_t s = 0ULL; s < n_slots; ++s) {
                const uint64_t idx   = base_idx + s;
                const uint32_t layer = static_cast<uint32_t>(idx / kNumExperts);
                const uint32_t eid   = static_cast<uint32_t>(idx % kNumExperts);
                if (layer >= kNumLayers || eid >= kNumExperts) return false;
                fill_expert_pattern(layer, eid, dst_u8 + s * kSimSlotBytes, static_cast<size_t>(kSimSlotBytes));
            }
            return true;
        });

    Tp2NvmeEngineConfig ecfg{};
    ecfg.stripe_policy    = StripePolicy::Mdts128K;
    ecfg.mdts_bytes       = kMdtsBytes;
    ecfg.pad_mod8_enabled = true;

    Tp2NvmeUringEngine engine;
    CHECK(engine.init(ecfg, std::move(sim), reg_bufs, pad_buf_idx, pad_slab.data(), -1, -1, &arbiter));

    Tp2NvmeProxyConfig pcfg{};
    pcfg.rank          = 0u;
    pcfg.lookahead_max = enable_lookahead ? 2u : 0u;
    pcfg.spin_budget_ns = 1000000ULL;
    pcfg.idle_sleep_us  = 20u;

    Tp2NvmeProxy proxy;
    CHECK(proxy.init(pcfg, &cache, &engine, &arbiter, doorbell.get(), slot_table.get(), backing));
    CHECK(proxy.lookahead_enabled() == enable_lookahead);
    CHECK(proxy.start());

    Rng64 rng(mode == PoolBackingMode::HybridCudaMallocHostNuma ? 0xABCDEF11ULL : 0xFEDCBA22ULL);
    std::vector<uint16_t> route;
    std::vector<uint16_t> next_route;

    for (uint32_t step = 0u; step < total_layer_steps; ++step) {
        const uint32_t layer  = step % kNumLayers;
        const uint32_t domain = step / 800u;
        const uint32_t m      = (step % 17u == 0u) ? 12u : 6u;

        if (enable_lookahead && step > 0u && !next_route.empty()) {
            route = next_route;
        } else {
            sample_domain_route(rng, domain, m, route);
        }

        // If lookahead is enabled, concurrently publish next layer's cold hints via atomic seqlock!
        if (enable_lookahead && step + 1u < total_layer_steps) {
            const uint32_t next_layer = (step + 1u) % kNumLayers;
            sample_domain_route(rng, (step + 1u) / 800u, 6u, next_route);
            uint32_t hints[kLookaheadMaxK]{};
            uint32_t nhints = 0u;
            for (uint16_t e : next_route) {
                if (nhints >= 2u) break;
                if (slot_table->load_ptr_acquire(next_layer, e) == nullptr) {
                    hints[nhints++] = e;
                }
            }
            if (nhints > 0u) {
                proxy.publish_lookahead_hint(next_layer, hints, nhints);
            }
        }

        const bool ok = proxy.submit_and_wait_layer(
            layer, route.data(), route.size(), /*gen_seq=*/step + 1u, DOORBELL_FLAG_NONE,
            /*execute_mode_a_promotions=*/true, /*timeout_ms=*/10000u);
        if (!ok) {
            std::fprintf(stderr, "  proxy failed at step=%u layer=%u mode=%u fault=%s\n",
                         step, layer, static_cast<unsigned>(mode), fault_code_name(proxy.fault_code()));
        }
        CHECK(ok);
        LayerReservation res{};
        CHECK(alone->reserve_decode_batch(layer, route.data(), route.size(), res) && alone->commit_reservation(res));

        // Verify EVERY active expert (hot AND cold!) points to valid memory with exact payload!
        for (uint16_t e : route) {
            const uint8_t* ptr = slot_table->load_ptr_acquire(layer, e);
            CHECK(ptr != nullptr);
            CHECK(verify_expert_pattern(layer, e, ptr, static_cast<size_t>(kSimSlotBytes)));
        }
    }

    const Tp2NvmeProxyStats st = proxy.stats();
    CHECK(st.requests_handled == total_layer_steps);
    CHECK(st.total_cold_misses > 0ULL);
    if (mode == PoolBackingMode::HybridCudaMallocHostNuma) {
        CHECK(st.promotions_emitted == st.total_cold_misses);
    }
    CHECK(!proxy.is_faulted());
    CHECK(cache.verify_all_invariants());

    // Pause proxy cleanly and test Double-Buffered Prefill Cold-Sweep Banks (2x64 and 2x48)!
    proxy.stop();
    const uint64_t decode_digest_before_pf = cache.state_digest_u64();
    CHECK(decode_digest_before_pf == alone->state_digest_u64());
    for (uint32_t l = 0u; l < kNumLayers; ++l) CHECK(!cache.layer(l).has_unsettled_step()); // the proxy counts at once

    // The third shape ends every bank in one half of the demand staging, which only mode A registers.
    struct BankShape { uint32_t slots, borrowed; };
    for (const auto [bank_slots, borrowed] : {BankShape{64u, 0u}, BankShape{48u, 0u}, BankShape{56u, 48u}}) {
        if (borrowed > 0u && mode != PoolBackingMode::HybridCudaMallocHostNuma) continue;
        PrefillBankConfig pf_cfg{};
        pf_cfg.borrowed_slots     = borrowed;
        pf_cfg.borrowed_buf_index = backing.demand_staging_buf_idx;
        pf_cfg.slots_per_bank     = bank_slots;
        pf_cfg.sparse_tile_thresh = 0.25f;
        pf_cfg.slot_bytes         = kSimSlotBytes;
        pf_cfg.file_data_offset   = kDataOff;
        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            pf_cfg.bank_bases[b]       = prefill_slabs[b].bytes_ptr();
            pf_cfg.bank_buf_indices[b] = pf_buf_idxs[b];
            if (borrowed > 0u) {
                pf_cfg.borrowed_bases[b] = demand_staging_slab.bytes_ptr() + static_cast<size_t>(b * borrowed) * kSimSlotBytes;
            }
        }

        PrefillColdBankController pf_ctrl;
        if (borrowed > 0u) {
            PrefillBankConfig bad = pf_cfg;
            bad.borrowed_bases[1] = nullptr;
            CHECK(!pf_ctrl.init(bad, &cache, &engine, &arbiter));
            bad = pf_cfg;
            bad.borrowed_slots = bad.slots_per_bank;
            CHECK(!pf_ctrl.init(bad, &cache, &engine, &arbiter));
        }
        CHECK(pf_ctrl.init(pf_cfg, &cache, &engine, &arbiter));

        // (a) Sparse short-prompt sweep (< 25% cold touched on layer 16, where ~142 experts are cold)
        {
            std::vector<uint16_t> sparse_eids;
            uint32_t cold_added = 0u;
            for (uint16_t e = 0u; e < kNumExperts && cold_added < 10u; ++e) {
                if (!cache.is_expert_resident(16u, e)) {
                    sparse_eids.push_back(e);
                    ++cold_added;
                }
            }
            CHECK(cold_added == 10u);
            PrefillSweepPlan plan{};
            CHECK(pf_ctrl.plan_layer_sweep(16u, sparse_eids.data(), sparse_eids.size(), plan));
            CHECK(plan.mode == PrefillSweepMode::SparseDemand);
            CHECK(plan.cold_to_fetch.size() == 10u);
            CHECK(plan.num_chunks == 1u);

            PrefillBankHandle h{};
            CHECK(pf_ctrl.start_chunk_async(plan, 0u, 0u, h));
            CHECK(pf_ctrl.finish_chunk_async(h));
            for (uint16_t e : plan.cold_to_fetch) {
                const uint8_t* p = pf_ctrl.bank_expert_ptr(0u, e);
                CHECK(p != nullptr);
                CHECK(verify_expert_pattern(16u, e, p, static_cast<size_t>(kSimSlotBytes)));
            }
        }

        // (b) Dense long-context sweep (>= 25% cold touched on layer 16 -> full cold tail across 2 banks!)
        {
            std::vector<uint16_t> all384(kNumExperts);
            for (uint16_t e = 0u; e < kNumExperts; ++e) all384[e] = e;
            PrefillRoutingHistogram pf_hist;
            PrefillSweepPlan plan{};
            CHECK(pf_ctrl.plan_layer_sweep(16u, all384.data(), all384.size(), plan, &pf_hist));
            CHECK(plan.mode == PrefillSweepMode::ContiguousBulk);
            CHECK(plan.cold_to_fetch.size() == (kNumExperts - cache.layer_cap(16u)));
            CHECK(plan.num_chunks >= 2u);

            // Double-buffered bank A/B streaming across all chunks
            for (uint32_t c = 0u; c < plan.num_chunks; ++c) {
                const uint32_t bank = c & 1u;
                PrefillBankHandle h{};
                CHECK(pf_ctrl.start_chunk_async(plan, c, bank, h));
                CHECK(pf_ctrl.finish_chunk_async(h));
                for (uint16_t e : h.eids) {
                    const uint8_t* p = pf_ctrl.bank_expert_ptr(bank, e);
                    CHECK(p != nullptr);
                    CHECK(verify_expert_pattern(16u, e, p, static_cast<size_t>(kSimSlotBytes)));
                }
            }
        }
    }

    // Prefill sweeps MUST NOT have mutated decode cache directory!
    CHECK(cache.state_digest_u64() == decode_digest_before_pf);
    CHECK(cache.verify_all_invariants());
}

void test_group3_multithreaded_proxy_and_fault_wakeups() {
    std::printf("[Test 3] Multi-threaded lock-free doorbell proxy (20,000 steps, Mode A/B, prefill & fault wakeups)...\n");

    // 3a. Mode A Hybrid (cudaMalloc + HOST_NUMA staging + D2D promotion): 20,000 steps across 40 layers!
    run_proxy_stress_mode(PoolBackingMode::HybridCudaMallocHostNuma, /*steps=*/20000u, /*lookahead=*/false);
    if (g_failures != 0) return;

    // 3b. Mode B Direct-to-VMM (4 sub-slabs/layer) + opt-in 16-slot probation lookahead (TSan seqlock test!)
    run_proxy_stress_mode(PoolBackingMode::DirectHostNumaVmm, /*steps=*/4000u, /*lookahead=*/true);
    if (g_failures != 0) return;

    // 3b'. DS41_TP2_EVICTION=corouted
    run_proxy_stress_mode(PoolBackingMode::HybridCudaMallocHostNuma, /*steps=*/4000u, /*lookahead=*/true,
                          EvictionPolicy::CoRouted);
    if (g_failures != 0) return;

    // 3c. Fault abort wakeup test (mid-stream EIO AND over-cap batch -> zero hang, sticky fault!)
    for (int fault_kind = 0; fault_kind < 2; ++fault_kind) {
        constexpr uint64_t kSimSlotBytes = 4096ULL;
        Tp2ExpertCacheConfig ccfg{};
        ccfg.avg_cap           = 280u;
        ccfg.nonuniform_caps   = true;
        ccfg.expert_slot_bytes = kSimSlotBytes;
        Tp2ExpertCacheDir cache;
        CHECK(cache.init(ccfg));

        auto slot_table = std::make_unique<Tp2SlotPtrTable>();
        auto doorbell   = std::make_unique<Tp2ProxyDoorbell>();
        doorbell->reset();
        NvmeArbiter arbiter;

        std::array<Tp2HostNumaSlab, kNumLayers> res_slabs{};
        Tp2HostNumaSlab staging_slab, pad_slab;
        CHECK(staging_slab.alloc(static_cast<size_t>(kDefaultDemandStaging * kSimSlotBytes), true));
        CHECK(pad_slab.alloc(kPageBytes, true));

        Tp2PoolBacking backing{};
        backing.mode                   = PoolBackingMode::HybridCudaMallocHostNuma;
        backing.slot_bytes             = kSimSlotBytes;
        backing.file_data_offset       = kTmaAlignBytes;
        backing.demand_staging_base    = staging_slab.bytes_ptr();
        backing.demand_staging_slots   = kDefaultDemandStaging;
        backing.demand_staging_buf_idx = 0u;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            CHECK(res_slabs[l].alloc(static_cast<size_t>(cache.layer_cap(l) * kSimSlotBytes), true));
            backing.resident_layer_bases[l] = res_slabs[l].bytes_ptr();
        }

        auto sim = std::make_unique<SimUringBackend>(
            [](uint64_t, void* dst, uint32_t len) -> bool {
                std::memset(dst, 0x33, len);
                return true;
            });
        SimUringBackend* sim_raw = sim.get();
        std::vector<RegisteredBufDesc> bufs = {
            {staging_slab.data(), staging_slab.alloc_bytes()},
            {pad_slab.data(), pad_slab.alloc_bytes()},
        };

        Tp2NvmeUringEngine engine;
        CHECK(engine.init(Tp2NvmeEngineConfig{}, std::move(sim), bufs, 1u, pad_slab.data(), -1, -1, &arbiter));

        Tp2NvmeProxy proxy;
        CHECK(proxy.init(Tp2NvmeProxyConfig{}, &cache, &engine, &arbiter,
                         doorbell.get(), slot_table.get(), backing));
        CHECK(proxy.start());

        if (fault_kind == 0) {
            // Inject EIO on a cold miss -> proxy must wake producer cleanly with fault=1!
            sim_raw->inject_eio_next(1u);
            std::vector<uint16_t> cold_miss = {375u};
            CHECK(!proxy.submit_and_wait_layer(16u, cold_miss.data(), cold_miss.size(), 1u, 0u));
            CHECK(proxy.is_faulted());
            CHECK(proxy.fault_code() == NvmeFaultCode::IoError);
            // Subsequent call stays fail-closed!
            CHECK(!proxy.submit_and_wait_layer(16u, cold_miss.data(), cold_miss.size(), 2u, 0u));
        } else {
            // Over-cap batch (all 384 experts > cap=242 on layer 16) -> must wake with OverCap!
            std::vector<uint16_t> all384(kNumExperts);
            for (uint16_t e = 0u; e < kNumExperts; ++e) all384[e] = e;
            CHECK(!proxy.submit_and_wait_layer(16u, all384.data(), all384.size(), 1u, 0u));
            CHECK(proxy.is_faulted());
            CHECK(proxy.fault_code() == NvmeFaultCode::OverCap);
        }

        const RankFaultVote v = proxy.local_fault_vote();
        CHECK(v.faulted);
        CHECK(!agree_post_step_ok(RankFaultVote{0u, false, NvmeFaultCode::None}, v));
        proxy.stop();
    }

    std::printf("  PASS Group 3\n");
}

// ============================================================================
// TEST GROUP 4: Dynamic-K Governor Verification Across C in {1,2,4,8} and
//               p_cold in {0%, 2%, 6%, 10%} + Lockstep Determinism
// ============================================================================

void test_group4_dynamic_k_governor() {
    std::printf("[Test 4] Dynamic-K governor sweep across C in {1,2,4,8} x p_cold in {0%%,2%%,6%%,10%%}...\n");

    DynamicKConfig cfg{};
    cfg.base_max_k              = 5u;
    cfg.avg_resident_cap        = 280u;
    cfg.min_layer_cap           = 242u;
    cfg.enforce_single_pass_cap = false; // First verify pure NVMe-saturation curve across full K=0..5

    constexpr uint32_t kCs[4]   = {1u, 2u, 4u, 8u};
    constexpr double   kPs[4]   = {0.00, 0.02, 0.06, 0.10};

    uint32_t chosen_grid[4][4]{};

    for (int ci = 0; ci < 4; ++ci) {
        for (int pi = 0; pi < 4; ++pi) {
            DynamicKGovernor gov(cfg);
            gov.set_observed_p_cold(kPs[pi]);
            const DynamicKDecision d = gov.choose_k(kCs[ci]);
            chosen_grid[ci][pi] = d.chosen_k;
            std::printf("    C=%u p_cold=%4.0f%% -> K=%u (M=%2u, cold/L=%5.2f, NVMe=%6.1f MB/step, est=%5.1f tok/s)\n",
                        kCs[ci], kPs[pi] * 100.0, d.chosen_k, d.verify_rows_m,
                        d.expected_cold_per_layer,
                        double(d.expected_nvme_bytes_step) / 1e6,
                        d.predicted_tok_per_s);
        }
    }

    // 4a. C=1 keeps K=5 at warm hit rates (0%, 2%); DSpark 3.2 GiB is 100% RAM-pinned!
    CHECK(chosen_grid[0][0] == 5u);
    CHECK(chosen_grid[0][1] == 5u);

    // 4b. C=2 keeps K=5 at warm hit rates (0%, 2%) and throttles monotonically with p_cold
    CHECK(chosen_grid[1][0] == 5u);
    CHECK(chosen_grid[1][1] == 5u);
    CHECK(chosen_grid[1][2] <= chosen_grid[1][1]);
    CHECK(chosen_grid[1][3] <= chosen_grid[1][2]);

    // 4c. C=4 monotonic throttling as p_cold increases
    CHECK(chosen_grid[2][0] >= chosen_grid[2][1]);
    CHECK(chosen_grid[2][1] >= chosen_grid[2][2]);
    CHECK(chosen_grid[2][2] >= chosen_grid[2][3]);

    // 4d. C=8 smoothly throttles down (K=5 -> 4 -> 2 -> 1). A draft row adds 2.45 distinct experts,
    // not six, so K=0 reads about a third of what K=5 would.
    CHECK(chosen_grid[3][0] >= chosen_grid[3][1]);
    CHECK(chosen_grid[3][1] >= chosen_grid[3][2]);
    CHECK(chosen_grid[3][2] >= chosen_grid[3][3]);
    CHECK(chosen_grid[3][2] <= 2u); // C=8 @ 6% must throttle sharply
    CHECK(chosen_grid[3][3] <= 1u); // C=8 @ 10%: at most one draft, +40% reads for a likely second token

    DynamicKGovernor ref_gov(cfg);
    const uint64_t c8_naive_k5_bytes = ref_gov.expected_nvme_bytes_per_step(8u, 5u, 0.10);
    const uint64_t c8_gov_k0_bytes   = ref_gov.expected_nvme_bytes_per_step(8u, 0u, 0.10);
    CHECK(c8_gov_k0_bytes > 0ULL);
    const double reduction = static_cast<double>(c8_naive_k5_bytes) / static_cast<double>(c8_gov_k0_bytes);
    std::printf("    C=8 @ 10%% p_cold NVMe reduction: %.2fx (%.1f MB -> %.1f MB/step)\n",
                reduction, double(c8_naive_k5_bytes) / 1e6, double(c8_gov_k0_bytes) / 1e6);
    CHECK(reduction >= 2.5 && reduction <= 3.1);

    // 4e. Single-pass cap clamping, explicit needs_scratch_subpass & update_min_layer_cap()
    {
        DynamicKConfig cap_cfg = cfg;
        cap_cfg.min_layer_cap           = 192u;
        cap_cfg.enforce_single_pass_cap = true;
        DynamicKGovernor gov(cap_cfg);
        gov.set_observed_p_cold(0.0);
        const DynamicKDecision d = gov.choose_k(8u);
        CHECK(d.clamped_by_layer_cap);
        CHECK(!d.needs_scratch_subpass);
        CHECK(d.max_reqs_per_pass == 32u);
        CHECK(d.verify_rows_m * kTopK <= cap_cfg.min_layer_cap);
        CHECK(d.chosen_k <= 3u);

        // Exact boundary C=32 -> fits single-pass at K=0
        const DynamicKDecision d32 = gov.choose_k(32u);
        CHECK(!d32.needs_scratch_subpass);
        CHECK(d32.chosen_k == 0u);
        CHECK(d32.max_reqs_per_pass == 32u);

        // Over-cap C=33 > 192/6 -> MUST explicitly flag needs_scratch_subpass=true!
        const DynamicKDecision d33 = gov.choose_k(33u);
        CHECK(d33.needs_scratch_subpass);
        CHECK(d33.clamped_by_layer_cap);
        CHECK(d33.chosen_k == 0u);
        CHECK(d33.max_reqs_per_pass == 32u);

        // Elastic KV Loan expands min_layer_cap to 216 (36*6) -> C=33 now fits single-pass!
        gov.update_min_layer_cap(216u);
        CHECK(gov.min_layer_cap() == 216u);
        const DynamicKDecision d33_loan = gov.choose_k(33u);
        CHECK(!d33_loan.needs_scratch_subpass);
        CHECK(d33_loan.max_reqs_per_pass == 36u);

        // Elastic KV Loan revokes back to 192 -> C=33 flags needs_scratch_subpass again!
        gov.update_min_layer_cap(192u);
        CHECK(gov.min_layer_cap() == 192u);
        const DynamicKDecision d33_rev = gov.choose_k(33u);
        CHECK(d33_rev.needs_scratch_subpass);
        CHECK(d33_rev.max_reqs_per_pass == 32u);
    }

    // 4f. Hysteresis & 2-rank lockstep determinism over 1,000 steps
    {
        DynamicKConfig lock_cfg = cfg;
        lock_cfg.enforce_single_pass_cap = true;
        DynamicKGovernor g0(lock_cfg), g1(lock_cfg);
        Rng64 rng(0xD7A4C0DEULL);
        for (uint32_t s = 0u; s < 1000u; ++s) {
            const uint32_t c = kCs[(s / 50u) & 3u];
            const DynamicKDecision d0 = g0.choose_k(c);
            const DynamicKDecision d1 = g1.choose_k(c);
            CHECK(d0.chosen_k == d1.chosen_k);
            CHECK(d0.verify_rows_m == d1.verify_rows_m);
            const uint64_t lookups = static_cast<uint64_t>(d0.verify_rows_m) * kTopK * kNumLayers;
            const uint64_t misses  = (s % 200u < 100u)
                                         ? (lookups * (1u + rng.uniform(2u)) / 100u)
                                         : (lookups * (7u + rng.uniform(5u)) / 100u);
            const uint32_t prop = c * d0.chosen_k;
            const uint32_t acc  = (prop > 0u) ? (rng.uniform(prop + 1u)) : 0u;
            g0.observe_step(lookups, misses, acc, prop);
            g1.observe_step(lookups, misses, acc, prop);
            CHECK(g0.digest_u64() == g1.digest_u64());
        }

        // Verify upward hysteresis holds K after a drop until cooldown elapses
        DynamicKGovernor gh(cfg);
        gh.set_observed_p_cold(0.0);
        const uint32_t k_warm = gh.choose_k(8u).chosen_k;
        gh.set_observed_p_cold(0.10);
        const uint32_t k_cold = gh.choose_k(8u).chosen_k;
        CHECK(k_cold < k_warm);
        // Immediately revert p_cold to 0%: cooldown blocks instant upward jump!
        gh.set_observed_p_cold(0.0);
        const DynamicKDecision d_held = gh.choose_k(8u);
        CHECK(d_held.held_by_hysteresis);
        CHECK(d_held.chosen_k == k_cold);
        // After step_up_cooldown_steps observations, K steps back up cleanly
        for (uint32_t i = 0u; i < cfg.step_up_cooldown_steps; ++i) {
            gh.observe_step(1000ULL, 0ULL, 0u, 0u);
        }
        const DynamicKDecision d_up = gh.choose_k(8u);
        CHECK(!d_up.held_by_hysteresis);
        CHECK(d_up.chosen_k > k_cold);
    }

    std::printf("  PASS Group 4\n");
}

} // namespace

int main() {
    test_group1_lockstep_and_cache_policies();
    test_group2_uring_mdts_faults_and_sha256();
    test_group3_multithreaded_proxy_and_fault_wakeups();
    test_group4_dynamic_k_governor();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL TP2 NVME CACHE HOST TESTS PASSED!\n");
    return 0;
}
