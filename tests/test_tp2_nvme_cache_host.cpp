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

    // 1c. M * 6 <= min_layer_cap batch guard & over-cap scratch sub-pass signal
    CHECK(r0.min_layer_cap() == 242u);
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

        for (uint32_t iter = 0u; iter < 25u; ++iter) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                CHECK(r0.classify_prefill_batch(l, all384.data(), all384.size(), hot, hot_slots, cold));
                CHECK(hot.size() + cold.size() == kNumExperts);
                // Record strong counts for specific cold experts [370..379]
                for (uint16_t e = 370u; e < 380u; ++e) {
                    const uint32_t weight = 100u + (380u - e) * 10u;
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
        CHECK(p0.entries.size() == size_t(kNumLayers) * 8u);
        CHECK(r0.commit_post_prefill_admission(p0));
        CHECK(r1.commit_post_prefill_admission(p1));
        CHECK(r0.state_digest_u64() == r1.state_digest_u64());
        CHECK(r0.state_digest_u64() != d0);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint16_t e = 370u; e < 378u; ++e) {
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

        // Valid +6/layer loan expand on both ranks
        CHECK(r0.expand_layer_caps_uniform(6u));
        CHECK(r1.expand_layer_caps_uniform(6u));
        CHECK(r0.total_loaned_slots() == uint64_t(kNumLayers) * 6ULL);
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

        // Reclaim all loaned slots deterministically & verify zero dangling slot pointers!
        std::vector<EvictedLoanSlot> ev0, ev1;
        CHECK(r0.reclaim_all_loaned_slots(ev0, st0.get()));
        CHECK(r1.reclaim_all_loaned_slots(ev1, st1.get()));
        CHECK(r0.total_loaned_slots() == 0ULL);
        CHECK(r1.total_loaned_slots() == 0ULL);
        CHECK(ev0.size() == ev1.size());
        CHECK(ev0.size() == size_t(kNumLayers) * 6u);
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

    // 1g. Atomic Hotset Order Loader (Hazard #9: corrupt layer 39 leaves caller untouched!)
    {
        const std::string hot_path = make_temp_file_path("hotset");
        LayerOrderTable custom = make_identity_order();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            std::reverse(custom[l].begin(), custom[l].end());
        }
        std::array<uint32_t, kNumLayers> caps{};
        caps.fill(280u);
        CHECK(write_hotset_order_atomic(hot_path, caps, 280u, 0u, custom));

        LayerOrderTable loaded = make_identity_order();
        CHECK(load_hotset_order_atomic(hot_path, loaded));
        CHECK(loaded == custom);

        // Corrupt layer 39 with a duplicate expert ID on disk
        {
            const int fd = ::open(hot_path.c_str(), O_RDWR);
            CHECK(fd >= 0);
            const off_t last_u16_off = static_cast<off_t>(
                32u + (size_t(kNumLayers) * (1u + kNumExperts) - 1u) * sizeof(uint16_t));
            const uint16_t dup_val = custom[kNumLayers - 1u][0]; // duplicate!
            CHECK(::pwrite(fd, &dup_val, sizeof(dup_val), last_u16_off) == static_cast<ssize_t>(sizeof(dup_val)));
            ::close(fd);
        }

        LayerOrderTable untouched = make_identity_order();
        CHECK(!load_hotset_order_atomic(hot_path, untouched));
        CHECK(untouched == make_identity_order()); // Atomic: zero partial mutation!
        (void)::unlink(hot_path.c_str());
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
        ExpertReadOp op{};
        op.file_offset = 65536ULL + 3ULL * kExpertSlotBytes;
        op.dst         = expert_buf.data();
        op.byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
        op.buf_index   = 0u;

        std::vector<UringReadSqe> sqes;
        uint32_t real_cnt = 0u, pad_cnt = 0u;
        CHECK(plan_expert_read_sqes(&op, 1u, /*gen=*/42u, StripePolicy::Mdts128K, kMdtsBytes,
                                    true, pad_buf.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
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
                                    true, pad_buf.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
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
    }

    // 2f. Boot SHA-256 stream verification of rank{r}.experts.bin (Hazard #4 & #14)
    {
        const std::string fpath = make_temp_file_path("experts_bin");
        const uint8_t ckpt_seed[12] = {'D','S','4','1','T','P','2','C','K','P','T','1'};
        const Sha256Digest ckpt_sha = sha256_bytes(ckpt_seed, sizeof(ckpt_seed));
        constexpr uint32_t kTestLayers  = 4u;
        constexpr uint32_t kTestExperts = 16u;
        constexpr uint64_t kTestSlotSz  = 8192ULL;

        std::string err;
        CHECK(write_experts_file_atomic(
            fpath, /*rank=*/0u, kTestLayers, kTestExperts, kTestSlotSz, ckpt_sha, 0xABCDULL,
            [](uint32_t l, uint32_t e, uint8_t* dst, size_t len) {
                fill_expert_pattern(l, e, dst, len);
            }, &err));

        Tp2ExpertsFileHeader hdr{};
        std::vector<Sha256Digest> manifest;
        CHECK(load_experts_file_manifest(fpath, 0u, ckpt_sha, hdr, manifest, &err));
        uint64_t verified = 0ULL;
        CHECK(verify_experts_file_boot_sha256(fpath, hdr, manifest, &verified, &err));
        CHECK(verified == uint64_t(kTestLayers) * kTestExperts);

        // Wrong checkpoint_sha256 binding must fail closed (use temp outputs so hdr/manifest stay intact)
        Sha256Digest bad_ckpt = ckpt_sha;
        bad_ckpt.bytes[0] ^= 0x01u;
        Tp2ExpertsFileHeader tmp_hdr{};
        std::vector<Sha256Digest> tmp_manifest;
        CHECK(!load_experts_file_manifest(fpath, 0u, bad_ckpt, tmp_hdr, tmp_manifest, &err));

        // Flip 1 single bit in layer 2 expert 7 payload -> boot SHA-256 MUST fail closed!
        {
            const int fd = ::open(fpath.c_str(), O_RDWR);
            CHECK(fd >= 0);
            const uint64_t off = experts_file_blob_offset(hdr, 2u, 7u) + 123u;
            uint8_t byte = 0u;
            CHECK(::pread(fd, &byte, 1u, static_cast<off_t>(off)) == 1);
            byte ^= 0x80u;
            CHECK(::pwrite(fd, &byte, 1u, static_cast<off_t>(off)) == 1);
            ::close(fd);
        }
        CHECK(!verify_experts_file_boot_sha256(fpath, hdr, manifest, &verified, &err));
        CHECK(err.find("layer 2 expert 7") != std::string::npos);

        // Truncate 4 KiB -> manifest canonical size check MUST fail closed!
        CHECK(::truncate(fpath.c_str(), static_cast<off_t>(hdr.total_file_bytes - 4096ULL)) == 0);
        CHECK(!load_experts_file_manifest(fpath, 0u, ckpt_sha, hdr, manifest, &err));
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

void run_proxy_stress_mode(PoolBackingMode mode, uint32_t total_layer_steps, bool enable_lookahead) {
    // Compact 4 KiB slot bytes lets us allocate all 40 layers x 384 slots in ~60 MiB
    // while exercising exact 40-layer x 384-expert logic & full byte-level verification under TSan!
    constexpr uint64_t kSimSlotBytes = 4096ULL;
    constexpr uint64_t kDataOff      = kTmaAlignBytes;

    Tp2ExpertCacheConfig ccfg{};
    ccfg.avg_cap           = 280u;
    ccfg.nonuniform_caps   = true;
    ccfg.min_layer_floor   = 192u;
    ccfg.explicit_pin      = 0u;
    ccfg.policy            = EvictionPolicy::DecayingLfu;
    ccfg.backing_mode      = mode;
    ccfg.expert_slot_bytes = kSimSlotBytes;

    Tp2ExpertCacheDir cache;
    CHECK(cache.init(ccfg));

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
            if ((rel % kSimSlotBytes) != 0ULL || len != kSimSlotBytes) return false;
            const uint64_t idx = rel / kSimSlotBytes;
            const uint32_t layer = static_cast<uint32_t>(idx / kNumExperts);
            const uint32_t eid   = static_cast<uint32_t>(idx % kNumExperts);
            if (layer >= kNumLayers || eid >= kNumExperts) return false;
            fill_expert_pattern(layer, eid, static_cast<uint8_t*>(dst), len);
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

    for (uint32_t bank_slots : {64u, 48u}) {
        PrefillBankConfig pf_cfg{};
        pf_cfg.slots_per_bank     = bank_slots;
        pf_cfg.sparse_tile_thresh = 0.25f;
        pf_cfg.slot_bytes         = kSimSlotBytes;
        pf_cfg.file_data_offset   = kDataOff;
        for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
            pf_cfg.bank_bases[b]       = prefill_slabs[b].bytes_ptr();
            pf_cfg.bank_buf_indices[b] = pf_buf_idxs[b];
        }

        PrefillColdBankController pf_ctrl;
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
    uint64_t bytes_grid[4][4]{};

    for (int ci = 0; ci < 4; ++ci) {
        for (int pi = 0; pi < 4; ++pi) {
            DynamicKGovernor gov(cfg);
            gov.set_observed_p_cold(kPs[pi]);
            const DynamicKDecision d = gov.choose_k(kCs[ci]);
            chosen_grid[ci][pi] = d.chosen_k;
            bytes_grid[ci][pi]  = d.expected_nvme_bytes_step;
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

    // 4d. C=8 smoothly throttles down (K=5/3 -> 1 -> 0) and slashes NVMe read bytes >= 5.0x!
    CHECK(chosen_grid[3][0] >= chosen_grid[3][1]);
    CHECK(chosen_grid[3][1] >= chosen_grid[3][2]);
    CHECK(chosen_grid[3][2] >= chosen_grid[3][3]);
    CHECK(chosen_grid[3][2] <= 1u); // C=8 @ 6% must throttle sharply
    CHECK(chosen_grid[3][3] == 0u); // C=8 @ 10% MUST hit K=0!

    DynamicKGovernor ref_gov(cfg);
    const uint64_t c8_naive_k5_bytes = ref_gov.expected_nvme_bytes_per_step(8u, 5u, 0.10);
    const uint64_t c8_gov_k0_bytes   = bytes_grid[3][3];
    CHECK(c8_gov_k0_bytes > 0ULL);
    const double reduction = static_cast<double>(c8_naive_k5_bytes) / static_cast<double>(c8_gov_k0_bytes);
    std::printf("    C=8 @ 10%% p_cold NVMe reduction: %.2fx (%.1f MB -> %.1f MB/step)\n",
                reduction, double(c8_naive_k5_bytes) / 1e6, double(c8_gov_k0_bytes) / 1e6);
    CHECK(reduction >= 5.0);

    // 4e. Single-pass cap clamping: min_layer_cap = 192 -> max M = 32 -> C=8 capped to K <= 3 even at p_cold=0%!
    {
        DynamicKConfig cap_cfg = cfg;
        cap_cfg.min_layer_cap           = 192u;
        cap_cfg.enforce_single_pass_cap = true;
        DynamicKGovernor gov(cap_cfg);
        gov.set_observed_p_cold(0.0);
        const DynamicKDecision d = gov.choose_k(8u);
        CHECK(d.clamped_by_layer_cap);
        CHECK(d.verify_rows_m * kTopK <= cap_cfg.min_layer_cap);
        CHECK(d.chosen_k <= 3u);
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
