// ============================================================================
// tests/test_tp2_nvme_proxy_host.cpp — Wave A1 TP=2 NVMe Proxy Host Suite
//   1. Default Cortex-X925 CPU pinning (`sysconf(_SC_NPROCESSORS_ONLN) - 1`) &
//      `DS41_TP2_NVME_PIN_CPU` env override (`-1` disables, `auto`, explicit ID)
//   2. LBA-sorting of cold `nvme_ops` in `Tp2NvmeProxy` under scrambled disk permutation
//   3. End-to-end `Tp2NvmeProxy` `LargeRole` single-io_uring_enter W13+W2 overlap
//      (verifying `on_w13_observed` fires BEFORE W2 CQEs finish + W2 EIO fail-closed),
//      with 9 MiB slots (W=2, 6 + 3 MiB) and 18 MiB slots (W=1, 12 + 6 MiB)
//   4. Lightweight atomic timing/volume counters in `Tp2NvmeProxy` and
//      `PrefillColdBankController` + `DS41_TP2_PROFILE_NVME=1` summary output
//   5. Lookahead `WouldBlock` preemption under `P0W13Guard` never poisons proxy/ring
// ============================================================================

#include "ds41_tp2_nvme_proxy.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ds41::tp2;

static int g_checks = 0;

#define PROXY_CHECK(cond)                                                                           \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                  \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

void fill_pattern(uint64_t file_offset, void* dst, uint32_t len) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 13u) ^ 0x55AA33CC11223344ULL;
        std::memcpy(p + i, &v, 8u);
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        p[i] = static_cast<uint8_t>((off * 131ULL + 19ULL) & 0xFFu);
        ++off;
        ++i;
    }
}

bool verify_pattern(uint64_t file_offset, const void* buf, uint32_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t exp = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 13u) ^ 0x55AA33CC11223344ULL;
        uint64_t got = 0ULL;
        std::memcpy(&got, p + i, 8u);
        if (got != exp) return false;
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        if (p[i] != static_cast<uint8_t>((off * 131ULL + 19ULL) & 0xFFu)) return false;
        ++off;
        ++i;
    }
    return true;
}

// Staged backend for proxy end-to-end tests: records exact submitted SQEs and can hold
// W2 CQEs until the producer thread observes `w13_done_seq` and releases them!
class ProxyStagedBackend final : public INvmeUringBackend {
public:
    explicit ProxyStagedBackend(bool hold_w2, bool inject_w2_eio = false)
        : hold_w2_(hold_w2), inject_w2_eio_(inject_w2_eio) {}

    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>& bufs, int data_fd) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg.ring_entries == 0u || !validate_registered_buffers(bufs)) return false;
        cfg_ = cfg;
        bufs_ = bufs;
        registered_files_ = (data_fd >= 0);
        open_ = true;
        ready_cq_.clear();
        held_w2_cq_.clear();
        batches_.clear();
        return true;
    }

    void close_ring() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = false;
        ready_cq_.clear();
        held_w2_cq_.clear();
        cv_.notify_all();
    }

    bool is_open() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return open_;
    }

    bool has_registered_files() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return registered_files_;
    }

    uint32_t ring_entries() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_.ring_entries;
    }

    bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& out_fault) override {
        out_fault = NvmeFaultCode::None;
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (count == 0u) return true;
        batches_.emplace_back(sqes, sqes + count);

        uint32_t first_gen = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!sqes[i].is_pad && !user_data_is_pad(sqes[i].user_data)) {
                first_gen = user_data_gen(sqes[i].user_data);
                break;
            }
        }

        bool eio_done = false;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto& s = sqes[i];
            UringCqe cqe{};
            cqe.user_data = s.user_data;
            if (s.is_pad) {
                std::memset(s.dst, 0, s.len);
                cqe.res = static_cast<int32_t>(s.len);
                ready_cq_.push_back(cqe);
                continue;
            }
            const uint32_t g = user_data_gen(s.user_data);
            if (g == first_gen || !hold_w2_) {
                if (g != first_gen && inject_w2_eio_ && !eio_done) {
                    eio_done = true;
                    cqe.res = -EIO;
                } else {
                    fill_pattern(s.file_offset, s.dst, s.len);
                    cqe.res = static_cast<int32_t>(s.len);
                }
                ready_cq_.push_back(cqe);
            } else {
                if (inject_w2_eio_ && !eio_done) {
                    eio_done = true;
                    cqe.res = -EIO;
                } else {
                    fill_pattern(s.file_offset, s.dst, s.len);
                    cqe.res = static_cast<int32_t>(s.len);
                }
                held_w2_cq_.push_back(cqe);
            }
        }
        cv_.notify_all();
        return true;
    }

    void release_w2() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w2_released_.store(true, std::memory_order_release);
        ready_cq_.insert(ready_cq_.end(), held_w2_cq_.begin(), held_w2_cq_.end());
        held_w2_cq_.clear();
        cv_.notify_all();
    }

    bool w2_released() const noexcept { return w2_released_.load(std::memory_order_acquire); }

    std::vector<std::vector<UringReadSqe>> batches() const {
        std::lock_guard<std::mutex> lk(mu_);
        return batches_;
    }

    bool poll_cqes(uint32_t max_count, std::vector<UringCqe>& out_cqes, NvmeFaultCode& out_fault) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        const uint32_t take = std::min<uint32_t>(max_count, static_cast<uint32_t>(ready_cq_.size()));
        if (take > 0u) {
            out_cqes.assign(ready_cq_.begin(), ready_cq_.begin() + take);
            ready_cq_.erase(ready_cq_.begin(), ready_cq_.begin() + take);
        }
        return true;
    }

    bool wait_cqes(uint32_t want_count, bool, std::vector<UringCqe>& out_cqes, NvmeFaultCode& out_fault) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        std::unique_lock<std::mutex> lk(mu_);
        const bool ok = cv_.wait_for(lk, std::chrono::seconds(5), [&]() {
            return !open_ || ready_cq_.size() >= want_count;
        });
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (!ok || ready_cq_.size() < want_count) {
            out_fault = NvmeFaultCode::Timeout;
            return false;
        }
        out_cqes.assign(ready_cq_.begin(), ready_cq_.begin() + want_count);
        ready_cq_.erase(ready_cq_.begin(), ready_cq_.begin() + want_count);
        return true;
    }

    void cancel_all_inflight() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        ready_cq_.clear();
        held_w2_cq_.clear();
        cv_.notify_all();
    }

private:
    bool                                   hold_w2_       = false;
    bool                                   inject_w2_eio_ = false;
    mutable std::mutex                     mu_;
    std::condition_variable                cv_;
    bool                                   open_             = false;
    bool                                   registered_files_ = false;
    UringBackendConfig                     cfg_{};
    std::vector<RegisteredBufDesc>         bufs_;
    std::vector<UringCqe>                  ready_cq_;
    std::vector<UringCqe>                  held_w2_cq_;
    std::vector<std::vector<UringReadSqe>> batches_;
    std::atomic<bool>                      w2_released_{false};
};

void test_suite_1_cpu_pin_defaults_and_env() {
    std::printf("[Suite 1] Default Cortex-X925 CPU pinning & DS41_TP2_NVME_PIN_CPU override...\n");

    const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
    const int expected_auto = (nprocs > 0L) ? static_cast<int>(nprocs - 1L) : -1;

    ::unsetenv("DS41_TP2_NVME_PIN_CPU");
    PROXY_CHECK(resolve_default_nvme_pin_cpu() == expected_auto);
    PROXY_CHECK(Tp2NvmeProxyConfig{}.pin_cpu == expected_auto);

    ::setenv("DS41_TP2_NVME_PIN_CPU", "-1", 1);
    PROXY_CHECK(resolve_default_nvme_pin_cpu() == -1);
    PROXY_CHECK(Tp2NvmeProxyConfig{}.pin_cpu == -1);

    ::setenv("DS41_TP2_NVME_PIN_CPU", "off", 1);
    PROXY_CHECK(resolve_default_nvme_pin_cpu() == -1);

    ::setenv("DS41_TP2_NVME_PIN_CPU", "0", 1);
    PROXY_CHECK(resolve_default_nvme_pin_cpu() == 0);

    ::setenv("DS41_TP2_NVME_PIN_CPU", "auto", 1);
    PROXY_CHECK(resolve_default_nvme_pin_cpu() == expected_auto);

    if (nprocs > 0L) {
        ::setenv("DS41_TP2_NVME_PIN_CPU", "99999", 1);
        PROXY_CHECK(resolve_default_nvme_pin_cpu() == expected_auto);
    }
    ::unsetenv("DS41_TP2_NVME_PIN_CPU");

    std::printf("  PASS Suite 1 (auto_cpu=%d on %ld online CPUs)\n", expected_auto, nprocs);
}

void test_suite_2_and_3_lba_sort_overlap_and_w2_fault() {
    std::printf("[Suite 2/3] Proxy LBA-sort, LargeRole single-enter W13+W2 overlap & W2 EIO fail-closed...\n");
    ::unsetenv("DS41_TP2_NVME_STRIPE_POLICY");
    ::unsetenv("DS41_TP2_NVME_PIN_CPU");

    // W13/W2 block sizes are literals on purpose: 6 + 3 MiB at W=2, 12 + 6 MiB at W=1.
    struct SlotGeom {
        uint32_t world_size;
        uint64_t slot_bytes;
        uint32_t w13_bytes;
        uint32_t w2_bytes;
    };
    constexpr SlotGeom kTp2Slot{2u, 9437184ULL, 6291456u, 3145728u};
    constexpr SlotGeom kTp1Slot{1u, 18874368ULL, 12582912u, 6291456u};

    auto run_case = [&](const SlotGeom& g, bool inject_w2_eio) {
        Tp2ExpertCacheConfig ccfg{};
        ccfg.avg_cap         = 8u;
        ccfg.nonuniform_caps = false;
        ccfg.explicit_pin    = 0u;
        ccfg.pin_ratio_pct   = 0u;
        ccfg.world_size        = g.world_size;
        ccfg.expert_slot_bytes = g.slot_bytes;
        Tp2ExpertCacheDir cache;
        PROXY_CHECK(cache.init(ccfg));

        Tp2HostNumaSlab res_l0, staging, pad;
        PROXY_CHECK(res_l0.alloc(static_cast<size_t>(8u) * g.slot_bytes, true));
        PROXY_CHECK(staging.alloc(static_cast<size_t>(8u) * g.slot_bytes, true));
        PROXY_CHECK(pad.alloc(kPageBytes, true));

        // Non-monotonic physical disk_slot_of permutation for layer 0 so LBA order != logical eid order!
        std::vector<uint32_t> disk_slots(kNumLayers * kNumExperts, 0u);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                disk_slots[l * kNumExperts + e] = (kNumExperts - 1u) - e; // Reversed LBA order!
            }
        }

        auto backend = std::make_unique<ProxyStagedBackend>(/*hold_w2=*/true, inject_w2_eio);
        ProxyStagedBackend* b_raw = backend.get();
        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };

        Tp2NvmeUringEngine eng;
        PROXY_CHECK(eng.init(Tp2NvmeEngineConfig{}, std::move(backend), bufs, 1u, pad.data(), -1, -1, &arb));

        Tp2DoorbellAbi db{};
        db.reset();
        auto split_tbl = std::make_unique<Tp2SplitSlotTable>();
        split_tbl->clear();

        Tp2PoolBacking backing{};
        backing.mode                    = PoolBackingMode::HybridCudaMallocHostNuma;
        backing.slot_bytes              = g.slot_bytes;
        backing.file_data_offset        = kTmaAlignBytes;
        backing.disk_slot_of            = disk_slots.data();
        backing.resident_layer_bases[0] = res_l0.bytes_ptr();
        backing.demand_staging_base     = staging.bytes_ptr();
        backing.demand_staging_slots    = 8u;
        backing.demand_staging_buf_idx  = 0u;
        backing.resident_is_device_mem  = false;

        Tp2NvmeProxyConfig pcfg{};
        pcfg.rank                       = 0u;
        pcfg.enable_role_major_pipeline = true;
        Tp2NvmeProxy proxy;
        PROXY_CHECK(proxy.init(pcfg, &cache, &eng, &arb, &db, nullptr, backing, split_tbl.get()));
        PROXY_CHECK(proxy.start());

        // 4 cold experts [10, 50, 200, 350]; because disk_slot_of is reversed,
        // physical LBAs are descending unless LBA-sorted!
        const uint16_t cold_eids[4] = {10u, 50u, 200u, 350u};
        const uint64_t digest_before = cache.state_digest_u64();

        bool saw_w13_before_w2 = false;
        const bool ok = proxy.submit_and_wait_layer_pipelined(
            0u, cold_eids, 4u, /*gen_seq=*/1u, DOORBELL_FLAG_NONE,
            [&](uint64_t seq) {
                PROXY_CHECK(db.load_w13_done_seq_acquire() >= seq);
                // Prove W2 CQEs have NOT completed yet when GPU receives w13_done_seq!
                PROXY_CHECK(!b_raw->w2_released());
                PROXY_CHECK(db.load_done_seq_acquire() < seq);
                saw_w13_before_w2 = true;
                for (uint16_t eid : cold_eids) {
                    const uint8_t* ptr = split_tbl->load_cold_staging_ptr_acquire(0u, eid);
                    PROXY_CHECK(ptr != nullptr);
                    const uint64_t off = backing.expert_file_offset(0u, eid);
                    PROXY_CHECK(verify_pattern(off, ptr, g.w13_bytes));
                }
                b_raw->release_w2();
            },
            /*execute_mode_a_promotions=*/true);

        // Verify 1 single io_uring_enter submission of 4 W13 + 4 W2 SQEs in strictly ascending LBA order!
        const auto batches = b_raw->batches();
        PROXY_CHECK(batches.size() == 1u);
        PROXY_CHECK(batches[0].size() == 8u);
        for (size_t i = 0u; i < 4u; ++i) {
            PROXY_CHECK(batches[0][i].len == g.w13_bytes);
            PROXY_CHECK(batches[0][4u + i].len == g.w2_bytes);
            PROXY_CHECK(batches[0][4u + i].file_offset == batches[0][i].file_offset + g.w13_bytes);
        }
        for (size_t i = 1u; i < 4u; ++i) {
            PROXY_CHECK(batches[0][i - 1u].file_offset < batches[0][i].file_offset);
            PROXY_CHECK(batches[0][4u + i - 1u].file_offset < batches[0][4u + i].file_offset);
        }

        if (!inject_w2_eio) {
            PROXY_CHECK(ok);
            PROXY_CHECK(saw_w13_before_w2);
            PROXY_CHECK(!proxy.is_faulted());
            for (uint16_t eid : cold_eids) {
                const uint8_t* hp = split_tbl->load_hot_ptr_acquire(0u, eid);
                PROXY_CHECK(hp != nullptr);
                PROXY_CHECK(verify_pattern(backing.expert_file_offset(0u, eid), hp,
                                           static_cast<uint32_t>(g.slot_bytes)));
            }
            const Tp2NvmeProxyStats st = proxy.stats();
            PROXY_CHECK(st.total_cold_experts_read == 4ULL);
            PROXY_CHECK(st.total_cold_bytes_read == 4ULL * g.slot_bytes);
            PROXY_CHECK(st.nvme_read_calls == 1ULL);
            PROXY_CHECK(st.total_nvme_wait_ns > 0ULL);
            PROXY_CHECK(st.total_w13_wait_ns > 0ULL);
        } else {
            PROXY_CHECK(!ok);
            PROXY_CHECK(saw_w13_before_w2);
            PROXY_CHECK(proxy.is_faulted());
            PROXY_CHECK(db.load_fault_acquire() == kTp2FaultIoError);
            PROXY_CHECK(cache.state_digest_u64() == digest_before);
            for (uint16_t eid : cold_eids) {
                PROXY_CHECK(split_tbl->load_cold_staging_ptr_acquire(0u, eid) == nullptr);
            }
        }
        PROXY_CHECK(arb.total_inflight_bytes() == 0ULL);
        proxy.stop();
        eng.shutdown();
    };

    for (const SlotGeom& g : {kTp2Slot, kTp1Slot}) {
        run_case(g, /*inject_w2_eio=*/false);
        run_case(g, /*inject_w2_eio=*/true);
    }
    std::printf("  PASS Suite 2/3\n");
}

void test_suite_4_and_5_counters_profile_and_lookahead_would_block() {
    std::printf("[Suite 4/5] Atomic timing counters, DS41_TP2_PROFILE_NVME=1 & lookahead WouldBlock...\n");

    constexpr uint64_t kSimSlotBytes = 4096ULL;
    Tp2ExpertCacheConfig ccfg{};
    ccfg.avg_cap           = 280u;
    ccfg.nonuniform_caps   = true;
    ccfg.expert_slot_bytes = kSimSlotBytes;
    Tp2ExpertCacheDir cache;
    PROXY_CHECK(cache.init(ccfg));

    std::array<Tp2HostNumaSlab, kNumLayers> res_slabs{};
    Tp2HostNumaSlab staging, probation, pad;
    std::array<Tp2HostNumaSlab, kPrefillScratchBanks> pf_slabs{};
    PROXY_CHECK(staging.alloc(static_cast<size_t>(16u * kSimSlotBytes), true));
    PROXY_CHECK(probation.alloc(static_cast<size_t>(kProbationSlots * kSimSlotBytes), true));
    PROXY_CHECK(pad.alloc(kPageBytes, true));
    for (uint32_t b = 0u; b < kPrefillScratchBanks; ++b) {
        PROXY_CHECK(pf_slabs[b].alloc(static_cast<size_t>(kDefaultPrefillSlots * kSimSlotBytes), true));
    }
    Tp2PoolBacking backing{};
    backing.mode                   = PoolBackingMode::HybridCudaMallocHostNuma;
    backing.slot_bytes             = kSimSlotBytes;
    backing.file_data_offset       = kTmaAlignBytes;
    backing.demand_staging_base    = staging.bytes_ptr();
    backing.demand_staging_slots   = 16u;
    backing.demand_staging_buf_idx = 0u;
    backing.probation_base         = probation.bytes_ptr();
    backing.probation_slots        = kProbationSlots;
    backing.probation_buf_idx      = 3u;
    backing.resident_is_device_mem = false;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        PROXY_CHECK(res_slabs[l].alloc(static_cast<size_t>(cache.layer_cap(l) * kSimSlotBytes), true));
        backing.resident_layer_bases[l] = res_slabs[l].bytes_ptr();
    }

    auto sim = std::make_unique<SimUringBackend>(
        [](uint64_t off, void* dst, uint32_t len) -> bool {
            fill_pattern(off, dst, len);
            return true;
        });
    std::vector<RegisteredBufDesc> bufs = {
        {staging.data(), staging.alloc_bytes()},
        {pf_slabs[0].data(), pf_slabs[0].alloc_bytes()},
        {pf_slabs[1].data(), pf_slabs[1].alloc_bytes()},
        {probation.data(), probation.alloc_bytes()},
        {pad.data(), pad.alloc_bytes()},
    };
    NvmeArbiter arb;
    Tp2NvmeUringEngine eng;
    PROXY_CHECK(eng.init(Tp2NvmeEngineConfig{}, std::move(sim), bufs, 4u, pad.data(), -1, -1, &arb));

    ::setenv("DS41_TP2_PROFILE_NVME", "1", 1);

    // 4a. PrefillColdBankController counters (all_hot, sparse, bulk) + formatted summary!
    {
        PrefillBankConfig pfc{};
        pfc.slots_per_bank     = kDefaultPrefillSlots;
        pfc.sparse_tile_thresh = 0.25f;
        pfc.slot_bytes         = kSimSlotBytes;
        pfc.file_data_offset   = kTmaAlignBytes;
        pfc.bank_bases[0]      = pf_slabs[0].bytes_ptr();
        pfc.bank_bases[1]      = pf_slabs[1].bytes_ptr();
        pfc.bank_buf_indices[0] = 1u;
        pfc.bank_buf_indices[1] = 2u;

        PrefillColdBankController ctrl;
        PROXY_CHECK(ctrl.init(pfc, &cache, &eng, &arb));

        // All-hot sweep
        const uint16_t hot_only[2] = {0u, 1u};
        PrefillSweepPlan p_hot{};
        PROXY_CHECK(ctrl.plan_layer_sweep(16u, hot_only, 2u, p_hot));
        PROXY_CHECK(p_hot.mode == PrefillSweepMode::AllHot);

        // Sparse sweep (4 cold experts on layer 16)
        std::vector<uint16_t> sparse;
        for (uint16_t e = 0u; e < kNumExperts && sparse.size() < 4u; ++e) {
            if (!cache.is_expert_resident(16u, e)) sparse.push_back(e);
        }
        PrefillSweepPlan p_sp{};
        PROXY_CHECK(ctrl.plan_layer_sweep(16u, sparse.data(), sparse.size(), p_sp));
        PROXY_CHECK(p_sp.mode == PrefillSweepMode::SparseDemand);
        PrefillBankHandle h{};
        PROXY_CHECK(ctrl.start_chunk_async(p_sp, 0u, 0u, h));
        PROXY_CHECK(ctrl.finish_chunk_async(h));

        // Bulk sweep (all 384 experts on layer 16)
        std::vector<uint16_t> all384(kNumExperts);
        for (uint16_t e = 0u; e < kNumExperts; ++e) all384[e] = e;
        PrefillSweepPlan p_bk{};
        PROXY_CHECK(ctrl.plan_layer_sweep(16u, all384.data(), all384.size(), p_bk));
        PROXY_CHECK(p_bk.mode == PrefillSweepMode::ContiguousBulk);
        for (uint32_t c = 0u; c < p_bk.num_chunks; ++c) {
            PrefillBankHandle hb{};
            PROXY_CHECK(ctrl.start_chunk_async(p_bk, c, c & 1u, hb));
            PROXY_CHECK(ctrl.finish_chunk_async(hb));
        }

        const PrefillBankStats ps = ctrl.stats();
        PROXY_CHECK(ps.all_hot_sweeps == 1ULL);
        PROXY_CHECK(ps.sparse_sweeps == 1ULL);
        PROXY_CHECK(ps.bulk_sweeps == 1ULL);
        PROXY_CHECK(ps.chunks_completed == 1ULL + p_bk.num_chunks);
        PROXY_CHECK(ps.total_cold_experts_read == 4ULL + p_bk.cold_to_fetch.size());
        PROXY_CHECK(ps.total_cold_bytes_read == ps.total_cold_experts_read * kSimSlotBytes);

        // Verify formatted profile output
        FILE* tmp = std::tmpfile();
        PROXY_CHECK(tmp != nullptr);
        ctrl.print_profile_summary(tmp);
        std::rewind(tmp);
        char line[512]{};
        PROXY_CHECK(std::fgets(line, sizeof(line), tmp) != nullptr);
        PROXY_CHECK(std::strstr(line, "[ds41_tp2_prefill_nvme]") != nullptr);
        PROXY_CHECK(std::strstr(line, "sparse=1 bulk=1") != nullptr);
        std::fclose(tmp);
    }

    // 4b + 5. Proxy profile output + lookahead WouldBlock preemption under P0W13Guard NEVER faults!
    {
        Tp2DoorbellAbi db{};
        db.reset();
        auto slot_tbl = std::make_unique<Tp2SlotPtrTable>();
        Tp2NvmeProxyConfig pcfg{};
        pcfg.rank          = 1u;
        pcfg.lookahead_max = 2u;
        pcfg.pin_cpu       = -1;

        Tp2NvmeProxy proxy;
        PROXY_CHECK(proxy.init(pcfg, &cache, &eng, &arb, &db, slot_tbl.get(), backing));
        PROXY_CHECK(proxy.effective_pin_cpu() == -1);
        PROXY_CHECK(proxy.lookahead_enabled());
        PROXY_CHECK(proxy.start());

        // Publish lookahead hints while P0W13Guard is active -> MUST preempt cleanly (0 faults)!
        {
            NvmeArbiter::P0W13Guard p0(&arb);
            const uint32_t hints[2] = {370u, 371u};
            proxy.publish_lookahead_hint(16u, hints, 2u);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            PROXY_CHECK(!proxy.is_faulted());
            PROXY_CHECK(!eng.is_faulted());
        }

        // Subsequent real cold demand miss succeeds cleanly!
        const uint16_t cold_miss[2] = {375u, 376u};
        PROXY_CHECK(proxy.submit_and_wait_layer(16u, cold_miss, 2u, 1u, DOORBELL_FLAG_NONE));
        PROXY_CHECK(!proxy.is_faulted());
        PROXY_CHECK(proxy.total_cold_experts_read() == 2ULL);
        PROXY_CHECK(proxy.total_cold_bytes_read() == 2ULL * kSimSlotBytes);

        FILE* tmp = std::tmpfile();
        PROXY_CHECK(tmp != nullptr);
        proxy.print_profile_summary(tmp);
        std::rewind(tmp);
        char line[512]{};
        PROXY_CHECK(std::fgets(line, sizeof(line), tmp) != nullptr);
        PROXY_CHECK(std::strstr(line, "[ds41_tp2_nvme_proxy]") != nullptr);
        PROXY_CHECK(std::strstr(line, "cold_exp=2") != nullptr);
        std::fclose(tmp);

        proxy.stop();
    }

    ::unsetenv("DS41_TP2_PROFILE_NVME");
    eng.shutdown();
    std::printf("  PASS Suite 4/5\n");
}

void test_suite_6_start_eids_async_and_overflow_staging() {
    std::printf("[Suite 6] start_eids_async + Mode A overflow NO_ADMIT staging (0 victim eviction)...\n");
    constexpr uint32_t kSimSlotBytes = 4096u;
    constexpr uint32_t kDemandSlots  = 4u;
    constexpr uint32_t kBankSlots    = 4u;

    Tp2HostNumaSlab st_slab, bank0, bank1, pad;
    PROXY_CHECK(st_slab.alloc(kDemandSlots * kSimSlotBytes, true, true));
    PROXY_CHECK(bank0.alloc(kBankSlots * kSimSlotBytes, true, true));
    PROXY_CHECK(bank1.alloc(kBankSlots * kSimSlotBytes, true, true));
    PROXY_CHECK(pad.alloc(kPageBytes, true, true));
    std::vector<uint8_t> res_slab(256u * kSimSlotBytes, 0u);

    auto sim = std::make_unique<ProxyStagedBackend>(/*hold_w2=*/false, /*inject_w2_eio=*/false);
    ProxyStagedBackend* sim_raw = sim.get();
    Tp2NvmeEngineConfig ucfg{};
    ucfg.stripe_policy = StripePolicy::LargeRole;
    ucfg.enable_apst_keepalive = false;
    std::vector<RegisteredBufDesc> bufs = {
        {st_slab.data(), st_slab.requested_bytes()},
        {pad.data(),     pad.requested_bytes()},
        {bank0.data(),   bank0.requested_bytes()},
        {bank1.data(),   bank1.requested_bytes()},
    };
    NvmeArbiter arb;
    Tp2NvmeUringEngine eng;
    PROXY_CHECK(eng.init(ucfg, std::move(sim), bufs, 1u, pad.data(), /*data_fd=*/12, -1, &arb));

    Tp2ExpertCacheConfig ccfg{};
    ccfg.avg_cap           = 200u;
    ccfg.nonuniform_caps   = false;
    ccfg.expert_slot_bytes = kSimSlotBytes;
    Tp2ExpertCacheDir cache;
    PROXY_CHECK(cache.init(ccfg));
    const uint16_t cold0 = static_cast<uint16_t>(cache.layer_cap(16u));
    PROXY_CHECK(cold0 >= 1u && static_cast<uint32_t>(cold0) + 25u < kNumExperts);

    // 6a. PrefillColdBankController::start_eids_async with explicit LBA-sorted cold eids
    {
        PrefillBankConfig pfc{};
        pfc.slots_per_bank      = kBankSlots;
        pfc.slot_bytes          = kSimSlotBytes;
        pfc.file_data_offset    = kTmaAlignBytes;
        pfc.bank_bases[0]       = bank0.bytes_ptr();
        pfc.bank_bases[1]       = bank1.bytes_ptr();
        pfc.bank_buf_indices[0] = 2u;
        pfc.bank_buf_indices[1] = 3u;
        PrefillColdBankController ctrl;
        PROXY_CHECK(ctrl.init(pfc, &cache, &eng, &arb));

        const uint16_t eids_lba[3] = {
            static_cast<uint16_t>(cold0 + 5u),
            static_cast<uint16_t>(cold0 + 10u),
            static_cast<uint16_t>(cold0 + 20u)};
        PrefillBankHandle h{};
        PROXY_CHECK(ctrl.start_eids_async(16u, eids_lba, 3u, 1u, h));
        PROXY_CHECK(h.in_flight && h.bank == 1u && h.layer == 16u);
        PROXY_CHECK(ctrl.finish_chunk_async(h));
        PROXY_CHECK(!h.in_flight);
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint8_t* ptr = ctrl.bank_expert_ptr(1u, eids_lba[i]);
            PROXY_CHECK(ptr == bank1.bytes_ptr() + i * kSimSlotBytes);
            const uint64_t exp_off = kTmaAlignBytes +
                (16ULL * kNumExperts + eids_lba[i]) * kSimSlotBytes;
            PROXY_CHECK(verify_pattern(exp_off, ptr, kSimSlotBytes));
        }
        // Reject overflow count > slots_per_bank
        PrefillBankHandle hbad{};
        const uint16_t too_many[5] = {
            cold0, static_cast<uint16_t>(cold0 + 1u), static_cast<uint16_t>(cold0 + 2u),
            static_cast<uint16_t>(cold0 + 3u), static_cast<uint16_t>(cold0 + 4u)};
        PROXY_CHECK(!ctrl.start_eids_async(16u, too_many, 5u, 0u, hbad));
    }

    // 6b. Mode A overflow staging: 9 cold misses with demand=4, overflow=2x4=8 (total=12!)
    //     Misses 0..3 promote normally; misses 4..8 land in bank0/bank1 as NO_ADMIT!
    {
        Tp2PoolBacking backing{};
        backing.mode                              = PoolBackingMode::HybridCudaMallocHostNuma;
        backing.slot_bytes                        = kSimSlotBytes;
        backing.file_data_offset                  = kTmaAlignBytes;
        backing.resident_layer_bases[16]          = res_slab.data();
        backing.demand_staging_base               = st_slab.bytes_ptr();
        backing.demand_staging_slots              = kDemandSlots;
        backing.demand_staging_buf_idx            = 0u;
        backing.overflow_staging_bases[0]         = bank0.bytes_ptr();
        backing.overflow_staging_bases[1]         = bank1.bytes_ptr();
        backing.overflow_staging_slots_per_bank[0] = kBankSlots;
        backing.overflow_staging_slots_per_bank[1] = kBankSlots;
        backing.overflow_staging_buf_idxs[0]      = 2u;
        backing.overflow_staging_buf_idxs[1]      = 3u;
        backing.overflow_staging_total_slots      = 2u * kBankSlots;
        backing.resident_is_device_mem            = false;

        Tp2DoorbellAbi db{};
        db.reset();
        auto split_tbl = std::make_unique<Tp2SplitSlotTable>();
        Tp2NvmeProxyConfig pcfg{};
        pcfg.rank          = 0u;
        pcfg.lookahead_max = 0u;
        pcfg.pin_cpu       = -1;

        Tp2NvmeProxy proxy;
        PROXY_CHECK(proxy.init(pcfg, &cache, &eng, &arb, &db, /*slot_table=*/nullptr, backing, split_tbl.get()));
        PROXY_CHECK(proxy.start());

        uint16_t misses9[9]{};
        for (uint32_t i = 0u; i < 9u; ++i) misses9[i] = static_cast<uint16_t>(cold0 + 1u + i);
        PROXY_CHECK(proxy.submit_and_wait_layer(16u, misses9, 9u, 1u, DOORBELL_FLAG_NONE,
                                                /*execute_mode_a_promotions=*/false));
        PROXY_CHECK(!proxy.is_faulted());
        PROXY_CHECK(db.out_cold_served == 9u);
        PROXY_CHECK(db.out_num_promotions == kDemandSlots); // ONLY demand slots promote!

        // Verify ALL 9 cold pointers are readable with exact data bytes & overflow experts stayed cold!
        for (uint32_t i = 0u; i < 4u; ++i) {
            PROXY_CHECK(cache.is_expert_resident(16u, misses9[i]));
        }
        for (uint32_t i = 4u; i < 9u; ++i) {
            PROXY_CHECK(!cache.is_expert_resident(16u, misses9[i]));
            const uint8_t* ptr = split_tbl->cold_staging_ptrs[16][misses9[i]];
            PROXY_CHECK(ptr != nullptr);
            const uint64_t exp_off = kTmaAlignBytes +
                (16ULL * kNumExperts + misses9[i]) * kSimSlotBytes;
            PROXY_CHECK(verify_pattern(exp_off, ptr, kSimSlotBytes));
            const bool in_b0 = (ptr >= bank0.bytes_ptr() && ptr < bank0.bytes_ptr() + bank0.requested_bytes());
            const bool in_b1 = (ptr >= bank1.bytes_ptr() && ptr < bank1.bytes_ptr() + bank1.requested_bytes());
            PROXY_CHECK(in_b0 || in_b1);
        }
        proxy.release_layer_staging(16u, db.out_promo_seq);

        // Verify the submitted batch used mixed buf_index (0 for demand, 2/3 for overflow)!
        const auto batches = sim_raw->batches();
        PROXY_CHECK(!batches.empty());
        bool saw_buf0 = false, saw_buf2 = false, saw_buf3 = false;
        for (const auto& s : batches.back()) {
            if (s.buf_index == 0u) saw_buf0 = true;
            if (s.buf_index == 2u) saw_buf2 = true;
            if (s.buf_index == 3u) saw_buf3 = true;
        }
        PROXY_CHECK(saw_buf0 && saw_buf2 && saw_buf3);

        // Over-capacity (> demand + overflow = 12) must still fail closed with OverCap!
        uint16_t misses13[13]{};
        for (uint32_t i = 0u; i < 13u; ++i) misses13[i] = static_cast<uint16_t>(cold0 + 10u + i);
        PROXY_CHECK(!proxy.submit_and_wait_layer(16u, misses13, 13u, 2u, DOORBELL_FLAG_NONE));
        PROXY_CHECK(proxy.fault_code() == NvmeFaultCode::OverCap);

        proxy.stop();
    }

    eng.shutdown();
    std::printf("  PASS Suite 6\n");
}

} // namespace

int main() {
    test_suite_1_cpu_pin_defaults_and_env();
    test_suite_2_and_3_lba_sort_overlap_and_w2_fault();
    test_suite_4_and_5_counters_profile_and_lookahead_would_block();
    test_suite_6_start_eids_async_and_overflow_staging();
    std::printf("[ALL PASS] test_tp2_nvme_proxy_host (%d checks passed)\n", g_checks);
    return 0;
}
