// ============================================================================
// tests/test_tp2_nvme_uring_host.cpp — Wave A1 TP=2 NVMe uring Host Suite
//   1. StripePolicy::LargeRole (default ON, kRingEntries=1024, env override,
//      0 mod-8 pad SQEs, Mdts128K/Adaptive backwards compatibility)
//   2. Continuous Zero-Bubble W13+W2 Single-io_uring_enter Pipeline:
//      - LBA-sorted ops
//      - 1 single submit_sqes containing W13 + W2
//      - on_w13_ready() fires BEFORE W2 CQEs complete
//      - Out-of-order W2-before-W13 CQE handling
//      - W2 fault injection (EIO, ShortRead, ForeignCqe) fails closed with 0 arbiter leak
//      - Large batch (> 96 MiB) 2-phase wave fallback
//   3. NvmeArbiter non-fatal WouldBlock vs Fatal poison-hazard prevention
//   5. DS41_OFFLOAD_READ_WINDOW: sliding window for reads above 96 MiB, with faults, read-ahead and a busy arbiter
// ============================================================================

#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::tp2;

static int g_checks = 0;

#define URING_CHECK(cond)                                                                           \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                  \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

// Role-major split of the 9 MiB TP=2 expert.
constexpr uint32_t kW13Bytes = static_cast<uint32_t>(kExpbTp2W13BlockBytes);
constexpr uint32_t kW2Bytes  = static_cast<uint32_t>(kExpbTp2W2BlockBytes);

void fill_pattern(uint64_t file_offset, void* dst, uint32_t len) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 11u) ^ 0xCAFEBABE12345678ULL;
        std::memcpy(p + i, &v, 8u);
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        p[i] = static_cast<uint8_t>((off * 131ULL + 7ULL) & 0xFFu);
        ++off;
        ++i;
    }
}

bool verify_pattern(uint64_t file_offset, const void* buf, uint32_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t exp = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 11u) ^ 0xCAFEBABE12345678ULL;
        uint64_t got = 0ULL;
        std::memcpy(&got, p + i, 8u);
        if (got != exp) return false;
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        if (p[i] != static_cast<uint8_t>((off * 131ULL + 7ULL) & 0xFFu)) return false;
        ++off;
        ++i;
    }
    return true;
}

// Custom staged backend that separates W13 and W2 completions from a single
// submit_sqes() call so we can deterministically prove:
//   - Exactly ONE submit_sqes() call submitted all W13 + W2 SQEs together
//   - on_w13_ready() fires WHILE W2 CQEs have NOT yet completed!
//   - Out-of-order W2-before-W13 CQEs and W2 fault injection work identically
class StagedOverlapBackend final : public INvmeUringBackend {
public:
    enum class Mode {
        HoldW2UntilReleased,
        DeliverW2BeforeLastW13,
    };

    enum class W2Fault {
        None,
        Eio,
        ShortRead,
        ForeignGen,
    };

    explicit StagedOverlapBackend(Mode mode = Mode::HoldW2UntilReleased,
                                  W2Fault w2_fault = W2Fault::None)
        : mode_(mode), w2_fault_(w2_fault) {}

    bool init(
        const UringBackendConfig& cfg,
        const std::vector<RegisteredBufDesc>& bufs,
        int data_fd
    ) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (cfg.ring_entries == 0u || !validate_registered_buffers(bufs)) return false;
        cfg_ = cfg;
        bufs_ = bufs;
        registered_files_ = (data_fd >= 0);
        open_ = true;
        ready_cq_.clear();
        held_w2_cq_.clear();
        submitted_batches_.clear();
        return true;
    }

    void close_ring() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = false;
        ready_cq_.clear();
        held_w2_cq_.clear();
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
        if (!sqes || count > cfg_.ring_entries) {
            out_fault = NvmeFaultCode::BufRange;
            return false;
        }

        std::vector<UringReadSqe> batch(sqes, sqes + count);
        submitted_batches_.push_back(batch);

        // Identify the first non-pad gen as W13 gen, second distinct non-pad gen as W2 gen.
        uint32_t first_gen = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!sqes[i].is_pad && !user_data_is_pad(sqes[i].user_data)) {
                first_gen = user_data_gen(sqes[i].user_data);
                break;
            }
        }

        std::vector<UringCqe> w13_cqes;
        std::vector<UringCqe> w2_cqes;
        bool fault_injected = false;

        for (uint32_t i = 0u; i < count; ++i) {
            const auto& s = sqes[i];
            if (!is_o_direct_aligned(s.file_offset, s.dst, s.len) || s.len > kMaxSqeBytes) {
                out_fault = NvmeFaultCode::BadAlign;
                return false;
            }
            if (s.buf_index >= bufs_.size()) {
                out_fault = NvmeFaultCode::BufRange;
                return false;
            }

            UringCqe cqe{};
            cqe.user_data = s.user_data;
            if (s.is_pad) {
                std::memset(s.dst, 0, s.len);
                cqe.res = static_cast<int32_t>(s.len);
                w2_cqes.push_back(cqe);
                continue;
            }

            const uint32_t g = user_data_gen(s.user_data);
            if (g == first_gen) {
                fill_pattern(s.file_offset, s.dst, s.len);
                cqe.res = static_cast<int32_t>(s.len);
                w13_cqes.push_back(cqe);
            } else {
                if (!fault_injected && w2_fault_ != W2Fault::None) {
                    fault_injected = true;
                    if (w2_fault_ == W2Fault::Eio) {
                        cqe.res = -EIO;
                    } else if (w2_fault_ == W2Fault::ShortRead) {
                        fill_pattern(s.file_offset, s.dst, s.len);
                        cqe.res = static_cast<int32_t>(s.len - kPageBytes);
                    } else if (w2_fault_ == W2Fault::ForeignGen) {
                        fill_pattern(s.file_offset, s.dst, s.len);
                        cqe.user_data = encode_user_data(0x12345u, s.len);
                        cqe.res = static_cast<int32_t>(s.len);
                    }
                } else {
                    fill_pattern(s.file_offset, s.dst, s.len);
                    cqe.res = static_cast<int32_t>(s.len);
                }
                w2_cqes.push_back(cqe);
            }
        }

        if (mode_ == Mode::HoldW2UntilReleased) {
            ready_cq_.insert(ready_cq_.end(), w13_cqes.begin(), w13_cqes.end());
            held_w2_cq_.insert(held_w2_cq_.end(), w2_cqes.begin(), w2_cqes.end());
        } else {
            // Deliver all W13 except last, then ALL W2, then the final W13!
            if (!w13_cqes.empty()) {
                for (size_t i = 0u; i + 1u < w13_cqes.size(); ++i) {
                    ready_cq_.push_back(w13_cqes[i]);
                }
                ready_cq_.insert(ready_cq_.end(), w2_cqes.begin(), w2_cqes.end());
                ready_cq_.push_back(w13_cqes.back());
            } else {
                ready_cq_.insert(ready_cq_.end(), w2_cqes.begin(), w2_cqes.end());
            }
        }
        return true;
    }

    void release_held_w2() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        w2_released_.store(true, std::memory_order_release);
        ready_cq_.insert(ready_cq_.end(), held_w2_cq_.begin(), held_w2_cq_.end());
        held_w2_cq_.clear();
    }

    bool w2_released() const noexcept {
        return w2_released_.load(std::memory_order_acquire);
    }

    size_t held_w2_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return held_w2_cq_.size();
    }

    std::vector<std::vector<UringReadSqe>> submitted_batches() const {
        std::lock_guard<std::mutex> lk(mu_);
        return submitted_batches_;
    }

    bool poll_cqes(
        uint32_t max_count,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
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

    bool wait_cqes(
        uint32_t want_count,
        bool /*use_decode_spin*/,
        std::vector<UringCqe>& out_cqes,
        NvmeFaultCode& out_fault
    ) override {
        out_cqes.clear();
        out_fault = NvmeFaultCode::None;
        std::lock_guard<std::mutex> lk(mu_);
        if (!open_) {
            out_fault = NvmeFaultCode::RingClosed;
            return false;
        }
        if (ready_cq_.size() < want_count) {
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
    }

private:
    Mode                                   mode_;
    W2Fault                                w2_fault_;
    mutable std::mutex                     mu_;
    bool                                   open_             = false;
    bool                                   registered_files_ = false;
    UringBackendConfig                     cfg_{};
    std::vector<RegisteredBufDesc>         bufs_;
    std::vector<UringCqe>                  ready_cq_;
    std::vector<UringCqe>                  held_w2_cq_;
    std::vector<std::vector<UringReadSqe>> submitted_batches_;
    std::atomic<bool>                      w2_released_{false};
};

void test_suite_1_large_role_and_env_override() {
    std::printf("[Suite 1] StripePolicy::LargeRole default, kRingEntries=1024 & env override...\n");

    static_assert(kRingEntries == 1024u, "Default kRingEntries must be 1024");
    URING_CHECK(UringBackendConfig{}.ring_entries == 1024u);

    // Unset env -> default LargeRole
    ::unsetenv("DS41_TP2_NVME_STRIPE_POLICY");
    {
        Tp2NvmeEngineConfig cfg{};
        URING_CHECK(cfg.stripe_policy == StripePolicy::LargeRole);
    }

    // Env overrides: large | adaptive | mdts128k | invalid fallback
    ::setenv("DS41_TP2_NVME_STRIPE_POLICY", "mdts128k", 1);
    URING_CHECK(Tp2NvmeEngineConfig{}.stripe_policy == StripePolicy::Mdts128K);
    ::setenv("DS41_TP2_NVME_STRIPE_POLICY", "ADAPTIVE", 1);
    URING_CHECK(Tp2NvmeEngineConfig{}.stripe_policy == StripePolicy::Adaptive);
    ::setenv("DS41_TP2_NVME_STRIPE_POLICY", "large", 1);
    URING_CHECK(Tp2NvmeEngineConfig{}.stripe_policy == StripePolicy::LargeRole);
    ::setenv("DS41_TP2_NVME_STRIPE_POLICY", "bogus_value", 1);
    URING_CHECK(Tp2NvmeEngineConfig{}.stripe_policy == StripePolicy::LargeRole);
    ::unsetenv("DS41_TP2_NVME_STRIPE_POLICY");

    // plan_expert_read_sqes under LargeRole: 1 SQE per op (6 MiB W13, 3 MiB W2, 9 MiB prefill) & 0 pad SQEs!
    Tp2HostNumaSlab slab, pad;
    URING_CHECK(slab.alloc(static_cast<size_t>(3ULL * kExpertSlotBytes), true));
    URING_CHECK(pad.alloc(kPageBytes, true));

    std::vector<UringReadSqe> sqes;
    uint32_t real_cnt = 0u, pad_cnt = 0u;

    // 1x6 MiB W13
    ExpertReadOp w13_op{kTmaAlignBytes, slab.data(), static_cast<uint32_t>(kExpbTp2W13BlockBytes), 0u, 0u};
    URING_CHECK(plan_expert_read_sqes(&w13_op, 1u, 11u, StripePolicy::LargeRole, kMdtsBytes,
                                      /*pad_mod8_enabled=*/true, pad.data(), 1u, kRingEntries,
                                      sqes, &real_cnt, &pad_cnt));
    URING_CHECK(real_cnt == 1u && pad_cnt == 0u && sqes.size() == 1u);
    URING_CHECK(sqes[0].len == kExpbTp2W13BlockBytes);
    URING_CHECK(user_data_gen(sqes[0].user_data) == 11u);
    URING_CHECK(user_data_payload(sqes[0].user_data) == kExpbTp2W13BlockBytes);

    // 1x3 MiB W2
    ExpertReadOp w2_op{kTmaAlignBytes + kExpbTp2W13BlockBytes, slab.bytes_ptr() + kExpbTp2W13BlockBytes,
                       static_cast<uint32_t>(kExpbTp2W2BlockBytes), 0u, 0u};
    URING_CHECK(plan_expert_read_sqes(&w2_op, 1u, 12u, StripePolicy::LargeRole, kMdtsBytes,
                                      /*pad_mod8_enabled=*/true, pad.data(), 1u, kRingEntries,
                                      sqes, &real_cnt, &pad_cnt));
    URING_CHECK(real_cnt == 1u && pad_cnt == 0u && sqes.size() == 1u);
    URING_CHECK(sqes[0].len == kExpbTp2W2BlockBytes);

    // 3x9 MiB prefill (non-mod-8 count = 3 -> STILL 0 pad SQEs under LargeRole!)
    ExpertReadOp pf_ops[3]{};
    for (uint32_t i = 0u; i < 3u; ++i) {
        pf_ops[i].file_offset = kTmaAlignBytes + static_cast<uint64_t>(i) * kExpertSlotBytes;
        pf_ops[i].dst         = slab.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes;
        pf_ops[i].byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
        pf_ops[i].buf_index   = 0u;
    }
    URING_CHECK(plan_expert_read_sqes(pf_ops, 3u, 13u, StripePolicy::LargeRole, kMdtsBytes,
                                      /*pad_mod8_enabled=*/true, pad.data(), 1u, kRingEntries,
                                      sqes, &real_cnt, &pad_cnt));
    URING_CHECK(real_cnt == 3u && pad_cnt == 0u && sqes.size() == 3u);
    for (uint32_t i = 0u; i < 3u; ++i) {
        URING_CHECK(sqes[i].len == kExpertSlotBytes);
    }

    // Compact experts are 47 + 23 commands of 128 KiB. Pads fill up to a multiple of 8, and count what is in flight.
    const auto compact = ds41::tp::expert_blob_form(9048064ULL);
    URING_CHECK(compact.compact && nvme_commands(static_cast<uint32_t>(compact.w13_block_bytes), kMdtsBytes) == 47u &&
                nvme_commands(static_cast<uint32_t>(compact.w2_block_bytes), kMdtsBytes) == 23u);
    for (uint32_t n = 1u; n <= 3u; ++n) {
        for (uint32_t i = 0u; i < n; ++i) pf_ops[i].byte_len = static_cast<uint32_t>(compact.w13_block_bytes);
        URING_CHECK(plan_expert_read_sqes(pf_ops, n, 13u, StripePolicy::LargeRole, kMdtsBytes,
                                          true, pad.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
        URING_CHECK(real_cnt == n && pad_cnt == n && sqes.size() == 2u * n && (47u * n + pad_cnt) % 8u == 0u);
        for (uint32_t i = 0u; i < 2u * n; ++i) {
            URING_CHECK(sqes[i].is_pad == (i >= n));
            if (i >= n) URING_CHECK(sqes[i].len == kPageBytes && sqes[i].dst == pad.data() && sqes[i].user_data == kPadTag);
        }
        sqes.resize(n);
        URING_CHECK(append_irq_pads(sqes, kMdtsBytes, kRingEntries, pad.data(), 1u, /*ahead_commands=*/n) == 0u);
        URING_CHECK(append_irq_pads(sqes, kMdtsBytes, kRingEntries, pad.data(), 1u, n + 1u) == 7u && sqes.size() == n + 7u);
        sqes.resize(n);
        URING_CHECK(append_irq_pads(sqes, kMdtsBytes, 2u * n - 1u, pad.data(), 1u) == 0u && sqes.size() == n); // full ring
        URING_CHECK(append_irq_pads(sqes, kMdtsBytes, kRingEntries, nullptr, 1u) == 0u);
    }
    for (auto& op : pf_ops) op.byte_len = static_cast<uint32_t>(kExpertSlotBytes);

    // Backwards compatibility: Mdts128K (3 x 72 = 216 SQEs) & Adaptive (3 x 8 = 24 SQEs)
    URING_CHECK(plan_expert_read_sqes(pf_ops, 3u, 14u, StripePolicy::Mdts128K, kMdtsBytes,
                                      true, pad.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
    URING_CHECK(real_cnt == 216u && pad_cnt == 0u);
    URING_CHECK(plan_expert_read_sqes(pf_ops, 3u, 15u, StripePolicy::Adaptive, kMdtsBytes,
                                      true, pad.data(), 1u, kRingEntries, sqes, &real_cnt, &pad_cnt));
    URING_CHECK(real_cnt == 24u && pad_cnt == 0u);

    std::printf("  PASS Suite 1\n");
}

void test_suite_2_zero_bubble_single_enter_w13_w2() {
    std::printf("[Suite 2] Zero-bubble single-io_uring_enter W13+W2 overlap, LBA sort & W2 fault...\n");

    // 2a. Out-of-order 5-expert decode batch -> LBA-sorted, 1 single submit_sqes (10 SQEs),
    //     on_w13_ready() fires strictly BEFORE W2 CQEs complete!
    {
        constexpr uint32_t kNumExp = 5u;
        const uint32_t scrambled_slots[kNumExp] = {9u, 2u, 7u, 0u, 5u};
        const uint32_t sorted_slots[kNumExp]    = {0u, 2u, 5u, 7u, 9u};

        Tp2HostNumaSlab staging, pad;
        URING_CHECK(staging.alloc(static_cast<size_t>(kNumExp) * kExpertSlotBytes, true));
        URING_CHECK(pad.alloc(kPageBytes, true));

        auto backend = std::make_unique<StagedOverlapBackend>(
            StagedOverlapBackend::Mode::HoldW2UntilReleased, StagedOverlapBackend::W2Fault::None);
        StagedOverlapBackend* b_raw = backend.get();

        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeEngineConfig ecfg{};
        URING_CHECK(ecfg.stripe_policy == StripePolicy::LargeRole);
        Tp2NvmeUringEngine eng;
        URING_CHECK(eng.init(ecfg, std::move(backend), bufs, 1u, pad.data(), -1, -1, &arb));
        URING_CHECK(eng.arbiter() == &arb);

        std::vector<ExpertReadOp> ops(kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            ops[i].file_offset = kTmaAlignBytes + static_cast<uint64_t>(scrambled_slots[i]) * kExpertSlotBytes;
            ops[i].dst         = staging.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes;
            ops[i].byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
            ops[i].buf_index   = 0u;
            ops[i].slot_tag    = i;
        }

        bool cb_fired = false;
        const bool ok = eng.read_experts_role_major_sync(ops.data(), kNumExp, [&]() {
            cb_fired = true;
            // Prove W2 CQEs are STILL held/in-flight at the exact instant on_w13_ready() fires!
            URING_CHECK(!b_raw->w2_released());
            URING_CHECK(b_raw->held_w2_count() == kNumExp);
            // Prove W13 arbiter budget was released while W2 budget remains charged (blocks P2/P3, allows P1)!
            URING_CHECK(arb.total_inflight_bytes() == static_cast<uint64_t>(kNumExp) * kExpbTp2W2BlockBytes);
            URING_CHECK(!arb.p2_permitted());
            URING_CHECK(!arb.kv_l2_writes_allowed());
            URING_CHECK(arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, kPageBytes));
            arb.release_bytes(NvmePriority::P1_W2_L1Engram, kPageBytes);
            // Prove ALL 5 W13 (6 MiB) buffers are 100% 0-ULP exact right now!
            for (uint32_t i = 0u; i < kNumExp; ++i) {
                URING_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst,
                                           static_cast<uint32_t>(kExpbTp2W13BlockBytes)));
            }
            // Now let the mock NVMe complete the in-flight W2 CQEs!
            b_raw->release_held_w2();
        }, kW13Bytes, kW2Bytes);

        URING_CHECK(ok);
        URING_CHECK(cb_fired);
        URING_CHECK(b_raw->w2_released());
        URING_CHECK(!eng.is_faulted());
        URING_CHECK(arb.total_inflight_bytes() == 0ULL);
        URING_CHECK(arb.peak_inflight_bytes() == static_cast<uint64_t>(kNumExp) * kExpertSlotBytes);

        // Verify EXACTLY ONE io_uring_enter submission containing 5 LBA-sorted W13 + 5 LBA-sorted W2 SQEs!
        const auto batches = b_raw->submitted_batches();
        URING_CHECK(batches.size() == 1u);
        URING_CHECK(batches[0].size() == 2u * kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            const uint64_t exp_w13_off = kTmaAlignBytes + static_cast<uint64_t>(sorted_slots[i]) * kExpertSlotBytes;
            const uint64_t exp_w2_off  = exp_w13_off + kExpbTp2W13BlockBytes;
            URING_CHECK(batches[0][i].file_offset == exp_w13_off);
            URING_CHECK(batches[0][i].len == kExpbTp2W13BlockBytes);
            URING_CHECK(batches[0][kNumExp + i].file_offset == exp_w2_off);
            URING_CHECK(batches[0][kNumExp + i].len == kExpbTp2W2BlockBytes);
        }
        URING_CHECK(user_data_gen(batches[0][0].user_data) != user_data_gen(batches[0][kNumExp].user_data));

        const Tp2NvmeEngineStats st = eng.stats();
        URING_CHECK(st.combined_role_major_batches == 1ULL);
        URING_CHECK(st.role_major_batches == 1ULL);
        URING_CHECK(st.w13_phases_done == 1ULL && st.w2_phases_done == 1ULL);
        URING_CHECK(st.sqes_submitted == 2ULL * kNumExp);
        URING_CHECK(st.pad_sqes_submitted == 0ULL);
        URING_CHECK(st.bytes_read == static_cast<uint64_t>(kNumExp) * kExpertSlotBytes);

        // Verify ALL 5 full 9 MiB expert slots are 100% 0-ULP byte-exact!
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            URING_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst, static_cast<uint32_t>(kExpertSlotBytes)));
        }
        eng.shutdown();
    }

    // 2b. Out-of-order CQE completion: W2 CQEs arrive BEFORE the final W13 CQE!
    {
        constexpr uint32_t kNumExp = 3u;
        Tp2HostNumaSlab staging, pad;
        URING_CHECK(staging.alloc(static_cast<size_t>(kNumExp) * kExpertSlotBytes, true));
        URING_CHECK(pad.alloc(kPageBytes, true));

        auto backend = std::make_unique<StagedOverlapBackend>(
            StagedOverlapBackend::Mode::DeliverW2BeforeLastW13, StagedOverlapBackend::W2Fault::None);
        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeUringEngine eng;
        URING_CHECK(eng.init(Tp2NvmeEngineConfig{}, std::move(backend), bufs, 1u, pad.data(), -1, -1, &arb));

        std::vector<ExpertReadOp> ops(kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            ops[i] = {kTmaAlignBytes + static_cast<uint64_t>(i) * kExpertSlotBytes,
                      staging.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes,
                      static_cast<uint32_t>(kExpertSlotBytes), 0u, i};
        }
        bool cb_fired = false;
        URING_CHECK(eng.read_experts_role_major_sync(ops.data(), kNumExp, [&]() {
            cb_fired = true;
            for (uint32_t i = 0u; i < kNumExp; ++i) {
                URING_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst,
                                           static_cast<uint32_t>(kExpbTp2W13BlockBytes)));
            }
        }, kW13Bytes, kW2Bytes));
        URING_CHECK(cb_fired);
        URING_CHECK(arb.total_inflight_bytes() == 0ULL);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            URING_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst, static_cast<uint32_t>(kExpertSlotBytes)));
        }
        eng.shutdown();
    }

    // 2c. Fault injection on W2 in combined single-enter pipeline (EIO, ShortRead, ForeignGen) ->
    //     MUST fail closed even after on_w13_ready() fired, with zero arbiter leak!
    struct FaultCase {
        StagedOverlapBackend::W2Fault inject;
        NvmeFaultCode expected;
    };
    const FaultCase cases[3] = {
        {StagedOverlapBackend::W2Fault::Eio,        NvmeFaultCode::IoError},
        {StagedOverlapBackend::W2Fault::ShortRead,  NvmeFaultCode::ShortRead},
        {StagedOverlapBackend::W2Fault::ForeignGen, NvmeFaultCode::ForeignCqe},
    };
    for (const auto& fc : cases) {
        constexpr uint32_t kNumExp = 2u;
        Tp2HostNumaSlab staging, pad;
        URING_CHECK(staging.alloc(static_cast<size_t>(kNumExp) * kExpertSlotBytes, true));
        URING_CHECK(pad.alloc(kPageBytes, true));

        auto backend = std::make_unique<StagedOverlapBackend>(
            StagedOverlapBackend::Mode::HoldW2UntilReleased, fc.inject);
        StagedOverlapBackend* b_raw = backend.get();
        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeUringEngine eng;
        URING_CHECK(eng.init(Tp2NvmeEngineConfig{}, std::move(backend), bufs, 1u, pad.data(), -1, -1, &arb));

        std::vector<ExpertReadOp> ops(kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            ops[i] = {kTmaAlignBytes + static_cast<uint64_t>(i) * kExpertSlotBytes,
                      staging.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes,
                      static_cast<uint32_t>(kExpertSlotBytes), 0u, i};
        }
        bool cb_fired = false;
        const bool ok = eng.read_experts_role_major_sync(ops.data(), kNumExp, [&]() {
            cb_fired = true;
            b_raw->release_held_w2();
        }, kW13Bytes, kW2Bytes);
        URING_CHECK(!ok);
        URING_CHECK(cb_fired);
        URING_CHECK(eng.is_faulted());
        URING_CHECK(eng.last_fault_code() == fc.expected);
        URING_CHECK(arb.total_inflight_bytes() == 0ULL);
        URING_CHECK(!arb.is_expert_demand_active());
        eng.shutdown();
    }

    // 2d. Large batch (> 96 MiB blk-mq cap: 12 experts = 108 MiB) under LargeRole falls back
    //     cleanly to 2-phase waves while keeping peak_inflight_bytes <= 96 MiB!
    {
        constexpr uint32_t kNumExp = 12u; // 12 x 9 MiB = 108 MiB > 96 MiB
        Tp2HostNumaSlab staging, pad;
        URING_CHECK(staging.alloc(static_cast<size_t>(kNumExp) * kExpertSlotBytes, true));
        URING_CHECK(pad.alloc(kPageBytes, true));

        auto sim = std::make_unique<SimUringBackend>(
            [](uint64_t off, void* dst, uint32_t len) -> bool {
                fill_pattern(off, dst, len);
                return true;
            });
        SimUringBackend* sim_raw = sim.get();
        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeUringEngine eng;
        URING_CHECK(eng.init(Tp2NvmeEngineConfig{}, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

        std::vector<ExpertReadOp> ops(kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            ops[i] = {kTmaAlignBytes + static_cast<uint64_t>(kNumExp - 1u - i) * kExpertSlotBytes,
                      staging.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes,
                      static_cast<uint32_t>(kExpertSlotBytes), 0u, i};
        }
        bool cb_fired = false;
        URING_CHECK(eng.read_experts_role_major_sync(ops.data(), kNumExp, [&]() { cb_fired = true; }, kW13Bytes, kW2Bytes));
        URING_CHECK(cb_fired);
        URING_CHECK(eng.stats().combined_role_major_batches == 0ULL);
        URING_CHECK(eng.stats().role_major_batches == 1ULL);
        URING_CHECK(sim_raw->total_sqes_submitted() == 2ULL * kNumExp); // 12 W13 + 12 W2 (LargeRole!)
        URING_CHECK(sim_raw->total_pad_sqes() == 0ULL);
        URING_CHECK(arb.total_inflight_bytes() == 0ULL);
        URING_CHECK(arb.peak_inflight_bytes() <= kBlkMqMaxInflightBytes);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            URING_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst, static_cast<uint32_t>(kExpertSlotBytes)));
        }
        eng.shutdown();
    }

    std::printf("  PASS Suite 2\n");
}

void test_suite_3_arbiter_would_block_vs_fatal() {
    std::printf("[Suite 3] NvmeArbiter non-fatal WouldBlock vs Fatal poison-hazard prevention...\n");

    Tp2HostNumaSlab slab, pad;
    URING_CHECK(slab.alloc(static_cast<size_t>(kExpertSlotBytes), true));
    URING_CHECK(pad.alloc(kPageBytes, true));

    auto sim = std::make_unique<SimUringBackend>(
        [](uint64_t off, void* dst, uint32_t len) -> bool {
            fill_pattern(off, dst, len);
            return true;
        });
    SimUringBackend* sim_raw = sim.get();
    NvmeArbiter arb;
    std::vector<RegisteredBufDesc> bufs = {
        {slab.data(), slab.alloc_bytes()},
        {pad.data(), pad.alloc_bytes()},
    };
    Tp2NvmeEngineConfig ecfg{};
    ecfg.arbiter_timeout_ms = 20u;
    Tp2NvmeUringEngine eng;
    URING_CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

    ExpertReadOp op{kTmaAlignBytes, slab.data(), static_cast<uint32_t>(kExpertSlotBytes), 0u, 0u};

    // Hold P0_W13 + Demand -> ALL background P2 / P3 / Lookahead calls MUST return WouldBlock
    // and MUST NEVER latch ring_faulted_!
    {
        NvmeArbiter::P0W13Guard p0(&arb);
        NvmeArbiter::DemandGuard dem(&arb);

        URING_CHECK(arb.try_acquire_bytes_status(NvmePriority::P2_L14Engram_Lookahead, kPageBytes) ==
                    ArbiterAcquireStatus::WouldBlock);
        URING_CHECK(arb.try_acquire_bytes_status(NvmePriority::P3_KvL2, kPageBytes) ==
                    ArbiterAcquireStatus::WouldBlock);

        // Background sync Lookahead -> WouldBlock, ring stays 100% healthy!
        URING_CHECK(!eng.read_experts_sync(&op, 1u, IoPriority::Lookahead));
        URING_CHECK(eng.last_arbiter_status() == ArbiterAcquireStatus::WouldBlock);
        URING_CHECK(!eng.is_faulted());
        URING_CHECK(eng.is_ready());

        // Background P2 sync -> WouldBlock, ring stays 100% healthy!
        URING_CHECK(!eng.read_experts_prio_sync(&op, 1u, NvmePriority::P2_L14Engram_Lookahead));
        URING_CHECK(eng.last_arbiter_status() == ArbiterAcquireStatus::WouldBlock);
        URING_CHECK(!eng.is_faulted());

        // Background P3 sync -> WouldBlock, ring stays 100% healthy!
        URING_CHECK(!eng.read_experts_prio_sync(&op, 1u, NvmePriority::P3_KvL2));
        URING_CHECK(eng.last_arbiter_status() == ArbiterAcquireStatus::WouldBlock);
        URING_CHECK(!eng.is_faulted());

        // Background async Lookahead -> WouldBlock, ring stays 100% healthy!
        URING_CHECK(!eng.submit_experts_async(&op, 1u, IoPriority::Lookahead));
        URING_CHECK(eng.last_arbiter_status() == ArbiterAcquireStatus::WouldBlock);
        URING_CHECK(!eng.is_faulted());

        URING_CHECK(sim_raw->total_sqes_submitted() == 0ULL);
        URING_CHECK(eng.stats().arbiter_would_block == 4ULL);
    }

    // Immediately after P0/Demand releases, the SAME engine serves critical role-major reads cleanly!
    bool w13_ok = false;
    URING_CHECK(eng.read_experts_role_major_sync(&op, 1u, [&]() { w13_ok = true; }, kW13Bytes, kW2Bytes));
    URING_CHECK(w13_ok);
    URING_CHECK(!eng.is_faulted());
    URING_CHECK(verify_pattern(op.file_offset, op.dst, op.byte_len));

    // Critical-path DemandMiss exhaustion MUST still fail closed with Fatal + Timeout!
    URING_CHECK(arb.try_acquire(IoPriority::DemandMiss, 112u));
    URING_CHECK(!eng.read_experts_sync(&op, 1u, IoPriority::DemandMiss));
    URING_CHECK(eng.last_arbiter_status() == ArbiterAcquireStatus::Fatal);
    URING_CHECK(eng.is_faulted());
    URING_CHECK(eng.last_fault_code() == NvmeFaultCode::Timeout);
    arb.release(IoPriority::DemandMiss, 112u);
    URING_CHECK(arb.total_inflight_bytes() == 0ULL);
    eng.shutdown();

    std::printf("  PASS Suite 3\n");
}

void test_suite_4_lba_sqe_coalescing() {
    std::printf("[Suite 4] LBA-coalesced contiguous READ_FIXED SQEs & kMaxSqeBytes cap...\n");

    Tp2HostNumaSlab slab;
    Tp2HostNumaSlab pad;
    constexpr uint32_t kSlotBytes = 9u * 1024u * 1024u;
    URING_CHECK(slab.alloc(static_cast<size_t>(kSlotBytes) * 8u, false, true));
    URING_CHECK(pad.alloc(kPageBytes, true, true));

    // Pure helper edge cases:
    {
        std::vector<ExpertReadOp> ops(5);
        for (uint32_t i = 0u; i < 3u; ++i) {
            ops[i].file_offset = kTmaAlignBytes + static_cast<uint64_t>(i) * kSlotBytes;
            ops[i].dst         = slab.bytes_ptr() + static_cast<size_t>(i) * kSlotBytes;
            ops[i].byte_len    = kSlotBytes;
            ops[i].buf_index   = 0u;
        }
        // Gap in file_offset -> must split!
        ops[3].file_offset = kTmaAlignBytes + 4ULL * kSlotBytes;
        ops[3].dst         = slab.bytes_ptr() + static_cast<size_t>(3u) * kSlotBytes;
        ops[3].byte_len    = kSlotBytes;
        ops[3].buf_index   = 0u;
        // Different buf_index -> must split even if adjacent!
        ops[4].file_offset = kTmaAlignBytes + 5ULL * kSlotBytes;
        ops[4].dst         = slab.bytes_ptr() + static_cast<size_t>(4u) * kSlotBytes;
        ops[4].byte_len    = kSlotBytes;
        ops[4].buf_index   = 1u;

        std::vector<ExpertReadOp> merged;
        URING_CHECK(coalesce_contiguous_read_ops(ops.data(), 5u, merged));
        URING_CHECK(merged.size() == 3u);
        URING_CHECK(merged[0].byte_len == 3u * kSlotBytes);
        URING_CHECK(merged[1].byte_len == kSlotBytes);
        URING_CHECK(merged[2].byte_len == kSlotBytes && merged[2].buf_index == 1u);

        // Enforce the 96 MiB coalesced SQE cap!
        std::vector<ExpertReadOp> big(3);
        constexpr uint32_t kHalfCap = 52u * 1024u * 1024u; // 52 MiB (2x = 104 MiB > 96 MiB cap)
        big[0] = {kTmaAlignBytes, slab.bytes_ptr(), kHalfCap, 0u, 0u};
        big[1] = {kTmaAlignBytes + kHalfCap, slab.bytes_ptr() + kHalfCap, kHalfCap, 0u, 1u};
        big[2] = {kTmaAlignBytes + 2ULL * kHalfCap, slab.bytes_ptr() + 2ULL * kHalfCap, kPageBytes, 0u, 2u};
        URING_CHECK(coalesce_contiguous_read_ops(big.data(), 3u, merged));
        URING_CHECK(merged.size() == 2u);
        URING_CHECK(merged[0].byte_len == kHalfCap);
        URING_CHECK(merged[1].byte_len == kHalfCap + kPageBytes);

        // A full prefill bank of neighbours on disk, at both expert sizes. Only addresses count here, nothing is read.
        for (const int world : {1, 2}) {
            const uint32_t slot   = static_cast<uint32_t>(ds41::tp::NvmeOffloadSpec::for_world(world).slot_bytes);
            const uint32_t per_sqe = static_cast<uint32_t>((96ULL << 20) / slot);
            URING_CHECK(per_sqe == (world == 1 ? 5u : 10u));
            std::vector<ExpertReadOp> bank(24);
            for (uint32_t i = 0u; i < 24u; ++i) {
                bank[i] = {kTmaAlignBytes + static_cast<uint64_t>(i) * slot,
                           reinterpret_cast<void*>(kTmaAlignBytes + static_cast<uintptr_t>(i) * slot), slot, 0u, i};
            }
            // From slot 8 on the bank lies in the staging slab (borrowed slots).
            for (uint32_t i = 8u; i < 24u; ++i) bank[i].buf_index = 1u;
            URING_CHECK(coalesce_contiguous_read_ops(bank.data(), 24u, merged));
            URING_CHECK(merged.size() == 8u / per_sqe + (8u % per_sqe != 0u) + 16u / per_sqe + (16u % per_sqe != 0u));
            uint64_t next = kTmaAlignBytes;
            for (const auto& op : merged) {
                URING_CHECK(op.file_offset == next && reinterpret_cast<uintptr_t>(op.dst) == next);
                URING_CHECK(op.byte_len % slot == 0u && op.byte_len <= (96u << 20));
                URING_CHECK(op.buf_index == (next < kTmaAlignBytes + 8ULL * slot ? 0u : 1u));
                next += op.byte_len;
            }
            URING_CHECK(next == kTmaAlignBytes + 24ULL * slot);
        }
    }

    // End-to-end submit_experts_async: 6 contiguous 9 MiB ops -> 1 single 54 MiB SQE!
    auto sim = std::make_unique<SimUringBackend>(
        [](uint64_t off, void* dst, uint32_t len) -> bool {
            fill_pattern(off, dst, len);
            return true;
        });
    SimUringBackend* sim_raw = sim.get();

    Tp2NvmeEngineConfig cfg{};
    cfg.stripe_policy = StripePolicy::LargeRole;
    cfg.enable_apst_keepalive = false;
    std::vector<RegisteredBufDesc> bufs = {
        {slab.data(), slab.requested_bytes()},
        {pad.data(),  pad.requested_bytes()},
    };
    Tp2NvmeUringEngine eng;
    URING_CHECK(eng.init(cfg, std::move(sim), bufs, 1u, pad.data(), /*data_fd=*/10));

    std::vector<ExpertReadOp> run(6);
    for (uint32_t i = 0u; i < 6u; ++i) {
        run[i] = {
            kTmaAlignBytes + static_cast<uint64_t>(i) * kSlotBytes,
            slab.bytes_ptr() + static_cast<size_t>(i) * kSlotBytes,
            kSlotBytes, 0u, i
        };
    }
    URING_CHECK(eng.submit_experts_async(run.data(), 6u, IoPriority::PrefillSweep));
    bool completed = false;
    URING_CHECK(eng.poll_or_wait_async(/*blocking=*/true, &completed));
    URING_CHECK(completed && !eng.is_faulted());
    URING_CHECK(sim_raw->total_sqes_submitted() == 1ULL);
    URING_CHECK(eng.stats().experts_read == 6ULL);
    URING_CHECK(eng.stats().bytes_read == 6ULL * kSlotBytes);
    for (uint32_t i = 0u; i < 6u; ++i) {
        URING_CHECK(verify_pattern(run[i].file_offset, run[i].dst, kSlotBytes));
    }
    eng.shutdown();

    std::printf("  PASS Suite 4\n");
}

// A drive that finishes its reads one at a time, only when the engine looks for a completion. The bytes are written at
// that moment, so whatever the engine reports too early is wrong in the buffer.
class SlowDrive final : public INvmeUringBackend {
public:
    enum class Order { Fifo, Lifo, Random };
    enum class Fault { None, Eio, Cancelled, Short, Foreign };

    Order    order    = Order::Fifo;
    Fault    fault    = Fault::None;
    uint32_t fault_at = 0u; // number of the read, in the order of submission
    uint64_t hold_off = UINT64_MAX; // the read of this file offset lands after all others

    uint32_t reads = 0u, pads = 0u, submits = 0u, landed = 0u, cancels = 0u;
    uint64_t inflight_bytes = 0ULL, peak_bytes = 0ULL;
    uint32_t peak_reads = 0u;
    uint64_t low_bytes = UINT64_MAX; // least bytes in flight that a submission after the first one has met
    std::function<void()> before_landing;
    bool polls_land = false; // a poll finds a completion as well, not only a wait

    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>& bufs, int) override {
        entries_ = cfg.ring_entries;
        return open_ = validate_registered_buffers(bufs);
    }
    void close_ring() noexcept override { open_ = false; queue_.clear(); }
    bool is_open() const noexcept override { return open_; }
    bool has_registered_files() const noexcept override { return true; }
    uint32_t ring_entries() const noexcept override { return entries_; }
    void cancel_all_inflight() noexcept override { ++cancels; queue_.clear(); }

    bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& out_fault) override {
        out_fault = NvmeFaultCode::None;
        URING_CHECK(count > 0u && count <= entries_);
        if (submits++ > 0u) low_bytes = std::min(low_bytes, inflight_bytes);
        for (uint32_t i = 0u; i < count; ++i) {
            queue_.push_back({sqes[i], reads});
            if (sqes[i].is_pad) { ++pads; continue; }
            ++reads;
            inflight_bytes += sqes[i].len;
        }
        peak_bytes = std::max(peak_bytes, inflight_bytes);
        peak_reads = std::max(peak_reads, static_cast<uint32_t>(queue_.size()));
        return true;
    }
    bool wait_cqes(uint32_t want, bool, std::vector<UringCqe>& out, NvmeFaultCode& out_fault) override {
        out.clear();
        out_fault = NvmeFaultCode::None;
        if (queue_.size() < want) { // a real ring would sleep until the timeout
            out_fault = NvmeFaultCode::Timeout;
            return false;
        }
        while (out.size() < want) land(out);
        return true;
    }
    bool poll_cqes(uint32_t max_count, std::vector<UringCqe>& out, NvmeFaultCode& out_fault) override {
        out.clear();
        out_fault = NvmeFaultCode::None;
        if (polls_land && max_count > 0u && !queue_.empty()) land(out);
        return true;
    }

private:
    struct Entry { UringReadSqe sqe; uint32_t number; };

    void land(std::vector<UringCqe>& out) {
        if (before_landing) before_landing();
        size_t at = order == Order::Fifo ? 0u : order == Order::Lifo ? queue_.size() - 1u : (rng_ = rng_ * 48271u % 2147483647u) % queue_.size();
        if (queue_[at].sqe.file_offset == hold_off && queue_.size() > 1u) at = (at + 1u) % queue_.size();
        const Entry e = queue_[at];
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(at));
        UringCqe cqe{e.sqe.user_data, static_cast<int32_t>(e.sqe.len)};
        if (!e.sqe.is_pad) {
            inflight_bytes -= e.sqe.len;
            ++landed;
            const bool bad = fault != Fault::None && e.number == fault_at;
            if (bad && fault == Fault::Eio) cqe.res = -EIO;
            if (bad && fault == Fault::Cancelled) cqe.res = -ECANCELED;
            if (bad && fault == Fault::Short) cqe.res -= static_cast<int32_t>(kPageBytes);
            if (bad && fault == Fault::Foreign) cqe.user_data = encode_user_data(0x12345u, e.sqe.len);
            if (cqe.res > 0) fill_pattern(e.sqe.file_offset, e.sqe.dst, static_cast<uint32_t>(cqe.res));
        }
        out.push_back(cqe);
    }

    bool               open_    = false;
    uint32_t           entries_ = 0u;
    uint32_t           rng_     = 12345u;
    std::vector<Entry> queue_;
};

void test_suite_5_read_window() {
    std::printf("[Suite 5] DS41_OFFLOAD_READ_WINDOW: large demand reads in a sliding window...\n");
    using Order = SlowDrive::Order;
    using Fault = SlowDrive::Fault;

    ::unsetenv("DS41_OFFLOAD_READ_WINDOW");
    URING_CHECK(!Tp2NvmeEngineConfig{}.read_window);
    ::setenv("DS41_OFFLOAD_READ_WINDOW", "1", 1);
    URING_CHECK(Tp2NvmeEngineConfig{}.read_window);
    ::setenv("DS41_OFFLOAD_READ_WINDOW", "10", 1);
    URING_CHECK(!Tp2NvmeEngineConfig{}.read_window);
    ::unsetenv("DS41_OFFLOAD_READ_WINDOW");

    constexpr uint64_t kW1Slot = 18100224ULL, kW2Slot = 9048064ULL; // compact experts of one and two nodes
    constexpr uint32_t kMax    = 18u;
    Tp2HostNumaSlab staging, pad, ahead;
    URING_CHECK(staging.alloc(kMax * kW1Slot, true) && pad.alloc(kPageBytes, true) && ahead.alloc(4u * kW1Slot, true));
    const std::vector<RegisteredBufDesc> bufs = {
        {staging.data(), staging.alloc_bytes()}, {pad.data(), pad.alloc_bytes()}, {ahead.data(), ahead.alloc_bytes()}};

    struct Run {
        NvmeArbiter                   arb;
        Tp2NvmeUringEngine            eng;
        SlowDrive*                    drive = nullptr;
        std::vector<ExpertReadOp>     ops;
        ds41::tp::ExpertBlobForm      form{};
        int                           w13_calls = 0;
        bool read(const std::function<void(Tp2NvmeUringEngine::TailLane&)>& tail = {}) {
            return eng.read_experts_role_major_sync(ops.data(), static_cast<uint32_t>(ops.size()), [&]() {
                ++w13_calls;
                URING_CHECK(!eng.is_faulted());
                for (const ExpertReadOp& op : ops) {
                    URING_CHECK(verify_pattern(op.file_offset, op.dst, static_cast<uint32_t>(form.w13_block_bytes)));
                }
            }, static_cast<uint32_t>(form.w13_block_bytes), static_cast<uint32_t>(form.w2_block_bytes), tail);
        }
        void check_all_read() {
            URING_CHECK(!eng.is_faulted() && w13_calls == 1);
            for (const ExpertReadOp& op : ops) URING_CHECK(verify_pattern(op.file_offset, op.dst, op.byte_len));
        }
    };
    // `n` experts, scattered in the file; their slots start in the middle of the staging ring and wrap around its end.
    const auto start = [&](Run& r, uint32_t n, uint64_t slot, bool window = true, Tp2NvmeEngineConfig cfg = Tp2NvmeEngineConfig{}) {
        std::memset(staging.data(), 0xEE, staging.alloc_bytes());
        std::memset(ahead.data(), 0xEE, ahead.alloc_bytes());
        auto drive = std::make_unique<SlowDrive>();
        r.drive = drive.get();
        r.form  = ds41::tp::expert_blob_form(slot);
        cfg.read_window = window;
        URING_CHECK(r.form.valid() && r.eng.init(cfg, std::move(drive), bufs, 1u, pad.data(), -1, -1, &r.arb));
        r.ops.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            r.ops[i] = {kTmaAlignBytes + ((i * 7u + 3u) % 19u) * slot, staging.bytes_ptr() + ((kMax / 2u + 3u + i) % kMax) * slot,
                        static_cast<uint32_t>(slot), 0u, i};
        }
    };

    // 5a. Every size around the ceiling, in any order of landing: right bytes, W13 reported once and not too early, never
    //     more than 96 MiB in flight, and until the last read is out the drive never has much less: what landed is replaced at once.
    for (const uint64_t slot : {kW1Slot, kW2Slot}) {
        const uint32_t fits = static_cast<uint32_t>(kBlkMqMaxInflightBytes / slot);
        for (const Order order : {Order::Fifo, Order::Lifo, Order::Random}) {
            for (const uint32_t n : {1u, fits, fits + 1u, fits + 2u, kMax}) {
                Run r;
                start(r, n, slot);
                r.drive->order = order;
                r.drive->before_landing = [&]() { URING_CHECK(r.arb.total_inflight_bytes() >= r.drive->inflight_bytes); };
                URING_CHECK(r.read());
                r.check_all_read();
                URING_CHECK(r.drive->reads == 2u * n && r.drive->peak_bytes <= kBlkMqMaxInflightBytes);
                URING_CHECK(r.arb.peak_inflight_bytes() <= kBlkMqMaxInflightBytes && r.arb.total_inflight_bytes() == 0ULL);
                URING_CHECK(!r.arb.is_expert_demand_active());
                const auto st = r.eng.stats();
                URING_CHECK(st.combined_role_major_batches == 1u && st.windowed_role_major_batches == (n > fits ? 1u : 0u));
                URING_CHECK(st.bytes_read == n * slot && st.sqes_submitted == 2u * n + st.pad_sqes_submitted);
                URING_CHECK(st.pad_sqes_submitted == r.drive->pads);
                if (n <= fits) {
                    URING_CHECK(r.drive->submits == 1u);
                } else {
                    URING_CHECK(r.drive->submits > 1u && r.drive->low_bytes + 2u * r.form.w13_block_bytes > kBlkMqMaxInflightBytes);
                }
            }
        }
    }

    // 5b. A read that fits is sent as before: the same requests in the same single submission. A larger one without the
    //     window still goes in two phases.
    for (const bool window : {false, true}) {
        Run r;
        start(r, 5u, kW1Slot, window);
        URING_CHECK(r.read());
        r.check_all_read();
        URING_CHECK(r.drive->submits == 1u && r.eng.stats().windowed_role_major_batches == 0u);
    }
    {
        Run r;
        start(r, 6u, kW1Slot, false);
        URING_CHECK(r.read());
        r.check_all_read();
        URING_CHECK(r.eng.stats().combined_role_major_batches == 0u && r.drive->low_bytes == 0ULL); // it ran empty
    }

    // 5c. A bad read at any place, also among those that went out late: the read fails with the right code, the ring is
    //     closed after a cancel, nothing more is sent, and the arbiter gets everything back.
    for (const Fault fault : {Fault::Eio, Fault::Cancelled, Fault::Short, Fault::Foreign}) {
        for (const Order order : {Order::Fifo, Order::Random}) {
            for (uint32_t at = 0u; at < 16u; at += order == Order::Fifo ? 1u : 5u) {
                Run r;
                start(r, 8u, kW1Slot);
                r.drive->order    = order;
                r.drive->fault    = fault;
                r.drive->fault_at = at;
                uint32_t sent_before = 0u;
                r.drive->before_landing = [&]() { sent_before = r.drive->reads; };
                URING_CHECK(!r.read());
                URING_CHECK(r.eng.is_faulted() && r.drive->cancels >= 1u && r.drive->reads == sent_before);
                URING_CHECK(r.eng.last_fault_code() == (fault == Fault::Short     ? NvmeFaultCode::ShortRead
                                                        : fault == Fault::Foreign ? NvmeFaultCode::ForeignCqe
                                                                                  : NvmeFaultCode::IoError));
                URING_CHECK(r.w13_calls == (order == Order::Fifo ? (at >= 8u ? 1 : 0) : r.w13_calls));
                URING_CHECK(r.arb.total_inflight_bytes() == 0ULL && !r.arb.is_expert_demand_active());
                URING_CHECK(!r.read()); // and it stays closed
            }
        }
    }

    // 5d. Read-ahead chunks in flight: the demand read goes out at once, in front of their completion. Those that this read
    //     uses hold back W13 or the end; the others do not hold back anything, also when they fail.
    for (int kind = 0; kind < 5; ++kind) { // 0 not used, 1 used for W13, 2 used for W2, 3 not used and fails, 4 used and fails
        Run r;
        start(r, 7u, kW1Slot);
        ExpertReadOp& used  = r.ops[2];
        const uint32_t w13  = static_cast<uint32_t>(r.form.w13_block_bytes);
        const bool     uses = kind == 1 || kind == 2 || kind == 4;
        const uint32_t skip = kind == 2 ? w13 : 0u; // bytes of the expert that are there before the chunks
        used.dst       = ahead.data();
        used.buf_index = 2u;
        if (skip > 0u) fill_pattern(used.file_offset, used.dst, skip);
        const uint64_t file = uses ? used.file_offset + skip : kTmaAlignBytes + 30u * kW1Slot;
        uint8_t* const to   = ahead.bytes_ptr() + (uses ? skip : 2u * kW1Slot);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint64_t d = uint64_t{c} * kReadAheadChunkBytes;
            URING_CHECK(r.eng.try_read_ahead({file + d, to + d, kReadAheadChunkBytes, 2u, 7u}));
        }
        if (uses) used.ready_bytes = skip + 4u * kReadAheadChunkBytes;
        if (kind >= 3) {
            r.drive->fault    = Fault::Eio;
            r.drive->fault_at = 1u;
        }
        r.drive->hold_off = file; // the first chunk is the last one to land
        bool first = true;
        r.drive->before_landing = [&]() {
            if (first) URING_CHECK(r.drive->landed == 0u && r.drive->reads > 4u + 7u); // all W13 is out and no chunk has landed
            first = false;
        };
        const bool ok = r.read();
        URING_CHECK(ok == (kind != 4));
        if (ok) {
            r.check_all_read();
            URING_CHECK(r.drive->peak_bytes <= kBlkMqMaxInflightBytes && r.arb.peak_inflight_bytes() <= kBlkMqMaxInflightBytes);
            r.drive->hold_off = UINT64_MAX;
            std::vector<ReadAheadResult> got;
            URING_CHECK(r.eng.collect_read_ahead(got, /*wait=*/true) && got.size() == 4u);
            uint32_t bad = 0u;
            for (const auto& g : got) bad += g.ok ? 0u : 1u;
            URING_CHECK(bad == (kind == 3 ? 1u : 0u));
        } else {
            URING_CHECK(r.eng.last_fault_code() == NvmeFaultCode::IoError);
        }
        URING_CHECK(r.arb.total_inflight_bytes() == 0ULL);
    }

    // 5e. The lane for guesses opens only when nothing of the read is left to send.
    {
        Run r;
        start(r, 7u, kW1Slot);
        int lent = 0;
        URING_CHECK(r.read([&](Tp2NvmeUringEngine::TailLane&) {
            ++lent;
            URING_CHECK(r.w13_calls == 1 && r.drive->reads == 14u && r.drive->inflight_bytes <= kReadAheadTailBytes);
            r.drive->polls_land = lent == 3; // the loop polls while the lane is open
        }));
        r.check_all_read();
        URING_CHECK(lent >= 3);
    }

    // 5f. A small ring: the number of requests in flight is the limit.
    {
        Tp2NvmeEngineConfig cfg{};
        cfg.stripe_policy            = StripePolicy::Mdts128K;
        cfg.backend_cfg.ring_entries = 16u;
        Run r;
        start(r, 3u, kW2Slot, true, cfg);
        URING_CHECK(r.read());
        r.check_all_read();
        URING_CHECK(r.drive->reads == 3u * 70u && r.drive->peak_reads <= 16u + kIrqModulus);
        URING_CHECK(r.eng.stats().windowed_role_major_batches == 1u);
    }

    // 5g. Someone else holds most of the ceiling: the read goes on in small pieces and never waits for them. With the
    //     ceiling taken in full it waits, and gives up at the arbiter's deadline without losing a byte of budget.
    {
        Run r;
        start(r, 7u, kW1Slot);
        URING_CHECK(r.arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, 80ULL << 20));
        URING_CHECK(r.read());
        r.check_all_read();
        URING_CHECK(r.drive->peak_bytes <= 16ULL << 20 && r.arb.total_inflight_bytes() == 80ULL << 20);
    }
    for (const bool gives_back : {true, false}) {
        Tp2NvmeEngineConfig cfg{};
        cfg.arbiter_timeout_ms = gives_back ? 5000u : 20u;
        Run r;
        start(r, 7u, kW1Slot, true, cfg);
        URING_CHECK(r.arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, kBlkMqMaxInflightBytes));
        std::thread other([&]() {
            if (!gives_back) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            r.arb.release_bytes(NvmePriority::P1_W2_L1Engram, kBlkMqMaxInflightBytes);
        });
        const bool ok = r.read();
        other.join();
        URING_CHECK(ok == gives_back);
        if (ok) r.check_all_read();
        else    URING_CHECK(r.eng.last_fault_code() == NvmeFaultCode::Timeout && r.drive->reads == 0u);
        URING_CHECK(r.arb.total_inflight_bytes() == (gives_back ? 0ULL : kBlkMqMaxInflightBytes));
    }

    std::printf("  PASS Suite 5\n");
}

} // namespace

int main() {
    test_suite_1_large_role_and_env_override();
    test_suite_2_zero_bubble_single_enter_w13_w2();
    test_suite_3_arbiter_would_block_vs_fatal();
    test_suite_4_lba_sqe_coalescing();
    test_suite_5_read_window();
    std::printf("[ALL PASS] test_tp2_nvme_uring_host (%d checks passed)\n", g_checks);
    return 0;
}
