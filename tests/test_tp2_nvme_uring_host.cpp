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
// ============================================================================

#include "ds41_tp2_nvme_uring.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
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

} // namespace

int main() {
    test_suite_1_large_role_and_env_override();
    test_suite_2_zero_bubble_single_enter_w13_w2();
    test_suite_3_arbiter_would_block_vs_fatal();
    test_suite_4_lba_sqe_coalescing();
    std::printf("[ALL PASS] test_tp2_nvme_uring_host (%d checks passed)\n", g_checks);
    return 0;
}
