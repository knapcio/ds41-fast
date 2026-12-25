// ============================================================================
// tests/test_tp2_w4_kernels_roce_host.cpp — Stage B W4 Host Verification Suite
//
// Verifies (under both -O2 -Wall -Wextra -Werror AND ASan+UBSan):
//   1. Short-context exact DSA indexer skip (`dsv41_iota_vis`) & `ix_wq_b` L2PF
//      omission on exact boundaries `n_vis = 2047, 2048, 2049` (and DS4.1-Flash
//      `kIndexTopK = 512`: `511, 512, 513`), plus DSA `8q/CTA` & `HB=4` MQA dispatch.
//   2. Lockless RoCEv2 Thread-Domain extended verbs (`RoceTdContextT<MockOps>`):
//      - `ibv_alloc_td` + `ibv_alloc_parent_domain` + `ibv_create_qp_ex` + lockless writes
//      - Automatic runtime fallback on `EOPNOTSUPP` / `ENOSYS` with zero handle leaks
//      - `IBV_SEND_INLINE` threshold (`<= 256 B` inline vs `> 256 B` DMA; `256 -> 64` downgrade)
//      - Bounded `ENOMEM` retry + immediate `abort_flag` termination
//      - Strict reverse-order teardown (`qp -> cq -> parent_pd -> td`)
//      - `RoceIdleNapController` (`ActiveSpin -> LightNap -> DeepNap -> instant wakeup`)
//      - `DS41_RDMA_PROXY_CPU` / `SPARKNET_ROCE_PROXY_CPU` parsing
//   3. PTX L2 hints interior 128B alignment & overflow guards (`ds41_ptx_l2_hints.cuh`).
//   4. Resilient `DecodeGraphCacheT` & `DsparkFullGraphCacheT` exponential capture
//      retry backoff (`64, 128, 256, 512, ...`), healthy graph preservation, recovery,
//      and RAII `SideStreamEventJoinGuardT` normal + error-path event joining.
// ============================================================================

#include "ds41_decode_graph.hpp"
#include "ds41_ptx_l2_hints.cuh"
#include "ds41_roce_td_verbs.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_checks = 0;

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// ============================================================================
// Suite 1: Short-Context Exact DSA Indexer Skip + ix_wq_b L2PF Omission +
//          DSA 8q/CTA + HB=4 MQA Dispatch
// ============================================================================
static void test_dsa_short_ctx_and_dispatch() {
    using namespace ds41::runtime::dsa_w4;

    // 1a. Generalized 2048 boundary: n_vis = 2047, 2048, 2049
    REQUIRE(dsa_short_ctx_skip_eligible(0, 2048));
    REQUIRE(dsa_short_ctx_skip_eligible(2047, 2048));
    REQUIRE(dsa_short_ctx_skip_eligible(2048, 2048));
    REQUIRE(!dsa_short_ctx_skip_eligible(2049, 2048));
    REQUIRE(!dsa_short_ctx_skip_eligible(-1, 2048));

    // Ratio-1 positions -> n_vis = pos + 1
    {
        const int32_t pos_2047[2] = {100, 2046};  // max n_vis = 2047
        const int32_t pos_2048[2] = {2046, 2047}; // max n_vis = 2048
        const int32_t pos_2049[2] = {2047, 2048}; // max n_vis = 2049
        REQUIRE(dsa_batch_all_short_ctx(pos_2047, 2, /*ratio=*/1, /*top_k=*/2048));
        REQUIRE(dsa_batch_all_short_ctx(pos_2048, 2, /*ratio=*/1, /*top_k=*/2048));
        REQUIRE(!dsa_batch_all_short_ctx(pos_2049, 2, /*ratio=*/1, /*top_k=*/2048));
    }

    // Ratio-2 positions -> n_vis = (pos + 1) / 2
    {
        const int32_t pos_r2_2047[2] = {10, 4094}; // (4094+1)/2 = 2047
        const int32_t pos_r2_2048[2] = {10, 4096}; // (4096+1)/2 = 2048
        const int32_t pos_r2_2049[2] = {10, 4097}; // (4097+1)/2 = 2049
        REQUIRE(dsa_batch_all_short_ctx(pos_r2_2047, 2, /*ratio=*/2, /*top_k=*/2048));
        REQUIRE(dsa_batch_all_short_ctx(pos_r2_2048, 2, /*ratio=*/2, /*top_k=*/2048));
        REQUIRE(!dsa_batch_all_short_ctx(pos_r2_2049, 2, /*ratio=*/2, /*top_k=*/2048));
    }

    // 1b. Exact DS4.1-Flash kIndexTopK = 512 boundary: n_vis = 511, 512, 513
    REQUIRE(ds41::kIndexTopK == 512);
    REQUIRE(dsa_short_ctx_skip_eligible(511, ds41::kIndexTopK));
    REQUIRE(dsa_short_ctx_skip_eligible(512, ds41::kIndexTopK));
    REQUIRE(!dsa_short_ctx_skip_eligible(513, ds41::kIndexTopK));

    // 1c. ix_wq_b L2PF omission exact boundary (MiaAI-Lab 0112)
    REQUIRE(dsa_should_omit_idx_wqb_l2pf(/*is_idx=*/true,  /*skip=*/true,  2047, 2048));
    REQUIRE(dsa_should_omit_idx_wqb_l2pf(/*is_idx=*/true,  /*skip=*/true,  2048, 2048));
    REQUIRE(!dsa_should_omit_idx_wqb_l2pf(/*is_idx=*/true, /*skip=*/true,  2049, 2048));
    REQUIRE(!dsa_should_omit_idx_wqb_l2pf(/*is_idx=*/true, /*skip=*/false, 2048, 2048));
    REQUIRE(!dsa_should_omit_idx_wqb_l2pf(/*is_idx=*/false,/*skip=*/true,  2048, 2048));

    REQUIRE(!dsa_should_prefetch_idx_wqb_l2pf(true, true, 2047, 2048));
    REQUIRE(!dsa_should_prefetch_idx_wqb_l2pf(true, true, 2048, 2048));
    REQUIRE(dsa_should_prefetch_idx_wqb_l2pf(true,  true, 2049, 2048));

    REQUIRE(dsa_should_omit_idx_wqb_l2pf(true,  true, 511, ds41::kIndexTopK));
    REQUIRE(dsa_should_omit_idx_wqb_l2pf(true,  true, 512, ds41::kIndexTopK));
    REQUIRE(!dsa_should_omit_idx_wqb_l2pf(true, true, 513, ds41::kIndexTopK));

    // 1d. dsv41_iota_vis bit-exact fill verification (pre-poisoned with stale values)
    {
        constexpr int kTopK = 2048;
        const int32_t positions[4] = {-1, 0, 2046, 2047}; // n_vis = {0, 1, 2047, 2048}
        std::vector<int32_t> topk(4 * kTopK, 0x123456);
        std::vector<int32_t> topk_n(4, -99);
        std::vector<int32_t> cand_cnt(4, 777);

        dsa_iota_vis_host(positions, 4, /*ratio=*/1, kTopK, ds41::kCandidateSourceLayer,
                          topk.data(), topk_n.data(), cand_cnt.data());

        const int expected_vis[4] = {0, 1, 2047, 2048};
        for (int m = 0; m < 4; ++m) {
            REQUIRE(topk_n[m] == expected_vis[m]);
            REQUIRE(cand_cnt[m] == 0);
            for (int j = 0; j < kTopK; ++j) {
                const int32_t got = topk[static_cast<size_t>(m) * kTopK + j];
                const int32_t exp = (j < expected_vis[m]) ? j : -1;
                REQUIRE(got == exp);
            }
        }
        // Non-candidate layer must not clobber cand_cnt
        std::fill(cand_cnt.begin(), cand_cnt.end(), 555);
        dsa_iota_vis_host(positions, 4, /*ratio=*/1, kTopK, /*layer_id=*/24,
                          topk.data(), topk_n.data(), cand_cnt.data());
        for (int m = 0; m < 4; ++m) REQUIRE(cand_cnt[m] == 555);
    }

    // 1e. DSA 8q/CTA widening & HB=4 low-CTA multi-user MQA dispatch
    REQUIRE(!should_use_indexer_q8(7, true, true, true));
    REQUIRE(should_use_indexer_q8(8, true, true, true));
    REQUIRE(!should_use_indexer_q8(64, false, true, true));
    REQUIRE(!should_use_indexer_q8(64, true, false, true));
    REQUIRE(!should_use_indexer_q8(64, true, true, false));

    // At WORLD=2, H_local = 32 heads on GB10 (48 SMs):
    //   (32/8)*M < 48 <=> M in [1..11] -> HB=4 (8 CTAs/user -> 48 CTAs at M=6!)
    //   M >= 12 -> 16 heads/CTA
    for (int m = 1; m <= 11; ++m) {
        REQUIRE(select_mqa_heads_per_cta(32, m, 48, true) == 4);
    }
    REQUIRE(select_mqa_heads_per_cta(32, 12, 48, true) == 16);
    REQUIRE(select_mqa_heads_per_cta(32, 6, 48, false) == 16);
    REQUIRE(select_mqa_heads_per_cta(24, 20, 48, true) == 8);
    REQUIRE(select_mqa_heads_per_cta(16, 1, 48, true) == 4);

    std::printf("[PASS] Suite 1: DSA short-context skip (2047/2048/2049 & 511/512/513), ix_wq_b L2PF omission, 8q/CTA, HB=4 MQA\n");
}

// ============================================================================
// Suite 2: Lockless RoCEv2 Thread-Domain Extended Verbs + Fallback + ENOMEM +
//          Reverse Teardown + Idle Nap + Proxy CPU Pinning
// ============================================================================
struct MockVerbsState {
    int fail_alloc_td_errno       = 0;
    int fail_parent_pd_errno      = 0;
    int fail_create_qp_ex_errno   = 0;
    uint32_t hca_max_inline       = 256u;
    uint32_t hca_inline_floor     = 0u; // a created QP reports at least this much
    int enomem_burst_remaining    = 0;
    int hard_post_error           = 0;
    std::atomic<bool>* trigger_abort_on_attempt = nullptr;
    int trigger_abort_after       = -1;

    int live_td                   = 0;
    int live_parent_pd            = 0;
    int live_qp                   = 0;
    int live_cq                   = 0;
    int post_attempts             = 0;
    int ex_write_flag_calls       = 0;
    int legacy_write_flag_calls   = 0;
    int ex_write_imm_calls        = 0;
    int legacy_write_imm_calls    = 0;
    bool last_data_inline         = false;
    uint64_t last_wr_id           = 0ull;
    std::vector<std::string> teardown_log;
};

struct MockVerbsOps {
    using ContextPtr = void*;
    using PdPtr      = void*;
    using TdPtr      = void*;
    using CqPtr      = void*;
    using QpPtr      = void*;
    using QpExPtr    = void*;

    MockVerbsState* st = nullptr;

    TdPtr alloc_td(ContextPtr, int& err_out) const noexcept {
        if (st->fail_alloc_td_errno != 0) {
            err_out = st->fail_alloc_td_errno;
            return nullptr;
        }
        ++st->live_td;
        err_out = 0;
        return reinterpret_cast<TdPtr>(0x1001);
    }

    void dealloc_td(TdPtr td) const noexcept {
        if (!td) return;
        --st->live_td;
        st->teardown_log.emplace_back("dealloc_td");
    }

    PdPtr alloc_parent_domain(ContextPtr, PdPtr, TdPtr, int& err_out) const noexcept {
        if (st->fail_parent_pd_errno != 0) {
            err_out = st->fail_parent_pd_errno;
            return nullptr;
        }
        ++st->live_parent_pd;
        err_out = 0;
        return reinterpret_cast<PdPtr>(0x2002);
    }

    void dealloc_pd(PdPtr pd) const noexcept {
        if (!pd) return;
        --st->live_parent_pd;
        st->teardown_log.emplace_back("dealloc_parent_pd");
    }

    QpPtr create_qp_ex(
        ContextPtr, PdPtr, CqPtr, CqPtr,
        const ds41::comm::RoceTdQpParams&, uint32_t& actual_inline, int& err_out
    ) const noexcept {
        if (st->fail_create_qp_ex_errno != 0) {
            err_out = st->fail_create_qp_ex_errno;
            return nullptr;
        }
        if (actual_inline > st->hca_max_inline) {
            err_out = EINVAL;
            return nullptr;
        }
        actual_inline = std::max(actual_inline, st->hca_inline_floor);
        ++st->live_qp;
        err_out = 0;
        return reinterpret_cast<QpPtr>(0x3003);
    }

    QpExPtr qp_to_qp_ex(QpPtr qp) const noexcept {
        return qp ? reinterpret_cast<QpExPtr>(0x4004) : nullptr;
    }

    QpPtr create_qp_legacy(
        PdPtr, CqPtr, CqPtr,
        const ds41::comm::RoceTdQpParams&, uint32_t& actual_inline
    ) const noexcept {
        if (actual_inline > st->hca_max_inline) return nullptr;
        actual_inline = std::max(actual_inline, st->hca_inline_floor);
        ++st->live_qp;
        return reinterpret_cast<QpPtr>(0x5005);
    }

    void destroy_qp(QpPtr qp) const noexcept {
        if (!qp) return;
        --st->live_qp;
        st->teardown_log.emplace_back("destroy_qp");
    }

    int simulate_post_rc() const noexcept {
        ++st->post_attempts;
        if (st->trigger_abort_on_attempt && st->trigger_abort_after >= 0 &&
            st->post_attempts >= st->trigger_abort_after) {
            st->trigger_abort_on_attempt->store(true, std::memory_order_release);
        }
        if (st->hard_post_error != 0) return st->hard_post_error;
        if (st->enomem_burst_remaining > 0) {
            --st->enomem_burst_remaining;
            return ENOMEM;
        }
        return 0;
    }

    int post_write_with_flag_ex(
        QpExPtr, const ds41::comm::RoceTdWriteWithFlagReq& r, bool data_inline
    ) const noexcept {
        ++st->ex_write_flag_calls;
        st->last_data_inline = data_inline;
        st->last_wr_id = r.wr_id;
        return simulate_post_rc();
    }

    int post_write_with_flag_legacy(
        QpPtr, const ds41::comm::RoceTdWriteWithFlagReq& r, bool data_inline
    ) const noexcept {
        ++st->legacy_write_flag_calls;
        st->last_data_inline = data_inline;
        st->last_wr_id = r.wr_id;
        return simulate_post_rc();
    }

    int post_write_imm_ex(
        QpExPtr, const ds41::comm::RoceTdWriteImmReq& r, bool use_inline
    ) const noexcept {
        ++st->ex_write_imm_calls;
        st->last_data_inline = use_inline;
        st->last_wr_id = r.wr_id;
        return simulate_post_rc();
    }

    int post_write_imm_legacy(
        QpPtr, const ds41::comm::RoceTdWriteImmReq& r, bool use_inline
    ) const noexcept {
        ++st->legacy_write_imm_calls;
        st->last_data_inline = use_inline;
        st->last_wr_id = r.wr_id;
        return simulate_post_rc();
    }

    void retry_backoff(uint32_t) const noexcept {}
};

static void test_roce_td_verbs_and_nap() {
    using namespace ds41::comm;

    void* const fake_ctx = reinterpret_cast<void*>(0x10);
    void* const fake_pd  = reinterpret_cast<void*>(0x20);
    void* const fake_cq  = reinterpret_cast<void*>(0x30);

    // 2a. Full TD extended verbs path + inline threshold + strict reverse teardown
    {
        MockVerbsState ms{};
        ms.live_cq = 1;
        RoceTdContextT<MockVerbsOps> td(MockVerbsOps{&ms});
        RoceTdQpParams p{};
        p.enable_rdma_write = true;
        p.enable_write_imm  = true;
        REQUIRE(td.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, p, /*try_td=*/true));
        REQUIRE(td.td_active());
        REQUIRE(td.max_inline_data() == 256u);
        REQUIRE(td.stats().fallback_reason == RoceTdFallbackReason::None);
        REQUIRE(ms.live_td == 1 && ms.live_parent_pd == 1 && ms.live_qp == 1);

        // Inline boundary: 256 B -> inline; 257 B -> SGE DMA
        RoceTdWriteWithFlagReq req{};
        req.data_bytes = 256u;
        req.wr_id = 42ull;
        REQUIRE(td.post_rdma_write_with_flag(req));
        REQUIRE(ms.last_data_inline);
        REQUIRE(td.stats().posts_td_ex == 1u);
        REQUIRE(td.stats().inline_data_posts == 1u);

        req.data_bytes = 257u;
        req.wr_id = 43ull;
        REQUIRE(td.post_rdma_write_with_flag(req));
        REQUIRE(!ms.last_data_inline);
        REQUIRE(td.stats().posts_td_ex == 2u);
        REQUIRE(td.stats().inline_data_posts == 1u);

        // RDMA_WRITE_WITH_IMM inline boundary
        RoceTdWriteImmReq imm{};
        imm.length = 64u;
        imm.wr_id  = 99ull;
        REQUIRE(td.post_rdma_write_imm(imm));
        REQUIRE(ms.last_data_inline);
        REQUIRE(ms.ex_write_imm_calls == 1);

        // Strict reverse teardown: qp -> cq -> parent_pd -> td
        td.destroy_qp();
        ms.teardown_log.emplace_back("destroy_cq");
        --ms.live_cq;
        td.destroy_domains();

        REQUIRE(ms.live_qp == 0 && ms.live_cq == 0 && ms.live_parent_pd == 0 && ms.live_td == 0);
        REQUIRE(ms.teardown_log.size() == 4u);
        REQUIRE(ms.teardown_log[0] == "destroy_qp");
        REQUIRE(ms.teardown_log[1] == "destroy_cq");
        REQUIRE(ms.teardown_log[2] == "dealloc_parent_pd");
        REQUIRE(ms.teardown_log[3] == "dealloc_td");
    }

    // 2b. EOPNOTSUPP fallback on alloc_td, parent_pd, and create_qp_ex (zero leaks!)
    {
        MockVerbsState ms{};
        ms.fail_alloc_td_errno = EOPNOTSUPP;
        RoceTdContextT<MockVerbsOps> td(MockVerbsOps{&ms});
        RoceTdQpParams p{};
        REQUIRE(td.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, p, true));
        REQUIRE(!td.td_active());
        REQUIRE(td.stats().fallback_reason == RoceTdFallbackReason::TdUnsupported);
        REQUIRE(ms.live_td == 0 && ms.live_parent_pd == 0 && ms.live_qp == 1);

        RoceTdWriteWithFlagReq req{};
        req.data_bytes = 128u;
        REQUIRE(td.post_rdma_write_with_flag(req));
        REQUIRE(ms.legacy_write_flag_calls == 1);
        REQUIRE(ms.ex_write_flag_calls == 0);
        REQUIRE(td.stats().posts_legacy == 1u);
        td.destroy_all();
        REQUIRE(ms.live_qp == 0);
    }
    {
        MockVerbsState ms{};
        ms.fail_parent_pd_errno = EOPNOTSUPP;
        RoceTdContextT<MockVerbsOps> td(MockVerbsOps{&ms});
        REQUIRE(td.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, RoceTdQpParams{}, true));
        REQUIRE(!td.td_active());
        REQUIRE(td.stats().fallback_reason == RoceTdFallbackReason::ParentPdFailed);
        REQUIRE(ms.live_td == 0 && ms.live_parent_pd == 0 && ms.live_qp == 1);
        td.destroy_all();
        REQUIRE(ms.live_qp == 0);
    }
    {
        MockVerbsState ms{};
        ms.fail_create_qp_ex_errno = ENOSYS;
        ms.hca_max_inline = 64u; // also exercises 256 -> 64 inline downgrade!
        RoceTdContextT<MockVerbsOps> td(MockVerbsOps{&ms});
        REQUIRE(td.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, RoceTdQpParams{}, true));
        REQUIRE(!td.td_active());
        REQUIRE(td.max_inline_data() == 64u);
        REQUIRE(td.stats().fallback_reason == RoceTdFallbackReason::QpExUnsupported);
        REQUIRE(ms.live_td == 0 && ms.live_parent_pd == 0 && ms.live_qp == 1);
        td.destroy_all();
        REQUIRE(ms.live_qp == 0);
    }

    // 2c. Bounded ENOMEM retry + abort_flag termination
    {
        MockVerbsState ms{};
        RoceTdContextT<MockVerbsOps> td(MockVerbsOps{&ms});
        RoceTdQpParams p{};
        p.max_enomem_retries = 8u;
        REQUIRE(td.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, p, true));

        // Succeeds after 5 transient ENOMEMs
        ms.enomem_burst_remaining = 5;
        RoceTdWriteWithFlagReq req{};
        req.data_bytes = 64u;
        REQUIRE(td.post_rdma_write_with_flag(req));
        REQUIRE(td.stats().enomem_retries == 5u);
        REQUIRE(td.stats().posts_td_ex == 1u);

        // Fails cleanly when ENOMEM exceeds max_enomem_retries
        ms.enomem_burst_remaining = 100;
        REQUIRE(!td.post_rdma_write_with_flag(req));
        REQUIRE(td.stats().post_failures == 1u);

        // Aborts immediately when abort_flag fires mid-retry
        std::atomic<bool> abort_flag{false};
        ms.post_attempts = 0;
        ms.enomem_burst_remaining = 100;
        ms.trigger_abort_on_attempt = &abort_flag;
        ms.trigger_abort_after = 2;
        REQUIRE(!td.post_rdma_write_with_flag(req, &abort_flag));
        REQUIRE(ms.post_attempts == 2);
        REQUIRE(td.stats().post_failures == 2u);

        // P1-9 regression: ENOMEM retry drains send CQ via callback before sleeping,
        // and aborts fail-closed when CQ poll returns < 0!
        struct CqDrainCtx {
            MockVerbsState* st = nullptr;
            int polls = 0;
            int return_val = 1;
        } drain_ctx{&ms, 0, 1};
        auto poll_fn = [](void* p) noexcept -> int {
            auto* c = static_cast<CqDrainCtx*>(p);
            ++c->polls;
            if (c->return_val > 0 && c->st->enomem_burst_remaining > 0) {
                --c->st->enomem_burst_remaining;
            }
            return c->return_val;
        };
        ms.trigger_abort_on_attempt = nullptr;
        ms.enomem_burst_remaining = 3;
        REQUIRE(td.post_rdma_write_with_flag(req, nullptr, poll_fn, &drain_ctx));
        REQUIRE(drain_ctx.polls >= 1);
        REQUIRE(td.stats().cq_drains_on_enomem >= 1u);

        drain_ctx.return_val = -1;
        ms.enomem_burst_remaining = 3;
        REQUIRE(!td.post_rdma_write_with_flag(req, nullptr, poll_fn, &drain_ctx));
        td.destroy_all();
    }

    // 2c'. Three and four nodes post as in v0.18.0: no thread domains unless asked for, at most 64 inline bytes on the
    // two-sided QP, and a full send queue fails the post at once.
    {
        for (const char* env : {static_cast<const char*>(nullptr), "", "0", "1"}) {
            const bool set = env != nullptr && env[0] != '\0', one = set && env[0] == '1';
            for (int world : {0, 1, 2, 3, 4}) {
                const RoceVerbsPolicy v = roce_verbs_policy(env, world);
                const bool two = world == 2;
                REQUIRE(v.thread_domains == (set ? one : two));
                REQUIRE(v.imm_inline_bytes == (two ? 256u : 64u));
                REQUIRE(v.max_enomem_retries == (two ? 64u : 0u));

                MockVerbsState ms{};
                ms.hca_inline_floor = 92u; // mlx5 rounds a request for 64 bytes up
                RoceTdContextT<MockVerbsOps> qp(MockVerbsOps{&ms});
                RoceTdQpParams p{};
                p.preferred_inline   = v.imm_inline_bytes;
                p.inline_limit       = v.imm_inline_limit;
                p.max_enomem_retries = v.max_enomem_retries;
                REQUIRE(qp.init_qp(fake_ctx, fake_pd, fake_cq, fake_cq, p, v.thread_domains));
                REQUIRE(qp.td_active() == v.thread_domains);
                for (uint32_t len : {64u, 65u, 256u}) {
                    RoceTdWriteImmReq imm{};
                    imm.length = len;
                    REQUIRE(qp.post_rdma_write_imm(imm));
                    REQUIRE(ms.last_data_inline == (two || len <= 64u));
                }
                ms.post_attempts = 0;
                ms.enomem_burst_remaining = 1;
                REQUIRE(qp.post_rdma_write_imm(RoceTdWriteImmReq{}) == two);
                REQUIRE(ms.post_attempts == (two ? 2 : 1));
            }
        }
    }

    // 2d. RoceIdleNapController state machine
    {
        RoceNapConfig cfg{};
        cfg.enabled       = true;
        cfg.spin_grace_ns = 50000000ull;   // 50 ms
        cfg.deep_after_ns = 2000000000ull; // 2 s
        cfg.light_nap_us  = 50u;
        cfg.deep_nap_us   = 1000u;

        const uint64_t t0 = 1000000000ull;
        RoceIdleNapController nap(cfg, t0);
        REQUIRE(nap.state() == RoceNapState::ActiveSpin);

        // Within spin grace -> no nap
        REQUIRE(nap.evaluate_idle_us(t0 + 49999999ull, 0u) == 0u);
        REQUIRE(nap.state() == RoceNapState::ActiveSpin);

        // Pending sends > 0 -> NEVER naps even past deep_after_ns!
        REQUIRE(nap.evaluate_idle_us(t0 + 5000000000ull, 1u) == 0u);
        REQUIRE(nap.state() == RoceNapState::ActiveSpin);

        // Past spin_grace_ns -> LightNap (50 us)
        REQUIRE(nap.evaluate_idle_us(t0 + 50000000ull, 0u) == 50u);
        REQUIRE(nap.state() == RoceNapState::LightNap);
        REQUIRE(nap.total_naps() == 1u);

        // Past deep_after_ns -> DeepNap (1000 us)
        REQUIRE(nap.evaluate_idle_us(t0 + 2000000000ull, 0u) == 1000u);
        REQUIRE(nap.state() == RoceNapState::DeepNap);
        REQUIRE(nap.total_naps() == 2u);

        // Doorbell arrives -> instant wakeup back to ActiveSpin!
        nap.on_activity(t0 + 2001000000ull);
        REQUIRE(nap.state() == RoceNapState::ActiveSpin);
        REQUIRE(nap.wakeups_from_nap() == 1u);
        REQUIRE(nap.consecutive_naps() == 0u);
        REQUIRE(nap.evaluate_idle_us(t0 + 2010000000ull, 0u) == 0u);
    }

    // 2e. Proxy CPU env string parser (DS41_RDMA_PROXY_CPU / SPARKNET_ROCE_PROXY_CPU)
    REQUIRE(parse_rdma_proxy_cpu_str("a725") == kGb10DefaultA725ProxyCpu);
    REQUIRE(parse_rdma_proxy_cpu_str("auto") == kGb10DefaultA725ProxyCpu);
    REQUIRE(parse_rdma_proxy_cpu_str("0") == 0);
    REQUIRE(parse_rdma_proxy_cpu_str("19") == 19);
    REQUIRE(parse_rdma_proxy_cpu_str("-1") == -1);
    REQUIRE(parse_rdma_proxy_cpu_str("bad") == -1);
    REQUIRE(parse_rdma_proxy_cpu_str("") == -1);
    REQUIRE(parse_rdma_proxy_cpu_str(nullptr) == -1);
    // Three and four ranks ignore the two new names, as in v0.18.0.
    ::setenv("DS41_RDMA_PROXY_CPU", "7", 1);
    ::setenv("SPARKNET_ROCE_PROXY_CPU", "8", 1);
    ::setenv("DS41_PIN_CPU", "9", 1);
    ::unsetenv("DS41_RING_PIN_CPU");
    REQUIRE(resolve_rdma_proxy_cpu_env(2) == 7);
    REQUIRE(resolve_rdma_proxy_cpu_env(3) == 9);
    REQUIRE(resolve_rdma_proxy_cpu_env(4) == 9);
    ::setenv("DS41_RING_PIN_CPU", "6", 1);
    REQUIRE(resolve_rdma_proxy_cpu_env(4) == 6);
    for (const char* n : {"DS41_RDMA_PROXY_CPU", "SPARKNET_ROCE_PROXY_CPU", "DS41_PIN_CPU", "DS41_RING_PIN_CPU"}) ::unsetenv(n);

    std::printf("[PASS] Suite 2: RoceTdContext mock, EOPNOTSUPP fallback, inline threshold, ENOMEM retry, reverse teardown, RoceIdleNap, proxy CPU\n");
}

// ============================================================================
// Suite 3: PTX L2 Hints 128B Interior Alignment Safety
// ============================================================================
static void test_ptx_l2_discard_alignment() {
    using namespace ds41::ptx_l2;

    // Exact aligned 512 B range -> 4 lines
    {
        const auto r = compute_interior_l2_discard_range(0x100000u, 512u);
        REQUIRE(!r.empty());
        REQUIRE(r.begin_addr == 0x100000u);
        REQUIRE(r.num_lines == 4u);
        REQUIRE(r.bytes() == 512u);
    }
    // Unaligned leading + trailing edges -> ONLY interior 128B lines!
    {
        const uintptr_t base = 0x100000u + 32u;
        const size_t len = 512u; // [0x100020 .. 0x100220) -> aligned interior [0x100080 .. 0x100200) = 3 lines
        const auto r = compute_interior_l2_discard_range(base, len);
        REQUIRE(!r.empty());
        REQUIRE(r.begin_addr == 0x100080u);
        REQUIRE(r.begin_addr >= base);
        REQUIRE(r.begin_addr + r.bytes() <= base + len);
        REQUIRE(r.num_lines == 3u);
    }
    // Sub-128B or straddling only partial lines -> empty (never clobbers neighbors!)
    REQUIRE(compute_interior_l2_discard_range(0x100000u, 127u).empty());
    REQUIRE(compute_interior_l2_discard_range(0x100040u, 128u).empty()); // [0x40..0xC0) has 0 full interior lines
    REQUIRE(compute_interior_l2_discard_range(0u, 4096u).empty());
    REQUIRE(compute_interior_l2_discard_range(static_cast<uintptr_t>(-64), 256u).empty()); // overflow guard

    std::printf("[PASS] Suite 3: PTX L2 discard 128B interior alignment & overflow safety\n");
}

// ============================================================================
// Suite 4: Resilient DecodeGraphCache Exponential Backoff (`64 << (f-1)`) +
//          DsparkFullGraphCache Backoff + RAII SideStreamEventJoinGuard
// ============================================================================
struct MockSideStreamOps {
    std::vector<std::string>* log = nullptr;
    bool fail_record = false;

    bool record_event(int ev, int stream) const noexcept {
        if (fail_record) return false;
        log->push_back("rec(ev=" + std::to_string(ev) + ",s=" + std::to_string(stream) + ")");
        return true;
    }
    bool wait_event(int stream, int ev) const noexcept {
        log->push_back("wait(s=" + std::to_string(stream) + ",ev=" + std::to_string(ev) + ")");
        return true;
    }
};

static void test_graph_resilience_and_side_stream_join() {
    using namespace ds41::runtime;

    // 4a. Exact exponential backoff sequence: 64, 128, 256, 512, 1024, 2048, 4096, 8192
    REQUIRE(graph_capture_backoff_steps(0u) == 0ull);
    REQUIRE(graph_capture_backoff_steps(1u) == 64ull);
    REQUIRE(graph_capture_backoff_steps(2u) == 128ull);
    REQUIRE(graph_capture_backoff_steps(3u) == 256ull);
    REQUIRE(graph_capture_backoff_steps(4u) == 512ull);
    REQUIRE(graph_capture_backoff_steps(5u) == 1024ull);
    REQUIRE(graph_capture_backoff_steps(6u) == 2048ull);
    REQUIRE(graph_capture_backoff_steps(7u) == 4096ull);
    REQUIRE(graph_capture_backoff_steps(8u) == 8192ull);

    // 4b. DecodeGraphCacheT resilient backoff preserves healthy graphs & recovers!
    int destroyed = 0;
    auto destroyer = [&](int h) noexcept { if (h > 0) ++destroyed; };
    DecodeGraphCacheT<int, decltype(destroyer)> cache(destroyer, 64u, /*strict_buckets=*/false);

    DecodeGraphKey k_good{};
    k_good.M = 4;
    k_good.generation = cache.generation();
    REQUIRE(cache.should_capture_on_miss(k_good));
    cache.insert(k_good, 101);

    DecodeGraphKey k_bad{};
    k_bad.M = 24;
    k_bad.generation = cache.generation();
    REQUIRE(cache.should_capture_on_miss(k_bad));

    // 1st failure -> 64-step backoff; k_good STILL replays!
    cache.record_capture_failure(k_bad);
    REQUIRE(!cache.is_disabled_by_error());
    REQUIRE(cache.key_failure_count(k_bad) == 1u);
    REQUIRE(cache.key_backoff_remaining_steps(k_bad) == 64ull);
    int out_h = 0;
    REQUIRE(cache.find(k_good, out_h) && out_h == 101);
    REQUIRE(!cache.should_capture_on_miss(k_bad));

    cache.advance_capture_step(63ull);
    REQUIRE(cache.key_backoff_remaining_steps(k_bad) == 1ull);
    REQUIRE(!cache.should_capture_on_miss(k_bad));

    cache.advance_capture_step(1ull);
    REQUIRE(cache.key_backoff_remaining_steps(k_bad) == 0ull);
    REQUIRE(cache.should_capture_on_miss(k_bad)); // retries at exact step 64!

    // 2nd failure -> 128-step backoff!
    cache.record_capture_failure(k_bad);
    REQUIRE(!cache.is_disabled_by_error());
    REQUIRE(cache.key_failure_count(k_bad) == 2u);
    REQUIRE(cache.key_backoff_remaining_steps(k_bad) == 128ull);
    cache.advance_capture_step(127ull);
    REQUIRE(!cache.should_capture_on_miss(k_bad));
    cache.advance_capture_step(1ull);
    REQUIRE(cache.should_capture_on_miss(k_bad)); // retries at exact step +128!

    // 3rd failure -> 256-step backoff, then RECOVERS via insert!
    cache.record_capture_failure(k_bad);
    REQUIRE(cache.key_backoff_remaining_steps(k_bad) == 256ull);
    cache.advance_capture_step(256ull);
    REQUIRE(cache.should_capture_on_miss(k_bad));
    cache.insert(k_bad, 202);
    REQUIRE(cache.key_failure_count(k_bad) == 0u);
    REQUIRE(cache.stats().backoff_recoveries == 1u);
    REQUIRE(cache.find(k_bad, out_h) && out_h == 202);
    REQUIRE(cache.find(k_good, out_h) && out_h == 101);

    // 8 consecutive unrecovered failures trip global disable; invalidate_all resets cleanly
    DecodeGraphKey k_perm{};
    k_perm.M = 32;
    k_perm.generation = cache.generation();
    for (int f = 1; f <= 7; ++f) {
        cache.record_capture_failure(k_perm);
        REQUIRE(!cache.is_disabled_by_error());
    }
    cache.record_capture_failure(k_perm);
    REQUIRE(cache.is_disabled_by_error());
    REQUIRE(!cache.should_capture_on_miss(k_perm));
    // Already-captured healthy graphs STILL survive lookup until invalidated!
    REQUIRE(cache.find(k_good, out_h) && out_h == 101);

    cache.invalidate_all();
    REQUIRE(!cache.is_disabled_by_error());
    REQUIRE(destroyed == 2);

    // 4c. DsparkFullGraphCacheT exponential backoff & recovery
    {
        struct Noop { void operator()(int) const noexcept {} };
        DsparkFullGraphCacheT<int, std::hash<int>, int, Noop> dcache;
        REQUIRE(dcache.should_capture_on_miss(1, 4));
        dcache.record_capture_failure(1);
        REQUIRE(!dcache.should_capture_on_miss(1, 4));
        REQUIRE(dcache.should_capture_on_miss(2, 4)); // unrelated key unaffected!
        dcache.advance_capture_step(63ull);
        REQUIRE(!dcache.should_capture_on_miss(1, 4));
        dcache.advance_capture_step(1ull);
        REQUIRE(dcache.should_capture_on_miss(1, 4)); // retries at step 64!
        dcache.insert(1, 4, 77);
        int h = 0;
        REQUIRE(dcache.find(1, h) && h == 77);
    }

    // 4d. SideStreamEventJoinGuardT normal join & RAII error-path join
    {
        std::vector<std::string> log;
        bool aux_used = false;
        {
            SideStreamEventJoinGuardT<int, int, MockSideStreamOps> g(
                /*main=*/1, /*aux=*/2, /*ev_fork=*/10, /*ev_done=*/20,
                &aux_used, MockSideStreamOps{&log, false});
            REQUIRE(g.fork());
            REQUIRE(aux_used);
            REQUIRE(g.is_forked());
            // Simulate early error return (destructor must join automatically!)
        }
        REQUIRE(!aux_used);
        REQUIRE(log.size() == 4u);
        REQUIRE(log[0] == "rec(ev=10,s=1)");
        REQUIRE(log[1] == "wait(s=2,ev=10)");
        REQUIRE(log[2] == "rec(ev=20,s=2)");
        REQUIRE(log[3] == "wait(s=1,ev=20)");

        // Three and four nodes leave the join to the end of the segment: the guard must not touch the main stream, neither
        // where the window ends nor in its destructor, and the flag that makes rejoin_aux_stream_checked join stays set.
        for (bool join_now : {true, false}) {
            log.clear();
            {
                SideStreamEventJoinGuardT<int, int, MockSideStreamOps> g(
                    /*main=*/1, /*aux=*/2, /*ev_fork=*/10, /*ev_done=*/20, &aux_used, MockSideStreamOps{&log, false});
                REQUIRE(g.fork() && g.join_or_defer(join_now) && !g.is_forked());
            }
            REQUIRE(aux_used == !join_now);
            REQUIRE(log.size() == (join_now ? 4u : 2u));
        }
        // Without a fork there is nothing to do either way.
        SideStreamEventJoinGuardT<int, int, MockSideStreamOps> idle(1, 2, 10, 20, &aux_used, MockSideStreamOps{&log, true});
        REQUIRE(idle.join_or_defer(true) && idle.join_or_defer(false) && aux_used);
    }

    // 4e. Stage-B P0-1..P0-4, P1-5, P1-8, P1-9 source contract checks
    {
        auto read_src = [](const char* path) -> std::string {
            FILE* f = std::fopen(path, "rb");
            if (!f) return {};
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string s(sz > 0 ? static_cast<size_t>(sz) : 0u, '\0');
            if (sz > 0) (void)std::fread(s.data(), 1u, static_cast<size_t>(sz), f);
            std::fclose(f);
            return s;
        };
        // P0-1: no enum `#if defined(IBV_...)` guards in ds41_roce_td_verbs.hpp
        const std::string roce_h = read_src("include/ds41_roce_td_verbs.hpp");
        const std::string rdma_c = read_src("src/rdma_direct4.cpp");
        REQUIRE(roce_h.find("defined(IBV_ACCESS_LOCAL_WRITE)") == std::string::npos);
        REQUIRE(roce_h.find("defined(IBV_QP_INIT_ATTR_SEND_OPS_FLAGS)") == std::string::npos);
        REQUIRE(roce_h.find("defined(IBV_QP_EX_WITH_RDMA_WRITE") == std::string::npos);
        REQUIRE(roce_h.find("defined(INFINIBAND_VERBS_H) || defined(DS41_ROCE_WITH_IBVERBS)") != std::string::npos);
        REQUIRE(rdma_c.find("#define DS41_ROCE_WITH_IBVERBS 1") != std::string::npos);

        // P0-2: static linkage on header __global__ discard kernel
        const std::string ptx_h = read_src("include/ds41_ptx_l2_hints.cuh");
        REQUIRE(ptx_h.find("static __global__ void rt_ptx_discard_l2_range_kernel(") != std::string::npos);

        // P0-3: init-time cudaFuncSetAttribute for HB=4 and Q8 indexer (no lazy static bool!)
        const std::string s22 = read_src("src/runtime/22_init_lifecycle.cuh");
        const std::string s25 = read_src("src/runtime/25_attention.cuh");
        REQUIRE(s22.find("rt_csa2_swa_flash_attn_cqsp_v2_kernel<4>") != std::string::npos);
        REQUIRE(s22.find("rt_csa2_indexer_q8_tc_kernel") != std::string::npos);
        REQUIRE(s25.find("static bool q8_smem_configured") == std::string::npos);
        REQUIRE(s25.find("idx_q8_smem_ok_") != std::string::npos);

        // P0-4: CTA warp-sync barrier fix in rt_csa2_indexer_q8_tc_kernel
        const std::string s10 = read_src("src/runtime/10_csa2_indexer.cuh");
        const size_t q8_pos = s10.find("rt_csa2_indexer_q8_tc_kernel");
        REQUIRE(q8_pos != std::string::npos);
        REQUIRE(s10.find("__syncthreads_or(want_flush)", q8_pos) != std::string::npos);

        // P1-5: canonical Ds41ExpbHeader offsets in scripts/fleet-doctor.py
        const std::string fdoc = read_src("scripts/fleet-doctor.py");
        REQUIRE(fdoc.find("struct.unpack(\"<IIII\", hdr[8:24])") != std::string::npos);
        REQUIRE(fdoc.find("struct.unpack(\"<Q\", hdr[112:120])") != std::string::npos);

        // P1-8: advance_capture_step + keyed record_capture_failure(skey)
        const std::string s29 = read_src("src/runtime/29_decode_forward.cuh");
        const std::string s32 = read_src("src/runtime/32_dspark_draft.cuh");
        REQUIRE(s29.find("decode_graphs_.advance_capture_step();") != std::string::npos);
        REQUIRE(s29.find("decode_graphs_.record_capture_failure();") == std::string::npos);
        REQUIRE(s29.find("decode_graphs_.record_capture_failure(skey);") != std::string::npos);
        REQUIRE(s32.find("dspark_full_graphs_.advance_capture_step();") != std::string::npos);
        REQUIRE(s32.find("dspark_body_graphs_.advance_capture_step();") != std::string::npos);

        // Only one and two nodes join the attention window's prefetch before wo_a and prefetch idx_wq_b.
        REQUIRE(s25.find("attn_l2pf_join_guard.join_or_defer(/*join_now=*/tp_policy_.nvme_offload && "
                         "!ds41::p20bd::env_attn_l2pf_late_join(tp_policy_.long_core_l2pf))") != std::string::npos);
        REQUIRE(s25.find("attn_l2pf_join_guard.join()") == std::string::npos);
        REQUIRE(s25.find("if (tp_policy_.nvme_offload && run_kv_src_write_here && is_idx_layer_cur") != std::string::npos);
        // The others rely on these joins: a decode segment (captured or eager), the three ends of forward_tokens, one layer.
        const std::string s27 = read_src("src/runtime/27_layer_forward.cuh");
        for (const char* at : {"run_decode_graph_segment aux join", "forward_tokens CED aux join",
                               "forward_tokens head aux join", "forward_tokens no-head aux join"}) {
            REQUIRE(s29.find(at) != std::string::npos);
        }
        REQUIRE(s27.find("forward_single_layer_device aux join") != std::string::npos);

        // Every link of the mesh tells the RDMA layer how many nodes there are.
        const std::string s06 = read_src("src/engine/06_cluster_mesh.cuh");
        REQUIRE(s06.find("rcfg.world_size = world_size;") != std::string::npos);
        REQUIRE(s06.find("acfg.world_size = world_size;") != std::string::npos);
        REQUIRE(rdma_c.find("roce_verbs_policy(std::getenv(\"DS41_ROCE_TD_VERBS\"), cfg.world_size)") != std::string::npos);

        // P1-9: omit_idx_wqb_l2pf actually gates idx_wq_b L2 prefetch
        REQUIRE(s25.find("(void)omit_idx_wqb_l2pf;") == std::string::npos);
        REQUIRE(s25.find("!omit_idx_wqb_l2pf") != std::string::npos);
    }

    std::printf("[PASS] Suite 4: DecodeGraphCache/Dspark backoff (64, 128, 256, recovery, 8-fail cap) & SideStreamEventJoinGuard\n");
}

int main() {
    test_dsa_short_ctx_and_dispatch();
    test_roce_td_verbs_and_nap();
    test_ptx_l2_discard_alignment();
    test_graph_resilience_and_side_stream_join();
    std::printf("[ALL PASS] test_tp2_w4_kernels_roce_host (%d checks)\n", g_checks);
    return 0;
}
