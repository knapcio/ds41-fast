#include "ds41_rdma.hpp"
#include "ds41_ctrl_fastpath.hpp"

#include <infiniband/verbs.h>
#define DS41_ROCE_WITH_IBVERBS 1
#include "ds41_roce_td_verbs.hpp"
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace ds41::comm {

void ds41_add_f32_exact(const float* a, const float* b, float* dst, size_t n) noexcept {
    add_f32_exact_impl(a, b, dst, n);
}

void ds41_add4_f32_exact(
    const float* r0, const float* r1, const float* r2, const float* r3,
    float* dst, size_t n
) noexcept {
    add4_f32_exact_impl(r0, r1, r2, r3, dst, n);
}

void ds41_f32_to_bf16_rn_vec(const float* src, uint16_t* dst, size_t n) noexcept {
    f32_to_bf16_rn_vec_impl(src, dst, n);
}

void ds41_bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n) noexcept {
    bf16_to_f32_vec_impl(src, dst, n);
}

void ds41_or_u16_exact(const uint16_t* a, const uint16_t* b, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 32u <= n; i += 32u) {
        uint16x8_t a0 = vld1q_u16(a + i);
        uint16x8_t b0 = vld1q_u16(b + i);
        uint16x8_t a1 = vld1q_u16(a + i + 8u);
        uint16x8_t b1 = vld1q_u16(b + i + 8u);
        uint16x8_t a2 = vld1q_u16(a + i + 16u);
        uint16x8_t b2 = vld1q_u16(b + i + 16u);
        uint16x8_t a3 = vld1q_u16(a + i + 24u);
        uint16x8_t b3 = vld1q_u16(b + i + 24u);
        vst1q_u16(dst + i,       vorrq_u16(a0, b0));
        vst1q_u16(dst + i + 8u,  vorrq_u16(a1, b1));
        vst1q_u16(dst + i + 16u, vorrq_u16(a2, b2));
        vst1q_u16(dst + i + 24u, vorrq_u16(a3, b3));
    }
    for (; i + 8u <= n; i += 8u) {
        vst1q_u16(dst + i, vorrq_u16(vld1q_u16(a + i), vld1q_u16(b + i)));
    }
#else
    for (; i + 4u <= n; i += 4u) {
        uint64_t va = 0, vb = 0;
        std::memcpy(&va, a + i, sizeof(uint64_t));
        std::memcpy(&vb, b + i, sizeof(uint64_t));
        uint64_t vc = va | vb;
        std::memcpy(dst + i, &vc, sizeof(uint64_t));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = static_cast<uint16_t>(a[i] | b[i]);
    }
}

// 32-bit immediate wire tag (collision-free when paired with wc.byte_len):
//   bits [0..28] : 29-bit monotonic wire_gen_ (0x1FFFFFFF -> 0 preserves strict gen & 1 slot parity)
//   bit  [29]    : total_nbytes & 1u (exact total length disambiguation on Rail 0 even in dual-rail)
//   bit  [30]    : dual_rail mode (0 = single-rail Rail 0 only, 1 = dual-rail striped Rail 0 + Rail 1)
//   bit  [31]    : rail_id (0 = Rail 0, 1 = Rail 1)
// Together with wc.byte_len (rail0_len = nbytes for single-rail, or nbytes/2 for dual-rail,
// and rail1_len = nbytes - nbytes/2), this uniquely validates wire_gen_, dual_rail mode,
// rail_id, and exact total_nbytes (so 16 KiB single-rail vs 32 KiB dual-rail can NEVER match).
static constexpr uint32_t kWireGenMask = 0x1FFFFFFFu;

static inline uint32_t encode_imm_tag(uint32_t wire_gen, size_t total_nbytes,
                                      bool dual_rail, uint32_t rail) noexcept {
    return (wire_gen & kWireGenMask)
         | ((static_cast<uint32_t>(total_nbytes) & 1u) << 29)
         | ((dual_rail ? 1u : 0u) << 30)
         | ((rail & 1u) << 31);
}

static inline uint64_t encode_send_wr_id(uint32_t imm_tag, uint32_t chunk_len) noexcept {
    return (static_cast<uint64_t>(chunk_len) << 32) | static_cast<uint64_t>(imm_tag);
}

struct QpInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t ring_qpn;
    uint64_t vaddr;
    uint64_t rx_slot_stride;
    uint32_t ring_psn;
    uint32_t ctrl_qpn;
    uint32_t ctrl_psn;
    uint32_t ctrl_rkey;
    uint64_t ctrl_rx_vaddr;
    uint8_t  gid[16];
};

struct DualRailExchange {
    QpInfo r0;
    QpInfo r1;
};

uint8_t DualRailRoceLink::resolve_qp_timeout_env() noexcept {
    uint8_t val = kDefaultRoceQpTimeout;
    if (const char* env = std::getenv("DS41_ROCE_QP_TIMEOUT"); env && env[0] != '\0') {
        char* end = nullptr;
        long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0') {
            if (parsed < 6L) parsed = 6L;
            if (parsed > 20L) parsed = 20L;
            val = static_cast<uint8_t>(parsed);
        }
    }
    return val;
}

uint8_t DualRailRoceLink::resolve_traffic_class_env(bool warn_on_invalid) noexcept {
    return resolve_rdma_traffic_class_env(warn_on_invalid);
}

struct DualRailRoceLink::RailState {
    ibv_context* ctx = nullptr;
    ibv_pd*      pd  = nullptr;
    ibv_cq*      cq  = nullptr;
    ibv_mr*      tx_mr = nullptr;
    ibv_mr*      rx_mr = nullptr;
    ibv_qp*      qp  = nullptr;
    RoceTdContext qp_td_;
    // Dedicated zero-copy Direct-MR ring QP/CQ (100% isolated from RDMA_WRITE_WITH_IMM traffic!)
    ibv_cq*      ring_cq = nullptr;
    ibv_qp*      ring_qp = nullptr;
    RoceTdContext ring_td_;
    ibv_mr*      slab_mr = nullptr;
    uint64_t     slab_local_vaddr = 0;
    size_t       slab_local_bytes = 0;
    uint64_t     slab_remote_vaddr = 0;
    size_t       slab_remote_bytes = 0;
    uint32_t     slab_remote_rkey = 0;
    uint32_t     ring_max_inline = 64;
    // Pass 16J: Dedicated Rail-0 one-sided RDMA control channel (isolated from data QPs/CQs)
    ibv_comp_channel* ctrl_comp_ch = nullptr;
    ibv_cq*      ctrl_cq = nullptr;
    ibv_qp*      ctrl_qp = nullptr;
    ibv_mr*      ctrl_tx_mr = nullptr;
    ibv_mr*      ctrl_rx_mr = nullptr;
    uint8_t*     ctrl_tx_buf = nullptr;
    uint8_t*     ctrl_rx_ring = nullptr;
    uint32_t     ctrl_max_inline = 64;
    bool         ctrl_ready = false;
    QpInfo       local{};
    QpInfo       remote{};
    uint32_t     rail_id = 0;
    bool         has_pending_r = false;
    bool         pending_r_has_imm = false;
    uint32_t     pending_r_imm = 0;
    uint32_t     pending_r_len = 0;
    static constexpr uint32_t kRingDrainedCap = 256u;
    uint64_t     ring_drained_ids[kRingDrainedCap]{};
    uint32_t     ring_drained_head = 0u;
    uint32_t     ring_drained_count = 0u;
    bool         ring_cq_err = false;

    int drain_ring_cq_for_retry() noexcept {
        if (!ring_cq) return 0;
        if (ring_cq_err) return -1;
        const uint32_t avail = kRingDrainedCap - ring_drained_count;
        if (avail == 0u) return 0;
        ibv_wc wcs[16]{};
        const int want = static_cast<int>(avail < 16u ? avail : 16u);
        const int n = ibv_poll_cq(ring_cq, want, wcs);
        if (n < 0) {
            ring_cq_err = true;
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                ring_cq_err = true;
                return -1;
            }
            const uint32_t idx = (ring_drained_head + ring_drained_count) & (kRingDrainedCap - 1u);
            ring_drained_ids[idx] = wcs[i].wr_id;
            ++ring_drained_count;
        }
        return n;
    }

    static int drain_ring_cq_trampoline(void* ctx) noexcept {
        return ctx ? static_cast<RailState*>(ctx)->drain_ring_cq_for_retry() : 0;
    }

    bool init(const std::string& dev_name, int gid_idx, uint32_t rail,
              uint8_t* tx, size_t tx_bytes, uint8_t* rx, size_t rx_total_bytes,
              size_t rx_slot_stride, uint32_t psn, const RoceVerbsPolicy& verbs) {
        rail_id = rail;
        has_pending_r = false;
        ring_drained_head = 0u;
        ring_drained_count = 0u;
        ring_cq_err = false;
        pending_r_has_imm = false;
        pending_r_imm = 0;
        pending_r_len = 0;

        int n = 0;
        ibv_device** list = ibv_get_device_list(&n);
        if (!list) return false;
        ibv_device* dev = nullptr;
        for (int i = 0; i < n; ++i) {
            if (dev_name == ibv_get_device_name(list[i])) { dev = list[i]; break; }
        }
        if (!dev) { ibv_free_device_list(list); return false; }
        ctx = ibv_open_device(dev);
        ibv_free_device_list(list);
        if (!ctx) return false;

        pd = ibv_alloc_pd(ctx);
        if (!pd) return false;
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        tx_mr = ibv_reg_mr(pd, tx, tx_bytes, IBV_ACCESS_LOCAL_WRITE);
        rx_mr = ibv_reg_mr(pd, rx, rx_total_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!cq || !tx_mr || !rx_mr) return false;

        // Stage B W4 (MiaAI-Lab 0111, Apache-2.0): Lockless thread-domain extended verbs
        // (`ibv_alloc_td` + `ibv_alloc_parent_domain` + `ibv_create_qp_ex`) with automatic
        // runtime fallback to standard `ibv_create_qp` / `ibv_post_send` on EOPNOTSUPP.
        // `verbs` decides whether to try them.
        RoceTdQpParams qp_params{};
        qp_params.max_send_wr      = 128u;
        qp_params.max_recv_wr      = 128u;
        qp_params.max_send_sge     = 1u;
        qp_params.max_recv_sge     = 1u;
        qp_params.preferred_inline = verbs.imm_inline_bytes;
        qp_params.fallback_inline  = kRoceTdMinInlineBytes;
        qp_params.inline_limit     = verbs.imm_inline_limit;
        qp_params.max_enomem_retries = verbs.max_enomem_retries;
        qp_params.sq_sig_all       = false;
        qp_params.enable_rdma_write = true;
        qp_params.enable_write_imm  = true;
        if (!qp_td_.init_qp(ctx, pd, cq, cq, qp_params, verbs.thread_domains)) return false;
        qp = qp_td_.qp();

        // Dedicated Direct-MR ring CQ & RC QP (one-sided RDMA_WRITE + inline flag, zero recv reposts).
        // `sq_sig_all = 0` ensures `wr_data` is unsignaled and ONLY the trailing inline `wr_flag`
        // generates a send CQE; `ring_max_inline >= 64` (up to 256 B) guarantees inline 8B flags &
        // small-message fast path via lockless `ibv_wr_rdma_write` when TD is active.
        ring_cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        if (!ring_cq) return false;
        RoceTdQpParams ring_params{};
        ring_params.max_send_wr       = 128u;
        ring_params.max_recv_wr       = 1u;
        ring_params.max_send_sge      = 1u;
        ring_params.max_recv_sge      = 1u;
        ring_params.preferred_inline  = kRoceTdPreferredInlineBytes;
        ring_params.fallback_inline   = kRoceTdMinInlineBytes;
        ring_params.max_enomem_retries = verbs.max_enomem_retries;
        ring_params.sq_sig_all        = false;
        ring_params.enable_rdma_write = true;
        ring_params.enable_write_imm  = false;
        if (!ring_td_.init_qp(ctx, pd, ring_cq, ring_cq, ring_params, verbs.thread_domains)) return false;
        ring_qp = ring_td_.qp();
        ring_max_inline = ring_td_.max_inline_data();
        if (!ring_qp || ring_max_inline < kRoceTdMinInlineBytes) return false;

        ibv_gid gid{};
        if (ibv_query_gid(ctx, 1, gid_idx, &gid) != 0) return false;
        local.qpn = qp->qp_num;
        local.psn = psn;
        local.rkey = rx_mr->rkey;
        local.ring_qpn = ring_qp->qp_num;
        local.vaddr = reinterpret_cast<uint64_t>(rx);
        local.rx_slot_stride = static_cast<uint64_t>(rx_slot_stride);
        local.ring_psn = psn + 0x100u;
        local.ctrl_qpn = 0u;
        local.ctrl_psn = 0u;
        local.ctrl_rkey = 0u;
        local.ctrl_rx_vaddr = 0u;
        std::memcpy(local.gid, gid.raw, 16);

        if (rail == 0u) {
            init_ctrl_channel(psn + 0x200u);
        }
        return true;
    }

    void destroy_ctrl_channel() noexcept {
        ctrl_ready = false;
        if (ctrl_qp) { ibv_destroy_qp(ctrl_qp); ctrl_qp = nullptr; }
        if (ctrl_tx_mr) { ibv_dereg_mr(ctrl_tx_mr); ctrl_tx_mr = nullptr; }
        if (ctrl_rx_mr) { ibv_dereg_mr(ctrl_rx_mr); ctrl_rx_mr = nullptr; }
        if (ctrl_cq) { ibv_destroy_cq(ctrl_cq); ctrl_cq = nullptr; }
        if (ctrl_comp_ch) { ibv_destroy_comp_channel(ctrl_comp_ch); ctrl_comp_ch = nullptr; }
        if (ctrl_tx_buf) { std::free(ctrl_tx_buf); ctrl_tx_buf = nullptr; }
        if (ctrl_rx_ring) { std::free(ctrl_rx_ring); ctrl_rx_ring = nullptr; }
        local.ctrl_qpn = 0u;
        local.ctrl_psn = 0u;
        local.ctrl_rkey = 0u;
        local.ctrl_rx_vaddr = 0u;
    }

    void init_ctrl_channel(uint32_t ctrl_psn) noexcept {
        destroy_ctrl_channel();
        const size_t rx_ring_bytes = ds41::ctrl::kRdmaCtrlRingSlots * ds41::ctrl::kRdmaCtrlSlotBytes;
        if (posix_memalign(reinterpret_cast<void**>(&ctrl_tx_buf), 4096, ds41::ctrl::kRdmaCtrlSlotBytes) != 0 ||
            posix_memalign(reinterpret_cast<void**>(&ctrl_rx_ring), 4096, rx_ring_bytes) != 0) {
            destroy_ctrl_channel();
            return;
        }
        std::memset(ctrl_tx_buf, 0, ds41::ctrl::kRdmaCtrlSlotBytes);
        std::memset(ctrl_rx_ring, 0, rx_ring_bytes);

        ctrl_comp_ch = ibv_create_comp_channel(ctx);
        if (!ctrl_comp_ch) {
            destroy_ctrl_channel();
            return;
        }
        int cflags = fcntl(ctrl_comp_ch->fd, F_GETFL, 0);
        if (cflags >= 0) {
            (void)fcntl(ctrl_comp_ch->fd, F_SETFL, cflags | O_NONBLOCK);
        }
        ctrl_cq = ibv_create_cq(ctx, 256, nullptr, ctrl_comp_ch, 0);
        ctrl_tx_mr = ibv_reg_mr(pd, ctrl_tx_buf, ds41::ctrl::kRdmaCtrlSlotBytes, IBV_ACCESS_LOCAL_WRITE);
        ctrl_rx_mr = ibv_reg_mr(pd, ctrl_rx_ring, rx_ring_bytes,
                                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!ctrl_cq || !ctrl_tx_mr || !ctrl_rx_mr) {
            destroy_ctrl_channel();
            return;
        }
        ibv_qp_init_attr cqia{};
        cqia.send_cq = ctrl_cq;
        cqia.recv_cq = ctrl_cq;
        cqia.qp_type = IBV_QPT_RC;
        cqia.sq_sig_all = 0;
        cqia.cap.max_send_wr = 128;
        cqia.cap.max_recv_wr = 128;
        cqia.cap.max_send_sge = 1;
        cqia.cap.max_recv_sge = 1;
        cqia.cap.max_inline_data = 256;
        ctrl_qp = ibv_create_qp(pd, &cqia);
        if (!ctrl_qp) {
            cqia.cap.max_inline_data = 64;
            ctrl_qp = ibv_create_qp(pd, &cqia);
        }
        if (!ctrl_qp) {
            destroy_ctrl_channel();
            return;
        }
        ctrl_max_inline = cqia.cap.max_inline_data;
        local.ctrl_qpn = ctrl_qp->qp_num;
        local.ctrl_psn = ctrl_psn;
        local.ctrl_rkey = ctrl_rx_mr->rkey;
        local.ctrl_rx_vaddr = reinterpret_cast<uint64_t>(ctrl_rx_ring);
    }

    bool post_ctrl_recv() noexcept {
        if (!ctrl_qp) return false;
        ibv_recv_wr rwr{}, *bad = nullptr;
        rwr.wr_id = 1;
        return ibv_post_recv(ctrl_qp, &rwr, &bad) == 0;
    }

    bool post_recv() {
        ibv_recv_wr rwr{}, *bad = nullptr;
        rwr.wr_id = 1;
        return ibv_post_recv(qp, &rwr, &bad) == 0;
    }

    bool bring_up(const QpInfo& rem, int gid_idx, uint8_t traffic_class) {
        remote = rem;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            return false;
        for (int i = 0; i < 64; ++i) if (!post_recv()) return false;

        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_1024;
        attr.dest_qp_num = rem.qpn;
        attr.rq_psn = rem.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.traffic_class = traffic_class;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        if (ibv_modify_qp(qp, &attr,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            return false;

        const uint8_t qp_timeout = DualRailRoceLink::resolve_qp_timeout_env();
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = qp_timeout;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local.psn;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(qp, &attr,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return false;
        }

        // Bring up dedicated Direct-MR ring QP (INIT -> RTR -> RTS, zero Recv WRs needed)
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(ring_qp, &attr,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = IBV_MTU_1024;
        attr.dest_qp_num = rem.ring_qpn;
        attr.rq_psn = rem.ring_psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.traffic_class = traffic_class;
        std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
        if (ibv_modify_qp(ring_qp, &attr,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            return false;
        }
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = qp_timeout;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local.ring_psn;
        attr.max_rd_atomic = 1;
        if (ibv_modify_qp(ring_qp, &attr,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return false;
        }

        // Bring up optional Rail-0 dedicated RDMA control QP (graceful fallback if unavailable)
        ctrl_ready = false;
        if (rail_id == 0u && ctrl_qp && rem.ctrl_qpn != 0u && rem.ctrl_rx_vaddr != 0u) {
            bool ctrl_ok = true;
            std::memset(&attr, 0, sizeof(attr));
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = 1;
            attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
            if (ibv_modify_qp(ctrl_qp, &attr,
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                ctrl_ok = false;
            }
            for (uint32_t i = 0u; ctrl_ok && i < ds41::ctrl::kRdmaCtrlRingSlots; ++i) {
                if (!post_ctrl_recv()) ctrl_ok = false;
            }
            if (ctrl_ok) {
                std::memset(&attr, 0, sizeof(attr));
                attr.qp_state = IBV_QPS_RTR;
                attr.path_mtu = IBV_MTU_1024;
                attr.dest_qp_num = rem.ctrl_qpn;
                attr.rq_psn = rem.ctrl_psn;
                attr.max_dest_rd_atomic = 1;
                attr.min_rnr_timer = 12;
                attr.ah_attr.is_global = 1;
                attr.ah_attr.port_num = 1;
                attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
                attr.ah_attr.grh.hop_limit = 1;
                attr.ah_attr.grh.traffic_class = traffic_class;
                std::memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
                if (ibv_modify_qp(ctrl_qp, &attr,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                    ctrl_ok = false;
                }
            }
            if (ctrl_ok) {
                std::memset(&attr, 0, sizeof(attr));
                attr.qp_state = IBV_QPS_RTS;
                attr.timeout = qp_timeout;
                attr.retry_cnt = 7;
                attr.rnr_retry = 7;
                attr.sq_psn = local.ctrl_psn;
                attr.max_rd_atomic = 1;
                if (ibv_modify_qp(ctrl_qp, &attr,
                        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                    ctrl_ok = false;
                }
            }
            if (ctrl_ok) {
                ctrl_ready = true;
            } else {
                destroy_ctrl_channel();
            }
        }
        return true;
    }

    bool post_write_imm(uint8_t* base_tx, size_t offset, size_t len,
                        uint32_t wire_gen, size_t total_nbytes, bool dual_rail) {
        if (offset + len > remote.rx_slot_stride) return false;
        const uint32_t imm_tag = encode_imm_tag(wire_gen, total_nbytes, dual_rail, rail_id);
        const uint32_t chunk_len = static_cast<uint32_t>(len);
        const uint64_t remote_slot_off = static_cast<uint64_t>(wire_gen & 1u) * remote.rx_slot_stride;
        RoceTdWriteImmReq req{};
        req.local_addr  = reinterpret_cast<uint64_t>(base_tx + offset);
        req.local_lkey  = tx_mr->lkey;
        req.remote_addr = remote.vaddr + remote_slot_off + static_cast<uint64_t>(offset);
        req.remote_rkey = remote.rkey;
        req.length      = chunk_len;
        req.imm_data_be = htonl(imm_tag);
        req.wr_id       = encode_send_wr_id(imm_tag, chunk_len);
        req.signaled    = true;
        return qp_td_.post_rdma_write_imm(req);
    }

    bool wait_both(uint32_t wire_gen, size_t expected_chunk, size_t total_nbytes,
                   bool dual_rail, int timeout_ms = 5000,
                   const std::chrono::steady_clock::time_point* post_tp = nullptr,
                   HopSkewSample* skew_out = nullptr) {
        const uint32_t expected_imm = encode_imm_tag(wire_gen, total_nbytes, dual_rail, rail_id);
        const uint32_t expected_len = static_cast<uint32_t>(expected_chunk);
        const uint64_t expected_wr_id = encode_send_wr_id(expected_imm, expected_len);
        bool got_s = false;
        bool got_r = false;
        if (skew_out) {
            *skew_out = HopSkewSample{};
        }

        // Consume a single early receive completion buffered during the previous send-wait
        // (valid under 2-slot double buffering because generation N+1 writes into slot (N+1)&1).
        if (has_pending_r) {
            has_pending_r = false;
            if (!pending_r_has_imm || pending_r_imm != expected_imm || pending_r_len != expected_len) {
                return false;
            }
            got_r = true;
            if (skew_out) {
                skew_out->early_recv = true;
                skew_out->post_to_recv_us = 0.0;
            }
        }

        ibv_wc wcs[2]{};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t empty_polls = 0u;
        while (!got_s || !got_r) {
            const int want = (!got_s && !got_r) ? 2 : 1;
            int n = ibv_poll_cq(cq, want, wcs);
            if (n < 0) return false;
            if (n == 0) {
                if ((++empty_polls & 4095u) == 0u) {
                    if (std::chrono::steady_clock::now() > deadline) return false;
                }
                continue;
            }
            empty_polls = 0u;
            const auto poll_tp = (post_tp && skew_out) ? std::chrono::steady_clock::now()
                                                       : std::chrono::steady_clock::time_point{};
            for (int k = 0; k < n; ++k) {
                const ibv_wc& wc = wcs[k];
                if (wc.status != IBV_WC_SUCCESS) return false;
                if (wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    if (!post_recv()) return false;
                    const bool has_imm = (wc.wc_flags & IBV_WC_WITH_IMM) != 0;
                    const uint32_t got_imm = ntohl(wc.imm_data);
                    if (!got_r) {
                        if (!has_imm || got_imm != expected_imm || wc.byte_len != expected_len) {
                            return false;
                        }
                        got_r = true;
                        if (post_tp && skew_out) {
                            skew_out->post_to_recv_us =
                                std::chrono::duration<double, std::micro>(poll_tp - *post_tp).count();
                        }
                    } else {
                        // At most 1 lookahead receive (the opposite double-buffer slot for wire_gen + 1)
                        // may arrive before our local send completion is polled.
                        if (has_pending_r) return false;
                        const uint32_t next_gen = (wire_gen + 1u) & kWireGenMask;
                        if (!has_imm || (got_imm & kWireGenMask) != next_gen || ((got_imm >> 31) & 1u) != (rail_id & 1u)) {
                            return false;
                        }
                        has_pending_r = true;
                        pending_r_has_imm = has_imm;
                        pending_r_imm = got_imm;
                        pending_r_len = wc.byte_len;
                    }
                } else if (wc.opcode == IBV_WC_RDMA_WRITE) {
                    if (got_s || wc.wr_id != expected_wr_id) return false;
                    got_s = true;
                    if (post_tp && skew_out) {
                        skew_out->post_to_send_us =
                            std::chrono::duration<double, std::micro>(poll_tp - *post_tp).count();
                    }
                } else {
                    return false;
                }
            }
        }
        if (skew_out) skew_out->valid = true;
        return true;
    }

    bool register_slab(void* slab_ptr, size_t slab_bytes, uint32_t* rkey_out) {
        deregister_slab();
        if (!pd || !slab_ptr || slab_bytes == 0u) return false;
        slab_mr = ibv_reg_mr(pd, slab_ptr, slab_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!slab_mr) return false;
        slab_local_vaddr = reinterpret_cast<uint64_t>(slab_ptr);
        slab_local_bytes = slab_bytes;
        if (rkey_out) *rkey_out = slab_mr->rkey;
        return true;
    }

    void bind_remote_slab(uint64_t vaddr, size_t bytes, uint32_t rkey) noexcept {
        slab_remote_vaddr = vaddr;
        slab_remote_bytes = bytes;
        slab_remote_rkey  = rkey;
    }

    void deregister_slab() noexcept {
        if (slab_mr) {
            (void)ibv_dereg_mr(slab_mr);
            slab_mr = nullptr;
        }
        slab_local_vaddr  = 0;
        slab_local_bytes  = 0;
        slab_remote_vaddr = 0;
        slab_remote_bytes = 0;
        slab_remote_rkey  = 0;
    }

    bool post_direct_write_with_flag(
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_val,
        uint64_t wr_id
    ) {
        if (!ring_qp || !slab_mr || slab_remote_vaddr == 0u) return false;
        if (remote_flag_off + sizeof(uint64_t) > slab_remote_bytes) return false;
        if (data_bytes > 0u) {
            if (data_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                local_data_off > slab_local_bytes || data_bytes > slab_local_bytes - local_data_off ||
                remote_data_off > slab_remote_bytes || data_bytes > slab_remote_bytes - remote_data_off) {
                return false;
            }
        }
        RoceTdWriteWithFlagReq req{};
        req.local_data_addr  = slab_local_vaddr + static_cast<uint64_t>(local_data_off);
        req.local_data_lkey  = slab_mr->lkey;
        req.remote_data_addr = slab_remote_vaddr + static_cast<uint64_t>(remote_data_off);
        req.data_bytes       = data_bytes;
        req.remote_flag_addr = slab_remote_vaddr + static_cast<uint64_t>(remote_flag_off);
        req.flag_val         = flag_val;
        req.remote_rkey      = slab_remote_rkey;
        req.wr_id            = wr_id;
        return ring_td_.post_rdma_write_with_flag(
            req, nullptr, &RailState::drain_ring_cq_trampoline, this);
    }

    int poll_direct_send_cq(uint64_t* wr_ids_out, int max_cqes) {
        if (!ring_cq || max_cqes <= 0 || !wr_ids_out) return 0;
        if (ring_cq_err) return -1;
        int out_n = 0;
        while (out_n < max_cqes && ring_drained_count > 0u) {
            wr_ids_out[out_n++] = ring_drained_ids[ring_drained_head];
            ring_drained_head = (ring_drained_head + 1u) & (kRingDrainedCap - 1u);
            --ring_drained_count;
        }
        if (out_n >= max_cqes) return out_n;
        ibv_wc wcs[16]{};
        const int rem = max_cqes - out_n;
        const int want = (rem < 16) ? rem : 16;
        const int n = ibv_poll_cq(ring_cq, want, wcs);
        if (n < 0) {
            ring_cq_err = true;
            return -1;
        }
        for (int i = 0; i < n; ++i) {
            if (wcs[i].status != IBV_WC_SUCCESS) {
                ring_cq_err = true;
                return -1;
            }
            wr_ids_out[out_n++] = wcs[i].wr_id;
        }
        return out_n;
    }

    bool post_ctrl_send(const void* data, size_t nbytes, uint32_t seq) noexcept {
        if (!ctrl_ready || !ctrl_qp || !data || nbytes == 0u ||
            nbytes > ds41::ctrl::kRdmaCtrlMaxPayloadBytes) {
            return false;
        }
        const bool use_inline = (nbytes <= static_cast<size_t>(ctrl_max_inline));
        ibv_sge sge{};
        if (use_inline) {
            sge.addr   = reinterpret_cast<uint64_t>(data);
            sge.length = static_cast<uint32_t>(nbytes);
            sge.lkey   = 0u;
        } else {
            std::memcpy(ctrl_tx_buf, data, nbytes);
            sge.addr   = reinterpret_cast<uint64_t>(ctrl_tx_buf);
            sge.length = static_cast<uint32_t>(nbytes);
            sge.lkey   = ctrl_tx_mr->lkey;
        }
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id      = static_cast<uint64_t>(seq);
        wr.sg_list    = &sge;
        wr.num_sge    = 1;
        wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = static_cast<unsigned int>(IBV_SEND_SIGNALED) |
                        (use_inline ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.imm_data   = htonl(seq);
        wr.wr.rdma.remote_addr = remote.ctrl_rx_vaddr + static_cast<uint64_t>(ds41::ctrl::rdma_ctrl_slot_offset(seq));
        wr.wr.rdma.rkey        = remote.ctrl_rkey;
        return ibv_post_send(ctrl_qp, &wr, &bad) == 0;
    }

    bool wait_ctrl_send(uint32_t expected_seq, int timeout_ms) noexcept {
        if (!ctrl_ready || !ctrl_cq) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t empty_polls = 0u;
        ibv_wc wc{};
        for (;;) {
            const int n = ibv_poll_cq(ctrl_cq, 1, &wc);
            if (n < 0) return false;
            if (n == 0) {
                if ((++empty_polls & 4095u) == 0u) {
                    if (std::chrono::steady_clock::now() > deadline) return false;
                }
                continue;
            }
            if (wc.status != IBV_WC_SUCCESS ||
                wc.opcode != IBV_WC_RDMA_WRITE ||
                wc.wr_id != static_cast<uint64_t>(expected_seq)) {
                return false;
            }
            return true;
        }
    }

    int try_poll_ctrl_recv(uint32_t expected_seq, const uint8_t** data_out, size_t* len_out) noexcept {
        if (!ctrl_ready || !ctrl_cq || !data_out || !len_out) return -1;
        ibv_wc wc{};
        const int n = ibv_poll_cq(ctrl_cq, 1, &wc);
        if (n < 0) return -1;
        if (n == 0) return 0;
        if (wc.status != IBV_WC_SUCCESS ||
            wc.opcode != IBV_WC_RECV_RDMA_WITH_IMM ||
            (wc.wc_flags & IBV_WC_WITH_IMM) == 0) {
            return -1;
        }
        if (!post_ctrl_recv()) return -1;
        const uint32_t got_seq = ntohl(wc.imm_data);
        if (got_seq != expected_seq ||
            wc.byte_len == 0u ||
            wc.byte_len > static_cast<uint32_t>(ds41::ctrl::kRdmaCtrlMaxPayloadBytes)) {
            return -1;
        }
        *data_out = ctrl_rx_ring + ds41::ctrl::rdma_ctrl_slot_offset(got_seq);
        *len_out  = static_cast<size_t>(wc.byte_len);
        return 1;
    }

    bool arm_ctrl_recv_notify() noexcept {
        if (!ctrl_ready || !ctrl_cq) return false;
        return ibv_req_notify_cq(ctrl_cq, 0) == 0;
    }

    void ack_ctrl_recv_events() noexcept {
        if (!ctrl_comp_ch || !ctrl_cq) return;
        unsigned int acked = 0u;
        ibv_cq* ev_cq = nullptr;
        void* ev_ctx = nullptr;
        while (ibv_get_cq_event(ctrl_comp_ch, &ev_cq, &ev_ctx) == 0) {
            if (ev_cq == ctrl_cq) ++acked;
        }
        if (acked > 0u) {
            ibv_ack_cq_events(ctrl_cq, acked);
        }
    }

    void destroy() {
        destroy_ctrl_channel();
        // Strict reverse-order teardown (`qp -> cq -> parent_pd -> td -> base_pd -> ctx`)
        // to prevent mlx5 EBUSY or leaks when thread domains are active (MiaAI-Lab 0111).
        ring_td_.destroy_qp();
        ring_qp = nullptr;
        deregister_slab();
        if (ring_cq) { ibv_destroy_cq(ring_cq); ring_cq = nullptr; }
        ring_td_.destroy_domains();

        qp_td_.destroy_qp();
        qp = nullptr;
        if (tx_mr) { ibv_dereg_mr(tx_mr); tx_mr = nullptr; }
        if (rx_mr) { ibv_dereg_mr(rx_mr); rx_mr = nullptr; }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        qp_td_.destroy_domains();

        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
        has_pending_r = false;
        ring_drained_head = 0u;
        ring_drained_count = 0u;
        ring_cq_err = false;
    }
};

static int resolve_rdma_setup_timeout_ms() noexcept {
    int timeout_ms = 180000; // 180s default setup budget across accept + QP exchange + ready barrier
    if (const char* env = std::getenv("DS41_RDMA_SETUP_TIMEOUT_MS")) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end && end != env && *end == '\0' && v >= 1000L && v <= 600000L) {
            timeout_ms = static_cast<int>(v);
        }
    }
    return timeout_ms;
}

static int remaining_setup_ms(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (ms <= 0) return 1;
    return (ms > 600000) ? 600000 : static_cast<int>(ms);
}

static bool poll_fd_until(int fd, short events, std::chrono::steady_clock::time_point deadline) noexcept {
    for (;;) {
        const int rem = remaining_setup_ms(deadline);
        if (rem <= 0) return false;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = events;
        const int rc = ::poll(&pfd, 1, rem);
        if (rc > 0) {
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & events)) return false;
            return true;
        }
        if (rc == 0) return false;
        if (errno == EINTR) continue;
        return false;
    }
}

static void apply_socket_timeouts(int fd, std::chrono::steady_clock::time_point deadline) noexcept {
    const int rem = remaining_setup_ms(deadline);
    const int bounded_ms = (rem > 0) ? rem : 1;
    struct timeval tv{};
    tv.tv_sec = bounded_ms / 1000;
    tv.tv_usec = (bounded_ms % 1000) * 1000;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static int tcp_open(const DualRailConfig& cfg, std::chrono::steady_clock::time_point deadline) {
    int fd = -1;
    if (cfg.is_server) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) return -1;
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        const int flags = fcntl(s, F_GETFL, 0);
        if (flags >= 0) (void)fcntl(s, F_SETFL, flags | O_NONBLOCK);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        if (!cfg.local_ip.empty() &&
            (inet_pton(AF_INET, cfg.local_ip.c_str(), &a.sin_addr) != 1 || a.sin_addr.s_addr == INADDR_ANY)) {
            close(s);
            return -1;
        }
        a.sin_port = htons(static_cast<uint16_t>(cfg.tcp_port));
        if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || listen(s, 1) != 0) { close(s); return -1; }
        while (fd < 0) {
            if (!poll_fd_until(s, POLLIN, deadline)) {
                std::fprintf(stderr, "[ds41_rdma] tcp_open accept timed out on port %d\n", cfg.tcp_port);
                break;
            }
            fd = accept(s, nullptr, nullptr);
            if (fd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) continue;
                break;
            }
        }
        close(s);
        if (fd >= 0) {
            const int cflags = fcntl(fd, F_GETFL, 0);
            if (cflags >= 0 && (cflags & O_NONBLOCK)) (void)fcntl(fd, F_SETFL, cflags & ~O_NONBLOCK);
            apply_socket_timeouts(fd, deadline);
        }
    } else {
        for (int t = 0; t < 50 && std::chrono::steady_clock::now() < deadline; ++t) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { usleep(100000); continue; }
            const int flags = fcntl(fd, F_GETFL, 0);
            if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<uint16_t>(cfg.tcp_port));
            if (inet_pton(AF_INET, cfg.peer_ip.c_str(), &a.sin_addr) != 1) {
                close(fd);
                return -1;
            }
            int rc = connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a));
            if (rc < 0 && errno == EINPROGRESS) {
                if (poll_fd_until(fd, POLLOUT, deadline)) {
                    int so_err = 0;
                    socklen_t slen = sizeof(so_err);
                    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                        rc = 0;
                    }
                }
            }
            if (rc == 0) {
                if (flags >= 0) (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
                apply_socket_timeouts(fd, deadline);
                break;
            }
            close(fd); fd = -1;
            if (std::chrono::steady_clock::now() >= deadline) break;
            usleep(100000);
        }
    }
    return fd;
}

static bool tcp_xchg(int fd, const void* tx, void* rx, size_t n, std::chrono::steady_clock::time_point deadline) {
    apply_socket_timeouts(fd, deadline);
    size_t sent = 0;
    while (sent < n) {
        if (!poll_fd_until(fd, POLLOUT, deadline)) return false;
        ssize_t w = ::send(fd, static_cast<const char*>(tx) + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += static_cast<size_t>(w);
    }
    size_t got = 0;
    while (got < n) {
        if (!poll_fd_until(fd, POLLIN, deadline)) return false;
        ssize_t r = ::recv(fd, static_cast<char*>(rx) + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static void reduce_bf16_sum_into_rx(const uint8_t* tx, uint8_t* rx, size_t nbytes) {
    const size_t elems = nbytes / sizeof(uint16_t);
    for (size_t i = 0; i < elems; ++i) {
        uint16_t a = 0;
        uint16_t b = 0;
        std::memcpy(&a, tx + i * sizeof(uint16_t), sizeof(uint16_t));
        std::memcpy(&b, rx + i * sizeof(uint16_t), sizeof(uint16_t));
        uint16_t out = float_to_bf16_rn(bf16_to_float(a) + bf16_to_float(b));
        std::memcpy(rx + i * sizeof(uint16_t), &out, sizeof(uint16_t));
    }
}

DualRailRoceLink::~DualRailRoceLink() { disconnect(); }

bool DualRailRoceLink::connect(const DualRailConfig& cfg) {
    disconnect();
    if (cfg.buf_bytes == 0 ||
        cfg.buf_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        cfg.buf_bytes > (std::numeric_limits<size_t>::max() / 2) - 4096) {
        return false;
    }
    buf_bytes_ = cfg.buf_bytes;
    rx_slot_stride_ = (buf_bytes_ + 4095u) & ~size_t(4095u);
    const size_t rx_total_bytes = rx_slot_stride_ * 2u;
    stripe_thresh_ = cfg.stripe_threshold;
    wire_gen_ = 0;
    last_wire_gen_ = 0;
    last_wire_seq_ = 0;
    last_rx_slot_ = 0;
    poisoned_ = false;
    in_flight_ = false;
    in_flight_dual_ = false;
    in_flight_nbytes_ = 0;
    in_flight_gen_ = 0;
    in_flight_seq_ = 0;
    last_skew_ = HopSkewSample{};
    profile_skew_ = false;
    if (const char* ps = std::getenv("DS41_PROFILE_SKEW")) {
        profile_skew_ = (std::atoi(ps) != 0);
    }

    const RoceVerbsPolicy verbs = roce_verbs_policy(std::getenv("DS41_ROCE_TD_VERBS"), cfg.world_size);
    uint32_t base_psn = cfg.is_server ? 0x1000u : 0x2000u;
    bool mr_ready = false;

    // Try caller-supplied custom allocator (e.g. cudaHostAllocMapped for GPU-direct MRs) first,
    // cleanly falling back to posix_memalign if allocation or ibv_reg_mr fails.
    if (cfg.alloc_fn && cfg.free_fn) {
        tx_buf_ = static_cast<uint8_t*>(cfg.alloc_fn(buf_bytes_));
        rx_buf_ = static_cast<uint8_t*>(cfg.alloc_fn(rx_total_bytes));
        if (tx_buf_ && rx_buf_) {
            free_fn_ = cfg.free_fn;
            used_custom_alloc_ = true;
            std::memset(tx_buf_, cfg.is_server ? 0x33 : 0x55, buf_bytes_);
            std::memset(rx_buf_, 0, rx_total_bytes);
            r0_ = new RailState();
            r1_ = new RailState();
            if (r0_->init(cfg.rail0_dev, cfg.gid_idx, 0u, tx_buf_, buf_bytes_, rx_buf_, rx_total_bytes, rx_slot_stride_, base_psn + 1, verbs) &&
                r1_->init(cfg.rail1_dev, cfg.gid_idx, 1u, tx_buf_, buf_bytes_, rx_buf_, rx_total_bytes, rx_slot_stride_, base_psn + 2, verbs)) {
                mr_ready = true;
            } else {
                r0_->destroy(); delete r0_; r0_ = nullptr;
                r1_->destroy(); delete r1_; r1_ = nullptr;
                free_fn_(tx_buf_); tx_buf_ = nullptr;
                free_fn_(rx_buf_); rx_buf_ = nullptr;
                free_fn_ = nullptr;
                used_custom_alloc_ = false;
            }
        } else {
            if (tx_buf_) { cfg.free_fn(tx_buf_); tx_buf_ = nullptr; }
            if (rx_buf_) { cfg.free_fn(rx_buf_); rx_buf_ = nullptr; }
        }
    }

    if (!mr_ready) {
        if (posix_memalign(reinterpret_cast<void**>(&tx_buf_), 4096, buf_bytes_) != 0) {
            disconnect();
            return false;
        }
        if (posix_memalign(reinterpret_cast<void**>(&rx_buf_), 4096, rx_total_bytes) != 0) {
            disconnect();
            return false;
        }
        std::memset(tx_buf_, cfg.is_server ? 0x33 : 0x55, buf_bytes_);
        std::memset(rx_buf_, 0, rx_total_bytes);

        r0_ = new RailState();
        r1_ = new RailState();
        if (!r0_->init(cfg.rail0_dev, cfg.gid_idx, 0u, tx_buf_, buf_bytes_, rx_buf_, rx_total_bytes, rx_slot_stride_, base_psn + 1, verbs) ||
            !r1_->init(cfg.rail1_dev, cfg.gid_idx, 1u, tx_buf_, buf_bytes_, rx_buf_, rx_total_bytes, rx_slot_stride_, base_psn + 2, verbs)) {
            disconnect();
            return false;
        }
    }

    const auto setup_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(resolve_rdma_setup_timeout_ms());
    int sock = tcp_open(cfg, setup_deadline);
    if (sock < 0) {
        disconnect();
        return false;
    }
    DualRailExchange l_ex{r0_->local, r1_->local}, r_ex{};
    if (!tcp_xchg(sock, &l_ex, &r_ex, sizeof(l_ex), setup_deadline)) {
        close(sock);
        disconnect();
        return false;
    }
    if (r_ex.r0.rx_slot_stride < buf_bytes_ || r_ex.r1.rx_slot_stride < buf_bytes_) {
        close(sock);
        disconnect();
        return false;
    }

    const uint8_t traffic_class = resolve_traffic_class_env(/*warn_on_invalid=*/true);
    if (!r0_->bring_up(r_ex.r0, cfg.gid_idx, traffic_class) ||
        !r1_->bring_up(r_ex.r1, cfg.gid_idx, traffic_class)) {
        close(sock);
        disconnect();
        return false;
    }
    uint32_t rdy = 0x52445932u, rdy_rx = 0;
    bool ok = tcp_xchg(sock, &rdy, &rdy_rx, sizeof(rdy), setup_deadline);
    close(sock);
    if (!ok || rdy_rx != 0x52445932u) {
        disconnect();
        return false;
    }
    return true;
}

void DualRailRoceLink::disconnect() {
    if (r0_) { r0_->destroy(); delete r0_; r0_ = nullptr; }
    if (r1_) { r1_->destroy(); delete r1_; r1_ = nullptr; }
    if (tx_buf_) {
        if (free_fn_) free_fn_(tx_buf_); else std::free(tx_buf_);
        tx_buf_ = nullptr;
    }
    if (rx_buf_) {
        if (free_fn_) free_fn_(rx_buf_); else std::free(rx_buf_);
        rx_buf_ = nullptr;
    }
    free_fn_ = nullptr;
    used_custom_alloc_ = false;
    direct_slab_ready_ = false;
    local_slab_checksum_ = 0;
    buf_bytes_ = 0;
    rx_slot_stride_ = 0;
    wire_gen_ = 0;
    last_wire_gen_ = 0;
    last_wire_seq_ = 0;
    last_rx_slot_ = 0;
    poisoned_ = false;
    in_flight_ = false;
    in_flight_dual_ = false;
    in_flight_nbytes_ = 0;
    in_flight_gen_ = 0;
    in_flight_seq_ = 0;
    last_skew_ = HopSkewSample{};
}

bool DualRailRoceLink::post_exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail) {
    if (poisoned_ || in_flight_ || !r0_ || !r1_ || !tx_buf_ || !rx_buf_) return false;
    if (nbytes == 0 || nbytes > buf_bytes_ ||
        nbytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false; // Audit P1-09 bounds guard
    }
    const uint32_t gen = wire_gen_;
    size_t r0_len = 0u, r1_len = 0u;
    const bool dual = dual_rail_split_bytes(nbytes, stripe_thresh_, force_dual_rail, r0_len, r1_len);
    if (profile_skew_) {
        post_tp_ = std::chrono::steady_clock::now();
    }
    if (!dual) {
        // <= 16 KiB (kSingleRailThresholdBytes) and not forced dual-rail: stay on Rail 0
        if (!r0_->post_write_imm(tx_buf_, 0, r0_len, gen, nbytes, false)) {
            poisoned_ = true;
            return false;
        }
    } else {
        // 50/50 balanced striping across Rail 0 (rocep1s0f0) and Rail 1 (roceP2p1s0f0) simultaneously
        if (!r0_->post_write_imm(tx_buf_, 0, r0_len, gen, nbytes, true)) {
            poisoned_ = true;
            return false;
        }
        if (!r1_->post_write_imm(tx_buf_, r0_len, r1_len, gen, nbytes, true)) {
            poisoned_ = true;
            return false;
        }
    }
    in_flight_ = true;
    in_flight_dual_ = dual;
    in_flight_nbytes_ = nbytes;
    in_flight_gen_ = gen;
    in_flight_seq_ = seq;
    return true;
}

bool DualRailRoceLink::wait_exchange_full_duplex() {
    if (poisoned_ || !in_flight_ || !r0_ || !r1_) return false;
    in_flight_ = false;
    const uint32_t gen = in_flight_gen_;
    const size_t nbytes = in_flight_nbytes_;
    const bool dual = in_flight_dual_;
    const std::chrono::steady_clock::time_point* post_ptr = profile_skew_ ? &post_tp_ : nullptr;
    if (!dual) {
        HopSkewSample s0{};
        if (!r0_->wait_both(gen, nbytes, nbytes, false, 5000, post_ptr, profile_skew_ ? &s0 : nullptr)) {
            poisoned_ = true;
            return false;
        }
        if (profile_skew_) last_skew_ = s0;
    } else {
        const size_t half = nbytes / 2;
        const size_t rem  = nbytes - half;
        HopSkewSample s0{};
        HopSkewSample s1{};
        if (!r0_->wait_both(gen, half, nbytes, true, 5000, post_ptr, profile_skew_ ? &s0 : nullptr) ||
            !r1_->wait_both(gen, rem, nbytes, true, 5000, post_ptr, profile_skew_ ? &s1 : nullptr)) {
            poisoned_ = true;
            return false;
        }
        if (profile_skew_) {
            HopSkewSample comb{};
            comb.post_to_recv_us = (s0.post_to_recv_us > s1.post_to_recv_us) ? s0.post_to_recv_us : s1.post_to_recv_us;
            comb.post_to_send_us = (s0.post_to_send_us > s1.post_to_send_us) ? s0.post_to_send_us : s1.post_to_send_us;
            comb.early_recv = s0.early_recv && s1.early_recv;
            comb.valid = s0.valid && s1.valid;
            last_skew_ = comb;
        }
    }
    wire_gen_ = (gen + 1u) & kWireGenMask;
    last_wire_gen_ = gen;
    last_wire_seq_ = in_flight_seq_;
    last_rx_slot_ = gen & 1u;
    return true;
}

bool DualRailRoceLink::exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail) {
    return post_exchange_full_duplex(nbytes, seq, force_dual_rail) && wait_exchange_full_duplex();
}

bool DualRailRoceLink::allreduce_direct_wire_bf16(size_t nbytes, uint32_t seq) {
    if (poisoned_ || !r0_ || !r1_ || !tx_buf_ || !rx_buf_) return false;
    if (nbytes == 0 || nbytes > buf_bytes_ || (nbytes & 1u) != 0) return false;
    if (!exchange_full_duplex(nbytes, seq)) return false;
    reduce_bf16_sum_into_rx(tx_buf_, rx_buf(), nbytes);
    return true;
}

bool DualRailRoceLink::register_direct_slab(
    void* slab_ptr, size_t slab_bytes, uint64_t layout_checksum, DirectSlabMrInfo* local_info_out
) {
    deregister_direct_slab();
    if (poisoned_ || !r0_ || !r1_ || !slab_ptr || slab_bytes == 0u || !local_info_out) {
        return false;
    }
    uint32_t rkey0 = 0u;
    uint32_t rkey1 = 0u;
    if (!r0_->register_slab(slab_ptr, slab_bytes, &rkey0) ||
        !r1_->register_slab(slab_ptr, slab_bytes, &rkey1)) {
        deregister_direct_slab();
        return false;
    }
    local_slab_checksum_ = layout_checksum;
    local_info_out->vaddr           = reinterpret_cast<uint64_t>(slab_ptr);
    local_info_out->slab_bytes      = static_cast<uint64_t>(slab_bytes);
    local_info_out->rkey0           = rkey0;
    local_info_out->rkey1           = rkey1;
    local_info_out->layout_checksum = layout_checksum;
    return true;
}

bool DualRailRoceLink::bind_remote_direct_slab(const DirectSlabMrInfo& remote_info) {
    direct_slab_ready_ = false;
    if (poisoned_ || !r0_ || !r1_ || !r0_->slab_mr || !r1_->slab_mr) return false;
    if (remote_info.vaddr == 0u || remote_info.slab_bytes == 0u ||
        remote_info.slab_bytes != static_cast<uint64_t>(r0_->slab_local_bytes) ||
        remote_info.layout_checksum != local_slab_checksum_) {
        return false;
    }
    r0_->bind_remote_slab(remote_info.vaddr, static_cast<size_t>(remote_info.slab_bytes), remote_info.rkey0);
    r1_->bind_remote_slab(remote_info.vaddr, static_cast<size_t>(remote_info.slab_bytes), remote_info.rkey1);
    direct_slab_ready_ = true;
    return true;
}

void DualRailRoceLink::deregister_direct_slab() {
    direct_slab_ready_ = false;
    local_slab_checksum_ = 0;
    if (r0_) r0_->deregister_slab();
    if (r1_) r1_->deregister_slab();
}

bool DualRailRoceLink::post_direct_write_with_flag(
    uint32_t rail,
    size_t local_data_off,
    size_t remote_data_off,
    size_t data_bytes,
    size_t remote_flag_off,
    uint64_t flag_val,
    uint64_t wr_id
) {
    if (poisoned_ || !direct_slab_ready_ || !r0_ || !r1_) return false;
    RailState* rs = (rail == 0u) ? r0_ : ((rail == 1u) ? r1_ : nullptr);
    if (!rs) return false;
    if (!rs->post_direct_write_with_flag(local_data_off, remote_data_off, data_bytes,
                                         remote_flag_off, flag_val, wr_id)) {
        poisoned_ = true;
        return false;
    }
    return true;
}

int DualRailRoceLink::poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
    if (poisoned_ || !direct_slab_ready_ || !r0_ || !r1_) return -1;
    RailState* rs = (rail == 0u) ? r0_ : ((rail == 1u) ? r1_ : nullptr);
    if (!rs) return -1;
    const int n = rs->poll_direct_send_cq(wr_ids_out, max_cqes);
    if (n < 0) poisoned_ = true;
    return n;
}

bool DualRailRoceLink::ctrl_ready() const noexcept {
    return !poisoned_ && r0_ != nullptr && r0_->ctrl_ready;
}

int DualRailRoceLink::ctrl_comp_fd() const noexcept {
    return (r0_ && r0_->ctrl_ready && r0_->ctrl_comp_ch) ? r0_->ctrl_comp_ch->fd : -1;
}

bool DualRailRoceLink::post_ctrl_send(const void* data, size_t nbytes, uint32_t seq) {
    if (poisoned_ || !r0_ || !r0_->ctrl_ready) return false;
    if (!r0_->post_ctrl_send(data, nbytes, seq)) {
        poisoned_ = true;
        return false;
    }
    return true;
}

bool DualRailRoceLink::wait_ctrl_send(uint32_t expected_seq, int timeout_ms) {
    if (poisoned_ || !r0_ || !r0_->ctrl_ready) return false;
    if (!r0_->wait_ctrl_send(expected_seq, timeout_ms)) {
        poisoned_ = true;
        return false;
    }
    return true;
}

int DualRailRoceLink::try_poll_ctrl_recv(uint32_t expected_seq, const uint8_t** data_out, size_t* len_out) {
    if (poisoned_ || !r0_ || !r0_->ctrl_ready) return -1;
    const int rc = r0_->try_poll_ctrl_recv(expected_seq, data_out, len_out);
    if (rc < 0) poisoned_ = true;
    return rc;
}

bool DualRailRoceLink::arm_ctrl_recv_notify() {
    if (poisoned_ || !r0_ || !r0_->ctrl_ready) return false;
    return r0_->arm_ctrl_recv_notify();
}

void DualRailRoceLink::ack_ctrl_recv_events() {
    if (r0_) r0_->ack_ctrl_recv_events();
}

bool DualRailRoceLink::sp_reduce_scatter_direct_wire(size_t nbytes, uint32_t seq) {
    if (poisoned_ || !r0_ || !r1_ || !tx_buf_ || !rx_buf_) return false;
    if (nbytes == 0 || nbytes > buf_bytes_ || (nbytes & 1u) != 0) return false;
    if (!exchange_full_duplex(nbytes, seq)) return false;
    reduce_bf16_sum_into_rx(tx_buf_, rx_buf(), nbytes);
    return true;
}

} // namespace ds41::comm
