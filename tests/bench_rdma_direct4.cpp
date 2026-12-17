// ============================================================================
// tests/bench_rdma_direct4.cpp — Live 200G ConnectX-7 RoCE Direct-4 Transport
//                                Microbenchmark (libibverbs, RDMA_WRITE_WITH_IMM)
//
// Benchmarks exact TP4 AllReduce payload sizes across real 200G RoCE rails:
//   M=1  (5120 * 2B =  10 KiB)
//   M=6  (6 * 5120 * 2B =  60 KiB)
//   M=16 (16 * 5120 * 2B = 160 KiB)
//   M=64 (64 * 5120 * 2B = 640 KiB)
// Uses one-shot RDMA_WRITE + inline doorbell + atomic sequence completion
// (zero relay hops, matching ds41_comm_direct4.cu's 2-kernel CUDA-graph model!).
// ============================================================================

#include "../include/ds41_rdma.hpp"

#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct QpExchange {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t vaddr;
    uint8_t  gid[16];
};

static void die(const char* msg) {
    std::perror(msg);
    std::exit(1);
}

static int tcp_connect_or_accept(bool is_server, const char* peer_ip, int port) {
    int fd = -1;
    if (is_server) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) die("bind");
        if (listen(s, 1) != 0) die("listen");
        fd = accept(s, nullptr, nullptr);
        close(s);
    } else {
        for (int tries = 0; tries < 50; ++tries) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            inet_pton(AF_INET, peer_ip, &addr.sin_addr);
            if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
            close(fd);
            fd = -1;
            usleep(100000);
        }
    }
    if (fd < 0) die("tcp_connect_or_accept");
    return fd;
}

static void tcp_exchange(int fd, const void* tx, void* rx, size_t len) {
    if (write(fd, tx, len) != static_cast<ssize_t>(len)) die("tcp write");
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, static_cast<char*>(rx) + got, len - got);
        if (n <= 0) die("tcp read");
        got += static_cast<size_t>(n);
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <server|client> <peer_ip> <port> <ib_dev> [gid_idx=3]\n", argv[0]);
        return 1;
    }
    bool is_server = (std::strcmp(argv[1], "server") == 0);
    const char* peer_ip = argv[2];
    int port = std::atoi(argv[3]);
    const char* dev_name = argv[4];
    int gid_idx = (argc >= 6) ? std::atoi(argv[5]) : 3;

    int num_dev = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_dev);
    ibv_device* dev = nullptr;
    for (int i = 0; i < num_dev; ++i) {
        if (std::strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) { dev = dev_list[i]; break; }
    }
    if (!dev) { std::fprintf(stderr, "IB device %s not found\n", dev_name); return 1; }

    ibv_context* ctx = ibv_open_device(dev);
    ibv_pd* pd = ibv_alloc_pd(ctx);
    ibv_cq* cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);

    const size_t BUF_BYTES = 1024 * 1024; // 1 MiB page-aligned RDMA buffer
    uint8_t* tx_buf = static_cast<uint8_t*>(aligned_alloc(4096, BUF_BYTES));
    uint8_t* rx_buf = static_cast<uint8_t*>(aligned_alloc(4096, BUF_BYTES));
    std::memset(tx_buf, is_server ? 0x33 : 0x55, BUF_BYTES);
    std::memset(rx_buf, 0, BUF_BYTES);

    ibv_mr* tx_mr = ibv_reg_mr(pd, tx_buf, BUF_BYTES, IBV_ACCESS_LOCAL_WRITE);
    ibv_mr* rx_mr = ibv_reg_mr(pd, rx_buf, BUF_BYTES, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!tx_mr || !rx_mr) die("ibv_reg_mr");

    ibv_qp_init_attr qia{};
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 64;
    ibv_qp* qp = ibv_create_qp(pd, &qia);
    if (!qp) die("ibv_create_qp");

    ibv_gid my_gid{};
    if (ibv_query_gid(ctx, 1, gid_idx, &my_gid) != 0) die("ibv_query_gid");

    QpExchange local{};
    local.qpn = qp->qp_num;
    local.psn = is_server ? 0x1111 : 0x2222;
    local.rkey = rx_mr->rkey;
    local.vaddr = reinterpret_cast<uint64_t>(rx_buf);
    std::memcpy(local.gid, my_gid.raw, 16);

    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    QpExchange remote{};
    int sock = tcp_connect_or_accept(is_server, peer_ip, port);
    tcp_exchange(sock, &local, &remote, sizeof(local));
    std::fprintf(stderr, "[%s] TCP exchanged (remote qpn=%u, my qpn=%u)\n",
                 is_server ? "srv" : "cli", remote.qpn, local.qpn);

    // INIT -> post_recv -> RTR -> RTS -> TCP ready barrier!
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
        die("modify INIT");

    auto post_recv = [&]() {
        ibv_recv_wr rwr{}, *bad_rwr = nullptr;
        rwr.wr_id = 1;
        if (ibv_post_recv(qp, &rwr, &bad_rwr) != 0) die("ibv_post_recv");
    };
    for (int i = 0; i < 64; ++i) post_recv();

    const uint8_t traffic_class = ds41::comm::resolve_rdma_traffic_class_env();
    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_1024; // safe for CRS812 MTU 1500!
    attr.dest_qp_num = remote.qpn;
    attr.rq_psn = remote.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.grh.traffic_class = traffic_class;
    std::memcpy(attr.ah_attr.grh.dgid.raw, remote.gid, 16);
    if (ibv_modify_qp(qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
        die("modify RTR");

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local.psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0)
        die("modify RTS");

    // Synchronize BOTH peers in RTS with 64 posted recvs before first RDMA write!
    uint32_t ready_tx = 0x52445921u, ready_rx = 0;
    tcp_exchange(sock, &ready_tx, &ready_rx, sizeof(ready_tx));
    close(sock);
    std::fprintf(stderr, "[%s] QP RTS & barrier passed!\n", is_server ? "srv" : "cli");

    const size_t sizes[] = {10240, 61440, 163840, 655360}; // M=1, M=6, M=16, M=64 BF16 hidden payloads!
    const char* labels[] = {"M=1  (10 KiB)", "M=6  (60 KiB)", "M=16 (160 KiB)", "M=64 (640 KiB)"};
    const int ITERS = 500;

    if (!is_server) {
        std::printf("=== LIVE 200G RoCE DIRECT-4 RDMA BENCHMARK (%s, gid=%d, tc=%u, MTU=1024) ===\n",
                    dev_name, gid_idx, static_cast<unsigned>(traffic_class));
    }

    for (int si = 0; si < 4; ++si) {
        size_t sz = sizes[si];
        auto do_send = [&](uint32_t seq) {
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uint64_t>(tx_buf);
            sge.length = static_cast<uint32_t>(sz);
            sge.lkey = tx_mr->lkey;
            ibv_send_wr wr{}, *bad = nullptr;
            wr.wr_id = seq;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.imm_data = htonl(seq);
            wr.wr.rdma.remote_addr = remote.vaddr;
            wr.wr.rdma.rkey = remote.rkey;
            if (ibv_post_send(qp, &wr, &bad) != 0) die("ibv_post_send");
        };
        auto wait_both = [&]() {
            bool got_send = false, got_recv = false;
            ibv_wc wc[8];
            while (!got_send || !got_recv) {
                int n = ibv_poll_cq(cq, 8, wc);
                if (n < 0) die("ibv_poll_cq");
                for (int k = 0; k < n; ++k) {
                    if (wc[k].status != IBV_WC_SUCCESS) {
                        std::fprintf(stderr, "WC error %d\n", wc[k].status);
                        std::exit(1);
                    }
                    if (wc[k].opcode == IBV_WC_RECV_RDMA_WITH_IMM) { got_recv = true; post_recv(); }
                    else { got_send = true; }
                }
            }
        };

        // Warmup 20 simultaneous full-duplex exchanges (exact Direct-4 AllReduce pattern!)
        for (int i = 0; i < 20; ++i) { do_send(i + 1); wait_both(); }

        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            do_send(1000 + i);
            wait_both();
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;
        if (!is_server) {
            double gbps = (double(sz) * 8.0) / (us * 1000.0); // unidirectional Gbps per rail!
            std::printf("  %s : %6.2f us/allreduce-hop  (%.1f Gbps/dir | x80 calls = %.2f ms/step)\n",
                        labels[si], us, gbps, us * 80.0 / 1000.0);
        }
    }

    ibv_destroy_qp(qp);
    ibv_dereg_mr(tx_mr);
    ibv_dereg_mr(rx_mr);
    ibv_destroy_cq(cq);
    ibv_dealloc_pd(pd);
    ibv_close_device(ctx);
    ibv_free_device_list(dev_list);
    return 0;
}
