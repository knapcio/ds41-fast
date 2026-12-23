// ============================================================================
// tests/test_ring4_hardening_host.cpp — two ring4 faults that must stop the cluster, not hang or bend it
//
//   A. Startup with different sparknet releases (v0.8.0 and v0.9.4 have mesh blobs of 272 and 328 bytes).
//      The shipped SparknetTransport::init() runs on four threads over real sockets, with a stand-in for the
//      sparknet library (tests/stub_sparknet). All ranks must fail with a clear message before any buffer
//      whose size depends on the release is exchanged, and a silent rank must run into the deadline.
//   B. The RDMA control channel fails after it was agreed. The shipped ClusterMesh::broadcast_ctrl_packet()
//      and its helpers (cut out of 06_cluster_mesh.cuh at build time) run over real sockets and a control
//      mesh in which rank 1 relays to rank 2. No command may follow over TCP: rank 2 would run it before the
//      one that is still at rank 1.
// ============================================================================

#include "ds41_ctrl_fastpath.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_rdma.hpp"
#include "ds41_sparknet_transport.cuh" // a copy, so that the stand-ins win over include/

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define DS41_ENGINE_TU 1
#include "../src/engine/04_net_helpers.cuh"

namespace {

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

using Clock = std::chrono::steady_clock;

int64_t ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

// Control sockets of four ranks: rank 0 holds one end per worker.
struct StarSockets {
    std::array<int, 4> root{{-1, -1, -1, -1}};
    std::array<int, 4> worker{{-1, -1, -1, -1}};
    StarSockets() {
        for (size_t r = 1; r < 4; ++r) {
            int fd[2];
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0, "socketpair");
            // Part B sends and receives on one thread, so a whole command must fit.
            const int room = 1 << 18;
            for (int f : fd) {
                CHECK(::setsockopt(f, SOL_SOCKET, SO_SNDBUF, &room, sizeof(room)) == 0 &&
                          ::setsockopt(f, SOL_SOCKET, SO_RCVBUF, &room, sizeof(room)) == 0, "socket buffers");
            }
            root[r] = fd[0];
            worker[r] = fd[1];
        }
    }
    ~StarSockets() {
        for (size_t r = 0; r < 4; ++r) close_rank(r);
        for (int fd : root) if (fd >= 0) ::close(fd);
    }
    StarSockets(const StarSockets&) = delete;
    StarSockets& operator=(const StarSockets&) = delete;
    // What the engine does on a failed startup: the process gives up its sockets.
    void close_rank(size_t r) {
        if (r == 0) {
            for (int& fd : root) if (fd >= 0) { ::close(fd); fd = -1; }
        } else if (worker[r] >= 0) {
            ::close(worker[r]);
            worker[r] = -1;
        }
    }
};

// ============================================================================
// Stand-in for the sparknet library, one release per thread
// ============================================================================
constexpr StubSparknetRelease kV080{800, "0.8.0", 1, 1, 272, 10, 512u};
constexpr StubSparknetRelease kV094{904, "0.9.4", 2, 2, 328, 10, 512u};

thread_local const StubSparknetRelease* t_release = &kV080;
std::atomic<int> g_mesh_creates{0};
std::atomic<int> g_host_wake_calls{0};

void fill_blob(void* out, size_t n, int rank) { std::memset(out, 0x40 + rank, n); }
bool blobs_ok(const void* all, size_t n_all, size_t n_one) {
    if (n_all != 4u * n_one) return false;
    const auto* p = static_cast<const uint8_t*>(all);
    for (size_t i = 0; i < n_all; ++i) if (p[i] != 0x40u + i / n_one) return false;
    return true;
}

} // namespace

struct roce_mesh_t { int ring4; };
struct roce_ctx_t { int rank; };

const StubSparknetRelease& stub_release() noexcept { return *t_release; }

extern "C" {
int roce_mesh_abi_version(void) { return t_release->mesh_abi_lib; }
int roce_mesh_blob_size(void) { return t_release->mesh_blob; }
roce_mesh_t* roce_mesh_create(int rank, int, int ring4, void*, size_t, int, const char* const*, const uint32_t*, const int*,
                              int, const int*, int, void* out_blob, char*, size_t) {
    ++g_mesh_creates;
    fill_blob(out_blob, static_cast<size_t>(t_release->mesh_blob), rank);
    return new roce_mesh_t{ring4};
}
int roce_mesh_connect(roce_mesh_t*, const void* all, size_t n) {
    return blobs_ok(all, n, static_cast<size_t>(t_release->mesh_blob)) ? 0 : -1;
}
int roce_mesh_start(roce_mesh_t*) { return 0; }
void roce_mesh_destroy(roce_mesh_t* m) { delete m; }
int roce_mesh_post_direct_write(roce_mesh_t*, int, uint32_t, size_t, size_t, size_t, size_t, uint64_t, uint64_t) { return -1; }
int roce_mesh_poll_direct_send_cq(roce_mesh_t*, int, uint32_t, uint64_t*, int) { return -1; }
int roce_mesh_post_ctrl_send(roce_mesh_t*, int, const void*, size_t, uint32_t) { return -1; }
int roce_mesh_wait_ctrl_send(roce_mesh_t*, int, uint32_t, int) { return -1; }
int roce_mesh_try_poll_ctrl_recv(roce_mesh_t*, uint32_t, const uint8_t**, size_t*) { return -1; }
int roce_mesh_is_ring4(const roce_mesh_t* m) { return m->ring4; }
int roce_mesh_failed(const roce_mesh_t*) { return 0; }
const char* roce_mesh_error(const roce_mesh_t*) { return "stub mesh"; }
uint64_t roce_mesh_stat(const roce_mesh_t*, int) { return 0u; }
int roce_abi_version(void) { return t_release->host_abi; }
int roce_layout(int, uint64_t, uint64_t* out7) {
    const uint64_t layout[7] = {0u, 0u, 4096u, 8192u, 12288u, 0u, 0u};
    std::memcpy(out7, layout, sizeof(layout));
    return 0;
}
uint64_t roce_blob_bytes(void) { return t_release->host_blob; }
roce_ctx_t* roce_create(int, int rank, const char* const*, int, const int*, int, const uint32_t*, const int*, int, int, void*,
                        uint64_t, uint64_t, char*, size_t) {
    return new roce_ctx_t{rank};
}
int roce_local_blob(roce_ctx_t* c, void* out, uint64_t n) { fill_blob(out, static_cast<size_t>(n), c->rank); return 0; }
int roce_connect(roce_ctx_t*, const void* all, uint64_t n) {
    return blobs_ok(all, static_cast<size_t>(n), static_cast<size_t>(t_release->host_blob)) ? 0 : -1;
}
int roce_start(roce_ctx_t*) { return 0; }
int roce_failed(roce_ctx_t*) { return 0; }
const char* roce_error(roce_ctx_t*) { return "stub host context"; }
void roce_destroy(roce_ctx_t* c) { delete c; }
int roce_host_op(roce_ctx_t*, uint32_t, uint32_t, uint64_t) { return -1; }
void roce_wake_all(void) {}
void roce_set_host_wake(int) { ++g_host_wake_calls; }
}

namespace {

// ============================================================================
// A. Sparknet startup agreement
// ============================================================================
constexpr const char* kRingMap = R"({"schema_version": 1, "nodes": [
  {"name": "a", "rank": 0, "roce_peer_hcas": {"1": ["h0", "h1"], "3": ["h2", "h3"]},
   "roce_subnets": {"h0": "192.0.2.0/30", "h1": "192.0.2.4/30", "h2": "192.0.2.8/30", "h3": "192.0.2.12/30"}},
  {"name": "b", "rank": 1, "roce_peer_hcas": {"2": ["h0", "h1"], "0": ["h2", "h3"]},
   "roce_subnets": {"h0": "192.0.2.16/30", "h1": "192.0.2.20/30", "h2": "192.0.2.0/30", "h3": "192.0.2.4/30"}},
  {"name": "c", "rank": 2, "roce_peer_hcas": {"3": ["h0", "h1"], "1": ["h2", "h3"]},
   "roce_subnets": {"h0": "192.0.2.24/30", "h1": "192.0.2.28/30", "h2": "192.0.2.16/30", "h3": "192.0.2.20/30"}},
  {"name": "d", "rank": 3, "roce_peer_hcas": {"0": ["h0", "h1"], "2": ["h2", "h3"]},
   "roce_subnets": {"h0": "192.0.2.8/30", "h1": "192.0.2.12/30", "h2": "192.0.2.24/30", "h3": "192.0.2.28/30"}}]})";

struct StartupResult {
    std::array<bool, 4>        ok{};
    std::array<std::string, 4> err;
    std::array<int, 4>         exchanges{};
    int64_t                    ms = 0;
};

// Runs init() on four ranks. A rank that fails closes its sockets, as the engine does. `silent` = a rank
// that keeps its sockets open and never says anything, -1 for none.
StartupResult start_ranks(const std::array<StubSparknetRelease, 4>& rel, int silent = -1, int deadline_ms = 20000) {
    StarSockets net;
    StartupResult res;
    g_mesh_creates = 0;
    g_host_wake_calls = 0;
    std::array<std::unique_ptr<ds41::sparknet_bridge::SparknetTransport>, 4> transports;
    std::array<std::vector<uint8_t>, 4> slabs;
    std::array<std::thread, 4> th;
    const auto t0 = Clock::now();
    for (int r = 0; r < 4; ++r) {
        if (r == silent) continue;
        const size_t i = static_cast<size_t>(r);
        slabs[i].assign(4096u, 0u);
        transports[i] = std::make_unique<ds41::sparknet_bridge::SparknetTransport>();
        th[i] = std::thread([&, r, i]() {
            t_release = &rel[i];
            const auto gather = [&](const void* in, void* out, size_t n) {
                ++res.exchanges[i];
                return star_allgather_deadline(r, 4, net.worker[i], net.root.data(), in, out, n,
                                               Clock::now() + std::chrono::milliseconds(deadline_ms));
            };
            res.ok[i] = transports[i]->init(r, 4, slabs[i].data(), slabs[i].size(), gather, res.err[i]);
            if (!res.ok[i]) net.close_rank(i);
        });
    }
    for (auto& t : th) if (t.joinable()) t.join();
    res.ms = ms_since(t0);
    return res;
}

void expect_mismatch(const StartupResult& res, const char* what) {
    for (size_t r = 0; r < 4; ++r) {
        CHECK(!res.ok[r], what);
        CHECK(res.err[r].find("sparknet cross-rank wire config mismatch vs rank") != std::string::npos ||
                  res.err[r].find("does not match its headers") != std::string::npos ||
                  res.err[r].find("unusable sparknet blob sizes") != std::string::npos, what);
        CHECK(res.exchanges[r] == 1, "nothing may be exchanged after the agreement failed");
    }
    CHECK(g_mesh_creates == 0 && g_host_wake_calls == 0, "sparknet must not be touched before the agreement");
    CHECK(res.ms < 10000, "a mismatch must be reported at once, not at the deadline");
}

void test_mixed_sparknet_releases() {
    // Same release everywhere: startup completes. v0.8.0 and v0.9.4 both stay supported.
    for (const auto& rel : {kV080, kV094}) {
        const StartupResult res = start_ranks({rel, rel, rel, rel});
        for (size_t r = 0; r < 4; ++r) CHECK(res.ok[r] && res.exchanges[r] == 3, res.err[r].c_str());
        CHECK(g_mesh_creates == 4, "each rank creates one mesh");
    }
    // One rank differs, whichever it is and in both directions.
    for (size_t odd = 0; odd < 4; ++odd) {
        for (const bool newer : {false, true}) {
            std::array<StubSparknetRelease, 4> rel;
            rel.fill(newer ? kV080 : kV094);
            rel[odd] = newer ? kV094 : kV080;
            const StartupResult res = start_ranks(rel);
            expect_mismatch(res, "v0.8.0 and v0.9.4 must not start together");
            for (size_t r = 0; r < 4; ++r) {
                CHECK(res.err[r].find("v0.8.0 (mesh ABI 1, mesh blob 272 B") != std::string::npos &&
                          res.err[r].find("v0.9.4 (mesh ABI 2, mesh blob 328 B") != std::string::npos,
                      "the message must name both releases and their blob sizes");
            }
        }
    }
    // Each number counts by itself.
    for (int field = 0; field < 5; ++field) {
        std::array<StubSparknetRelease, 4> rel;
        rel.fill(kV094);
        if (field == 0) rel[2].version = 903;
        if (field == 1) rel[2].mesh_abi = rel[2].mesh_abi_lib = 3;
        if (field == 2) rel[2].mesh_blob = 336;
        if (field == 3) rel[2].host_abi = 11;
        if (field == 4) rel[2].host_blob = 520u;
        expect_mismatch(start_ranks(rel), "every sparknet number belongs to the agreement");
    }
    // All ranks alike but built against other headers than they link, or with a broken library.
    {
        StubSparknetRelease stale = kV094;
        stale.mesh_abi_lib = 1;
        expect_mismatch(start_ranks({stale, stale, stale, stale}), "a stale sparknet object must be found");
        for (const int blob : {0, -1, 1 << 20}) {
            StubSparknetRelease broken = kV094;
            broken.mesh_blob = blob;
            expect_mismatch(start_ranks({broken, broken, broken, broken}), "a broken blob size must be found");
        }
    }
    std::printf("[PASS] test_mixed_sparknet_releases\n");
}

void test_startup_deadlines() {
    // A rank that says nothing. The others must give up by themselves.
    for (int silent = 0; silent < 4; ++silent) {
        const StartupResult res = start_ranks({kV080, kV080, kV080, kV080}, silent, /*deadline_ms=*/200);
        for (int r = 0; r < 4; ++r) {
            if (r == silent) continue;
            CHECK(!res.ok[static_cast<size_t>(r)] && !res.err[static_cast<size_t>(r)].empty(), "a silent rank must fail startup");
        }
        CHECK(res.ms < 10000 && g_mesh_creates == 0, "the deadline must bound the wait");
    }
    // What happened before the agreement covered the blob size: rank 2 sends 328 bytes and waits for 1,312,
    // the others work with 272 and 1,088. Without a deadline rank 2 never returns.
    {
        StarSockets net;
        std::array<bool, 4> ok{};
        std::array<int, 4> peer{{-1, -1, -1, -1}};
        std::array<std::thread, 4> th;
        const auto t0 = Clock::now();
        for (size_t r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r]() {
                const size_t n = static_cast<size_t>(r == 2 ? kV094.mesh_blob : kV080.mesh_blob);
                std::vector<uint8_t> in(n, static_cast<uint8_t>(r)), out(4u * n);
                ok[r] = star_allgather_deadline(static_cast<int>(r), 4, net.worker[r], net.root.data(), in.data(), out.data(),
                                                n, Clock::now() + std::chrono::milliseconds(200), &peer[r]);
            });
        }
        for (auto& t : th) t.join();
        CHECK(ok[0] && ok[1] && !ok[2] && ok[3] && peer[2] == 0, "a rank with a larger blob must time out");
        CHECK(ms_since(t0) >= 190 && ms_since(t0) < 10000, "and it must do so at the deadline"); // poll() rounds to ms
    }
    CHECK(kSparknetStartupExchangeSec > 0 && kSparknetStartupExchangeSec <= 180, "the engine's own deadline is finite");
    std::printf("[PASS] test_startup_deadlines\n");
}

// ============================================================================
// B. Failed RDMA control channel
// ============================================================================
constexpr uint32_t kCtrlMagic = 0x4453434Du;
enum : uint32_t { CMD_FORWARD = 1u, CMD_TRUNCATE_SLOT = 6u, CMD_CTRL_TCP_SYNC = 14u };
struct StepCmdHeader { uint32_t magic, op, count, flags, prompt_total_len; };

// sparknet's control path on ring4: ranks 1 and 3 get a command directly, rank 2 gets it from rank 1. The
// completion on rank 0 covers the first hop only.
struct RelayCtrlMesh {
    static constexpr size_t kCtrlMaxPayloadBytes = 4080u;
    struct Packet { uint32_t seq; std::vector<uint8_t> bytes; };
    std::array<std::deque<Packet>, 4> arrived;
    std::deque<Packet> at_relay;          // on rank 1, on its way to rank 2
    bool present = true, failed = false, fail_post = false;
    mutable int healthy_checks_left = -1; // >= 0: fails by itself after that many checks

    bool active() const noexcept { return present; }
    bool healthy() const noexcept { return !failed; }
    bool ctrl_ready() const noexcept {
        if (healthy_checks_left >= 0 && healthy_checks_left-- == 0) const_cast<RelayCtrlMesh*>(this)->fail();
        return present && !failed;
    }
    bool post_ctrl_send(int r, const void* data, size_t n, uint32_t seq) {
        if (failed || fail_post || n > kCtrlMaxPayloadBytes) return false;
        const auto* p = static_cast<const uint8_t*>(data);
        (r == 2 ? at_relay : arrived[static_cast<size_t>(r)]).push_back({seq, std::vector<uint8_t>(p, p + n)});
        return true;
    }
    bool wait_ctrl_send(int, uint32_t, int) const { return !failed; }
    void relay() { for (; !at_relay.empty(); at_relay.pop_front()) arrived[2].push_back(at_relay.front()); }
    void fail() { failed = true; at_relay.clear(); } // the relay thread stops with what it holds
};

struct NoLink { // the switched links; not used while sparknet is active
    bool ctrl_ready() const noexcept { return false; }
    bool post_ctrl_send(const void*, size_t, uint32_t) { return false; }
    bool wait_ctrl_send(uint32_t, int) { return false; }
};
struct NoProfile { uint64_t ctrl_bcast_calls = 0u; };

// The members that the shipped methods use, with the names of ClusterMesh.
struct Rank0Ctrl {
    explicit Rank0Ctrl(StarSockets& net) : worker_ctrl_fds_(net.root) {}

    bool is_active() const noexcept { return true; }
    size_t rdma_ctrl_max_payload() const noexcept { return RelayCtrlMesh::kCtrlMaxPayloadBytes; }
    bool broadcast_ctrl_burst(
        const void*, size_t, uint32_t, const std::chrono::steady_clock::time_point*
    ) {
        return false;
    }

#include "ring4_ctrl_methods.inc"

    int rank_ = 0;
    int world_size_ = 4;
    std::atomic<bool> poisoned_{false};
    bool rdma_ctrl_enabled_ = true; // agreed at startup
    bool roce_prefill_ctrl_ = false;
    bool tcp_barrier_needed_ = false;
    uint32_t rdma_tx_seq_ = 0u;
    uint32_t unacked_rdma_ctrl_ = 0u;
    uint64_t ctrl_broadcast_epoch_ = 0u, ctrl_synced_epoch_ = 0u;
    ds41::ctrl::RdmaCtrlSyncState rdma_ctrl_sync_{};
    std::array<int, 4> worker_ctrl_fds_;
    int rank0_ctrl_fd_ = -1;
    std::vector<uint8_t> tx_sync_buf_;
    std::atomic<bool> prof_active_{false};
    NoProfile* prof_ = nullptr;
    RelayCtrlMesh sparknet_;
    std::array<std::unique_ptr<NoLink>, 4> peer_links_;
};

// A worker's side of the protocol, with the shipped receive buffer and ordering state.
struct Worker {
    int rank = 0, fd = -1;
    ds41::ctrl::CtrlRxBuffer rx{};
    ds41::ctrl::RdmaCtrlSyncState sync{};
    std::vector<uint32_t> executed{}; // ids of the commands, in order
    size_t tcp_bytes = 0u;
    bool eof = false;

    void run_command(const uint8_t* p, size_t n) {
        StepCmdHeader h{};
        CHECK(n >= sizeof(h), "short command");
        std::memcpy(&h, p, sizeof(h));
        CHECK(h.magic == kCtrlMagic, "bad command");
        executed.push_back(h.count);
    }
    // Everything that can be done now. All TCP commands of a test have the length `tcp_len`.
    void drain(RelayCtrlMesh& mesh, size_t tcp_len) {
        for (;;) {
            char buf[4096];
            const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
            if (n <= 0) { eof = eof || n == 0; break; }
            tcp_bytes += static_cast<size_t>(n);
            CHECK(rx.feed_bytes(buf, static_cast<size_t>(n)), "feed");
        }
        for (;;) {
            auto& q = mesh.arrived[static_cast<size_t>(rank)];
            if (!q.empty() && q.front().seq == sync.rdma_rx_seq) {
                const auto pkt = q.front();
                q.pop_front();
                bool ack = false;
                sync.on_rdma_consumed(&ack);
                run_command(pkt.bytes.data(), pkt.bytes.size());
                continue;
            }
            if (!sync.can_read_tcp() || rx.available() < sizeof(StepCmdHeader)) return;
            StepCmdHeader h{};
            CHECK(rx.read_buffered_only(&h, sizeof(h)), "header");
            if (h.op == CMD_CTRL_TCP_SYNC) {
                bool ack = false;
                (void)sync.on_tcp_sync_marker(h.count, (h.flags & 1u) != 0u, &ack);
                continue;
            }
            std::vector<uint8_t> body(tcp_len);
            std::memcpy(body.data(), &h, sizeof(h));
            CHECK(rx.read_buffered_only(body.data() + sizeof(h), tcp_len - sizeof(h)), "body");
            run_command(body.data(), body.size());
        }
    }
};

struct CtrlCluster {
    StarSockets net;
    Rank0Ctrl root{net};
    std::array<Worker, 4> workers;
    CtrlCluster() {
        for (size_t r = 1; r < 4; ++r) { workers[r].rank = static_cast<int>(r); workers[r].fd = net.worker[r]; }
    }
    static std::vector<uint8_t> command(uint32_t id, size_t bytes) {
        std::vector<uint8_t> p(bytes, static_cast<uint8_t>(id));
        const StepCmdHeader h{kCtrlMagic, CMD_FORWARD, id, 0u, 0u};
        std::memcpy(p.data(), &h, sizeof(h));
        return p;
    }
    bool send(uint32_t id, size_t bytes, bool force_tcp = false) {
        const auto p = command(id, bytes);
        return root.broadcast_ctrl_packet(p.data(), p.size(), force_tcp);
    }
    void drain(size_t tcp_len = 0u) { for (size_t r = 1; r < 4; ++r) workers[r].drain(root.sparknet_, tcp_len); }
    void expect_stopped() {
        CHECK(root.poisoned_.load(), "the session must be poisoned");
        for (size_t r = 1; r < 4; ++r) CHECK(workers[r].eof, "each worker must see the end of its socket");
        CHECK(!send(99u, 64u) && !send(99u, 64u, true), "a poisoned session sends nothing more");
    }
};

using Ids = std::vector<uint32_t>;
constexpr size_t kSmall = 64u;
constexpr size_t kPrefill = 20u + 36u * 1024u; // CMD_FORWARD of 1,024 rows: too large for a control slot

void test_ctrl_state_and_plan() {
    using namespace ds41::ctrl;
    CHECK(rdma_ctrl_state(false, false) == RdmaCtrlState::DisabledByConfig, "never agreed");
    CHECK(rdma_ctrl_state(false, true) == RdmaCtrlState::DisabledByConfig, "never agreed, links up");
    CHECK(rdma_ctrl_state(true, true) == RdmaCtrlState::ActiveHealthy, "agreed and up");
    CHECK(rdma_ctrl_state(true, false) == RdmaCtrlState::NegotiatedButFailed, "agreed and down");
    for (size_t bytes : {kSmall, kPrefill, kRdmaCtrlMaxPayloadBytes + 1u}) {
        for (uint32_t unacked : {0u, 3u, kRdmaCtrlCreditWindow}) {
            for (bool force : {false, true}) {
                const auto off = plan_ctrl_send(RdmaCtrlState::DisabledByConfig, bytes, unacked, force, 4080u);
                CHECK(!off.fail_closed && !off.use_rdma && !off.prepend_tcp_sync, "off means plain TCP");
                CHECK(!plan_ctrl_send(RdmaCtrlState::ActiveHealthy, bytes, unacked, force, 4080u).fail_closed, "healthy");
                const auto bad = plan_ctrl_send(RdmaCtrlState::NegotiatedButFailed, bytes, unacked, force, 4080u);
                CHECK(bad.fail_closed && !bad.use_rdma && !bad.prepend_tcp_sync && !bad.need_credit_sync_ack,
                      "failed means no path at all, also with nothing in flight");
            }
        }
    }
    std::printf("[PASS] test_ctrl_state_and_plan\n");
}

void test_healthy_and_disabled_paths_unchanged() {
    { // agreed and healthy: small over RDMA, large over TCP behind a marker, and the order holds on rank 2
        CtrlCluster c;
        CHECK(c.send(1u, kSmall) && c.send(2u, kPrefill), "healthy sends");
        CHECK(c.root.tcp_barrier_needed_ && c.root.unacked_rdma_ctrl_ == 1u && !c.root.poisoned_.load(), "healthy state");
        c.drain(kPrefill);
        CHECK((c.workers[1].executed == Ids{1u, 2u}) && (c.workers[3].executed == Ids{1u, 2u}), "neighbours run both");
        CHECK(c.workers[2].executed.empty(), "rank 2 must hold the TCP command until the relayed one is there");
        c.root.sparknet_.relay();
        c.drain(kPrefill);
        CHECK((c.workers[2].executed == Ids{1u, 2u}), "rank 2 runs both in order");
    }
    { // never agreed: TCP from the start, without markers, although the links are down
        CtrlCluster c;
        c.root.rdma_ctrl_enabled_ = false;
        c.root.sparknet_.failed = true;
        CHECK(c.send(1u, kSmall) && c.send(2u, kSmall, true), "TCP-only sends");
        c.drain(kSmall);
        for (size_t r = 1; r < 4; ++r) {
            CHECK((c.workers[r].executed == Ids{1u, 2u}) && c.workers[r].tcp_bytes == 2u * kSmall, "plain TCP, no marker");
        }
        CHECK(!c.root.tcp_barrier_needed_ && !c.root.poisoned_.load(), "a cluster without RDMA control is healthy");
    }
    std::printf("[PASS] test_healthy_and_disabled_paths_unchanged\n");
}

void test_failed_ctrl_never_bypasses_over_tcp() {
    // Rank 0 has its completion for command 1, rank 2 does not have the command. Then the mesh fails.
    struct Next { size_t bytes; bool force_tcp; };
    for (const Next next : {Next{kPrefill, false}, Next{kSmall, false}, Next{kSmall, true}}) {
        CtrlCluster c;
        CHECK(c.send(1u, kSmall), "first command");
        c.root.sparknet_.fail();
        CHECK(!c.send(2u, next.bytes, next.force_tcp), "a command after the fault must be refused");
        CHECK(c.root.unacked_rdma_ctrl_ == 1u && c.root.rdma_tx_seq_ == 1u, "the record of what is in flight must stay");
        c.drain(next.bytes);
        for (size_t r = 1; r < 4; ++r) CHECK(c.workers[r].tcp_bytes == 0u, "not one byte may leave over TCP");
        CHECK((c.workers[1].executed == Ids{1u}) && c.workers[2].executed.empty(), "nobody may run command 2");
        c.expect_stopped();
    }
    { // nothing in flight: still no way back to TCP
        CtrlCluster c;
        CHECK(c.send(1u, kSmall), "first command");
        c.root.sparknet_.relay();
        c.root.note_collective_sync();
        c.root.sparknet_.fail();
        CHECK(!c.send(2u, kPrefill), "refused");
        c.drain(kPrefill);
        for (size_t r = 1; r < 4; ++r) CHECK(c.workers[r].tcp_bytes == 0u, "not one byte may leave over TCP");
        c.expect_stopped();
    }
    { // fails while a TCP command goes out: it is behind its marker, and the caller learns of the fault
        CtrlCluster c;
        CHECK(c.send(1u, kSmall), "first command");
        c.root.sparknet_.healthy_checks_left = 1; // healthy for the plan, failed after the send
        CHECK(!c.send(2u, kPrefill), "the fault must be reported");
        c.drain(kPrefill);
        CHECK(c.workers[2].executed.empty(), "the marker must keep rank 2 from running command 2 first");
        c.expect_stopped();
    }
    { // a failed post, as before
        CtrlCluster c;
        c.root.sparknet_.fail_post = true;
        CHECK(!c.send(1u, kSmall), "a failed post must be reported");
        c.drain();
        c.expect_stopped();
    }
    { // The old logic knew "ready" or "not ready" only, so a failed channel looked like one that was never
      // agreed. The same code in that state shows the fault this test is about.
        CtrlCluster c;
        CHECK(c.send(1u, kSmall), "first command");
        c.root.sparknet_.fail();
        c.root.rdma_ctrl_enabled_ = false;
        CHECK(c.send(2u, kPrefill), "the old path reports success");
        c.drain(kPrefill);
        CHECK((c.workers[2].executed == Ids{2u}), "rank 2 runs command 2 without command 1");
    }
    std::printf("[PASS] test_failed_ctrl_never_bypasses_over_tcp\n");
}

// The worker's receive loop is too large to run here, and so is the vision abort. Check the lines that count.
void test_engine_wiring() {
    const std::string file = __FILE__;
    const size_t cut = file.rfind("tests/");
    std::ifstream in((cut == std::string::npos ? std::string() : file.substr(0, cut)) + "src/engine/06_cluster_mesh.cuh");
    const std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(!src.empty(), "06_cluster_mesh.cuh must be readable");
    const auto body = [&](const char* from, const char* to) {
        const size_t a = src.find(from), b = src.find(to, a);
        CHECK(a != std::string::npos && b != std::string::npos, from);
        return src.substr(a, b - a);
    };
    // The sender asks for the state with the same line, so the search starts at the worker's own function.
    const std::string poll = body("    WorkerPollStatus worker_poll_cmd(", "auto poll_rdma_ctrl = ");
    const std::string guard = "        if (rdma_state == ds41::ctrl::RdmaCtrlState::NegotiatedButFailed) {\n"
                              "            abort_after_rdma_ctrl_fault(\"while waiting for a command\");\n"
                              "            return WorkerPollStatus::Error;\n"
                              "        }\n";
    const auto stops_before_tcp = [&](const std::string& s) {
        const size_t state = s.find("const ds41::ctrl::RdmaCtrlState rdma_state = rdma_ctrl_state();");
        const size_t stop = s.find(guard), use = s.find("const bool use_rdma = ");
        return state != std::string::npos && stop != std::string::npos && use != std::string::npos && state < stop && stop < use;
    };
    CHECK(stops_before_tcp(poll), "a worker must stop before it reads the next TCP command");
    std::string without = poll;
    without.erase(without.find(guard), guard.size());
    CHECK(!stops_before_tcp(without), "this check must notice a missing guard");
    CHECK(src.find("if (rrc < 0) {\n") != std::string::npos, "receive errors");
    for (size_t p = src.find("if (rrc < 0) {"); p != std::string::npos; p = src.find("if (rrc < 0) {", p + 1)) {
        CHECK(src.find("abort_after_rdma_ctrl_fault(", p) < src.find("return WorkerPollStatus::Error;", p),
              "a worker must report every receive error to rank 0");
    }
    const std::string abort = body("void abort_after_vision_fault() noexcept {", "bool broadcast_vision_chunk_roce_meta(");
    CHECK(abort.find("rdma_ctrl_enabled_ = false;") == std::string::npos, "an abort must not turn failed into never agreed");
    CHECK(src.find("star_allgather_deadline(rank_, world_size_") != std::string::npos, "sparknet startup needs its deadline");
    std::printf("[PASS] test_engine_wiring\n");
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    char map_path[] = "/tmp/ds41_ring4_map_XXXXXX";
    const int fd = ::mkstemp(map_path);
    CHECK(fd >= 0 && ::write(fd, kRingMap, std::strlen(kRingMap)) == static_cast<ssize_t>(std::strlen(kRingMap)), "map file");
    ::close(fd);
    ::setenv("DS41_SPARKNET_MAP", map_path, 1);
    for (const char* v : {"DS41_SPARKNET_TOPOLOGY", "DS41_SPARKNET_SINGLE_LANE_MAX_BYTES", "SPARKNET_ROCE_HOST_WAKE",
                          "SPARKNET_ROCE_TRAFFIC_CLASS", "DS41_RDMA_TRAFFIC_CLASS"}) ::unsetenv(v);

    test_mixed_sparknet_releases();
    test_startup_deadlines();
    ::unlink(map_path);
    test_ctrl_state_and_plan();
    test_healthy_and_disabled_paths_unchanged();
    test_failed_ctrl_never_bypasses_over_tcp();
    test_engine_wiring();
    std::printf("PASS: test_ring4_hardening_host\n");
    return 0;
}
