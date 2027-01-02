// ============================================================================
// tests/test_startup_sockets_host.cpp — a start must not wait for ever, and must not be spoiled by a stranger
//
// Runs the shipped startup methods of ClusterMesh (cut out by tests/extract_methods.py) on one thread per rank over
// loopback sockets. Connections that say nothing or something else must not take the place of a rank, both sides
// check who greets, and a rank that never answers ends the start with a line that names it. The time limits are
// shortened for the test; their values are checked below.
// ============================================================================

#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, in ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE 1
#endif

#include <fstream>
#include <iterator>
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_propcal.hpp"
#include "ds41_rdma.hpp"
#include "ds41_sampler.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_tp1_layer_major.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_vision_tp.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define DS41_ENGINE_TU 1

// Two limits that the protocol header reads from the GPU runtime.
namespace ds41::runtime {
inline constexpr int kMaxPrefillBatch = 18432;
struct Ds41KvPool { static constexpr int kMaxForkBranches = kv_layout::kMaxForkBranches; };
} // namespace ds41::runtime

namespace engine {

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;

#include "../src/engine/04_net_helpers.cuh"
#include "../src/engine/05_ctrl_protocol.cuh"

static_assert(kStartupLinksSec >= 30 && kStartupConnectSec >= 180 && kStartupAgreementSec >= 600);

// main() lets one RDMA link take 1 s, so rank 0 waits 3 s at the barrier of four nodes.
int g_greeting_sec = 2, g_connect_sec = 8, g_links_sec = 0, g_exchange_sec = 2, g_agreement_sec = 2;
#define kStartupGreetingSec g_greeting_sec
#define kStartupConnectSec g_connect_sec
#define kStartupLinksSec g_links_sec
#define kStartupExchangeSec g_exchange_sec
#define kStartupAgreementSec g_agreement_sec

struct Mesh {
    int rank_ = 0;
    int world_size_ = 1;
    bool connected_ = false;
    bool poisoned_ = false;
    bool ctrl_spin_enabled_ = false;
    bool link_guard_ = false;
    int ctrl_spin_us_ = 0;
    int rank0_ctrl_fd_ = -1;
    std::array<int, ds41::kWorldSize> worker_ctrl_fds_{{-1, -1, -1, -1}};

    Mesh(int rank, int world) : rank_(rank), world_size_(world) {}
    Mesh(const Mesh&) = delete;
    ~Mesh() { close_all(); }
    void close_all() {
        for (int& fd : worker_ctrl_fds_) { if (fd >= 0) ::close(fd); fd = -1; }
        if (rank0_ctrl_fd_ >= 0) ::close(rank0_ctrl_fd_);
        rank0_ctrl_fd_ = -1;
    }

#include "startup_mesh_methods.inc"
};

int loopback_socket() {
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(s >= 0);
    return s;
}

sockaddr_in loopback(int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
}

// A base port whose control ports (base + 101..103) are free.
int free_base_port() {
    static int next = 20000 + static_cast<int>(::getpid() % 20000);
    for (;; next += 16) {
        bool ok = true;
        for (int r = 1; ok && r < 4; ++r) {
            const int s = loopback_socket();
            const sockaddr_in a = loopback(next + 100 + r);
            ok = ::bind(s, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0;
            ::close(s);
        }
        if (ok) {
            const int base = next;
            next += 16;
            return base;
        }
    }
}

int connect_to(int port) {
    for (int i = 0; i < 4000; ++i) { // 20 s: a busy machine may start the listener late
        const int s = loopback_socket();
        const sockaddr_in a = loopback(port);
        if (::connect(s, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0) return s;
        ::close(s);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(!"no listener");
    return -1;
}

// The other side has closed this connection (or reset it) within `ms`.
bool closed_within(int fd, int ms) {
    struct pollfd p{fd, POLLIN, 0};
    if (::poll(&p, 1, ms) <= 0) return false;
    char c = 0;
    return ::recv(fd, &c, 1, MSG_DONTWAIT) <= 0;
}

std::vector<PeerEndpoint> peers_at(int world, int base) {
    return std::vector<PeerEndpoint>(static_cast<size_t>(world), PeerEndpoint{"127.0.0.1", base});
}

double seconds_of(const std::function<void()>& f) {
    const auto t0 = Clock::now();
    f();
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Cluster {
    std::vector<std::unique_ptr<Mesh>> mesh;
    std::vector<char> ok;
    explicit Cluster(int world) : ok(static_cast<size_t>(world), 0) {
        for (int r = 0; r < world; ++r) mesh.push_back(std::make_unique<Mesh>(r, world));
    }
    int world() const { return static_cast<int>(mesh.size()); }
    // Runs f on every rank but `absent`, each on its own thread. A rank that fails closes its sockets, as the engine does.
    void run(const std::function<bool(Mesh&)>& f, int absent = -1) {
        std::vector<std::thread> t;
        for (int r = 0; r < world(); ++r) {
            if (r == absent) continue;
            t.emplace_back([&, r] {
                Mesh& m = *mesh[static_cast<size_t>(r)];
                ok[static_cast<size_t>(r)] = f(m) ? 1 : 0;
                if (!ok[static_cast<size_t>(r)]) m.close_all();
            });
        }
        for (auto& x : t) x.join();
    }
    bool all_ok() const { return std::all_of(ok.begin(), ok.end(), [](char c) { return c != 0; }); }
};

bool connect_rank(Mesh& m, int base, int layers = 43, CtrlTransport tr = CtrlTransport::Roce) {
    if (!m.connect_control_sockets(m.rank_, m.world_size_, peers_at(m.world_size_, base), base, layers, tr)) return false;
    m.connected_ = true;
    return true;
}

void test_idle_control() {
    for (int world : {1, 2, 3, 4}) {
        Cluster c(world);
        auto& root = *c.mesh[0];
        for (int r = 1; r < world; ++r) {
            int fds[2];
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
            root.worker_ctrl_fds_[r] = fds[0];
            c.mesh[r]->rank0_ctrl_fd_ = fds[1];
        }
        for (int missing = 0; missing <= world; ++missing) {
            const bool on = missing == world;
            c.run([&](Mesh& m) {
                m.connected_ = true;
                int32_t rows = 8192 - m.rank_;
                int whose = -1;
                return m.agree_on_smallest(rows, whose, "chunk", m.rank_ != missing) &&
                       rows == 8192 - (world - 1) && whose == world - 1;
            });
            CHECK(c.all_ok());
            for (auto& m : c.mesh) CHECK(m->link_guard_ == on);
            uint32_t ms = 0;
            CHECK(root.idle_control_ok(&ms) && ms == (on && world > 1 ? 1000u : 0u));
        }
        if (world == 1) continue;
        CHECK(!control_keepalive(root.worker_ctrl_fds_[1])); // no TCP options on a local socket
        uint32_t ms = 1;
        CHECK(send_all(c.mesh[1]->rank0_ctrl_fd_, "x", 1));
        CHECK(root.idle_control_ok(&ms) && ms == 1);
        char ch = 0;
        CHECK(::recv(root.worker_ctrl_fds_[1], &ch, 1, MSG_DONTWAIT) == 1 && ch == 'x');
        c.mesh.back()->close_all();
        CHECK(!root.idle_control_ok(&ms));

        // No listener or traffic needed to read the options back.
        for (auto& m : c.mesh) m->close_all();
        for (int r = 1; r < world; ++r) {
            root.worker_ctrl_fds_[r] = loopback_socket();
            c.mesh[r]->rank0_ctrl_fd_ = loopback_socket();
        }
        for (auto& m : c.mesh) CHECK(m->enable_link_guard());
        for (int r = 1; r < world; ++r) {
            for (int fd : {c.mesh[0]->worker_ctrl_fds_[r], c.mesh[r]->rank0_ctrl_fd_}) {
                const auto option = [&](int level, int name) {
                    int value = 0;
                    socklen_t len = sizeof(value);
                    CHECK(::getsockopt(fd, level, name, &value, &len) == 0);
                    return value;
                };
                CHECK(option(SOL_SOCKET, SO_KEEPALIVE) != 0);
#ifdef __APPLE__
                CHECK(option(IPPROTO_TCP, TCP_KEEPALIVE) == 180);
#else
                CHECK(option(IPPROTO_TCP, TCP_KEEPIDLE) == 180);
#endif
                CHECK(option(IPPROTO_TCP, TCP_KEEPINTVL) == 15);
                CHECK(option(IPPROTO_TCP, TCP_KEEPCNT) == 6);
            }
        }
    }
    // DS41_LINK_GUARD default-ON parser and 14_c_api.cuh wiring
    CHECK(ds41::ctrl::parse_link_guard_str(nullptr));
    CHECK(ds41::ctrl::parse_link_guard_str(""));
    CHECK(ds41::ctrl::parse_link_guard_str("1"));
    CHECK(ds41::ctrl::parse_link_guard_str("on"));
    CHECK(ds41::ctrl::parse_link_guard_str("ON"));
    CHECK(ds41::ctrl::parse_link_guard_str("true"));
    CHECK(ds41::ctrl::parse_link_guard_str("TRUE"));
    CHECK(!ds41::ctrl::parse_link_guard_str("0"));
    CHECK(!ds41::ctrl::parse_link_guard_str("off"));
    CHECK(!ds41::ctrl::parse_link_guard_str("OFF"));
    CHECK(!ds41::ctrl::parse_link_guard_str("false"));
    CHECK(!ds41::ctrl::parse_link_guard_str("FALSE"));
    CHECK(!ds41::ctrl::parse_link_guard_str("invalid"));
    {
        std::ifstream api("src/engine/14_c_api.cuh");
        CHECK(api.is_open());
        const std::string src((std::istreambuf_iterator<char>(api)), std::istreambuf_iterator<char>());
        CHECK(src.find("const bool want_guard = ds41::ctrl::link_guard_enabled_from_env();") != std::string::npos);
    }
    std::puts("[PASS] idle controls, unanimous guard, unread data, missing last worker");
}

void test_plain_start() {
    for (int world : {2, 3, 4}) {
        Cluster c(world);
        const int base = free_base_port();
        c.run([&](Mesh& m) {
            if (m.rank_ == 1) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return connect_rank(m, base) && m.control_ready_barrier();
        });
        CHECK(c.all_ok());
        // Every rank reads its own limit; all take the smallest, and learn whose it was.
        const std::array<int32_t, 4> chunk{16384, 8192, 16384, 4096};
        std::array<int32_t, 4> got{};
        std::array<int, 4> whose{};
        c.run([&](Mesh& m) {
            const size_t r = static_cast<size_t>(m.rank_);
            got[r] = chunk[r];
            return m.agree_on_smallest(got[r], whose[r], "chunk");
        });
        CHECK(c.all_ok());
        for (size_t r = 0; r < static_cast<size_t>(world); ++r) {
            CHECK(got[r] == (world == 4 ? 4096 : 8192));
            CHECK(whose[r] == (world == 4 ? 3 : 1));
        }
        ds41::StartupAgreement a{};
        a.abi_version = 1u;
        a.world_size = static_cast<uint8_t>(world);
        a.max_slots = 16u;
        a.kv_pool_tokens = 524288u;
        a.max_graph_m = 64u;
        std::vector<std::string> err(static_cast<size_t>(world));
        c.run([&](Mesh& m) { return m.exchange_and_verify_startup_agreement(a, &err[static_cast<size_t>(m.rank_)]); });
        if (!c.all_ok()) std::fprintf(stderr, "%s\n", err[0].c_str());
        CHECK(c.all_ok());
    }
    Mesh alone(0, 1);
    int32_t v = 7;
    int whose = -1;
    CHECK(alone.agree_on_smallest(v, whose, "chunk") && v == 7 && whose == 0);
    std::printf("[PASS] ranks start in any order, for 2, 3 and 4 nodes\n");
}

void test_strangers_do_not_take_a_port() {
    Cluster c(4);
    const int base = free_base_port();
    std::atomic<bool> strangers_in{false};
    int silent = -1, http = -1, half = -1, wrong_rank = -1;
    std::thread s([&] {
        silent = connect_to(base + 101);
        http = connect_to(base + 102);
        CHECK(::send(http, "GET /metrics HTTP/1.1\r\n\r\n", 25, 0) == 25);
        ::close(connect_to(base + 103)); // looks whether the port is open
        half = connect_to(base + 103);
        CHECK(::send(half, "WSSD", 4, 0) == 4);
        wrong_rank = connect_to(base + 103);
        const HandshakePacket two{kCtrlHandshakeMagic, 2u, 4u, 43u};
        CHECK(::send(wrong_rank, &two, sizeof(two), 0) == sizeof(two));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        strangers_in = true;
    });
    c.run([&](Mesh& m) {
        while (m.rank_ != 0 && !strangers_in) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return connect_rank(m, base) && m.control_ready_barrier();
    });
    s.join();
    CHECK(c.all_ok());
    for (int fd : {silent, http, half, wrong_rank}) {
        CHECK(closed_within(fd, 1000));
        ::close(fd);
    }
    std::printf("[PASS] silent, foreign and wrong connections do not take the place of a rank\n");
}

void test_silent_stranger_is_dropped() {
    // The rank itself never comes. The stranger loses its socket after the greeting limit, and the start ends in time.
    Cluster c(2);
    const int base = free_base_port();
    g_greeting_sec = 1;
    g_connect_sec = 3;
    std::vector<int> fds;
    std::thread s([&] {
        fds.push_back(connect_to(base + 101));
        // More than rank 0 keeps, but no faster than it takes them: only five fit in the queue of the port, and Linux
        // lets the next one wait a full second. Three of those, and rank 0 has stopped listening, as it should.
        const sockaddr_in a = loopback(base + 101);
        for (int i = 1; i < 20; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const int fd = connect_until(a, Clock::now() + std::chrono::milliseconds(100));
            if (fd >= 0) fds.push_back(fd);
        }
        CHECK(closed_within(fds[0], 2500) && closed_within(fds.back(), 2500));
    });
    const double sec = seconds_of([&] { c.run([&](Mesh& m) { return connect_rank(m, base); }, /*absent=*/1); });
    s.join();
    for (int fd : fds) ::close(fd);
    CHECK(!c.ok[0] && sec > 2.5 && sec < 6.0);
    g_greeting_sec = 2;
    g_connect_sec = 8;
    std::printf("[PASS] a silent connection is dropped, and the start ends after its limit (%.1f s)\n", sec);
}

void test_other_settings_fail_at_once() {
    // The rank with other settings starts last. If it came first, rank 0 would close its ports while another rank
    // still waits between two attempts, and that rank would give up only after its limit for connecting.
    const auto last = [](const Mesh& m, int rank) {
        if (m.rank_ == rank) std::this_thread::sleep_for(std::chrono::milliseconds(300));
    };
    {
        Cluster c(3);
        const int base = free_base_port();
        const double sec = seconds_of([&] {
            c.run([&](Mesh& m) {
                last(m, 2);
                return connect_rank(m, base, m.rank_ == 2 ? 40 : 43);
            });
        });
        CHECK(!c.ok[0] && !c.ok[1] && !c.ok[2] && sec < 5.0);
    }
    {
        Cluster c(4);
        const int base = free_base_port();
        c.run([&](Mesh& m) {
            last(m, 1);
            return connect_rank(m, base, 43, m.rank_ == 1 ? CtrlTransport::Sparknet : CtrlTransport::Roce);
        });
        CHECK(!c.ok[0] && !c.ok[1] && !c.ok[2] && !c.ok[3]);
    }
    for (auto other : {CtrlTransport::Roce, CtrlTransport::Tp3Switched, CtrlTransport::Sparknet}) {
        Cluster c(3);
        const int base = free_base_port();
        c.run([&](Mesh& m) {
            last(m, 1);
            return connect_rank(m, base, 43, m.rank_ == 1 ? other : CtrlTransport::Tp3Chain);
        });
        CHECK(!c.ok[0] && !c.ok[1] && !c.ok[2]);
    }
    std::printf("[PASS] a rank with other settings ends the start at once\n");
}

void test_worker_checks_who_answers() {
    for (const bool right : {true, false}) {
        const int base = free_base_port();
        const int l = loopback_socket();
        const int one = 1;
        (void)::setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        const sockaddr_in a = loopback(base + 101);
        CHECK(::bind(l, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0 && ::listen(l, 1) == 0);
        std::thread other([&] {
            const int fd = ::accept(l, nullptr, nullptr);
            HandshakePacket hs{};
            CHECK(recv_all_deadline(fd, &hs, sizeof(hs), Clock::now() + std::chrono::seconds(5)) && hs.rank == 1u);
            hs.rank = right ? 0u : 2u;
            CHECK(send_all(fd, &hs, sizeof(hs)));
            ::close(fd);
        });
        Mesh m(1, 4);
        CHECK(connect_rank(m, base) == right);
        other.join();
        ::close(l);
    }
    std::printf("[PASS] a worker accepts the greeting of rank 0 only\n");
}

void test_silent_rank_ends_the_start() {
    using Step = std::function<bool(Mesh&, std::string&)>;
    const std::vector<std::pair<const char*, Step>> steps{
        {"ready barrier", [](Mesh& m, std::string&) { return m.control_ready_barrier(); }},
        {"startup agreement", [](Mesh& m, std::string& err) {
             ds41::StartupAgreement a{};
             return m.exchange_and_verify_startup_agreement(a, &err);
         }},
        {"smallest chunk", [](Mesh& m, std::string&) {
             int32_t v = 1;
             int whose = 0;
             return m.agree_on_smallest(v, whose, "chunk");
         }},
    };
    for (const auto& s : steps) {
        const char* const name = s.first;
        const Step& step = s.second;
        Cluster c(4);
        const int base = free_base_port();
        c.run([&](Mesh& m) { return connect_rank(m, base); });
        CHECK(c.all_ok());
        std::array<std::string, 4> err;
        // Rank 2 is connected and hangs. Rank 0 gives up after its limit, and the others when it closes.
        const double sec = seconds_of([&] {
            c.run([&](Mesh& m) { return step(m, err[static_cast<size_t>(m.rank_)]); }, /*absent=*/2);
        });
        CHECK(!c.ok[0] && !c.ok[1] && !c.ok[3]);
        CHECK(sec > 1.5 && sec < 3.9);
        if (!err[0].empty()) CHECK(err[0].find("rank 2") != std::string::npos);
        std::printf("[PASS] %s: a silent rank ends the start after %.1f s\n", name, sec);
    }
}

// The links between the other ranks may take longer than those of rank 0, up to the limit for each of them.
void test_barrier_waits_for_slow_links() {
    Cluster c(4);
    const int base = free_base_port();
    const double sec = seconds_of([&] {
        c.run([&](Mesh& m) {
            if (!connect_rank(m, base)) return false;
            if (m.rank_ >= 2) std::this_thread::sleep_for(std::chrono::milliseconds(2300));
            return m.control_ready_barrier();
        });
    });
    CHECK(c.all_ok() && sec > 2.2);
    std::printf("[PASS] the barrier waits as long as three links in a row may take\n");
}

// A rank that is gone when rank 0 answers: no other rank may hear that all is well.
void test_agreement_with_a_rank_that_left() {
    for (const bool reset : {false, true}) {
        Cluster c(4);
        const int base = free_base_port();
        c.run([&](Mesh& m) { return connect_rank(m, base); });
        CHECK(c.all_ok());
        ds41::StartupAgreement a{};
        a.abi_version = 1u;
        a.world_size = 4u;
        a.max_slots = 16u;
        a.kv_pool_tokens = 524288u;
        a.max_graph_m = 64u;
        std::array<std::string, 4> err;
        c.run([&](Mesh& m) {
            if (m.rank_ == 1) {
                CHECK(send_all(m.rank0_ctrl_fd_, &a, sizeof(a)));
                std::this_thread::sleep_for(std::chrono::milliseconds(100)); // rank 0 has read it
                const struct linger now{1, 0};
                if (reset) (void)::setsockopt(m.rank0_ctrl_fd_, SOL_SOCKET, SO_LINGER, &now, sizeof(now));
                return false;
            }
            if (m.rank_ == 3) std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return m.exchange_and_verify_startup_agreement(a, &err[static_cast<size_t>(m.rank_)]);
        });
        CHECK(!c.ok[0] && !c.ok[2] && !c.ok[3]);
        CHECK(err[0].find("rank 1") != std::string::npos);
    }
    std::printf("[PASS] no rank starts if one has left during the agreement\n");
}

void test_connect_has_a_limit() {
    const int l = loopback_socket();
    sockaddr_in a = loopback(0);
    socklen_t len = sizeof(a);
    CHECK(::bind(l, reinterpret_cast<const sockaddr*>(&a), sizeof(a)) == 0 && ::listen(l, 1) == 0);
    CHECK(::getsockname(l, reinterpret_cast<sockaddr*>(&a), &len) == 0);
    std::vector<int> in;
    double sec = 0;
    for (int i = 0; i < 300; ++i) { // until the queue is full and the system no longer answers
        int fd = -1;
        sec = seconds_of([&] { fd = connect_until(a, Clock::now() + std::chrono::milliseconds(400)); });
        CHECK(sec < 1.5);
        if (fd < 0) break;
        CHECK((::fcntl(fd, F_GETFL, 0) & O_NONBLOCK) == 0);
        in.push_back(fd);
    }
    CHECK(!in.empty());
    for (int fd : in) ::close(fd);
    ::close(l);
    CHECK(connect_until(a, Clock::now() + std::chrono::seconds(5)) < 0); // nobody listens
    std::printf("[PASS] a connection attempt ends at the deadline (%zu connected, the last one took %.2f s)\n", in.size(), sec);
}

// All attempts of a client together have one limit, and none follows when rank 0 has left.
void test_link_attempts_end() {
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    const auto never = Clock::time_point::max();
    const auto tries = [&](bool server, int rank0_fd, Clock::time_point until, int works_at, int ms = 0) {
        int        n    = 0;
        const bool done = connect_link(server, rank0_fd, until, [&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            return ++n == works_at;
        });
        CHECK(done == (n == works_at));
        return n;
    };
    CHECK(tries(false, fd[0], never, 3) == 3 && tries(false, -1, never, 3) == 3); // no connection to rank 0 is not a dead rank 0
    CHECK(tries(true, fd[0], never, 3) == 1);
    CHECK(tries(false, fd[0], Clock::now(), 1) == 1); // the first attempt always runs
    const auto began = Clock::now();
    CHECK(tries(false, fd[0], began + std::chrono::milliseconds(700), 21, 200) <= 3);
    CHECK(Clock::now() - began < std::chrono::milliseconds(1500)); // without a limit 6 s
    ::close(fd[1]);
    CHECK(tries(false, fd[0], never, 21) == 1);
    ::close(fd[0]);
    std::printf("[PASS] a client stops trying at its limit, and when rank 0 has left\n");
}

void test_waiting_is_reported() {
    int fd[2];
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    std::FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    const int saved = ::dup(2);
    std::fflush(stderr);
    CHECK(::dup2(::fileno(tmp), 2) == 2);
    uint32_t x = 0;
    const bool got = recv_startup(0, 3, fd[0], &x, sizeof(x), Clock::now() + std::chrono::milliseconds(2300), "test", 1);
    ::close(fd[1]);
    const bool gone = recv_startup(0, 3, fd[0], &x, sizeof(x), Clock::now() + std::chrono::seconds(5), "test", 1);
    std::fflush(stderr);
    CHECK(::dup2(saved, 2) == 2);
    ::close(saved);
    ::close(fd[0]);
    std::rewind(tmp);
    std::string log(4096, '\0');
    log.resize(std::fread(log.data(), 1, log.size(), tmp));
    std::fclose(tmp);
    CHECK(!got && !gone);
    size_t notes = 0;
    for (size_t at = 0; (at = log.find("still waiting for rank 3", at)) != std::string::npos; ++at) ++notes;
    CHECK(notes == 2);
    CHECK(log.find("rank 3 did not answer") != std::string::npos);
    CHECK(log.find("rank 3 closed the connection") != std::string::npos);
    std::printf("[PASS] the log says which rank is awaited, and why the wait ended\n");
}

void test_peer_list();

} // namespace engine

void engine::test_peer_list() {
    std::vector<PeerEndpoint> p;
    CHECK(parse_peers_csv("192.0.2.1:29610, 192.0.2.2:65535", p) && p.size() == 2u && p[1].port == 65535);
    for (const char* bad : {"192.0.2.1:29610abc", "192.0.2.1:", "192.0.2.1:0", "192.0.2.1:65536", "192.0.2.1:4295000000",
                            "192.0.2.1:-1", "192.0.2.1: 1", "192.0.2.1", "host:1", "192.0.2.1:1,,192.0.2.2:1"}) {
        CHECK(!parse_peers_csv(bad, p));
    }
    CHECK(control_ports_fit(29610, 4) && control_ports_fit(65433, 3) && !control_ports_fit(65433, 4));
    std::printf("[PASS] the list of ranks takes whole port numbers only\n");
}

int main(int argc, char** argv) {
    using namespace engine;
    test_peer_list();
    std::signal(SIGPIPE, SIG_IGN);
    test_idle_control();
    if (argc == 2 && std::strcmp(argv[1], "--idle-only") == 0) return 0;
    (void)::setenv("DS41_RDMA_SETUP_TIMEOUT_MS", "1000", 1);
    test_plain_start();
    test_strangers_do_not_take_a_port();
    test_silent_stranger_is_dropped();
    test_other_settings_fail_at_once();
    test_worker_checks_who_answers();
    test_silent_rank_ends_the_start();
    test_barrier_waits_for_slow_links();
    test_agreement_with_a_rank_that_left();
    test_connect_has_a_limit();
    test_link_attempts_end();
    test_waiting_is_reported();
    std::printf("test_startup_sockets_host: OK\n");
    return 0;
}
