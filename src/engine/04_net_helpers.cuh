// src/engine/04_net_helpers.cuh — Peer endpoint parsing and TCP socket helpers
#ifndef DS41_ENGINE_TU
#error "src/engine/04_net_helpers.cuh must only be included from src/ds41_engine.cu"
#endif
// ============================================================================
// Parsing & Socket Helpers
// ============================================================================
struct PeerEndpoint {
    std::string ip;
    int port = 29610;
};

bool parse_peers_csv(const char* peers_str, std::vector<PeerEndpoint>& out) {
    out.clear();
    if (!peers_str || peers_str[0] == '\0') return false;
    std::string s(peers_str);
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        std::string tok = (comma == std::string::npos) ? s.substr(start) : s.substr(start, comma - start);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
        if (tok.empty()) return false;
        size_t colon = tok.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= tok.size()) return false;
        std::string ip = tok.substr(0, colon);
        const std::string digits = tok.substr(colon + 1);
        if (digits.size() > 5u || digits.find_first_not_of("0123456789") != std::string::npos) return false;
        const int port = std::atoi(digits.c_str());
        if (port <= 0 || port > 65535) return false;
        in_addr addr{};
        if (inet_pton(AF_INET, ip.c_str(), &addr) != 1 || addr.s_addr == INADDR_ANY) return false;
        out.push_back({ip, port});
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

// Rank 0 listens on base_port + 100 + r for every other rank r.
constexpr bool control_ports_fit(int base_port, int world_size) noexcept {
    return base_port > 0 && base_port <= 65535 - 100 - (world_size - 1);
}

void parse_verbs_csv(const char* verbs_str, std::string& rail0_dev, std::string& rail1_dev, int& gid_idx) {
    rail0_dev = "rocep1s0f0";
    rail1_dev = "roceP2p1s0f0";
    gid_idx = 3;
    if (!verbs_str || verbs_str[0] == '\0') return;

    std::string s(verbs_str);
    size_t comma = s.find(',');
    std::string first = (comma == std::string::npos) ? s : s.substr(0, comma);
    std::string second = (comma == std::string::npos) ? std::string() : s.substr(comma + 1);

    auto parse_one = [](const std::string& item, std::string& dev_out, int& gid_out) {
        size_t colon = item.find(':');
        if (colon == std::string::npos) {
            if (!item.empty()) dev_out = item;
        } else {
            if (colon > 0) dev_out = item.substr(0, colon);
            if (colon + 1 < item.size()) gid_out = std::atoi(item.substr(colon + 1).c_str());
        }
    };
    int gid0 = 3;
    int gid1 = 3;
    parse_one(first, rail0_dev, gid0);
    if (!second.empty()) {
        parse_one(second, rail1_dev, gid1);
    } else {
        rail1_dev = rail0_dev;
    }
    gid_idx = gid0;
    (void)gid1;
}

bool set_tcp_nodelay(int fd) noexcept {
    int one = 1;
    return setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0;
}

bool send_all(int fd, const void* buf, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, kFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all_deadline(
    int fd,
    const void* buf,
    size_t len,
    std::chrono::steady_clock::time_point deadline
) noexcept {
    if (len == 0u) return true;
    if (fd < 0 || !buf) return false;
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0u;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL | MSG_DONTWAIT;
#else
    constexpr int kFlags = MSG_DONTWAIT;
#endif
    while (sent < len) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        const ssize_t n = ::send(fd, p + sent, len - sent, kFlags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        const int pr = ::poll(&pfd, 1, rem_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) return false;
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    }
    return true;
}

bool recv_all_deadline(
    int fd,
    void* buf,
    size_t len,
    std::chrono::steady_clock::time_point deadline
) noexcept {
    if (len == 0u) return true;
    if (fd < 0 || !buf) return false;
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    while (got < len) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        const ssize_t n = ::recv(fd, p + got, len - got, MSG_DONTWAIT);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, rem_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) return false;
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
    }
    return true;
}

// Per exchange. Long enough for a slow memory registration on one rank, short enough to report a dead one.
inline constexpr int kSparknetStartupExchangeSec = 60;

// Startup all-gather of one fixed-size record per rank over the control sockets (star through rank 0).
// The deadline covers the whole exchange, so a rank that sends another length, or nothing, ends it.
// `failed_peer_out` gets the rank this one was waiting for.
inline bool star_allgather_deadline(
    int rank,
    int world_size,
    int rank0_fd,
    const int* worker_fds, // rank 0 only, indexed by rank
    const void* local_in,
    void* out_all,
    size_t nbytes,
    std::chrono::steady_clock::time_point deadline,
    int* failed_peer_out = nullptr
) noexcept {
    auto fail = [&](int peer) noexcept {
        if (failed_peer_out) *failed_peer_out = peer;
        return false;
    };
    if (!local_in || !out_all || nbytes == 0u) return fail(rank);
    auto* dst = static_cast<uint8_t*>(out_all);
    const size_t all_bytes = static_cast<size_t>(world_size) * nbytes;
    if (rank != 0) {
        return (send_all_deadline(rank0_fd, local_in, nbytes, deadline) &&
                recv_all_deadline(rank0_fd, dst, all_bytes, deadline)) || fail(0);
    }
    if (!worker_fds) return fail(rank);
    std::memcpy(dst, local_in, nbytes);
    for (int r = 1; r < world_size; ++r) {
        if (!recv_all_deadline(worker_fds[r], dst + static_cast<size_t>(r) * nbytes, nbytes, deadline)) return fail(r);
    }
    for (int r = 1; r < world_size; ++r) {
        if (!send_all_deadline(worker_fds[r], dst, all_bytes, deadline)) return fail(r);
    }
    return true;
}

// Limits of the other startup waits, so that a rank that hangs, or whose computer is gone, cannot keep the
// others waiting without a word.
inline constexpr int kStartupGreetingSec  = 10;  // a rank greets right after it has connected
inline constexpr int kStartupConnectSec   = 180; // the ranks load their packs first, at different speeds
inline constexpr int kStartupLinksSec     = 60;  // on top of the time that the RDMA links may take
inline constexpr int kStartupExchangeSec  = 120; // memory registration and small allocations
inline constexpr int kStartupAgreementSec = 900; // the KV pool, experts from the SSD and the Engram cache come first
inline constexpr int kStartupNoteSec      = 30;  // a line in the log while a rank is awaited

// TCP connection to `addr`, or -1. One attempt ends after 10 s, and none goes past `deadline`: without that the
// system decides, which can take minutes if nothing answers.
inline int connect_until(const sockaddr_in& addr, std::chrono::steady_clock::time_point deadline) noexcept {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    const int fl = ::fcntl(fd, F_GETFL, 0);
    bool ok = fl >= 0 && ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
    if (ok && ::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        const auto until = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::seconds(10));
        ok = errno == EINPROGRESS;
        for (int pr = 0; ok && pr == 0;) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now()).count();
            struct pollfd pfd{fd, POLLOUT, 0};
            pr = left > 0 ? ::poll(&pfd, 1, static_cast<int>(left)) : -1;
            if (pr < 0) ok = left > 0 && errno == EINTR;
            if (pr < 0 && ok) pr = 0;
        }
        int err = 0;
        socklen_t err_len = sizeof(err);
        ok = ok && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &err_len) == 0 && err == 0;
    }
    if (ok && ::fcntl(fd, F_SETFL, fl) == 0) return fd;
    ::close(fd);
    return -1;
}

// The other side has closed this connection and nothing is left to read.
inline bool closed_by_peer(int fd) noexcept {
    char c = 0;
    const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

// recv_all_deadline() with a line in the log every `note_sec` while nothing comes, and the reason if it fails.
inline bool recv_startup(
    int rank,
    int peer,
    int fd,
    void* buf,
    size_t len,
    std::chrono::steady_clock::time_point deadline,
    const char* what,
    int note_sec = kStartupNoteSec
) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto began = Clock::now();
    const auto waited = [&]() noexcept {
        return static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - began).count());
    };
    auto note = began + std::chrono::seconds(note_sec);
    while (fd >= 0) {
        const auto now = Clock::now();
        if (now >= deadline) break;
        if (now >= note) {
            std::fprintf(stderr, "[ds41_engine] rank=%d %s: still waiting for rank %d (%lld s)\n", rank, what, peer, waited());
            note = now + std::chrono::seconds(note_sec);
        }
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(std::min(deadline, note) - now).count();
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, static_cast<int>(std::max<long long>(1, left)));
        if (pr < 0 && errno != EINTR) break;
        if (pr > 0) {
            if (recv_all_deadline(fd, buf, len, deadline)) return true;
            break;
        }
    }
    const bool late = fd >= 0 && Clock::now() >= deadline;
    std::fprintf(stderr, "[ds41_engine] rank=%d %s: rank %d %s after %lld s\n", rank, what, peer,
                 late ? "did not answer: gave up" : "closed the connection", waited());
    return false;
}

inline bool send_startup(
    int rank,
    int peer,
    int fd,
    const void* buf,
    size_t len,
    std::chrono::steady_clock::time_point deadline,
    const char* what
) noexcept {
    if (send_all_deadline(fd, buf, len, deadline)) return true;
    std::fprintf(stderr, "[ds41_engine] rank=%d %s: could not send to rank %d\n", rank, what, peer);
    return false;
}

enum class Greeting {
    kRank,          // the rank that this port is for, with the same settings
    kStranger,      // not one of our ranks: drop it and keep the port open
    kOtherSettings, // that rank, but it cannot work with this one: the start ends
};

// Rank 0: takes one connection per worker from listen_fds[1..world_size-1] into worker_fds and closes the
// listeners. A port stays open until the rank it belongs to has greeted. So a connection that says nothing,
// or something else (a port scanner, a health check), loses only its own socket. `judge(rank, packet)` decides.
template <class Packet, class Judge>
bool accept_greetings(
    int world_size,
    int* listen_fds,
    int* worker_fds,
    std::chrono::steady_clock::time_point deadline,
    std::chrono::milliseconds greeting_limit,
    Judge&& judge
) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t kMaxSilent = 16u; // per port: past this, the oldest one goes first
    struct Pending {
        int fd = -1;
        int rank = 0;
        size_t got = 0u;
        Clock::time_point until{};
        std::string from;
        std::array<uint8_t, sizeof(Packet)> bytes{};
    };
    std::vector<Pending> pending;
    int dropped = 0;
    const auto drop = [&](size_t i, const char* why) {
        if (why && ++dropped <= 8) {
            std::fprintf(stderr, "[ds41_engine] rank=0 dropped a connection from %s to the port of rank %d: %s\n",
                         pending[i].from.c_str(), pending[i].rank, why);
        }
        ::close(pending[i].fd);
        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));
    };
    const auto finish = [&](bool ok) {
        while (!pending.empty()) drop(pending.size() - 1u, nullptr);
        for (int r = 1; r < world_size; ++r) {
            if (listen_fds[r] >= 0) ::close(listen_fds[r]);
            listen_fds[r] = -1;
        }
        return ok;
    };

    for (int r = 1; r < world_size; ++r) {
        // A connection that is gone again must not make accept() wait for the next one.
        const int fl = ::fcntl(listen_fds[r], F_GETFL, 0);
        if (fl < 0 || ::fcntl(listen_fds[r], F_SETFL, fl | O_NONBLOCK) != 0) return finish(false);
    }
    for (;;) {
        std::string missing;
        for (int r = 1; r < world_size; ++r) {
            if (worker_fds[r] < 0) missing += (missing.empty() ? "" : ",") + std::to_string(r);
        }
        if (missing.empty()) return finish(true);
        const auto now = Clock::now();
        if (now >= deadline) {
            std::fprintf(stderr, "[ds41_engine] rank=0 timed out waiting for rank %s\n", missing.c_str());
            return finish(false);
        }
        for (size_t i = pending.size(); i-- > 0u;) {
            if (now >= pending[i].until) drop(i, "it did not greet in time");
        }

        std::vector<struct pollfd> pfds;
        for (const Pending& p : pending) pfds.push_back({p.fd, POLLIN, 0});
        std::vector<int> open_ranks;
        for (int r = 1; r < world_size; ++r) {
            if (listen_fds[r] < 0) continue;
            pfds.push_back({listen_fds[r], POLLIN, 0});
            open_ranks.push_back(r);
        }
        const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 200);
        if (pr < 0 && errno != EINTR) return finish(false);
        if (pr <= 0) continue;

        const size_t n_pending = pending.size();
        for (size_t i = n_pending; i-- > 0u;) {
            if (pfds[i].revents == 0) continue;
            Pending& p = pending[i];
            if (worker_fds[p.rank] >= 0) { // the right one came in this round
                drop(i, nullptr);
                continue;
            }
            const ssize_t n = ::recv(p.fd, p.bytes.data() + p.got, p.bytes.size() - p.got, MSG_DONTWAIT);
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (n <= 0) {
                drop(i, "it closed without a greeting");
                continue;
            }
            p.got += static_cast<size_t>(n);
            if (p.got < p.bytes.size()) continue;
            Packet pkt{};
            std::memcpy(&pkt, p.bytes.data(), sizeof(pkt));
            const int r = p.rank;
            switch (judge(r, pkt)) {
                case Greeting::kStranger: drop(i, "it is not that rank"); break;
                case Greeting::kOtherSettings: return finish(false);
                case Greeting::kRank:
                    worker_fds[r] = p.fd;
                    pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));
                    ::close(listen_fds[r]);
                    listen_fds[r] = -1;
                    break;
            }
        }
        for (size_t i = pending.size(); i-- > 0u;) {
            if (worker_fds[pending[i].rank] >= 0) drop(i, nullptr);
        }

        for (size_t k = 0u; k < open_ranks.size(); ++k) {
            const int r = open_ranks[k];
            if ((pfds[n_pending + k].revents & POLLIN) == 0 || listen_fds[r] < 0) continue;
            sockaddr_in from{};
            socklen_t from_len = sizeof(from);
            const int fd = ::accept(listen_fds[r], reinterpret_cast<sockaddr*>(&from), &from_len);
            if (fd < 0) continue;
            const int fl = ::fcntl(fd, F_GETFL, 0);
            if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK); // some systems pass it on
            (void)set_tcp_nodelay(fd);
            size_t silent = 0u, oldest = pending.size();
            for (size_t i = pending.size(); i-- > 0u;) {
                if (pending[i].rank == r) { ++silent; oldest = i; }
            }
            if (silent >= kMaxSilent) drop(oldest, "too many connections that say nothing");
            char text[INET_ADDRSTRLEN]{};
            Pending p{};
            p.fd = fd;
            p.rank = r;
            p.until = Clock::now() + greeting_limit;
            p.from = ::inet_ntop(AF_INET, &from.sin_addr, text, sizeof(text)) ? text : "?";
            pending.push_back(std::move(p));
        }
    }
}

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool file_exists_regular(const std::string& path) noexcept {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

inline std::string dirname_of(const std::string& path) {
    size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

