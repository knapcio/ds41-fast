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
        int port = std::atoi(tok.substr(colon + 1).c_str());
        if (port <= 0 || port > 65535) return false;
        in_addr addr{};
        if (inet_pton(AF_INET, ip.c_str(), &addr) != 1 || addr.s_addr == INADDR_ANY) return false;
        out.push_back({ip, port});
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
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

bool recv_all(int fd, void* buf, size_t len) noexcept {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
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

