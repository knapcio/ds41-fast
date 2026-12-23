#pragma once

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace ds41::ctrl {

// ============================================================================
// Pass 16J Target 2: Low-Latency Control-Plane Fastpath
//
// 1. Dedicated one-sided RDMA Control Channel parameters (Rail 0 RC QP):
//    - 64 x 320 KiB receive ring (20 MiB per link including optional draft tables).
//      sparknet has its own ring with 4 KiB slots: pass its limit to plan_ctrl_send().
//    - Payloads fitting one slot go over RoCE RDMA_WRITE_WITH_IMM (~2 us vs ~120 us TCP),
//      with payloads <= 256 B sent via IBV_SEND_INLINE (zero NIC DMA read).
//    - Credit window of 48 (< 64) prevents ring overwrite without per-cmd ACK;
//      reset to 0 after every synchronous 4-rank collective, or drained via
//      CMD_CTRL_TCP_SYNC(flags=1) if >= 48 non-collective control commands queue.
// 2. Strict FIFO ordering between RDMA control messages and oversize
//    TCP control messages via `RdmaCtrlSyncState` + `CMD_CTRL_TCP_SYNC`.
// 3. Single-`recv` buffered TCP reader (`CtrlRxBuffer`) eliminating 6-9 syscalls
//    per control command on TCP fallback / large prefill commands.
// ============================================================================

inline constexpr uint32_t kRdmaCtrlRingSlots       = 64u;
inline constexpr uint32_t kRdmaCtrlRingMask        = kRdmaCtrlRingSlots - 1u;
inline constexpr size_t   kRdmaCtrlSlotBytes       = 320u * 1024u;
inline constexpr size_t   kRdmaCtrlMaxPayloadBytes = kRdmaCtrlSlotBytes - 16u;
inline constexpr uint32_t kRdmaCtrlCreditWindow    = 48u;
inline constexpr uint32_t kCtrlSyncAckMagic        = 0x53594E43u; // "SYNC"

static_assert((kRdmaCtrlRingSlots & (kRdmaCtrlRingSlots - 1u)) == 0u,
              "kRdmaCtrlRingSlots must be a power of 2");
static_assert(kRdmaCtrlCreditWindow < kRdmaCtrlRingSlots,
              "kRdmaCtrlCreditWindow must be strictly smaller than ring capacity");
static_assert(kRdmaCtrlMaxPayloadBytes <= kRdmaCtrlSlotBytes,
              "kRdmaCtrlMaxPayloadBytes must fit inside a ring slot");

inline bool parse_rdma_ctrl_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return true; // default ON for W=4 RoCE
    if (std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "OFF") == 0 ||
        std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0) {
        return false;
    }
    return std::atoi(raw) != 0 ||
           std::strcmp(raw, "on") == 0 ||
           std::strcmp(raw, "ON") == 0 ||
           std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "TRUE") == 0;
}

inline bool rdma_ctrl_enabled_from_env() noexcept {
    return parse_rdma_ctrl_str(std::getenv("DS41_RDMA_CTRL"));
}

inline uint32_t rdma_ctrl_slot_index(uint32_t seq) noexcept {
    return seq & kRdmaCtrlRingMask;
}

inline size_t rdma_ctrl_slot_offset(uint32_t seq) noexcept {
    return static_cast<size_t>(rdma_ctrl_slot_index(seq)) * kRdmaCtrlSlotBytes;
}

// Wrap-safe comparison: returns true iff `cur_seq` is strictly behind `target_seq` (mod 2^32).
inline bool seq_is_behind(uint32_t cur_seq, uint32_t target_seq) noexcept {
    return static_cast<int32_t>(cur_seq - target_seq) < 0;
}

// Zero-copy slice reader for RDMA control packets (and unit tests).
class SliceByteReader {
public:
    SliceByteReader(const uint8_t* data, size_t len) noexcept
        : data_(data), len_(len), pos_(0u) {}

    bool read_exact(void* dst, size_t n) noexcept {
        if (n == 0u) return true;
        if (!data_ || !dst || n > len_ - pos_) return false;
        std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    bool read_exact_until(void* dst, size_t n, std::chrono::steady_clock::time_point /*deadline*/) noexcept {
        return read_exact(dst, n);
    }

    bool read_exact_deadline(void* dst, size_t n, int64_t /*timeout_ms*/) noexcept {
        return read_exact(dst, n);
    }

    size_t remaining() const noexcept { return len_ - pos_; }
    size_t consumed() const noexcept { return pos_; }
    bool   exhausted() const noexcept { return pos_ == len_; }
    void   set_deadline(std::chrono::steady_clock::time_point) noexcept {}
    void   set_deadline_if_unset(std::chrono::steady_clock::time_point) noexcept {}
    void   tighten_deadline(std::chrono::steady_clock::time_point) noexcept {}
    void   clear_deadline() noexcept {}

private:
    const uint8_t* data_ = nullptr;
    size_t         len_  = 0u;
    size_t         pos_  = 0u;
};

// Reusable 64 KiB buffered TCP reader: coalesces up to 64 KiB per `recv()` syscall
// so multi-field control commands require 1 syscall instead of 6-9.
class CtrlRxBuffer {
public:
    static constexpr size_t kBufCap = 65536u;

    CtrlRxBuffer() : buf_(kBufCap, 0u) {}

    void reset() noexcept {
        head_ = 0u;
        tail_ = 0u;
        has_buffered_since_ = false;
    }

    size_t available() const noexcept { return tail_ - head_; }
    bool has_buffered() const noexcept { return head_ < tail_; }
    std::chrono::steady_clock::time_point buffered_since_or_now() const noexcept {
        return (has_buffered() && has_buffered_since_) ? buffered_since_ : std::chrono::steady_clock::now();
    }

    // Inject bytes directly (useful for host unit testing without sockets).
    bool feed_bytes(const void* src, size_t n) noexcept {
        if (n == 0u) return true;
        if (!src) return false;
        const bool was_empty = !has_buffered();
        compact_if_needed(n);
        if (n > buf_.size() - tail_) {
            buf_.resize(tail_ + n);
        }
        std::memcpy(buf_.data() + tail_, src, n);
        tail_ += n;
        if (was_empty) {
            buffered_since_ = std::chrono::steady_clock::now();
            has_buffered_since_ = true;
        }
        return true;
    }

#if defined(__linux__) || defined(__APPLE__)
    // Non-blocking drain into internal buffer.
    // Returns: >0 bytes available (including previously buffered), 0 if EAGAIN/would-block, -1 on EOF/error.
    int try_fill_nonblocking(int fd) noexcept {
        if (has_buffered()) return static_cast<int>(available());
        head_ = 0u;
        tail_ = 0u;
        has_buffered_since_ = false;
        if (fd < 0) return -1;
        for (;;) {
            ssize_t r = ::recv(fd, buf_.data(), buf_.size(), MSG_DONTWAIT);
            if (r > 0) {
                tail_ = static_cast<size_t>(r);
                buffered_since_ = std::chrono::steady_clock::now();
                has_buffered_since_ = true;
                return static_cast<int>(r);
            }
            if (r == 0) return -1; // peer closed
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
            return -1;
        }
    }

    // Blocking read of exactly `n` bytes from buffered socket.
    bool read_exact(int fd, void* dst, size_t n) noexcept {
        if (n == 0u) return true;
        if (!dst) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t need = n;

        if (has_buffered()) {
            const size_t take = (available() < need) ? available() : need;
            std::memcpy(out, buf_.data() + head_, take);
            head_ += take;
            out += take;
            need -= take;
            if (head_ == tail_) {
                head_ = 0u;
                tail_ = 0u;
                has_buffered_since_ = false;
            }
        }
        if (need == 0u) return true;
        if (fd < 0) return false;

        // Large payload (> 16 KiB): read directly into destination to avoid extra copy.
        if (need >= 16384u) {
            while (need > 0u) {
                ssize_t r = ::recv(fd, out, need, 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                out += static_cast<size_t>(r);
                need -= static_cast<size_t>(r);
            }
            return true;
        }

        // Small/medium payload: opportunistically read a full chunk into buffer to coalesce
        // all remaining fields (and potentially back-to-back commands) in a single syscall!
        while (need > 0u) {
            head_ = 0u;
            tail_ = 0u;
            has_buffered_since_ = false;
            ssize_t r = ::recv(fd, buf_.data(), buf_.size(), 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            tail_ = static_cast<size_t>(r);
            const size_t take = (tail_ < need) ? tail_ : need;
            std::memcpy(out, buf_.data(), take);
            head_ = take;
            out += take;
            need -= take;
            if (head_ == tail_) {
                head_ = 0u;
                tail_ = 0u;
                has_buffered_since_ = false;
            } else {
                buffered_since_ = std::chrono::steady_clock::now();
                has_buffered_since_ = true;
            }
        }
        return true;
    }

    // Unified deadline-bounded exact read (VMM + A4 Vision): enforces one absolute steady_clock
    // deadline before every buffered take or I/O attempt, pre-buffers small reads with arrival
    // timestamps (`buffered_since_`), and reports `*timed_out_out = true` on expiry.
    bool read_exact_until(
        int fd,
        void* dst,
        size_t n,
        std::chrono::steady_clock::time_point deadline,
        bool* timed_out_out = nullptr
    ) noexcept {
        if (timed_out_out) *timed_out_out = false;
        if (n == 0u) return true;
        if (!dst) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t need = n;

        if (has_buffered()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                if (timed_out_out) *timed_out_out = true;
                return false;
            }
            const size_t take = (available() < need) ? available() : need;
            std::memcpy(out, buf_.data() + head_, take);
            head_ += take;
            out += take;
            need -= take;
            if (head_ == tail_) {
                head_ = 0u;
                tail_ = 0u;
                has_buffered_since_ = false;
            }
        }
        if (need == 0u) return true;
        if (fd < 0) return false;

        auto wait_readable = [&]() noexcept -> bool {
            for (;;) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    if (timed_out_out) *timed_out_out = true;
                    return false;
                }
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                const int wait_ms = (rem_ms <= 0) ? 1 : ((rem_ms > 60000) ? 60000 : static_cast<int>(rem_ms));
                struct pollfd pfd{};
                pfd.fd = fd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, wait_ms);
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (pr == 0) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        if (timed_out_out) *timed_out_out = true;
                        return false;
                    }
                    continue;
                }
                if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
                return true;
            }
        };

        if (need >= 16384u) {
            while (need > 0u) {
                if (!wait_readable()) return false;
                ssize_t r = ::recv(fd, out, need, MSG_DONTWAIT);
                if (r < 0) {
                    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    return false;
                }
                if (r == 0) return false;
                out += static_cast<size_t>(r);
                need -= static_cast<size_t>(r);
            }
            return true;
        }

        while (need > 0u) {
            if (!wait_readable()) return false;
            head_ = 0u;
            tail_ = 0u;
            has_buffered_since_ = false;
            ssize_t r = ::recv(fd, buf_.data(), buf_.size(), MSG_DONTWAIT);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return false;
            }
            if (r == 0) return false;
            tail_ = static_cast<size_t>(r);
            const size_t take = (tail_ < need) ? tail_ : need;
            std::memcpy(out, buf_.data(), take);
            head_ = take;
            out += take;
            need -= take;
            if (head_ == tail_) {
                head_ = 0u;
                tail_ = 0u;
                has_buffered_since_ = false;
            } else {
                buffered_since_ = std::chrono::steady_clock::now();
                has_buffered_since_ = true;
            }
        }
        return true;
    }

    bool read_exact_deadline(int fd, void* dst, size_t n, int64_t timeout_ms) noexcept {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 1);
        return read_exact_until(fd, dst, n, deadline);
    }
#endif

    // Read strictly from already-buffered bytes (used in host tests without a socket).
    bool read_buffered_only(void* dst, size_t n) noexcept {
        if (n == 0u) return true;
        if (!dst || available() < n) return false;
        std::memcpy(dst, buf_.data() + head_, n);
        head_ += n;
        if (head_ == tail_) {
            head_ = 0u;
            tail_ = 0u;
            has_buffered_since_ = false;
        }
        return true;
    }

private:
    void compact_if_needed(size_t incoming) noexcept {
        if (head_ == tail_) {
            head_ = 0u;
            tail_ = 0u;
            has_buffered_since_ = false;
            return;
        }
        if (incoming > buf_.size() - tail_ && head_ > 0u) {
            const size_t rem = tail_ - head_;
            std::memmove(buf_.data(), buf_.data() + head_, rem);
            head_ = 0u;
            tail_ = rem;
        }
    }

    std::vector<uint8_t> buf_;
    size_t head_ = 0u;
    size_t tail_ = 0u;
    bool has_buffered_since_ = false;
    std::chrono::steady_clock::time_point buffered_since_{};
};

// Adapter pairing a `CtrlRxBuffer` + socket fd behind the same `read_exact(dst, n)` interface
// as `SliceByteReader`, so RDMA and TCP control paths share ONE command parser!
#if defined(__linux__) || defined(__APPLE__)
class TcpBufferedByteReader {
public:
    TcpBufferedByteReader(CtrlRxBuffer& buf, int fd) noexcept : buf_(buf), fd_(fd) {}
    TcpBufferedByteReader(
        CtrlRxBuffer& buf,
        int fd,
        std::chrono::steady_clock::time_point deadline
    ) noexcept
        : buf_(buf),
          fd_(fd),
          has_deadline_(deadline != std::chrono::steady_clock::time_point::max()),
          deadline_(deadline) {}

    bool read_exact(void* dst, size_t n) noexcept {
        if (has_deadline_) {
            return buf_.read_exact_until(fd_, dst, n, deadline_, &timed_out_);
        }
        return buf_.read_exact(fd_, dst, n);
    }
    bool read_exact_until(void* dst, size_t n, std::chrono::steady_clock::time_point deadline) noexcept {
        const auto eff_dl = (has_deadline_ && deadline_ < deadline) ? deadline_ : deadline;
        return buf_.read_exact_until(fd_, dst, n, eff_dl, &timed_out_);
    }
    bool read_exact_deadline(void* dst, size_t n, int64_t timeout_ms) noexcept {
        const auto dl = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 1);
        return buf_.read_exact_until(fd_, dst, n, dl, &timed_out_);
    }
    bool timed_out() const noexcept { return timed_out_; }
    bool exhausted() const noexcept { return true; }
    void set_deadline(std::chrono::steady_clock::time_point dl) noexcept {
        if (dl == std::chrono::steady_clock::time_point::max()) {
            clear_deadline();
        } else {
            has_deadline_ = true;
            deadline_ = dl;
        }
    }
    void set_deadline_if_unset(std::chrono::steady_clock::time_point dl) noexcept {
        if (!has_deadline_ && dl != std::chrono::steady_clock::time_point::max()) {
            has_deadline_ = true;
            deadline_ = dl;
        }
    }
    void tighten_deadline(std::chrono::steady_clock::time_point dl) noexcept {
        if (dl == std::chrono::steady_clock::time_point::max()) return;
        if (!has_deadline_ || dl < deadline_) {
            has_deadline_ = true;
            deadline_ = dl;
        }
    }
    void clear_deadline() noexcept {
        has_deadline_ = false;
        deadline_ = std::chrono::steady_clock::time_point::max();
    }
private:
    CtrlRxBuffer& buf_;
    int fd_ = -1;
    bool has_deadline_ = false;
    bool timed_out_ = false;
    std::chrono::steady_clock::time_point deadline_{};
};

// Constructs a deadline-bounded reader for a TCP control frame once its first byte is buffered:
// uses `abs_deadline` when a staged/suspended deadline is active; otherwise, if a full header
// (`complete_header_bytes`) is already buffered in memory (e.g. a second pipelined command behind
// a long-running first command), avoids expiring the already-complete header on stale arrival time,
// while still bounding any partial header awaiting network progress to `default_frame_deadline_ms`.
inline TcpBufferedByteReader make_framed_tcp_reader(
    CtrlRxBuffer& buf,
    int fd,
    bool has_abs_deadline,
    std::chrono::steady_clock::time_point abs_deadline,
    uint32_t default_frame_deadline_ms,
    size_t complete_header_bytes = 0u
) noexcept {
    if (!has_abs_deadline && complete_header_bytes > 0u && buf.available() >= complete_header_bytes) {
        return TcpBufferedByteReader(buf, fd);
    }
    const auto frame_dl = has_abs_deadline
        ? abs_deadline
        : (buf.buffered_since_or_now() + std::chrono::milliseconds(default_frame_deadline_ms));
    return TcpBufferedByteReader(buf, fd, frame_dl);
}
#endif

// Distinct named CMD_EVICT_PARKED flags + single shared wire validator used by both the
// control-plane parser (`06_cluster_mesh.cuh`) and worker dispatcher (`11_worker_step.cuh`).
inline constexpr uint32_t kEvictFlagVmmAck       = 1u << 0; // forced-TCP VMM eviction requiring nonzero monotonic tx_id + ACK
inline constexpr uint32_t kEvictFlagVerifiedVote = 1u << 1; // verified eviction followed by cross-rank vote_all_ranks
inline constexpr uint32_t kEvictFlagValidMask    = kEvictFlagVmmAck | kEvictFlagVerifiedVote;
static_assert((kEvictFlagVmmAck & kEvictFlagVerifiedVote) == 0u, "CMD_EVICT_PARKED flags must be disjoint");

enum class EvictParkedMode : uint8_t {
    Invalid      = 0,
    Ordinary     = 1, // flags == 0, tx_id == 0
    VmmAck       = 2, // flags == kEvictFlagVmmAck, tx_id != 0 and monotonic wrt last_vmm_tx_id
    VerifiedVote = 3, // flags == kEvictFlagVerifiedVote, tx_id == 0
};

inline constexpr EvictParkedMode validate_evict_parked_wire(
    uint32_t flags,
    uint32_t tx_id,
    uint32_t last_vmm_tx_id,
    bool check_monotonic = true
) noexcept {
    if ((flags & ~kEvictFlagValidMask) != 0u) return EvictParkedMode::Invalid;
    const bool has_vmm  = (flags & kEvictFlagVmmAck) != 0u;
    const bool has_vote = (flags & kEvictFlagVerifiedVote) != 0u;
    if (has_vmm && has_vote) return EvictParkedMode::Invalid;
    if (has_vmm) {
        if (tx_id == 0u) return EvictParkedMode::Invalid;
        if (check_monotonic && last_vmm_tx_id != 0u && !seq_is_behind(last_vmm_tx_id, tx_id)) {
            return EvictParkedMode::Invalid;
        }
        return EvictParkedMode::VmmAck;
    }
    if (tx_id != 0u) return EvictParkedMode::Invalid;
    return has_vote ? EvictParkedMode::VerifiedVote : EvictParkedMode::Ordinary;
}

// Strict FIFO ordering & credit-window sync state between RDMA ctrl and TCP ctrl on workers.
struct RdmaCtrlSyncState {
    uint32_t rdma_rx_seq       = 0u;
    bool     tcp_sync_pending  = false;
    uint32_t tcp_sync_target   = 0u;
    bool     tcp_sync_want_ack = false;

    void reset() noexcept {
        rdma_rx_seq       = 0u;
        tcp_sync_pending  = false;
        tcp_sync_target   = 0u;
        tcp_sync_want_ack = false;
    }

    // True when worker may read from TCP control socket (i.e., not currently waiting
    // for earlier RDMA control messages to catch up to a TCP sync barrier).
    bool can_read_tcp() const noexcept {
        return !tcp_sync_pending;
    }

    // Called when worker reads `CMD_CTRL_TCP_SYNC(target_seq, want_ack)` from TCP.
    // Returns true if the sync barrier is ALREADY satisfied (`rdma_rx_seq >= target_seq`),
    // setting `*send_ack_now = want_ack`.
    // Returns false if worker must drain RDMA messages until `rdma_rx_seq == target_seq`.
    bool on_tcp_sync_marker(uint32_t target_seq, bool want_ack, bool* send_ack_now) noexcept {
        if (send_ack_now) *send_ack_now = false;
        if (!seq_is_behind(rdma_rx_seq, target_seq)) {
            tcp_sync_pending  = false;
            tcp_sync_want_ack = false;
            if (send_ack_now) *send_ack_now = want_ack;
            return true;
        }
        tcp_sync_pending  = true;
        tcp_sync_target   = target_seq;
        tcp_sync_want_ack = want_ack;
        return false;
    }

    // Called immediately after worker consumes one RDMA control message at `rdma_rx_seq`.
    // Advances `rdma_rx_seq`. If a pending TCP sync barrier is now satisfied, clears it
    // and sets `*send_ack_now = tcp_sync_want_ack`.
    void on_rdma_consumed(bool* send_ack_now) noexcept {
        if (send_ack_now) *send_ack_now = false;
        ++rdma_rx_seq;
        if (tcp_sync_pending && !seq_is_behind(rdma_rx_seq, tcp_sync_target)) {
            const bool ack = tcp_sync_want_ack;
            tcp_sync_pending  = false;
            tcp_sync_want_ack = false;
            if (send_ack_now) *send_ack_now = ack;
        }
    }
};

// The RDMA control channel after the startup agreement. "Not ready" alone does not say which of the first
// and the last state holds, and only the first one may use plain TCP: a channel that worked before can have
// commands in flight that a worker has not read yet (on ring4 rank 1 still relays them to rank 2), and a
// plain TCP command would overtake them.
enum class RdmaCtrlState : uint8_t {
    DisabledByConfig = 0,    // never agreed at startup: TCP carries every command
    ActiveHealthy = 1,
    NegotiatedButFailed = 2, // agreed, then the transport failed: stop the session
};

inline constexpr RdmaCtrlState rdma_ctrl_state(bool negotiated, bool transport_ready) noexcept {
    if (!negotiated) return RdmaCtrlState::DisabledByConfig;
    return transport_ready ? RdmaCtrlState::ActiveHealthy : RdmaCtrlState::NegotiatedButFailed;
}

// Helper determining whether Rank 0 should route a control packet over RDMA or TCP.
struct CtrlSendPlan {
    bool use_rdma              = false;
    bool need_credit_sync_ack  = false; // must drain RDMA credit window over TCP before RDMA send
    bool prepend_tcp_sync      = false; // must prepend CMD_CTRL_TCP_SYNC(rdma_tx_seq, flags=0) to TCP send
    bool fail_closed           = false; // send nothing, on neither path: poison and abort the session
};

inline CtrlSendPlan plan_ctrl_send(
    RdmaCtrlState state,
    size_t payload_bytes,
    uint32_t unacked_rdma_ctrl,
    bool force_tcp,
    size_t transport_max_payload = kRdmaCtrlMaxPayloadBytes // slot payload of the active control transport
) noexcept {
    CtrlSendPlan plan{};
    if (state != RdmaCtrlState::ActiveHealthy) {
        plan.fail_closed = (state != RdmaCtrlState::DisabledByConfig);
        return plan;
    }
    const size_t rdma_max_payload =
        transport_max_payload < kRdmaCtrlMaxPayloadBytes ? transport_max_payload : kRdmaCtrlMaxPayloadBytes;
    if (!force_tcp && payload_bytes > 0u && payload_bytes <= rdma_max_payload) {
        plan.use_rdma = true;
        plan.need_credit_sync_ack = (unacked_rdma_ctrl >= kRdmaCtrlCreditWindow);
        return plan;
    }
    // Routing via TCP while RDMA ctrl is active: prepend zero-ACK sync barrier if any
    // RDMA control messages may still be in flight ahead of this TCP command.
    plan.use_rdma = false;
    plan.prepend_tcp_sync = (unacked_rdma_ctrl > 0u);
    return plan;
}

// ============================================================================
// Pass 27D: Control-Plane Coalescing (`DS41_CTRL_COALESCE_TRUNC=1`, default ON)
//
// Piggybacks step t's pending `CMD_TRUNCATE_SLOT` (and optional inline
// `finish_fork`) onto step t+1's `CMD_DRAFT_DSPARK` (or `CMD_FORWARD` when
// drafting is skipped), eliminating 1 RoCE control round-trip + 1 worker
// wakeup per steady-state decode step.
//
// Strict Fail-Closed Safety Invariant:
//   - Rank 0 MUST explicitly flush any pending deferred truncate BEFORE any
//     EOS/finish, cancel, exact-prefix sample, prefill, slot eviction/reset/
//     checkpoint/adopt, idle wait (`active_reqs == 0`), or shutdown.
//   - Workers (Ranks 1..3) MUST apply the piggybacked `finish_fork` +
//     `trunc_items` AT THE VERY TOP of `CmdDraftDspark` / `CmdForward` BEFORE
//     executing any draft, prepare_fork, history update, prefetch, snapshot,
//     or forward_tokens, preserving 100% canonical lockstep order with Rank 0!
// ============================================================================

inline bool parse_ctrl_coalesce_trunc_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return true; // default ON
    if (std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "OFF") == 0 ||
        std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0) {
        return false;
    }
    return std::atoi(raw) != 0 ||
           std::strcmp(raw, "on") == 0 ||
           std::strcmp(raw, "ON") == 0 ||
           std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "TRUE") == 0;
}

inline bool ctrl_coalesce_trunc_enabled_from_env() noexcept {
    return parse_ctrl_coalesce_trunc_str(std::getenv("DS41_CTRL_COALESCE_TRUNC"));
}

// 4-byte wire header for piggybacked inline truncate trailers inside
// `CMD_DRAFT_DSPARK` (flag `kDraftFlagInlineTruncate`) or `CMD_FORWARD`
// (flag `kFwdFlagInlineTruncate`).
struct InlineTruncateWireHdr {
    uint16_t count = 0u; // number of WireTruncateItem structs following
    uint16_t flags = 0u; // bit 0: has_finish_fork (WireForkCmd precedes items)
};
static_assert(sizeof(InlineTruncateWireHdr) == 4, "InlineTruncateWireHdr must be 4 bytes");

inline constexpr uint16_t kInlineTruncFlagHasFinishFork = 1u;

// Strict fail-closed eligibility predicate for deferring `broadcast_truncate_slots`
// at the end of a decode step on Rank 0.
inline bool should_defer_truncate_broadcast(
    bool coalesce_enabled,
    int  remaining_active_reqs,
    bool any_finished_this_step,
    bool any_pending_finish_queue,
    bool any_cancelled_req,
    bool any_pending_prefill_req,
    bool any_exact_prefix_hit_req
) noexcept {
    if (!coalesce_enabled) return false;
    if (remaining_active_reqs <= 0) return false;
    if (any_finished_this_step || any_pending_finish_queue) return false;
    if (any_cancelled_req || any_pending_prefill_req || any_exact_prefix_hit_req) return false;
    return true;
}

template <typename TruncItemT, typename ForkCmdT>
struct CoalescedTruncateState {
    std::vector<TruncItemT> items;
    bool                    has_fork = false;
    ForkCmdT                fork_cmd{};

    bool has_pending() const noexcept {
        return has_fork || !items.empty();
    }

    void clear() noexcept {
        items.clear();
        has_fork = false;
        fork_cmd = ForkCmdT{};
    }

    // Stages pending truncate + optional finish_fork. Fail-closed: returns false if
    // previous deferred state was not flushed/consumed yet!
    bool stage(const TruncItemT* in_items, int count, const ForkCmdT* in_fork) {
        if (has_pending()) return false;
        if (count < 0 || (count > 0 && !in_items)) return false;
        if (count == 0 && !in_fork) return true;
        if (count > 0) {
            items.assign(in_items, in_items + count);
        } else {
            items.clear();
        }
        if (in_fork) {
            has_fork = true;
            fork_cmd = *in_fork;
        } else {
            has_fork = false;
            fork_cmd = ForkCmdT{};
        }
        return true;
    }

    size_t inline_payload_bytes() const noexcept {
        if (!has_pending()) return 0u;
        return sizeof(InlineTruncateWireHdr) +
               (has_fork ? sizeof(ForkCmdT) : 0u) +
               items.size() * sizeof(TruncItemT);
    }

    // Writes the inline trailer to `dst` (which must hold at least `inline_payload_bytes()`).
    // Returns bytes written.
    size_t write_inline_trailer(uint8_t* dst) const noexcept {
        if (!has_pending() || !dst) return 0u;
        InlineTruncateWireHdr thdr{};
        thdr.count = static_cast<uint16_t>(items.size());
        thdr.flags = has_fork ? kInlineTruncFlagHasFinishFork : 0u;
        uint8_t* p = dst;
        std::memcpy(p, &thdr, sizeof(thdr));
        p += sizeof(thdr);
        if (has_fork) {
            std::memcpy(p, &fork_cmd, sizeof(ForkCmdT));
            p += sizeof(ForkCmdT);
        }
        if (!items.empty()) {
            const size_t ib = items.size() * sizeof(TruncItemT);
            std::memcpy(p, items.data(), ib);
            p += ib;
        }
        return static_cast<size_t>(p - dst);
    }

    // Parses an inline trailer from any reader implementing `bool read_exact(void*, size_t)`.
    template <typename ReaderT>
    static bool read_inline_trailer(
        ReaderT& reader,
        std::vector<TruncItemT>& out_items,
        bool& out_has_fork,
        ForkCmdT& out_fork,
        uint32_t max_items
    ) {
        out_items.clear();
        out_has_fork = false;
        out_fork = ForkCmdT{};

        InlineTruncateWireHdr thdr{};
        if (!reader.read_exact(&thdr, sizeof(thdr))) return false;
        if ((thdr.flags & ~kInlineTruncFlagHasFinishFork) != 0u) return false;
        const bool has_f = (thdr.flags & kInlineTruncFlagHasFinishFork) != 0u;
        const uint32_t cnt = static_cast<uint32_t>(thdr.count);
        if ((cnt == 0u && !has_f) || cnt > max_items) return false;
        if (has_f) {
            if (!reader.read_exact(&out_fork, sizeof(ForkCmdT))) return false;
            out_has_fork = true;
        }
        if (cnt > 0u) {
            out_items.resize(cnt);
            if (!reader.read_exact(out_items.data(), static_cast<size_t>(cnt) * sizeof(TruncItemT))) {
                out_items.clear();
                out_has_fork = false;
                return false;
            }
        }
        return true;
    }
};

} // namespace ds41::ctrl
