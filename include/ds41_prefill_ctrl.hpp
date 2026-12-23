// include/ds41_prefill_ctrl.hpp — CMD_FORWARD of a prefill chunk: compact rows, RDMA bursts (DS41_ROCE_PREFILL_CTRL)
//
// Rank 0 sends every prefill chunk to the workers as one CMD_FORWARD. With 32,768 rows that is 1.2 MB per
// worker, more than an RDMA control slot holds, so it went over TCP on the management network: 53 to 161 ms
// per chunk on a ring whose management network is Wi-Fi. DS41_ROCE_PREFILL_CTRL=1 (default 1, same value on
// all ranks; set 0 to disable) changes two things. Workers still see exactly the same rows.
//
// 1. Compact rows. If all rows belong to one slot, have consecutive positions and equal sampling parameters,
//    slot, first position and parameters are sent once and only the token ids per row. The worker expands them
//    before anything else looks at the command. This also helps a command that must use TCP.
//
// 2. Bursts. A command that is longer than one control slot goes out as consecutive frames on the RDMA
//    control channel. Only that channel is safe here: Engram threads run collectives on the host data QPs
//    while rank 0 broadcasts, and the direct QPs belong to the ring proxy thread.
//    There is no acknowledgment inside a burst. sparknet's control channel has no way back, and one over TCP
//    is what this feature avoids. So a burst starts only if all of its frames fit into slots that are known
//    to be free, and if no TCP command is waiting to be read. Otherwise the command uses TCP as before.
//    Every prefill chunk ends in a collective, which frees all slots for the next one.
//    A frame is an ordinary control message with its own sequence number. The order against other RDMA and
//    TCP commands therefore follows from the existing rules (RdmaCtrlSyncState).
#ifndef DS41_PREFILL_CTRL_HPP
#define DS41_PREFILL_CTRL_HPP

#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace ds41::prefill_ctrl {

// Default ON (set 0/false/no/off to disable).
inline bool parse_env(const char* e) noexcept { return ds41::parse_bool_with_default(e, true); }
inline bool enabled_from_env() noexcept { return parse_env(std::getenv("DS41_ROCE_PREFILL_CTRL")); }

// Startup agreement: unchanged while off, so the default digest is the one of a build without this feature.
// The tag digit is the revision of both wire formats below.
inline uint64_t fold_startup_agreement(uint64_t digest, bool enabled) noexcept {
    if (!enabled) return digest;
    for (const uint8_t b : {uint8_t('R'), uint8_t('P'), uint8_t('C'), uint8_t('1')}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

// ---- Compact rows ------------------------------------------------------------------------------------------
// Wire: CompactRowsHead, one WireSpT if the command has sampling parameters, M token ids. The rest of the
// command (snapshot, fork, lookahead, truncate, vision, slice, pair) follows unchanged.

struct CompactRowsHead {
    int32_t slot = -1;
    int32_t pos0 = -1;
};
static_assert(sizeof(CompactRowsHead) == 8u && std::is_trivially_copyable<CompactRowsHead>::value);

inline constexpr bool compact_head_ok(int32_t slot, int32_t pos0, int64_t rows) noexcept {
    return rows >= 2 && slot >= 0 && pos0 >= 0 &&
           static_cast<int64_t>(pos0) + rows - 1 <= std::numeric_limits<int32_t>::max();
}

template <typename WireSpT, typename SpT>
inline WireSpT to_wire(const SpT& sp) noexcept {
    return WireSpT{sp.seed, sp.temperature, sp.top_p, sp.top_k};
}

// True if the compact form describes these rows exactly. Parameters are compared as the bytes a worker would
// get, so -0.0 and 0.0 differ and equal NaNs do not.
template <typename WireSpT, typename SpT>
inline bool rows_uniform(const int32_t* slots, const int32_t* positions, const SpT* sps, int rows) noexcept {
    static_assert(sizeof(WireSpT) == sizeof(uint64_t) + 2u * sizeof(float) + 2u * sizeof(int32_t),
                  "sampling parameters with padding cannot be compared as bytes");
    if (rows < 2 || !compact_head_ok(slots[0], positions[0], rows)) return false;
    for (int i = 1; i < rows; ++i) {
        if (slots[i] != slots[0] || positions[i] != positions[0] + i) return false;
    }
    if (sps != nullptr) {
        const WireSpT first = to_wire<WireSpT>(sps[0]);
        for (int i = 1; i < rows; ++i) {
            const WireSpT w = to_wire<WireSpT>(sps[i]);
            if (std::memcmp(&w, &first, sizeof(w)) != 0) return false;
        }
    }
    return true;
}

template <typename WireSpT>
inline constexpr size_t compact_rows_bytes(int rows, bool has_sp) noexcept {
    return sizeof(CompactRowsHead) + (has_sp ? sizeof(WireSpT) : 0u) + static_cast<size_t>(rows) * sizeof(int32_t);
}

// Writes compact_rows_bytes() bytes for rows that passed rows_uniform() and returns the end.
template <typename WireSpT, typename SpT>
inline uint8_t* write_compact_rows(uint8_t* p, const int32_t* slots, const int32_t* tokens,
                                   const int32_t* positions, const SpT* sps, int rows) noexcept {
    const CompactRowsHead head{slots[0], positions[0]};
    std::memcpy(p, &head, sizeof(head));
    p += sizeof(head);
    if (sps != nullptr) {
        const WireSpT w = to_wire<WireSpT>(sps[0]);
        std::memcpy(p, &w, sizeof(w));
        p += sizeof(w);
    }
    const size_t token_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
    std::memcpy(p, tokens, token_bytes);
    return p + token_bytes;
}

// Expands compact rows into the vectors that the long form fills. `rows` was checked against the row limit.
// False: a short or impossible command.
template <typename WireSpT, typename SpT, typename ReaderT>
inline bool read_compact_rows(ReaderT& reader, uint32_t rows, bool has_sp, std::vector<int32_t>& slots,
                              std::vector<int32_t>& tokens, std::vector<int32_t>& positions,
                              std::vector<SpT>& sps) {
    CompactRowsHead head{};
    WireSpT w{};
    sps.clear();
    if (!reader.read_exact(&head, sizeof(head)) || !compact_head_ok(head.slot, head.pos0, rows) ||
        (has_sp && !reader.read_exact(&w, sizeof(w)))) {
        return false;
    }
    tokens.resize(rows);
    if (!reader.read_exact(tokens.data(), static_cast<size_t>(rows) * sizeof(int32_t))) return false;
    slots.assign(rows, head.slot);
    positions.resize(rows);
    for (uint32_t i = 0u; i < rows; ++i) positions[i] = head.pos0 + static_cast<int32_t>(i);
    if (has_sp) sps.assign(rows, SpT{w.seed, w.temperature, w.top_p, w.top_k});
    return true;
}

// ---- Bursts ------------------------------------------------------------------------------------------------

inline constexpr uint32_t kBurstMagic = 0x42435344u; // "DSCB", never the magic of a command

struct BurstFrameHdr {
    uint32_t magic       = kBurstMagic;
    uint32_t first_seq   = 0u; // control sequence number of frame 0
    uint32_t total_bytes = 0u; // length of the whole command
    uint16_t index       = 0u;
    uint16_t count       = 0u;
};
static_assert(sizeof(BurstFrameHdr) == 16u && std::is_trivially_copyable<BurstFrameHdr>::value);

// Slots in use at most when a burst ends, of 64 in both control rings (ds41's own and sparknet's). A worker may
// still read the last message it has acknowledged, so this must stay below 64. It is more than the 48 after which
// a single message asks for an acknowledgment, because 32,768 rows with a lookahead need 49 slots of sparknet.
inline constexpr uint32_t kBurstMaxSlotsInUse = ds41::ctrl::kRdmaCtrlRingSlots - 4u;

// The longest CMD_FORWARD has 32,768 rows of 36 bytes, 16,384 lookahead tokens and small trailers.
inline constexpr size_t kBurstMaxBytes = 2u * 1024u * 1024u;

// Sender and receiver give up on a burst after this time. Far above what 60 small RDMA writes need.
inline constexpr int kBurstTimeoutMs = 5000;

inline constexpr size_t burst_frame_capacity(size_t slot_payload) noexcept {
    return slot_payload > sizeof(BurstFrameHdr) ? slot_payload - sizeof(BurstFrameHdr) : 0u;
}

// Frames for a command of `len` bytes, 0 if it cannot be a burst at all.
inline constexpr uint32_t burst_frames(size_t len, size_t slot_payload) noexcept {
    const size_t cap = burst_frame_capacity(slot_payload);
    if (cap == 0u || len == 0u || len > kBurstMaxBytes) return 0u;
    const size_t n = (len + cap - 1u) / cap;
    return n <= std::numeric_limits<uint16_t>::max() ? static_cast<uint32_t>(n) : 0u;
}

// Number of frames if this command is to go out as a burst, 0 if it takes the normal path (one RDMA message or
// TCP). `slots_in_use`: messages sent since all workers were known to have read everything.
inline constexpr uint32_t plan_burst(bool enabled, bool rdma_active, bool force_tcp, bool tcp_unread, size_t len,
                                     size_t slot_payload, uint32_t slots_in_use) noexcept {
    if (!enabled || !rdma_active || force_tcp || tcp_unread || len <= slot_payload) return 0u;
    const uint32_t n = burst_frames(len, slot_payload);
    return slots_in_use < kBurstMaxSlotsInUse && n <= kBurstMaxSlotsInUse - slots_in_use ? n : 0u;
}

// The longest command that plan_burst() accepts with the same arguments, 0 if none.
inline constexpr size_t burst_room(bool enabled, bool rdma_active, bool force_tcp, bool tcp_unread,
                                   size_t slot_payload, uint32_t slots_in_use) noexcept {
    if (!enabled || !rdma_active || force_tcp || tcp_unread || slots_in_use >= kBurstMaxSlotsInUse) return 0u;
    return std::min(kBurstMaxBytes, (kBurstMaxSlotsInUse - slots_in_use) * burst_frame_capacity(slot_payload));
}

// Cuts `msg` into frames and calls send(data, bytes) for each. `send` has to deliver them with the sequence
// numbers first_seq, first_seq + 1, ... and must not keep the pointer. False as soon as a frame fails.
template <typename SendFrame>
inline bool send_burst(const void* msg, size_t len, size_t slot_payload, uint32_t first_seq,
                       std::vector<uint8_t>& frame, SendFrame&& send) {
    const uint32_t count = burst_frames(len, slot_payload);
    if (msg == nullptr || count == 0u) return false;
    const size_t cap = burst_frame_capacity(slot_payload);
    frame.resize(sizeof(BurstFrameHdr) + std::min(cap, len));
    for (uint32_t i = 0u; i < count; ++i) {
        const size_t off = static_cast<size_t>(i) * cap;
        const size_t bytes = std::min(cap, len - off);
        const BurstFrameHdr hdr{kBurstMagic, first_seq, static_cast<uint32_t>(len), static_cast<uint16_t>(i),
                                static_cast<uint16_t>(count)};
        std::memcpy(frame.data(), &hdr, sizeof(hdr));
        std::memcpy(frame.data() + sizeof(hdr), static_cast<const uint8_t*>(msg) + off, bytes);
        if (!send(static_cast<const void*>(frame.data()), sizeof(hdr) + bytes)) return false;
    }
    return true;
}

inline bool is_burst_frame(const uint8_t* pkt, size_t len) noexcept {
    uint32_t magic = 0u;
    if (pkt == nullptr || len < sizeof(magic)) return false;
    std::memcpy(&magic, pkt, sizeof(magic));
    return magic == kBurstMagic;
}

// Puts the frames of one burst together. Every field of every frame has one legal value once the first frame is
// known, and that one follows from its length and the slot size, so anything else is refused.
class BurstAssembler {
public:
    enum class Status { More, Done, Bad };

    void reset() noexcept {
        next_ = 0u;
        done_ = false;
        first_ = BurstFrameHdr{};
        buf_.clear();
    }

    // `seq` is the control sequence number this packet arrived with. The bytes are copied: the slot is free after it.
    Status accept(uint32_t seq, const uint8_t* pkt, size_t len, size_t slot_payload) {
        BurstFrameHdr h{};
        if (done_ || pkt == nullptr || len <= sizeof(h) || len > slot_payload) return Status::Bad;
        std::memcpy(&h, pkt, sizeof(h));
        if (h.magic != kBurstMagic || h.index != next_ || seq != h.first_seq + next_) return Status::Bad;
        if (next_ == 0u) {
            if (h.count != burst_frames(h.total_bytes, slot_payload) || h.count == 0u) return Status::Bad;
            first_ = h;
            buf_.resize(h.total_bytes);
        } else if (h.first_seq != first_.first_seq || h.total_bytes != first_.total_bytes || h.count != first_.count) {
            return Status::Bad;
        }
        const size_t cap = burst_frame_capacity(slot_payload);
        const size_t off = static_cast<size_t>(next_) * cap;
        const size_t bytes = std::min(cap, buf_.size() - off);
        if (len != sizeof(h) + bytes) return Status::Bad;
        std::memcpy(buf_.data() + off, pkt + sizeof(h), bytes);
        ++next_;
        done_ = next_ == first_.count;
        return done_ ? Status::Done : Status::More;
    }

    // The command, valid until the next reset().
    const uint8_t* data() const noexcept { return buf_.data(); }
    size_t size() const noexcept { return done_ ? buf_.size() : 0u; }

private:
    BurstFrameHdr first_{};
    uint32_t next_ = 0u;
    bool done_ = false;
    std::vector<uint8_t> buf_;
};

// Receives a whole burst, of which `pkt` is the first frame. The other frames are on their way or already in the
// ring, so this waits for them instead of returning to the command loop: no other command can come in between.
//   poll(&pkt, &len)  next message: 1 = arrived, 0 = not yet, below 0 = the channel failed
//   consumed()        advances the sequence number after a frame was copied, false = failed
//   expired()         true once the burst took too long
template <typename Poll, typename Consumed, typename Expired>
inline bool recv_burst(BurstAssembler& rx, uint32_t first_seq, const uint8_t* pkt, size_t len, size_t slot_payload,
                       Poll&& poll, Consumed&& consumed, Expired&& expired) {
    rx.reset();
    for (uint32_t seq = first_seq;; ++seq) {
        const BurstAssembler::Status st = rx.accept(seq, pkt, len, slot_payload);
        if (st == BurstAssembler::Status::Bad || !consumed()) return false;
        if (st == BurstAssembler::Status::Done) return true;
        uint32_t spins = 0u;
        for (;;) {
            const int rc = poll(&pkt, &len);
            if (rc > 0) break;
            if (rc < 0 || ((++spins & 255u) == 0u && expired())) return false;
        }
    }
}

} // namespace ds41::prefill_ctrl

#endif // DS41_PREFILL_CTRL_HPP
