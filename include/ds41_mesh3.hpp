#pragma once

// ============================================================================
// ds41_mesh3.hpp: world_size 3 host-side mesh pieces used by ClusterMesh.
//
// Kept outside src/engine/*.cuh so they compile and run in host tests without CUDA.
//
//   1. Cabling. In a 3-node ring each peer is behind a different QSFP port:
//        rank r port 0 <-> rank (r + 1) % 3 port 1
//      Each port shows up as two RDMA devices (one per PCIe Gen5 x4 link), so a rank needs
//      four devices, two per cable. TP4 behind a switch reaches every peer through one port,
//      and so do three ranks with DS41_TP3_SWITCHED=1: two devices, shared by both links.
//   2. Two-sided collectives over the two peer links. Both links run at the same time; every
//      call is one round.
//
// `LinkT` is DualRailRoceLink or a test double with the same wire-buffer methods.
// `par(count, body)` must run body(begin, end) over [0, count) and return when all of it is done.
// `exchange(next, prev, nbytes, seq)` is Ring3Exchange, or a wrapper that also measures it.
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ds41::comm {

struct Ring3Cable {
    std::string rail0;
    std::string rail1;
    int         gid = 3; // one GID index per cable, used by both rails
};

struct Ring3Cabling {
    Ring3Cable next{"rocep1s0f0", "roceP2p1s0f0", 3}; // port 0, to (rank + 1) % 3
    Ring3Cable prev{"rocep1s0f1", "roceP2p1s0f1", 3}; // port 1, to (rank + 2) % 3
};

// "1" selects one switched port per node, for bring-up behind the switch of a four-node cluster.
// Unset, empty or "0" keeps the direct cables. All ranks must agree (ctrl_handshake_magic).
inline constexpr const char* kTp3SwitchedEnv = "DS41_TP3_SWITCHED";

inline bool ring3_parse_switched(const char* value, bool& switched, std::string& err) {
    const std::string v(value ? value : "");
    switched = v == "1";
    err.clear();
    if (switched || v.empty() || v == "0") return true;
    err = std::string(kTp3SwitchedEnv) + " must be 0 or 1, got '" + v + "'";
    return false;
}

// Parses "next0:gid,next1:gid,prev0:gid,prev1:gid", or "rail0:gid,rail1:gid" if `switched`. Null or
// empty keeps the defaults: the four devices above, or the two of port 0. Any other number of
// devices is an error: two devices for direct cables would send both peers through one of them.
inline bool ring3_parse_verbs(const char* verbs, bool switched, Ring3Cabling& out, std::string& err) {
    out = Ring3Cabling{};
    err.clear();
    if (switched) out.prev = out.next;
    if (!verbs || verbs[0] == '\0') return true;
    const std::string s(verbs);
    const int count = switched ? 2 : 4;
    std::string dev[4];
    int gid[4] = {0, 0, 0, 0};
    size_t pos = 0u;
    for (int i = 0; i < count; ++i) {
        const size_t comma = s.find(',', pos);
        if ((comma == std::string::npos) != (i == count - 1)) {
            err = switched ? "DS41_TP3_SWITCHED=1 needs exactly two <dev>:<gid> entries, the devices of the switched port"
                           : "world_size 3 needs exactly four <dev>:<gid> entries (next rail 0, next rail 1, prev rail 0, "
                             "prev rail 1), or DS41_TP3_SWITCHED=1 and two entries behind a switch";
            err += ", got '" + s + "'";
            return false;
        }
        const std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma + 1u;
        const size_t colon = item.find(':');
        const std::string num = colon == std::string::npos ? std::string() : item.substr(colon + 1u);
        const bool digits = !num.empty() && num.size() <= 3u && num.find_first_not_of("0123456789") == std::string::npos;
        if (colon == 0u || !digits || std::atoi(num.c_str()) > 255) {
            err = "bad verbs entry '" + item + "', expected <dev>:<gid>";
            return false;
        }
        dev[i] = item.substr(0, colon);
        gid[i] = std::atoi(num.c_str());
        for (int j = 0; j < i; ++j) {
            if (dev[j] == dev[i]) {
                err = "verbs device '" + dev[i] + "' is listed twice";
                return false;
            }
        }
    }
    if (gid[0] != gid[1] || gid[2] != gid[3]) {
        err = "both rails of a cable must use the same GID index";
        return false;
    }
    out.next = {dev[0], dev[1], gid[0]};
    out.prev = switched ? out.next : Ring3Cable{dev[2], dev[3], gid[2]};
    return true;
}

inline const Ring3Cable& ring3_cable(const Ring3Cabling& c, int self, int peer) noexcept {
    return ring_peer_index(self, peer, 3) == 0 ? c.next : c.prev;
}

// Exchanges `nbytes` already staged in both send buffers. A posted link is always waited for,
// so a failure on one cable does not leave the other link mid-exchange.
struct Ring3Exchange {
    template <typename LinkT>
    bool operator()(LinkT& next, LinkT& prev, size_t nbytes, uint32_t seq) const {
        if (nbytes == 0u || nbytes > next.direct_wire_capacity_bytes() || nbytes > prev.direct_wire_capacity_bytes()) {
            return false;
        }
        const bool p0 = next.post_exchange_full_duplex(nbytes, seq);
        const bool p1 = p0 && prev.post_exchange_full_duplex(nbytes, seq);
        const bool w0 = p0 && next.wait_exchange_full_duplex();
        const bool w1 = p1 && prev.wait_exchange_full_duplex();
        return w0 && w1;
    }
};

// out_all[r * bytes] = rank r's local_in, on every rank.
template <typename LinkT, typename ExchangeFn = Ring3Exchange>
bool ring3_host_allgather(
    int rank, LinkT& next, LinkT& prev, const void* local_in, void* out_all, size_t bytes, uint32_t seq,
    ExchangeFn exchange = {}
) {
    if (bytes == 0u) return true;
    if (bytes > next.direct_wire_capacity_bytes() || bytes > prev.direct_wire_capacity_bytes()) return false;
    std::memcpy(next.direct_wire_send_ptr(), local_in, bytes);
    std::memcpy(prev.direct_wire_send_ptr(), local_in, bytes);
    if (!exchange(next, prev, bytes, seq)) return false;
    auto* dst = static_cast<uint8_t*>(out_all);
    // memmove: local_in may already be this rank's slice of out_all.
    std::memmove(dst + static_cast<size_t>(rank) * bytes, local_in, bytes);
    std::memcpy(dst + static_cast<size_t>((rank + 1) % 3) * bytes, next.direct_wire_recv_ptr(), bytes);
    std::memcpy(dst + static_cast<size_t>((rank + 2) % 3) * bytes, prev.direct_wire_recv_ptr(), bytes);
    return true;
}

// buf[i] = (r0[i] + r1[i]) + r2[i] on every rank. Uses one sequence number per chunk.
template <typename LinkT, typename ParFn, typename ExchangeFn = Ring3Exchange>
bool ring3_host_allreduce_f32(
    int rank, LinkT& next, LinkT& prev, float* buf, size_t n, uint32_t seq, ParFn&& par, ExchangeFn exchange = {}
) {
    const size_t cap =
        std::min<size_t>(next.direct_wire_capacity_bytes(), prev.direct_wire_capacity_bytes()) / sizeof(float);
    if (cap == 0u) return false;
    for (size_t off = 0u; off < n; off += cap, ++seq) {
        const size_t cnt = std::min(cap, n - off);
        float* const mine = buf + off;
        auto* tx0 = reinterpret_cast<float*>(next.direct_wire_send_ptr());
        auto* tx1 = reinterpret_cast<float*>(prev.direct_wire_send_ptr());
        par(cnt, [=](size_t b, size_t e) {
            std::memcpy(tx0 + b, mine + b, (e - b) * sizeof(float));
            std::memcpy(tx1 + b, mine + b, (e - b) * sizeof(float));
        });
        if (!exchange(next, prev, cnt * sizeof(float), seq)) return false;
        const float* r[3]{};
        r[rank]           = tx0;
        r[(rank + 1) % 3] = reinterpret_cast<const float*>(next.direct_wire_recv_ptr());
        r[(rank + 2) % 3] = reinterpret_cast<const float*>(prev.direct_wire_recv_ptr());
        const float *r0 = r[0], *r1 = r[1], *r2 = r[2];
        par(cnt, [=](size_t b, size_t e) {
            float* __restrict out = mine;
            for (size_t i = b; i < e; ++i) out[i] = (r0[i] + r1[i]) + r2[i];
        });
    }
    return true;
}

// Engram gather: every row was filled by exactly one rank and is all zero bits on the other two.
// buf[i] = (r0[i] | r1[i]) | r2[i], so all ranks end with the owner's exact bits.
// Advances `seq` by one per chunk; all ranks pass the same `n` and `max_chunk_bytes`.
template <typename LinkT, typename ParFn>
bool ring3_host_gather_disjoint_u16(
    int rank, LinkT& next, LinkT& prev, uint16_t* buf, size_t n, size_t max_chunk_bytes, uint32_t& seq, ParFn&& par
) {
    const size_t cap = std::min(max_chunk_bytes,
                                std::min<size_t>(next.direct_wire_capacity_bytes(), prev.direct_wire_capacity_bytes())) /
                       sizeof(uint16_t);
    if (cap == 0u) return false;
    for (size_t off = 0u; off < n; off += cap) {
        const size_t cnt = std::min(cap, n - off);
        uint16_t* const mine = buf + off;
        auto* tx0 = reinterpret_cast<uint16_t*>(next.direct_wire_send_ptr());
        auto* tx1 = reinterpret_cast<uint16_t*>(prev.direct_wire_send_ptr());
        par(cnt, [=](size_t b, size_t e) {
            std::memcpy(tx0 + b, mine + b, (e - b) * sizeof(uint16_t));
            std::memcpy(tx1 + b, mine + b, (e - b) * sizeof(uint16_t));
        });
        if (!Ring3Exchange{}(next, prev, cnt * sizeof(uint16_t), seq++)) return false;
        const uint16_t* r[3]{};
        r[rank]           = tx0;
        r[(rank + 1) % 3] = reinterpret_cast<const uint16_t*>(next.direct_wire_recv_ptr());
        r[(rank + 2) % 3] = reinterpret_cast<const uint16_t*>(prev.direct_wire_recv_ptr());
        const uint16_t *r0 = r[0], *r1 = r[1], *r2 = r[2];
        par(cnt, [=](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) mine[i] = static_cast<uint16_t>((r0[i] | r1[i]) | r2[i]);
        });
    }
    return true;
}

// Best (score, then lowest token_id) candidate per row over the three ranks.
template <typename LinkT, typename CandidateT, typename ExchangeFn = Ring3Exchange>
bool ring3_host_argmax(
    LinkT& next, LinkT& prev, CandidateT* cands, int rows, uint32_t seq, ExchangeFn exchange = {}
) {
    if (rows <= 0) return true;
    const size_t bytes = static_cast<size_t>(rows) * sizeof(CandidateT);
    if (bytes > next.direct_wire_capacity_bytes() || bytes > prev.direct_wire_capacity_bytes()) return false;
    std::memcpy(next.direct_wire_send_ptr(), cands, bytes);
    std::memcpy(prev.direct_wire_send_ptr(), cands, bytes);
    if (!exchange(next, prev, bytes, seq)) return false;
    for (const uint8_t* wire : {static_cast<const uint8_t*>(next.direct_wire_recv_ptr()),
                                static_cast<const uint8_t*>(prev.direct_wire_recv_ptr())}) {
        const auto* rem = reinterpret_cast<const CandidateT*>(wire);
        for (int m = 0; m < rows; ++m) {
            if (rem[m].score > cands[m].score ||
                (rem[m].score == cands[m].score && rem[m].token_id < cands[m].token_id)) {
                cands[m] = rem[m];
            }
        }
    }
    return true;
}

} // namespace ds41::comm
