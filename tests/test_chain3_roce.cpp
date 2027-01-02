// Exercise the real relay without weights or CUDA. Run once per rank on a private
// network. Arguments: rank, address of rank 0, port of rank 0 towards rank 1 (0 or 1).
// g++ -O2 -std=c++17 -Iinclude tests/test_chain3_roce.cpp src/rdma_direct4.cpp -libverbs -pthread -o test_chain3
#include "ds41_rdma.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ds41::comm;

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kSpan = chain3::kMaxPayload;
constexpr size_t kFlag = 2 * kSpan;
constexpr size_t kSize = kFlag + 64;

bool setup(DualRailRoceLink& link, const DirectSlabMrInfo& send, DirectSlabMrInfo& recv) {
    std::memcpy(link.direct_wire_send_ptr(), &send, sizeof(send));
    if (!link.exchange_full_duplex(sizeof(send), 0)) return false;
    std::memcpy(&recv, link.direct_wire_recv_ptr(), sizeof(recv));
    return true;
}

bool tip_test(DualRailRoceLink& link, int rank, uint64_t* slab) {
    DirectSlabMrInfo mine{}, other{}, unused{};
    if (!link.register_direct_slab(slab, kSize, 41, &mine) ||
        !setup(link, mine, unused) || !setup(link, {}, other) || !link.bind_remote_direct_slab(other)) return false;
    auto* data = reinterpret_cast<uint8_t*>(slab);
    // Different bytes at the two tips, >128 sends/rail, two receive slots,
    // a flag without data, and an odd final stripe. Synchronize before reuse.
    for (uint32_t i = 1; i <= 320; ++i) {
        const uint8_t local = static_cast<uint8_t>(rank * 63 + i);
        const uint8_t expected = static_cast<uint8_t>((3 - rank) * 63 + i);
        const size_t n = i == 320 ? kSpan : (i % 5 == 0 ? 0u : (i * 193u) % 65536u);
        const unsigned rail = i % 2;
        const size_t flag = kFlag + rail * 8;
        std::memset(data, local, n);
        if (!link.post_direct_write_with_flag(rail, 0, kSpan, n, flag, i, i)) return false;
        const auto until = Clock::now() + std::chrono::seconds(5);
        bool sent = false;
        while (!sent || __atomic_load_n(slab + flag / 8, __ATOMIC_ACQUIRE) != i) {
            uint64_t id = 0;
            const int count = link.poll_direct_send_cq(rail, &id, 1);
            if (count < 0 || (count && (id != i || sent)) || Clock::now() > until) return false;
            sent = sent || count == 1;
        }
        if (!std::all_of(data + kSpan, data + kSpan + n, [=](uint8_t v) { return v == expected; })) return false;

        const size_t bytes = i % 3 == 0 ? 19u : 65535u;
        std::memset(link.direct_wire_send_ptr(), local, bytes);
        if (!link.exchange_full_duplex(bytes, i)) return false;
        auto* rx = link.direct_wire_recv_ptr();
        if (!std::all_of(rx, rx + bytes, [=](uint8_t v) { return v == expected; })) return false;
    }
    return true;
}

bool run(int rank, const char* ip, int first_port) {
    auto connect = [&](DualRailRoceLink& link, int tip, bool via_relay) {
        const int port = first_port ^ (rank != 0) ^ (tip == 2);
        DualRailConfig c;
        c.rail0_dev.back() = c.rail1_dev.back() = static_cast<char>('0' + port);
        c.world_size = 3;
        c.local_rank = rank;
        c.peer_rank = rank ? (via_relay ? 3 - rank : 0) : tip;
        c.is_server = rank == 0;
        c.tcp_port = (via_relay ? 29670 : 29680) + tip;
        if (rank == 0) c.local_ip = ip;
        else c.peer_ip = ip;
        if (via_relay) c.chain_role = rank ? chain3::Role::Tip : chain3::Role::Relay;
        return link.connect(c);
    };
    if (rank) {
        std::vector<uint64_t> slab(kSize / 8);
        DualRailRoceLink link, status;
        if (!connect(status, rank, false) || !connect(link, rank, true)) return false;
        const bool ok = tip_test(link, rank, slab.data());
        *status.direct_wire_send_ptr() = ok ? 1 : 0;
        return status.exchange_full_duplex(1, 0) && ok;
    }
    DualRailRoceLink status[2];
    Chain3Relay relay;
    DirectSlabMrInfo keys[2], unused{};
    for (int i = 0; i < 2; ++i) {
        relay.legs[i] = std::make_unique<DualRailRoceLink>();
        if (!connect(status[i], i + 1, false) || !connect(*relay.legs[i], i + 1, true) ||
            !setup(*relay.legs[i], {}, keys[i])) return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!setup(*relay.legs[i], keys[1 - i], unused)) return false;
    }
    if (!relay.start(keys[0], keys[1])) return false;
    for (auto& s : status) {
        *s.direct_wire_send_ptr() = 1;
        if (!s.exchange_full_duplex(1, 0) || *s.direct_wire_recv_ptr() != 1) return false;
    }
    return !relay.failed();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '2' ||
        std::strlen(argv[3]) != 1 || (argv[3][0] != '0' && argv[3][0] != '1')) return 2;
    const bool ok = run(argv[1][0] - '0', argv[2], argv[3][0] - '0');
    std::printf("[%s] rank %s, TP3 chain relay\n", ok ? "PASS" : "FAIL", argv[1]);
    return ok ? 0 : 1;
}
