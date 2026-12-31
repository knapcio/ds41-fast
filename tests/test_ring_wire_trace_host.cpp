// Golden wire trace of the ring proxy.
//
// Runs every one-round op and RS_F32_AG_BF16 through four proxies and records, per rank and in
// order, each Direct-MR post (peer, rail, offsets, length, flag, value, wr_id) and each
// exchange_round call, then status, rounds, completion flags, transport stats and a hash of the
// receive and aux buffers. Rejected descriptors are recorded as well. The four-rank digests below
// were taken from the code before the three-rank ring shared its dispatch, so any change to what
// four ranks put on the wire fails here. The five from "direct ring4 ag_bytes" on are newer: they are from the two-hop
// all-gather of the native ring4. Only the large byte all-gathers post something else there; the sections behind them
// changed with the running totals in the stats.
//
// Three ranks and four ranks behind a switch are traced once more with the settings of the native ring4 all-gather
// (DS41_RING4_AG_*) in the proxy config. They must not change a byte of the trace there.
//
//   test_ring_wire_trace_host                 compare the four-rank trace with the digests
//   test_ring_wire_trace_host --dump [3|4]    print the trace; build it against two trees and `cmp`
//
// The wormhole ops and ALLTOALL_VAR have their own tests.

#include "ds41_gpu_direct_ring.hpp"

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace ds41::comm;

namespace {

constexpr uint64_t kFnvBasis = 1469598103934665603ull;

uint64_t fnv(const void* p, size_t n, uint64_t h = kFnvBasis) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "FAIL test_ring_wire_trace_host: %s\n", what);
    std::exit(1);
}

// The trace text, hashed per section and optionally printed.
struct Trace {
    struct Section {
        std::string name;
        uint64_t digest;
    };
    bool dump = false;
    // For comparing two runs op by op: posts sorted (on three ranks arrivals decide the order of small ops too), and
    // stats of the op alone instead of running totals.
    bool per_op = false;
    std::vector<Section> sections;
    size_t ops = 0, calls = 0, rejected = 0;

    void begin(std::string name) { sections.push_back({std::move(name), kFnvBasis}); }
    void line(const std::string& s) {
        sections.back().digest = fnv(s.data(), s.size(), sections.back().digest);
        if (dump) std::fputs(s.c_str(), stdout);
    }
};

std::string text(const char* fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(b, sizeof(b), fmt, ap);
    va_end(ap);
    if (n < 0 || n >= int(sizeof(b))) die("trace line too long");
    return b;
}

using Ull = unsigned long long;
using Ctrls = std::array<GpuDirectRingControl*, 4>;

// Direct-MR writes land in the peer's slab at once. Two-sided rounds go through the in-process fabric.
class TraceTransport final : public IRingTransport {
public:
    TraceTransport(Ctrls& ctrl, InProcessDirect4Fabric& f, int rank, int world, bool direct, bool ring4)
        : ctrl_(ctrl), side_(f, rank, world), rank_(rank), world_(world), direct_(direct), ring4_(ring4) {}
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return world_; }
    size_t max_msg_bytes() const noexcept override { return side_.max_msg_bytes(); }
    bool supports_direct_mr() const noexcept override { return direct_; }
    bool is_ring4() const noexcept override { return ring4_; }

    bool exchange_round(const RingPeerTransfer* x, size_t n) override {
        std::string s = "XR";
        for (size_t i = 0; i < n; ++i) {
            s += text(" [p%d tx %s+%zu rx %s+%zu w%zu s%u d%d i%d]", x[i].peer_rank, offset(x[i].tx_ptr).c_str(), x[i].tx_bytes,
                      offset(x[i].rx_ptr).c_str(), x[i].rx_bytes, x[i].wire_bytes, x[i].seq, x[i].dual_rail, x[i].inline_hint);
        }
        add(std::move(s));
        return side_.exchange_round(x, n);
    }
    bool post_direct_write_with_flag(int peer, uint32_t rail, size_t lo, size_t ro, size_t n, size_t fo, uint64_t v,
                                     uint64_t id) override {
        add(text("WR p%d r%u l%zu r%zu n%zu f%zu v%llu id%llx", peer, rail, lo, ro, n, fo, Ull(v), Ull(id)));
        const auto* src = reinterpret_cast<const uint8_t*>(ctrl_[size_t(rank_)]);
        auto* dst = reinterpret_cast<uint8_t*>(ctrl_[size_t(peer)]);
        if (n) std::memcpy(dst + ro, src + lo, n);
        ring_host_store_release(reinterpret_cast<uint64_t*>(dst + fo), v);
        std::lock_guard<std::mutex> lk(mtx_);
        cq_[peer][rail].push_back(id);
        return true;
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int max) override {
        std::lock_guard<std::mutex> lk(mtx_);
        auto& q = cq_[peer][rail];
        const int n = std::min<int>(max, int(q.size()));
        std::copy_n(q.begin(), n, out);
        q.erase(q.begin(), q.begin() + n);
        return n;
    }
    void record_direct_stats(size_t wire, size_t r0, size_t r1, bool inl, bool round) noexcept override {
        const uint64_t add[5]{wire, r0, r1, inl, round};
        for (int i = 0; i < 5; ++i) stats[i] += add[i];
    }

    std::vector<std::string> log;
    uint64_t stats[5]{};

private:
    std::string offset(const void* p) const {
        if (!p) return "null";
        const auto a = reinterpret_cast<uintptr_t>(p), b = reinterpret_cast<uintptr_t>(ctrl_[size_t(rank_)]);
        return a >= b && a < b + ctrl_[size_t(rank_)]->slab_bytes ? std::to_string(a - b) : "scratch";
    }
    void add(std::string s) {
        std::lock_guard<std::mutex> lk(mtx_);
        log.push_back(std::move(s));
    }

    Ctrls& ctrl_;
    InProcessDirect4Transport side_;
    int rank_, world_;
    bool direct_, ring4_;
    std::mutex mtx_;
    std::vector<uint64_t> cq_[4][2];
};

struct Op {
    GpuDirectRingOp op;
    const char* name;
    uint32_t dtype;
    size_t tx_parts;
    bool bulk; // peers' arrival order decides the post order, so the trace is sorted
    bool f32;
};

constexpr size_t kTx = 1u << 20, kRx = 1u << 19, kAux = 1u << 18, kGate = 65536;
constexpr size_t kMaxMsg = 30004;            // forces the two-sided path to chunk
constexpr uint64_t kInitialSeq = ~0ull - 40; // crosses the 64-bit wrap

void trace_ops(Trace& t, int world, bool direct, bool ring4, bool ring4_ag_set = false) {
    const size_t w = size_t(world);
    const Op ops[] = {
        {GpuDirectRingOp::ALLREDUCE_F32_1HOP, "ar_f32", 4, 1, false, true},
        {GpuDirectRingOp::ALLREDUCE_BF16_1HOP, "ar_bf16", 2, 1, false, false},
        {GpuDirectRingOp::ALLGATHER_BF16_1HOP, "ag_bf16", 2, 1, false, false},
        {GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, "rs", 4, w - 1, true, true},
        {GpuDirectRingOp::ALLGATHER_BYTES_1HOP, "ag_bytes", 1, 1, true, false},
        {GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP, "bcast", 1, 1, true, false},
        {GpuDirectRingOp::ALLTOALL_FP8_1HOP, "a2a", 3, w, true, false},
        {GpuDirectRingOp::ALLGATHER_FP8_1HOP, "ag_fp8", 5, 1, false, false},
        {GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, "rsag", 4, 1, false, true},
    };
    InProcessDirect4Fabric fabric(kMaxMsg);
    Ctrls ctrl{};
    std::vector<std::unique_ptr<GpuDirectRingAllocator>> slab;
    std::vector<std::unique_ptr<TraceTransport>> transport;
    std::vector<std::unique_ptr<GpuDirectRingProxy>> proxy;
    for (int r = 0; r < world; ++r) {
        GpuDirectRingSlabConfig c{};
        c.rank = r;
        c.world_size = world;
        c.slot_tx_bytes = kTx;
        c.slot_rx_bytes = kRx;
        c.slot_aux_bytes = kAux;
        c.initial_seq = kInitialSeq;
        slab.push_back(std::make_unique<GpuDirectRingAllocator>());
        if (!slab.back()->allocate_ring_slab(c)) die("slab");
        ctrl[size_t(r)] = slab.back()->control_host();
    }
    for (int r = 0; r < world; ++r) {
        transport.push_back(std::make_unique<TraceTransport>(ctrl, fabric, r, world, direct, ring4));
        GpuDirectRingProxyConfig c{};
        c.rank = r;
        c.world_size = world;
        c.initial_seq = kInitialSeq;
        c.enable_direct_mr = direct;
        c.pairwise_min_bytes = kGate;
        c.rsbal_min_bytes = 8192;
        c.idle_spin_ns = 50000000ull;
        if (ring4_ag_set) {
            c.ring4_ag_min_bytes = 16384;
            c.ring4_ag_wave_bytes = 16384;
        }
        proxy.push_back(std::make_unique<GpuDirectRingProxy>());
        if (!proxy.back()->start(ctrl[size_t(r)], transport.back().get(), c)) die("proxy");
    }
    for (const Op& o : ops) {
        t.begin(text("%s%s %s", direct ? "direct" : "two-sided", ring4 ? " ring4" : "", o.name));
        const bool rsag = o.op == GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
        const size_t cap = std::min(kTx / (o.dtype * o.tx_parts), rsag ? kTx / 4 : kRx / o.dtype);
        for (size_t bytes : {size_t(1), size_t(16), size_t(200), size_t(8191), size_t(8192), size_t(16384), kMaxMsg, kGate,
                             kGate + 4, kGate + 1000, size_t(200001), size_t(262144), size_t(1u << 20)}) {
            for (uint32_t flags : {0u, uint32_t(kRingFlagRsbalDualRail | kRingFlagInlineHint), uint32_t(kRingFlagForceDualRail)}) {
                const size_t n = std::min(std::max<size_t>(1, bytes / o.dtype), cap);
                const size_t tx_bytes = n * o.dtype * o.tx_parts;
                const uint64_t fill = t.ops + 1;
                uint64_t seq = 0;
                for (int r = 0; r < world; ++r) {
                    auto* c = ctrl[size_t(r)];
                    GpuDirectRingSlot& s = c->slots[ring_slot_index(c->gpu_seq_counter + 1, c->initial_seq)];
                    uint64_t x = fill * 0x9E3779B97F4A7C15ull ^ uint64_t(r + 1) * 0xBF58476D1CE4E5B9ull;
                    for (size_t i = 0; i < tx_bytes; i += 4) {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        uint32_t v = uint32_t(x);
                        if (o.f32) {
                            const float f = float(int32_t(v)) * 1e-6f;
                            std::memcpy(&v, &f, 4);
                        }
                        std::memcpy(s.tx_buf + i, &v, std::min<size_t>(4, tx_bytes - i));
                    }
                }
                for (auto* c : ctrl) {
                    if (c && !ring_host_try_submit_slot(c, o.op, n, o.dtype, flags, &seq)) die("submit");
                }
                for (auto& p : proxy) {
                    while (p->stats().last_completed_seq != seq) std::this_thread::yield();
                    if (!p->wait_direct_sends_drained()) die("drain");
                }
                for (int r = 0; r < world; ++r) {
                    auto* c = ctrl[size_t(r)];
                    GpuDirectRingSlot& s = c->slots[ring_slot_index(seq, c->initial_seq)];
                    while (!ring_seq_reached(ring_host_load_acquire(&s.send_done_seq), seq)) std::this_thread::yield();
                    std::string head = text("%s n%zu fl%x direct%d ring4%d rank%d st%u fault%u rounds%u", o.name, n, flags,
                                            direct, ring4, r, s.status, c->fault, s.last_wire_rounds);
                    for (int k = 0; k < world - 1; ++k) {
                        head += text(" f%d=%lld/%lld", k, (long long)(seq - s.peer_rx_flag[k][0].seq),
                                     (long long)(seq - s.peer_rx_flag[k][1].seq));
                    }
                    t.line(head + text(" cpu%lld aux%lld\n", (long long)(seq - s.cpu_done_seq),
                                       (long long)(seq - s.local_aux_ready_seq)));
                    uint64_t h = kFnvBasis;
                    const size_t rx_bytes = rsag ? kRx / 2 : std::min(kRx, n * o.dtype);
                    for (int k = 0; k < world - 1; ++k) h = fnv(s.rx_buf[k], rx_bytes, h);
                    h = fnv(s.aux_buf, kAux, h);
                    TraceTransport& tr = *transport[size_t(r)];
                    if (o.bulk || t.per_op) std::sort(tr.log.begin(), tr.log.end());
                    for (const auto& l : tr.log) t.line("  " + l + "\n");
                    t.calls += tr.log.size();
                    tr.log.clear();
                    t.line(text("  hash %016llx stats %llu %llu %llu %llu %llu\n", Ull(h), Ull(tr.stats[0]), Ull(tr.stats[1]),
                                Ull(tr.stats[2]), Ull(tr.stats[3]), Ull(tr.stats[4])));
                    if (t.per_op) std::fill(std::begin(tr.stats), std::end(tr.stats), 0ull);
                    ring_host_release_slot(c, seq); // three ranks: the slot is free for the peers again
                }
                ++t.ops;
            }
        }
    }
    for (auto& p : proxy) p->stop();
}

// Status and fault of rejected descriptors, one fresh rank each. None may reach the transport.
void trace_rejected(Trace& t, int world, bool direct) {
    t.begin(text("%s rejected", direct ? "direct" : "two-sided"));
    for (int op = 0; op < 16; ++op) {
        for (uint32_t dtype : {0u, 1u, 2u, 3u, 4u}) {
            for (uint64_t n : {uint64_t(0), uint64_t(1) << 20, uint64_t(1) << 21, ~uint64_t(0), ~uint64_t(0) / 4 + 2}) {
                InProcessDirect4Fabric fabric(kMaxMsg);
                GpuDirectRingAllocator slab;
                GpuDirectRingSlabConfig c{};
                c.rank = 1;
                c.world_size = world;
                c.slot_tx_bytes = 1u << 18;
                c.slot_rx_bytes = 1u << 17;
                c.slot_aux_bytes = 1u << 14;
                if (!slab.allocate_ring_slab(c)) die("slab");
                Ctrls ctrl;
                ctrl.fill(slab.control_host());
                TraceTransport tr(ctrl, fabric, 1, world, direct, false);
                GpuDirectRingProxyConfig pc{};
                pc.rank = 1;
                pc.world_size = world;
                pc.enable_direct_mr = direct;
                pc.idle_spin_ns = 50000000ull;
                GpuDirectRingProxy p;
                if (!p.start(slab.control_host(), &tr, pc)) die("proxy");
                uint64_t seq = 0;
                if (!ring_host_try_submit_slot(slab.control_host(), static_cast<GpuDirectRingOp>(op), n, dtype, 0u, &seq)) die("submit");
                while (p.stats().last_completed_seq != seq) std::this_thread::yield();
                t.line(text("bad op%d dt%u n%llu direct%d -> st%u fault%u calls%zu\n", op, dtype, Ull(n), direct,
                            slab.control_host()->slots[0].status, slab.control_host()->fault, tr.log.size()));
                ++t.rejected;
                p.stop();
            }
        }
    }
}

struct Golden {
    const char* section;
    uint64_t digest;
};
constexpr Golden kGolden4[] = {
    {"two-sided ar_f32", 0xa8b6b09b451b29aeull},
    {"two-sided ar_bf16", 0x03d629fd45905e27ull},
    {"two-sided ag_bf16", 0xcac0a6dda17a9108ull},
    {"two-sided rs", 0x7c6cdf04d2075ff6ull},
    {"two-sided ag_bytes", 0x65f6215d48a715e7ull},
    {"two-sided bcast", 0x7afc0383d4f05057ull},
    {"two-sided a2a", 0x7e159b7bd9980583ull},
    {"two-sided ag_fp8", 0x7acb7e6e5f17fce5ull},
    {"two-sided rsag", 0xa92ba0b0bd2efeb2ull},
    {"two-sided ring4 ar_f32", 0x54d7b77e2454d5c9ull},
    {"two-sided ring4 ar_bf16", 0x712a1ac9f3dc8fd4ull},
    {"two-sided ring4 ag_bf16", 0x9b92a4555c9919fbull},
    {"two-sided ring4 rs", 0x56d27f69d959a4a0ull},
    {"two-sided ring4 ag_bytes", 0xfc7e6c25633e76d5ull},
    {"two-sided ring4 bcast", 0x618ef24495f2869bull},
    {"two-sided ring4 a2a", 0x1003007495ccabd8ull},
    {"two-sided ring4 ag_fp8", 0xa17883c26ee5cce3ull},
    {"two-sided ring4 rsag", 0xccea0ac310b92200ull},
    {"direct ar_f32", 0x05a65263323d675dull},
    {"direct ar_bf16", 0xbcecbaf20779108eull},
    {"direct ag_bf16", 0x88fee87507e6b4d5ull},
    {"direct rs", 0x1941f4c1e55aa02cull},
    {"direct ag_bytes", 0x89d8e485020a22ecull},
    {"direct bcast", 0x065d4195dc608034ull},
    {"direct a2a", 0xbb73128341ad38daull},
    {"direct ag_fp8", 0xe6f7fda092f12532ull},
    {"direct rsag", 0x111309f28f5f16e6ull},
    {"direct ring4 ar_f32", 0xc6fba2b17fcfa2aeull},
    {"direct ring4 ar_bf16", 0x51dd1575894686f9ull},
    {"direct ring4 ag_bf16", 0xbc6a4816f4ea77acull},
    {"direct ring4 rs", 0x9998979438cdb1fcull},
    {"direct ring4 ag_bytes", 0xd0a712705adc79e5ull},
    {"direct ring4 bcast", 0x697d94bd7a277d65ull},
    {"direct ring4 a2a", 0x05a44fb626eb5bc2ull},
    {"direct ring4 ag_fp8", 0x91df9319db20cf71ull},
    {"direct ring4 rsag", 0xa2bf4c027e54306full},
    {"two-sided rejected", 0xa688628ae9f8a77dull},
    {"direct rejected", 0xfb27cdae6b3ef87full},
};
constexpr size_t kGoldenOps = 1404, kGoldenCalls = 24774, kGoldenRejected = 800;

} // namespace

int main(int argc, char** argv) {
    Trace t;
    t.dump = argc > 1 && std::strcmp(argv[1], "--dump") == 0;
    const int world = argc > 2 ? std::atoi(argv[2]) : 4;
    if ((argc > 1 && !t.dump) || argc > 3 || (world != 3 && world != 4)) die("usage: [--dump [3|4]]");

    for (bool direct : {false, true}) {
        for (bool ring4 : {false, true}) {
            if (!ring4 || world == 4) trace_ops(t, world, direct, ring4);
        }
    }
    setenv("DS41_RING_RSAG_THREADS", "1", 1); // hundreds of proxies, no helper threads
    for (bool direct : {false, true}) trace_rejected(t, world, direct);
    std::fprintf(stderr, "world %d: %zu ops, %zu transport calls, %zu rejected descriptors\n", world, t.ops, t.calls, t.rejected);
    if (t.dump) return 0;

    bool ok = t.sections.size() == std::size(kGolden4) && t.ops == kGoldenOps && t.calls == kGoldenCalls && t.rejected == kGoldenRejected;
    for (size_t i = 0; i < t.sections.size(); ++i) {
        const auto& s = t.sections[i];
        const bool same = i < std::size(kGolden4) && s.name == kGolden4[i].section && s.digest == kGolden4[i].digest;
        if (!same) std::fprintf(stderr, "FAIL {\"%s\", 0x%016llxull}, differs from the recorded trace\n", s.name.c_str(), Ull(s.digest));
        ok = ok && same;
    }
    if (!ok) die("the four-rank wire trace changed; --dump both trees and compare");

    size_t compared = 0;
    for (const auto& [w, ring4] : {std::pair{3, false}, {4, false}, {4, true}}) {
        for (bool direct : {false, true}) {
            Trace off, on;
            off.per_op = on.per_op = true;
            trace_ops(off, w, direct, ring4);
            trace_ops(on, w, direct, ring4, true);
            if (off.sections.size() != on.sections.size() || off.ops != on.ops || off.calls == 0) die("settings of the ring4 all-gather: trace length");
            for (size_t i = 0; i < off.sections.size(); ++i) {
                const bool same = off.sections[i].digest == on.sections[i].digest;
                if (same != (off.sections[i].name != "direct ring4 ag_bytes")) {
                    std::fprintf(stderr, "world %d, \"%s\": %s\n", w, off.sections[i].name.c_str(), same ? "unchanged" : "changed");
                    die("the settings of the ring4 all-gather must change that op alone");
                }
            }
            if (!ring4) compared += off.ops;
        }
    }
    std::printf("[PASS] DS41_RING4_AG_*: %zu ops on three ranks and behind a switch unchanged, on a ring4 only the byte all-gather differs\n", compared);
    std::printf("[ALL PASS] test_ring_wire_trace_host (%zu sections, %zu ops, %zu transport calls, %zu rejected)\n",
                t.sections.size(), t.ops, t.calls, t.rejected);
    return 0;
}
