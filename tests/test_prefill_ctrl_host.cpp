// ============================================================================
// tests/test_prefill_ctrl_host.cpp — DS41_ROCE_PREFILL_CTRL: compact CMD_FORWARD rows and RDMA control bursts,
//                                    DS41_PREFILL_MULTI_PAIR_CMD: the 32K pairs of a prompt from one command
//
// The channel state, the sender, the CMD_FORWARD encoder and parser and the worker poll loop are the engine's own
// code, cut out of src/engine/06_cluster_mesh.cuh by tests/cut_ctrl_mesh.awk. Only the links are simulated: 64-slot control rings
// with the slot sizes of sparknet and of DualRailRoceLink. TCP is a socket pair.
//
//   1. Switch and startup agreement: off changes nothing, on is refused by ranks that have it off.
//   2. Rows: which are uniform, and every command against a separate copy of the v0.16.0 encoder.
//   3. Broken compact commands poison the worker.
//   4. Frames: sizes around every boundary, each wrong header field, order, length.
//   5. Whole path: 32K chunks without one TCP byte, a random mix in strict order without ring overflow,
//      and lost, cut, repeated, swapped and damaged frames.
//   6. A channel that was agreed and then failed: no burst, no message and no TCP byte after it, on either side,
//      whatever was in flight. A channel that was never agreed still means TCP.
//   6. Pair runs: the split of a prompt, every pair of prompts up to 1M tokens against the v0.16.0 encoder, the
//      bytes on each path, prompts that take turns, stop, skip pairs or reuse a slot, and broken commands.
// ============================================================================
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, in ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE 1
#endif

#include "ds41_arm64_wfet.hpp"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_config.h"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_propcal.hpp"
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK(c)                                                                                       \
    do {                                                                                               \
        if (!(c)) {                                                                                    \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #c);                        \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

namespace pc = ds41::prefill_ctrl;
namespace run = ds41::prefill_run;
using Clock = std::chrono::steady_clock;

// What the cut-out code needs from headers that require CUDA.
namespace ds41::runtime {
inline constexpr int kMaxPrefillBatch = 16384;
inline constexpr int kMaxDecodeBatch = 64;
using kv_layout::kMaxSpecK;
struct Ds41KvPool { static constexpr int kMaxForkBranches = kv_layout::kMaxForkBranches; };
struct Ds41Tp4Runtime { struct BlockVerifySlotReq { int32_t slot_id = -1; }; };
} // namespace ds41::runtime

// ---- Simulated control ring ------------------------------------------------------------------------------------

constexpr size_t kSparknetSlotPayload = 4080u;

// One worker's receive ring. A slot belongs to the worker until it asks for the next message, as with the real
// rings: the parser reads the packet in place.
class SimRing {
public:
    explicit SimRing(size_t max_payload) : max_payload_(max_payload), slots_(ds41::ctrl::kRdmaCtrlRingSlots) {
        CHECK(::pipe(notify_fds_) == 0);
        for (int fd : notify_fds_) {
            CHECK(::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK) == 0);
        }
    }
    ~SimRing() {
        for (int fd : notify_fds_) {
            if (fd >= 0) ::close(fd);
        }
    }
    SimRing(const SimRing&) = delete;
    SimRing& operator=(const SimRing&) = delete;

    // Test hook, called in the sender: may change the packet, or return false to lose it.
    std::function<bool(uint32_t, std::vector<uint8_t>&)> fault;
    std::chrono::microseconds delay{0}; // until the worker can see a message (relay hop)

    bool post(const void* data, size_t len, uint32_t seq) {
        if (len == 0u || len > max_payload_) return false;
        if (seq - released_.load(std::memory_order_acquire) >= ds41::ctrl::kRdmaCtrlRingSlots) {
            overrun_.store(true);
            return false;
        }
        const auto* p = static_cast<const uint8_t*>(data);
        std::vector<uint8_t> pkt(p, p + len);
        const bool delivered = !fault || fault(seq, pkt);
        Slot& s = slots_[seq % ds41::ctrl::kRdmaCtrlRingSlots];
        s.pkt = std::move(pkt);
        s.visible = Clock::now() + delay;
        if (delivered) {
            s.tag.store(uint64_t(seq) + 1u, std::memory_order_release);
            const uint8_t wake = 1u;
            const ssize_t wr = ::write(notify_fds_[1], &wake, sizeof(wake));
            (void)wr;
        }
        ++posted_;
        return true;
    }
    int comp_fd() const noexcept { return notify_fds_[0]; }
    void ack_notify() noexcept {
        uint8_t buf[64];
        for (;;) {
            const ssize_t rd = ::read(notify_fds_[0], buf, sizeof(buf));
            if (rd <= 0) break;
        }
    }
    int poll(uint32_t seq, const uint8_t** pkt, size_t* len) {
        released_.store(seq, std::memory_order_release); // everything before `seq` has been read
        Slot& s = slots_[seq % ds41::ctrl::kRdmaCtrlRingSlots];
        if (s.tag.load(std::memory_order_acquire) != uint64_t(seq) + 1u || Clock::now() < s.visible) return 0;
        *pkt = s.pkt.data();
        *len = s.pkt.size();
        return 1;
    }
    bool overrun() const { return overrun_.load(); }
    uint32_t posted() const { return posted_; }

private:
    struct Slot {
        std::atomic<uint64_t> tag{0};
        Clock::time_point visible{};
        std::vector<uint8_t> pkt;
    };
    size_t max_payload_;
    std::vector<Slot> slots_;
    std::atomic<uint32_t> released_{0};
    std::atomic<bool> overrun_{false};
    uint32_t posted_ = 0;
    int notify_fds_[2]{-1, -1};
};

// One end of a control channel. It can fail at once, or by itself after some more looks at its state.
struct SimHealth {
    std::atomic<bool> failed{false};
    mutable std::atomic<int> looks_left{-1}; // -1: never
    uint32_t refused = 0u;                   // sends tried after the fault
    bool ok() const { return !failed.load(); }
    bool may_send() { return ok() || (++refused, false); }
    bool check() const {
        if (looks_left.load() >= 0 && looks_left.fetch_sub(1) == 0) const_cast<SimHealth*>(this)->failed.store(true);
        return ok();
    }
};

// The two transports of the engine, with the calls that the cut-out code makes.
namespace ds41::comm {
struct SimRoceLink {
    SimRing* ring = nullptr;
    SimHealth health;
    bool ctrl_ready() const { return health.check(); }
    bool post_ctrl_send(const void* d, size_t n, uint32_t seq) { return health.may_send() && ring->post(d, n, seq); }
    bool wait_ctrl_send(uint32_t, int) { return health.ok(); }
    int try_poll_ctrl_recv(uint32_t seq, const uint8_t** p, size_t* n) { return health.ok() ? ring->poll(seq, p, n) : -1; }
    bool arm_ctrl_recv_notify() { return true; }
    void ack_ctrl_recv_events() { if (ring) ring->ack_notify(); }
    int ctrl_comp_fd() const { return ring ? ring->comp_fd() : -1; }
};
} // namespace ds41::comm
struct SimSparknet {
    std::vector<SimRing*> peer; // rank 0: by worker rank. Worker: its own ring at [0].
    SimHealth health;
    bool active() const { return !peer.empty(); }
    bool healthy() const { return health.ok(); }
    bool ctrl_ready() const { return health.check(); }
    bool post_ctrl_send(int r, const void* d, size_t n, uint32_t seq) { return health.may_send() && peer[size_t(r)]->post(d, n, seq); }
    bool wait_ctrl_send(int, uint32_t, int) { return health.ok(); }
    int try_poll_ctrl_recv(uint32_t seq, const uint8_t** p, size_t* n) { return health.ok() ? peer[0]->poll(seq, p, n) : -1; }
};

// ---- The engine's code -------------------------------------------------------------------------------------------

#define DS41_ENGINE_TU 1
#define DS41_HAS_SPARKNET 1
#define DualRailRoceLink SimRoceLink // the real class needs verbs
namespace engine {
#include "../src/engine/04_net_helpers.cuh"
#include "../src/engine/05_ctrl_protocol.cuh"

inline void cpu_pause_hint() noexcept { std::this_thread::yield(); }

class Mesh {
public:
    Mesh(int rank, int world, bool on, bool multi_pair = false)
        : rank_(rank), world_size_(world), roce_prefill_ctrl_(on), multi_pair_cmd_(multi_pair) {
        peer_links_.resize(size_t(world));
        worker_ctrl_fds_.assign(size_t(world), -1);
    }

    bool is_active() const noexcept { return connected_ && world_size_ > 1; }
    size_t rdma_ctrl_max_payload() const noexcept {
        return sparknet_.active() ? kSparknetSlotPayload : ds41::ctrl::kRdmaCtrlMaxPayloadBytes;
    }
    // Count TCP traffic. In the class these hide the free functions, which they call.
    bool send_all_deadline(int fd, const void* b, size_t n, Clock::time_point dl) noexcept {
        tcp_tx_bytes += n;
        return engine::send_all_deadline(fd, b, n, dl);
    }
    bool send_all(int fd, const void* b, size_t n) noexcept {
        tcp_tx_bytes += n;
        return engine::send_all(fd, b, n);
    }

    // CMD_FORWARD is the engine's branch. CMD_PREFILL_RESUME stands for all short commands.
    template <typename ByteReader>
    WorkerPollStatus parse_ctrl_cmd_body(
        const StepCmdHeader& hdr, ByteReader& reader, int32_t&, int32_t&, std::vector<int32_t>& out_slots,
        std::vector<int32_t>& out_tokens, std::vector<int32_t>& out_positions,
        std::vector<ds41::SampleParams>& out_sample_params, std::vector<WireTruncateItem>& out_trunc_items,
        bool& out_has_sp, uint32_t& out_fwd_flags, uint32_t& out_prompt_total_len,
        std::vector<ds41::runtime::Ds41Tp4Runtime::BlockVerifySlotReq>*, uint64_t*, WireForkCmd* out_fork_cmd,
        std::vector<int32_t>* out_snap_slots, std::vector<int32_t>* out_snap_ks, WireEngramLookaheadHdr* out_la_hdr,
        std::vector<int32_t>* out_la_tokens, ds41::ot_fork::SparseForkSupport*, bool*,
        std::vector<ds41::propcal_p19c::DevicePropCalTable5x4>*,
        std::vector<ds41::propcal_p19c::DeviceSlotSuffixTable>*, std::vector<float>*,
        std::vector<ds41::p25b::DeviceSamSoftPriorTable>*, std::vector<int32_t>*, bool* out_has_inline_trunc,
        bool* out_has_inline_trunc_fork, WireForkCmd* out_inline_trunc_fork_cmd, int32_t*
    ) {
        if (hdr.op == CMD_PREFILL_RESUME) {
            short_cmd = hdr.count;
            return WorkerPollStatus::CmdPrefillResume;
        }
#include "prefill_ctrl_forward.inc"
        poisoned_ = true;
        return WorkerPollStatus::Error;
    }

#include "prefill_ctrl_methods.inc"

    // Test access.
    uint32_t short_cmd = 0u;
    size_t tcp_tx_bytes = 0u;

    struct Prof { uint64_t ctrl_bcast_calls = 0, ctrl_trunc_coalesced = 0; };
    int rank_;
    int world_size_;
    bool connected_ = true;
    bool poisoned_ = false;
    bool worker_shutdown_ = false;
    std::atomic<bool> prof_active_{false};
    Prof* prof_ = nullptr;
    std::vector<int> worker_ctrl_fds_;
    int rank0_ctrl_fd_ = -1;
    std::vector<std::unique_ptr<ds41::comm::DualRailRoceLink>> peer_links_;
    SimSparknet sparknet_;
    bool rdma_ctrl_enabled_ = false; // agreed at startup
    uint64_t ctrl_broadcast_epoch_ = 0, ctrl_synced_epoch_ = 0;
    uint32_t rdma_tx_seq_ = 0u, unacked_rdma_ctrl_ = 0u;
    bool tcp_barrier_needed_ = false, force_tcp_next_ctrl_ = false, kv_vmm_enabled_ = false;
    bool roce_prefill_ctrl_, roce_prefill_burst_logged_ = false;
    bool multi_pair_cmd_, multi_pair_logged_ = true; // no log lines here
    run::Sender pair_run_tx_{};
    run::Receiver pair_run_rx_{};
    std::vector<uint8_t> tx_cmd_buf_, tx_sync_buf_, tx_burst_frame_;
    pc::BurstAssembler rx_burst_{};
    ds41::ctrl::CoalescedTruncateState<WireTruncateItem, WireForkCmd> pending_trunc_;
    ds41::ctrl::RdmaCtrlSyncState rdma_ctrl_sync_;
    ds41::ctrl::CtrlRxBuffer ctrl_rx_buf_;
    Clock::time_point tcp_sync_deadline_{}, worker_cmd_deadline_{};
    bool ctrl_spin_enabled_ = true, ctrl_spin_active_ = true;
    int ctrl_spin_us_ = 200;
    std::vector<WireSampleParams> worker_wire_sp_;
    uint32_t worker_fwd_vis_seq_ = 0u;
    WirePrefillSlice worker_prefill_slice_{};
    WirePaired32k worker_paired_32k_{};
    ds41::cold_shield::Rows worker_cold_shield_{};
    WireLayerMajor worker_layer_major_{};
};
} // namespace engine
#undef DualRailRoceLink
#undef DS41_HAS_SPARKNET

using namespace engine;

namespace {

bool same(const void* a, const void* b, size_t n) { return n == 0u || std::memcmp(a, b, n) == 0; }
template <typename T> bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
    static_assert(std::is_trivially_copyable<T>::value && !std::is_same<T, ds41::SampleParams>::value);
    return a.size() == b.size() && same(a.data(), b.data(), a.size() * sizeof(T));
}
// SampleParams ends in padding, so compare what goes on the wire: every field, bit for bit.
bool same_sps(const std::vector<ds41::SampleParams>& a, const std::vector<ds41::SampleParams>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const WireSampleParams x = pc::to_wire<WireSampleParams>(a[i]), y = pc::to_wire<WireSampleParams>(b[i]);
        if (!same(&x, &y, sizeof(x))) return false;
    }
    return true;
}

// ---- Commands ----------------------------------------------------------------------------------------------------

struct Fwd {
    std::vector<int32_t> slots, tokens, positions;
    std::vector<ds41::SampleParams> sps; // empty: no parameters
    uint32_t extra_flags = 0u, prompt_total_len = 0u;
    std::vector<int32_t> snap_slots, snap_ks;
    bool has_fork = false;
    WireForkCmd fork{};
    WireEngramLookaheadHdr la{};
    std::vector<int32_t> la_tokens;
    std::vector<WireTruncateItem> trunc;
    bool has_trunc_fork = false;
    WireForkCmd trunc_fork{};
    uint32_t vis_seq = 0u;
    WirePrefillSlice slice{};
    WirePaired32k pair{};
    ds41::cold_shield::Rows shield{};
    WireLayerMajor layer_major{};
    std::shared_ptr<const std::vector<int32_t>> prompt; // null: the caller names no prompt
    uint64_t key = 0u;
    int rows() const { return int(tokens.size()); }
};

Fwd prefill(int rows, bool has_sp, uint32_t seed) {
    Fwd f;
    std::mt19937 rng(seed);
    f.slots.assign(size_t(rows), int32_t(seed % 64u));
    f.tokens.resize(size_t(rows));
    f.positions.resize(size_t(rows));
    const int32_t pos0 = int32_t(rng() % 500000u);
    for (int i = 0; i < rows; ++i) {
        f.tokens[size_t(i)] = int32_t(rng() % 163840u);
        f.positions[size_t(i)] = pos0 + i;
    }
    if (has_sp) f.sps.assign(size_t(rows), ds41::SampleParams{0x1234567890abcdefULL + seed, 0.7f, 0.95f, 40});
    f.prompt_total_len = uint32_t(pos0 + rows + 40000);
    return f;
}
void add_lookahead(Fwd& f, int n) {
    f.extra_flags |= 4u; // more chunks follow
    f.la = WireEngramLookaheadHdr{f.slots[0], f.positions.back() + 1, n, 0, 0u, 0u};
    f.la_tokens.resize(size_t(n));
    for (int i = 0; i < n; ++i) f.la_tokens[size_t(i)] = 7 * i + 3;
}
WireForkCmd a_fork(int32_t src) {
    WireForkCmd c{};
    c.src_slot = src;
    c.base_pos = 77;
    c.num_forks = 1;
    c.fork_slot[0] = 9;
    c.alt_tok[0] = 1234;
    return c;
}

// The CMD_FORWARD encoder of v0.16.0, written again on purpose: with the switch off no byte may change. The cold shield
// and the chunk group came later, as the last trailers.
std::vector<uint8_t> v016_bytes(const Fwd& f) {
    std::vector<uint8_t> out;
    auto put = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    auto put_u32 = [&](uint32_t v) { put(&v, 4u); };
    const bool trunc = !f.trunc.empty() || f.has_trunc_fork;
    uint32_t flags = f.extra_flags & ~1u;
    if (!f.sps.empty()) flags |= 1u;
    if (!f.snap_slots.empty()) flags |= 128u;
    if (f.has_fork) flags |= 512u;
    if (!f.la_tokens.empty()) flags |= 1024u;
    if (trunc) flags |= 2048u;
    if (f.vis_seq != 0u) flags |= 1u << 20;
    if (f.slice.generation != 0u) flags |= 1u << 22;
    if (f.pair.chunk0_tokens != 0) flags |= 1u << 23;
    if (f.shield.armed()) flags |= 1u << 28;
    if (f.layer_major.group.count != 0) flags |= 1u << 29;
    put_u32(0x4453434Du);
    put_u32(1u);
    put_u32(uint32_t(f.rows()));
    put_u32(flags);
    put_u32(f.prompt_total_len);
    const size_t row_bytes = f.tokens.size() * 4u;
    put(f.slots.data(), row_bytes);
    put(f.tokens.data(), row_bytes);
    put(f.positions.data(), row_bytes);
    for (const auto& sp : f.sps) {
        put(&sp.seed, 8u);
        put(&sp.temperature, 4u);
        put(&sp.top_p, 4u);
        put(&sp.top_k, 4u);
        put_u32(0u);
    }
    if (!f.snap_slots.empty()) {
        put_u32(uint32_t(f.snap_slots.size()));
        put(f.snap_slots.data(), f.snap_slots.size() * 4u);
        put(f.snap_ks.data(), f.snap_ks.size() * 4u);
    }
    if (f.has_fork) put(&f.fork, sizeof(f.fork));
    if (!f.la_tokens.empty()) {
        put(&f.la, sizeof(f.la));
        put(f.la_tokens.data(), f.la_tokens.size() * 4u);
    }
    if (trunc) {
        const uint16_t head[2] = {uint16_t(f.trunc.size()), uint16_t(f.has_trunc_fork ? 1u : 0u)};
        put(head, sizeof(head));
        if (f.has_trunc_fork) put(&f.trunc_fork, sizeof(f.trunc_fork));
        put(f.trunc.data(), f.trunc.size() * sizeof(WireTruncateItem));
    }
    if (f.vis_seq != 0u) put_u32(f.vis_seq);
    if (f.slice.generation != 0u) put(&f.slice, sizeof(f.slice));
    if (f.pair.chunk0_tokens != 0) put(&f.pair, sizeof(f.pair));
    if (f.shield.armed()) put(&f.shield, sizeof(f.shield));
    if (f.layer_major.group.count != 0) put(&f.layer_major, sizeof(f.layer_major));
    return out;
}

bool broadcast(Mesh& m, const Fwd& f) {
    if (!f.trunc.empty() || f.has_trunc_fork) {
        CHECK(m.pending_trunc_.stage(f.trunc.data(), int(f.trunc.size()), f.has_trunc_fork ? &f.trunc_fork : nullptr));
    }
    const run::Source src{f.key, f.prompt ? f.prompt->data() : nullptr, f.prompt ? int32_t(f.prompt->size()) : 0};
    return m.broadcast_forward(
        f.slots.data(), f.tokens.data(), f.positions.data(), f.sps.empty() ? nullptr : f.sps.data(), f.rows(),
        f.extra_flags, f.prompt_total_len, f.snap_slots.data(), f.snap_ks.data(), int(f.snap_slots.size()),
        f.has_fork ? &f.fork : nullptr, f.la_tokens.empty() ? nullptr : &f.la, f.la_tokens.data(), f.vis_seq,
        f.slice.generation != 0u ? &f.slice : nullptr, f.pair.chunk0_tokens != 0 ? &f.pair : nullptr,
        f.prompt ? &src : nullptr, f.shield.armed() ? &f.shield : nullptr,
        f.layer_major.group.count != 0 ? &f.layer_major : nullptr);
}

// Everything a worker gets out of one command.
struct Got {
    WorkerPollStatus st = WorkerPollStatus::Timeout;
    int32_t slot_id = 0, spec_k = 0;
    std::vector<int32_t> slots, tokens, positions, snap_slots, snap_ks, la_tokens;
    std::vector<ds41::SampleParams> sps;
    std::vector<WireTruncateItem> trunc;
    bool has_sp = false, has_trunc = false, has_trunc_fork = false;
    uint32_t flags = 0u, prompt_total_len = 0u, vis_seq = 0u;
    WireForkCmd fork{}, trunc_fork{};
    WireEngramLookaheadHdr la{};
    WirePrefillSlice slice{};
    WirePaired32k pair{};
    ds41::cold_shield::Rows shield{};
    WireLayerMajor layer_major{};
};
void keep_trailers(const Mesh& w, Got& g) {
    g.vis_seq = w.worker_fwd_vis_seq_;
    g.slice = w.worker_prefill_slice_;
    g.pair = w.worker_paired_32k_;
    g.shield = w.worker_cold_shield_;
    g.layer_major = w.worker_layer_major_;
}
Got poll_worker(Mesh& w, int timeout_ms) {
    Got g;
    g.st = w.worker_poll_cmd(timeout_ms, g.slot_id, g.spec_k, g.slots, g.tokens, g.positions, g.sps, g.trunc, g.has_sp,
                             g.flags, g.prompt_total_len, nullptr, nullptr, &g.fork, &g.snap_slots, &g.snap_ks, &g.la,
                             &g.la_tokens, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &g.has_trunc,
                             &g.has_trunc_fork, &g.trunc_fork);
    keep_trailers(w, g);
    return g;
}
// The parser alone. False if it fails or leaves bytes.
bool parse(Mesh& w, const std::vector<uint8_t>& bytes, Got& g) {
    ds41::ctrl::SliceByteReader rd(bytes.data(), bytes.size());
    StepCmdHeader hdr{};
    if (!rd.read_exact(&hdr, sizeof(hdr))) return false;
    g.st = w.parse_ctrl_cmd_body(hdr, rd, g.slot_id, g.spec_k, g.slots, g.tokens, g.positions, g.sps, g.trunc, g.has_sp,
                                 g.flags, g.prompt_total_len, nullptr, nullptr, &g.fork, &g.snap_slots, &g.snap_ks,
                                 &g.la, &g.la_tokens, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 &g.has_trunc, &g.has_trunc_fork, &g.trunc_fork, nullptr);
    keep_trailers(w, g);
    return g.st == WorkerPollStatus::CmdForward && rd.exhausted();
}
bool same_got(const Got& a, const Got& b) {
    return a.st == b.st && same_vec(a.slots, b.slots) && same_vec(a.tokens, b.tokens) &&
           same_vec(a.positions, b.positions) && same_sps(a.sps, b.sps) && a.has_sp == b.has_sp && a.flags == b.flags &&
           a.prompt_total_len == b.prompt_total_len && same_vec(a.snap_slots, b.snap_slots) &&
           same_vec(a.snap_ks, b.snap_ks) && same(&a.fork, &b.fork, sizeof(a.fork)) && same(&a.la, &b.la, sizeof(a.la)) &&
           same_vec(a.la_tokens, b.la_tokens) && same_vec(a.trunc, b.trunc) && a.has_trunc == b.has_trunc &&
           a.has_trunc_fork == b.has_trunc_fork && same(&a.trunc_fork, &b.trunc_fork, sizeof(a.trunc_fork)) &&
           a.vis_seq == b.vis_seq && same(&a.slice, &b.slice, sizeof(a.slice)) && same(&a.pair, &b.pair, sizeof(a.pair)) &&
           same(&a.shield, &b.shield, sizeof(a.shield)) &&
           same(&a.layer_major, &b.layer_major, sizeof(a.layer_major));
}
// What the parser makes of the v0.16.0 bytes: the reference for every compact command.
Got v016_got(const Fwd& f) {
    Mesh w(1, 4, false);
    Got g;
    CHECK(parse(w, v016_bytes(f), g));
    CHECK(same_vec(g.slots, f.slots) && same_vec(g.tokens, f.tokens) && same_vec(g.positions, f.positions));
    CHECK(same_sps(g.sps, f.sps) && same_vec(g.la_tokens, f.la_tokens));
    CHECK(same(&g.shield, &f.shield, sizeof(f.shield)) &&
          same(&g.layer_major, &f.layer_major, sizeof(f.layer_major)));
    return g;
}

// ---- Cluster -----------------------------------------------------------------------------------------------------

struct Cluster {
    enum class Net { Sparknet, DualRail };
    Mesh head;
    std::vector<std::unique_ptr<Mesh>> workers;
    std::vector<std::unique_ptr<SimRing>> rings;

    Cluster(int world, Net net, bool on, bool multi_pair = false) : head(0, world, on, multi_pair) {
        const size_t slot = net == Net::Sparknet ? kSparknetSlotPayload : ds41::ctrl::kRdmaCtrlMaxPayloadBytes;
        if (net == Net::Sparknet) head.sparknet_.peer.assign(size_t(world), nullptr);
        for (int r = 1; r < world; ++r) {
            rings.push_back(std::make_unique<SimRing>(slot));
            workers.push_back(std::make_unique<Mesh>(r, world, on, multi_pair));
            Mesh& w = *workers.back();
            head.rdma_ctrl_enabled_ = w.rdma_ctrl_enabled_ = true;
            int fds[2];
            CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
            // send_all_deadline() relies on MSG_DONTWAIT, which macOS ignores for send().
            CHECK(::fcntl(fds[0], F_SETFL, ::fcntl(fds[0], F_GETFL, 0) | O_NONBLOCK) == 0);
            head.worker_ctrl_fds_[size_t(r)] = fds[0];
            w.rank0_ctrl_fd_ = fds[1];
            if (net == Net::Sparknet) {
                head.sparknet_.peer[size_t(r)] = rings.back().get();
                w.sparknet_.peer = {rings.back().get()};
            } else {
                head.peer_links_[size_t(r)] = std::make_unique<ds41::comm::SimRoceLink>();
                head.peer_links_[size_t(r)]->ring = rings.back().get();
                w.peer_links_[0] = std::make_unique<ds41::comm::SimRoceLink>();
                w.peer_links_[0]->ring = rings.back().get();
            }
        }
    }
    ~Cluster() {
        for (int fd : head.worker_ctrl_fds_) if (fd >= 0) ::close(fd);
        for (auto& w : workers) ::close(w->rank0_ctrl_fd_);
    }
    // The end of the channel at `rank`. Rank 0 has one link per worker on a switch: only the one to rank 2 fails.
    static SimHealth& health(Mesh& m) {
        return m.sparknet_.active() ? m.sparknet_.health : m.peer_links_[m.rank_ == 0 ? 2u : 0u]->health;
    }
    bool overrun() const {
        for (const auto& r : rings) if (r->overrun()) return true;
        return false;
    }
    uint32_t posted() const {
        uint32_t n = 0u;
        for (const auto& r : rings) n += r->posted();
        return n;
    }
    size_t tcp_bytes() const {
        size_t n = head.tcp_tx_bytes;
        for (const auto& w : workers) n += w->tcp_tx_bytes;
        return n;
    }
};

// The bytes broadcast_forward() makes of a command, over the ring with the small slots.
std::vector<uint8_t> engine_bytes(const Fwd& f, bool on, bool* used_burst = nullptr, bool multi_pair = false) {
    Cluster c(2, Cluster::Net::Sparknet, on, multi_pair);
    const size_t want = v016_bytes(f).size();
    std::atomic<bool> sent{false};
    std::thread drain([&] { // for a command that uses TCP. No blocking recv(): macOS can lose the wakeup of shutdown().
        std::vector<uint8_t> buf(65536u);
        struct pollfd pfd{c.workers[0]->rank0_ctrl_fd_, POLLIN, 0};
        while (!sent.load()) {
            if (::poll(&pfd, 1, 1) > 0) (void)::recv(pfd.fd, buf.data(), buf.size(), MSG_DONTWAIT);
        }
    });
    CHECK(broadcast(c.head, f));
    sent.store(true);
    drain.join();
    if (used_burst) *used_burst = c.rings[0]->posted() > 1u;
    CHECK(on || multi_pair || c.head.tx_cmd_buf_.size() == want);
    CHECK(!c.head.pending_trunc_.has_pending());
    return c.head.tx_cmd_buf_;
}

// ---- 1. Switch and startup agreement ---------------------------------------------------------------------------

void test_switch_and_agreement() {
    CHECK(pc::parse_env(nullptr) && pc::parse_env("") && pc::parse_env("1") && pc::parse_env("on") &&
          pc::parse_env("true") && pc::parse_env("yes"));
    CHECK(!pc::parse_env("0") && !pc::parse_env("false") && !pc::parse_env("off") && !pc::parse_env("no") &&
          !pc::parse_env("2") && !pc::parse_env("1 "));
    ::unsetenv("DS41_ROCE_PREFILL_CTRL");
    CHECK(pc::enabled_from_env());
    ::setenv("DS41_ROCE_PREFILL_CTRL", "0", 1);
    CHECK(!pc::enabled_from_env());
    ::setenv("DS41_ROCE_PREFILL_CTRL", "1", 1);
    CHECK(pc::enabled_from_env());
    ::unsetenv("DS41_ROCE_PREFILL_CTRL");

    for (const uint64_t d : {0ull, 1ull, 0xcbf29ce484222325ull, ~0ull}) {
        CHECK(pc::fold_startup_agreement(d, false) == d);
        CHECK(pc::fold_startup_agreement(d, true) != d);
        const char tag[4] = {'R', 'P', 'C', '1'};
        CHECK(pc::fold_startup_agreement(d, true) == engine::fnv1a_update(d, tag, sizeof(tag)));
    }
    for (int world : {3, 4}) {
        for (uint32_t on_mask = 0u; on_mask < (1u << world); ++on_mask) {
            ds41::StartupAgreement ranks[4]{};
            for (int r = 0; r < world; ++r) {
                ranks[r].abi_version = 1u;
                ranks[r].world_size = uint8_t(world);
                ranks[r].max_slots = 16u;
                ranks[r].kv_pool_tokens = 524288u;
                ranks[r].max_graph_m = 64u;
                ranks[r].flags = ds41::STARTUP_FLAG_REUSE_EXACT;
                ranks[r].binary_digest_u64 =
                    pc::fold_startup_agreement(0x1122334455667788ull, ((on_mask >> r) & 1u) != 0u);
            }
            std::string err;
            const bool all_same = on_mask == 0u || on_mask == (1u << world) - 1u;
            const bool ok = ds41::verify_cluster_agreement(ranks, world, &err);
            if (ok != all_same) std::fprintf(stderr, "world %d mask %u: %s\n", world, on_mask, err.c_str());
            CHECK(ok == all_same);
            CHECK(ok || err.find("binary_digest") != std::string::npos);
        }
    }
    std::printf("[PASS] switch and startup agreement (3 and 4 ranks, every on/off pattern)\n");
}

// ---- 2. Rows and commands ----------------------------------------------------------------------------------------

bool uniform(const Fwd& f) {
    return pc::rows_uniform<WireSampleParams>(f.slots.data(), f.positions.data(), f.sps.empty() ? nullptr : f.sps.data(),
                                              f.rows());
}

void test_rows_uniform() {
    for (int m : {2, 3, 128, 4096}) {
        CHECK(uniform(prefill(m, true, 5u)) && uniform(prefill(m, false, 5u)));
        for (int at : {0, 1, m / 2, m - 1}) { // one row differs in one field
            Fwd f = prefill(m, true, 5u);
            f.slots[size_t(at)] ^= 1;
            CHECK(!uniform(f));
            f = prefill(m, true, 5u);
            f.positions[size_t(at)] += 1;
            CHECK(!uniform(f));
            for (int field = 0; field < 4; ++field) {
                f = prefill(m, true, 5u);
                auto& sp = f.sps[size_t(at)];
                if (field == 0) sp.seed ^= 1ull << 63;
                if (field == 1) sp.temperature = std::nextafter(sp.temperature, 2.0f);
                if (field == 2) sp.top_p = std::nextafter(sp.top_p, 2.0f);
                if (field == 3) sp.top_k += 1;
                CHECK(!uniform(f));
            }
        }
    }
    CHECK(!uniform(prefill(1, true, 5u)));
    Fwd f = prefill(4, true, 5u);
    for (auto& sp : f.sps) sp.temperature = 0.0f;
    CHECK(uniform(f));
    f.sps[2].temperature = -0.0f; // equal as numbers, not as bytes
    CHECK(!uniform(f));
    f = prefill(4, false, 5u);
    for (int i = 0; i < 4; ++i) f.positions[size_t(i)] = std::numeric_limits<int32_t>::max() - 3 + i;
    CHECK(uniform(f));
    CHECK(!pc::compact_head_ok(0, std::numeric_limits<int32_t>::max() - 2, 4)); // the last position would overflow
    f = prefill(4, false, 5u);
    f.slots.assign(4u, -1);
    CHECK(!uniform(f));
    f = prefill(4, false, 5u);
    for (int i = 0; i < 4; ++i) f.positions[size_t(i)] = -1 + i;
    CHECK(!uniform(f));
    std::printf("[PASS] rows_uniform (one differing row or field, signed zero, limits)\n");
}

void test_command_matrix() {
    int commands = 0, bursts = 0;
    for (int m : {1, 2, 128, 4096, 16384, 32768, 58000, 131072}) {
        for (bool has_sp : {false, true}) {
            std::vector<Fwd> cases;
            const Fwd base = prefill(m, has_sp, uint32_t(m) + (has_sp ? 1u : 0u));
            const bool pair_only = m > ds41::runtime::kMaxPrefillBatch;
            if (!pair_only) {
                cases.push_back(base);
                Fwd f = base; // lookahead
                add_lookahead(f, 16384);
                cases.push_back(f);
                f = base; // slice
                f.slice = WirePrefillSlice{41u, 1u << ds41::prefill_slice::kMinCutLayer};
                cases.push_back(f);
                f = base; // deferred truncate, then also with a fork to finish
                f.trunc = {{3, 100, -1, 2, 90}, {7, 5, 1, -1, -1}};
                cases.push_back(f);
                f.has_trunc_fork = true;
                f.trunc_fork = a_fork(3);
                cases.push_back(f);
                f = base; // vision chunk: must use TCP
                f.vis_seq = 0xdeadbeefu;
                cases.push_back(f);
                f = base; // snapshot and fork
                f.snap_slots = {f.slots[0], 12};
                f.snap_ks = {5, 7};
                f.has_fork = true;
                f.fork = a_fork(f.slots[0]);
                cases.push_back(f);
                if (m > 1) { // cold shield, alone and behind a deferred truncate
                    const float conf[] = {0.9f, 0.5f, 0.25f};
                    f = base;
                    f.shield = ds41::cold_shield::arm(std::min(m, 4), conf, 3);
                    cases.push_back(f);
                    f.trunc = {{3, 100, -1, 2, 90}};
                    cases.push_back(f);
                }
                f = base; // everything that can go together
                f.trunc = {{3, 100, -1, 2, 90}};
                add_lookahead(f, 777);
                f.slice = WirePrefillSlice{1u, 1u << ds41::prefill_slice::kMaxCutLayer};
                f.vis_seq = 0u;
                cases.push_back(f);
            } else {
                Fwd f = base; // several chunks that share the expert reads
                const int chunks = (m + 16383) / 16384;
                f.layer_major.group = ds41::tp1_lm::Group{chunks, 16384, m - (chunks - 1) * 16384};
                f.extra_flags |= 4u;
                cases.push_back(f);
                f.trunc = {{3, 100, -1, 2, 90}};
                cases.push_back(f);
            }
            if (m == 32768) {
                Fwd f = base;
                f.pair = WirePaired32k{16384, 16384};
                f.extra_flags |= 4u;
                cases.push_back(f);
                add_lookahead(f, 16384);
                cases.push_back(f);
                f.trunc = {{3, 100, -1, 2, 90}};
                cases.push_back(f);
            }
            for (const Fwd& f : cases) {
                const std::vector<uint8_t> want = v016_bytes(f);
                CHECK(same_vec(engine_bytes(f, false), want)); // off: the bytes of v0.16.0
                const Got ref = v016_got(f);
                bool burst = false;
                const std::vector<uint8_t> on = engine_bytes(f, true, &burst);
                bursts += burst ? 1 : 0;
                const size_t room = pc::burst_room(true, true, false, false, kSparknetSlotPayload, 0u); // behind it TCP
                CHECK(burst == (on.size() > kSparknetSlotPayload && on.size() <= room && f.vis_seq == 0u));
                if (m == 1) {
                    CHECK(same_vec(on, want));
                } else {
                    const size_t row = 12u + (has_sp ? 24u : 0u);
                    CHECK(on.size() == want.size() - size_t(m) * row + 8u + (has_sp ? 24u : 0u) + size_t(m) * 4u);
                    uint32_t flags = 0u;
                    std::memcpy(&flags, on.data() + 12, 4u);
                    CHECK((flags & kFwdFlagCompactPrefill) != 0u);
                }
                Mesh w(1, 4, true);
                Got g;
                CHECK(parse(w, on, g) && !w.poisoned_);
                CHECK(same_got(g, ref));
                CHECK((g.flags & kFwdFlagCompactPrefill) == 0u);
                CHECK(parse(w, want, g) && same_got(g, ref)); // the long form still works while on
                ++commands;
            }
        }
    }
    // The case of the task: 32,768 rows with parameters, before and after.
    Fwd f = prefill(32768, true, 1u);
    f.pair = WirePaired32k{16384, 16384};
    CHECK(v016_bytes(f).size() == 1179676u && engine_bytes(f, true).size() == 131132u);
    std::printf("[PASS] %d commands: v0.16.0 bytes while off, same worker state while on (%d as bursts)\n", commands,
                bursts);
}

void test_decode_batches_stay_long() {
    std::mt19937 rng(99u);
    int n = 0;
    auto expect_long = [&](const Fwd& f) {
        CHECK(!uniform(f));
        CHECK(same_vec(engine_bytes(f, true), v016_bytes(f)));
        ++n;
    };
    for (int round = 0; round < 200; ++round) { // several slots, each with a few draft rows
        Fwd f;
        const int slots = 2 + int(rng() % 7u);
        for (int s = 0; s < slots; ++s) {
            const int k = 1 + int(rng() % 9u);
            const int32_t pos = int32_t(rng() % 100000u);
            for (int i = 0; i < k; ++i) {
                f.slots.push_back(s);
                f.tokens.push_back(int32_t(rng() % 163840u));
                f.positions.push_back(pos + i);
                f.sps.push_back(ds41::SampleParams{rng(), 0.6f, 0.9f, 0});
            }
        }
        expect_long(f);
    }
    Fwd f = prefill(9, true, 3u); // one slot, but a seed per row
    for (size_t i = 0; i < f.sps.size(); ++i) f.sps[i].seed = i;
    expect_long(f);
    f = prefill(9, false, 3u); // fork siblings: a position twice
    f.positions[5] = f.positions[4];
    expect_long(f);
    std::printf("[PASS] %d decode batches keep the long form\n", n);
}

// A cold shield that is not one of this pass must neither be sent nor be taken.
void test_broken_cold_shield() {
    const float conf[] = {0.9f, 0.5f, 0.25f};
    Fwd f = prefill(4, true, 5u);
    f.shield = ds41::cold_shield::arm(4, conf, 3);
    const std::vector<uint8_t> good = v016_bytes(f);
    const auto taken = [&](const ds41::cold_shield::Rows& s, size_t keep) {
        std::vector<uint8_t> bytes = good;
        std::memcpy(bytes.data() + bytes.size() - sizeof(s), &s, sizeof(s));
        bytes.resize(bytes.size() - sizeof(s) + keep);
        Mesh w(1, 4, false);
        Got g;
        const bool ok = parse(w, bytes, g);
        CHECK(ok != w.poisoned_);
        return ok;
    };
    ds41::cold_shield::Rows s = f.shield;
    CHECK(taken(s, sizeof(s)));
    CHECK(!taken(s, sizeof(s) - 4u)); // cut off
    s.live = 3;
    CHECK(!taken(s, sizeof(s))); // a cut before the first layer
    s = f.shield;
    s.rows = s.live = 5;
    CHECK(!taken(s, sizeof(s))); // more rows than the pass
    s.rows = s.live = 1;
    CHECK(!taken(s, sizeof(s)));

    Mesh w(1, 4, false); // a command without one clears it
    Got g;
    CHECK(parse(w, good, g) && g.shield.armed());
    CHECK(parse(w, v016_bytes(prefill(4, true, 5u)), g) && !g.shield.armed());
    std::printf("[PASS] cold shield trailer: checked, and cleared by the next command\n");
}

// A chunk group that does not match its rows, or that comes with flags of another kind of forward.
void test_broken_layer_major() {
    Fwd f = prefill(40000, true, 5u);
    f.extra_flags |= 2u;
    f.layer_major.group = ds41::tp1_lm::Group{3, 16384, 40000 - 32768};
    const std::vector<uint8_t> good = v016_bytes(f);
    const auto taken = [&](const ds41::tp1_lm::Group& g, uint32_t more_flags, size_t cut) {
        std::vector<uint8_t> bytes = good;
        std::memcpy(bytes.data() + bytes.size() - sizeof(g), &g, sizeof(g));
        bytes.resize(bytes.size() - cut);
        uint32_t flags = 0u;
        std::memcpy(&flags, bytes.data() + 12, 4u);
        flags |= more_flags;
        std::memcpy(bytes.data() + 12, &flags, 4u);
        Mesh w(1, 2, false);
        Got got;
        const bool ok = parse(w, bytes, got);
        CHECK(ok != w.poisoned_);
        return ok;
    };
    using ds41::tp1_lm::Group;
    const Group g = f.layer_major.group;
    CHECK(taken(g, 0u, 0u));
    CHECK(!taken(g, 0u, 4u)); // cut off
    CHECK(!taken(Group{3, 16384, 7000}, 0u, 0u) && !taken(Group{1, 16384, 40000}, 0u, 0u));
    CHECK(!taken(Group{9, 4096, 7232}, 0u, 0u)); // 9 chunks, the rows would match
    for (const uint32_t bad : {kFwdFlagPaired32k, kFwdFlagPrefillSlice, kFwdFlagHasVisionChunk, kFwdFlagVisionClass,
                               kFwdFlagSeedPrefillDsparkWin, kFwdFlagInlineEngramLookahead, kFwdFlagColdShield, 8u, 16u}) {
        CHECK(!taken(g, bad, 0u));
    }
    std::vector<uint8_t> none = good; // so many rows need the group
    uint32_t flags = 0u;
    std::memcpy(&flags, none.data() + 12, 4u);
    flags &= ~kFwdFlagLayerMajor;
    std::memcpy(none.data() + 12, &flags, 4u);
    none.resize(none.size() - sizeof(g));
    Mesh w(1, 2, false);
    Got got;
    CHECK(!parse(w, none, got) && w.poisoned_);
    Mesh w2(1, 2, false); // a command without one clears it
    CHECK(parse(w2, good, got) && got.layer_major.group.count == 3);
    CHECK(parse(w2, v016_bytes(prefill(4, true, 5u)), got) && got.layer_major.group.count == 0);
    std::printf("[PASS] chunk group trailer: checked, and cleared by the next command\n");
}

// ---- 3. Broken compact commands ----------------------------------------------------------------------------------

void test_broken_compact_commands() {
    Fwd f = prefill(40, true, 11u);
    f.slots.assign(40u, 5);
    const std::vector<uint8_t> good = engine_bytes(f, true);
    auto rejects = [&](std::vector<uint8_t> b, bool on = true) {
        Mesh w(1, 4, on);
        Got g;
        CHECK(!parse(w, b, g));
        CHECK(w.poisoned_ && g.st == WorkerPollStatus::Error);
    };
    auto with_i32 = [&](size_t off, int32_t v) {
        std::vector<uint8_t> b = good;
        std::memcpy(b.data() + off, &v, 4u);
        return b;
    };
    for (size_t n = sizeof(StepCmdHeader); n < good.size(); ++n) rejects({good.begin(), good.begin() + long(n)});
    rejects(good, false);                                                    // this rank has the feature off
    rejects(with_i32(20u, -1));                                              // slot
    rejects(with_i32(20u, ds41::kMaxSlots));
    rejects(with_i32(24u, -1));                                              // first position
    rejects(with_i32(24u, std::numeric_limits<int32_t>::max() - 38));
    rejects(with_i32(8u, 0));                                                // rows
    rejects(with_i32(8u, 1));                                                // one row is never compact
    rejects(with_i32(8u, 41));
    rejects(with_i32(8u, ds41::runtime::kMaxPrefillBatch + 1));              // more than a chunk, not a pair
    std::printf("[PASS] cut or impossible compact commands poison the worker\n");
}

// ---- 4. Frames ---------------------------------------------------------------------------------------------------

using Frames = std::vector<std::vector<uint8_t>>;
Frames cut(const std::vector<uint8_t>& msg, size_t slot, uint32_t first_seq) {
    Frames out;
    std::vector<uint8_t> scratch;
    CHECK(pc::send_burst(msg.data(), msg.size(), slot, first_seq, scratch, [&](const void* d, size_t n) {
        const auto* p = static_cast<const uint8_t*>(d);
        out.emplace_back(p, p + n);
        return true;
    }));
    CHECK(out.size() == pc::burst_frames(msg.size(), slot));
    return out;
}
// Feeds packets with consecutive sequence numbers, as recv_burst() does. True: exactly the last one completes it.
bool join(const Frames& frames, size_t slot, uint32_t first_seq, std::vector<uint8_t>* out = nullptr) {
    pc::BurstAssembler rx;
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto st = rx.accept(first_seq + uint32_t(i), frames[i].data(), frames[i].size(), slot);
        if (st == pc::BurstAssembler::Status::Bad) return false;
        if ((st == pc::BurstAssembler::Status::Done) != (i + 1u == frames.size())) return false;
        if (st == pc::BurstAssembler::Status::More) CHECK(rx.size() == 0u); // nothing to read before the end
    }
    if (out) out->assign(rx.data(), rx.data() + rx.size());
    return rx.size() != 0u;
}
std::vector<uint8_t> noise(size_t n) {
    std::vector<uint8_t> v(n);
    uint32_t x = 2463534242u;
    for (auto& b : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        b = uint8_t(x);
    }
    return v;
}

void test_frames() {
    CHECK(pc::kBurstMaxSlotsInUse < ds41::ctrl::kRdmaCtrlRingSlots);
    CHECK(pc::kBurstMagic != kCtrlMagic);
    int sizes = 0;
    for (size_t slot : {size_t(64), kSparknetSlotPayload, ds41::ctrl::kRdmaCtrlMaxPayloadBytes}) {
        const size_t cap = pc::burst_frame_capacity(slot);
        std::vector<size_t> lens = {1u, cap - 1u, cap, cap + 1u, 2u * cap - 1u, 2u * cap, 2u * cap + 1u, 7u * cap + 1u};
        if (slot != 64u) lens.insert(lens.end(), {196692u, 196u << 10, 512u << 10, pc::kBurstMaxBytes});
        for (size_t len : lens) {
            if (len > pc::kBurstMaxBytes) continue;
            const std::vector<uint8_t> msg = noise(len);
            for (uint32_t seq : {0u, 61u, 0xfffffffeu}) { // also across the wrap of the sequence number
                const Frames fr = cut(msg, slot, seq);
                std::vector<uint8_t> back;
                CHECK(join(fr, slot, seq, &back) && same_vec(back, msg));
                for (const auto& p : fr) CHECK(p.size() <= slot && pc::is_burst_frame(p.data(), p.size()));
                CHECK(fr.back().size() == sizeof(pc::BurstFrameHdr) + (len - 1u) % cap + 1u);
            }
            ++sizes;
        }
    }
    CHECK(pc::burst_frames(0u, 4080u) == 0u && pc::burst_frames(pc::kBurstMaxBytes + 1u, 4080u) == 0u);
    CHECK(pc::burst_frames(100u, sizeof(pc::BurstFrameHdr)) == 0u && pc::burst_frames(100u, 0u) == 0u);
    CHECK(pc::burst_frames(1u << 20, 17u) == 0u); // more frames than the header can count

    const size_t slot = kSparknetSlotPayload;
    const std::vector<uint8_t> msg = noise(5u * 4064u + 1u); // six frames, the last with one byte
    const Frames good = cut(msg, slot, 10u);
    CHECK(good.size() == 6u && good.back().size() == 17u && join(good, slot, 10u));
    for (size_t i = 0; i < good.size(); ++i) {
        for (size_t bit = 0; bit < 8u * sizeof(pc::BurstFrameHdr); ++bit) { // any header bit of any frame
            Frames f = good;
            f[i][bit / 8u] ^= uint8_t(1u << (bit % 8u));
            CHECK(!join(f, slot, 10u));
        }
        Frames f = good; // lost
        f.erase(f.begin() + long(i));
        CHECK(!join(f, slot, 10u));
        f = good; // twice
        f.insert(f.begin() + long(i), good[i]);
        CHECK(!join(f, slot, 10u));
        f = good; // too short, too long
        f[i].pop_back();
        CHECK(!join(f, slot, 10u));
        f = good;
        f[i].push_back(0u);
        CHECK(!join(f, slot, 10u));
        for (size_t j = i + 1u; j < good.size(); ++j) {
            f = good;
            std::swap(f[i], f[j]);
            CHECK(!join(f, slot, 10u));
        }
        f = good; // a frame of the burst before, same shape
        f[i] = cut(msg, slot, 4u)[i];
        CHECK(!join(f, slot, 10u));
    }
    CHECK(!join(good, slot, 11u) && !join(good, slot - 1u, 10u));
    std::printf("[PASS] frames: %d sizes, every header bit, lost, repeated, swapped, resized\n", sizes);
}

void test_burst_plan() {
    const size_t sn = kSparknetSlotPayload, dr = ds41::ctrl::kRdmaCtrlMaxPayloadBytes;
    const size_t pair = 20u + 8u + 24u + 4u * 32768u + 24u + 4u * 16384u + 8u; // compact 32K with lookahead
    CHECK(pc::plan_burst(true, true, false, false, pair, sn, 0u) == 49u);
    CHECK(pc::plan_burst(true, true, false, false, pair, sn, 11u) == 49u);
    CHECK(pc::plan_burst(true, true, false, false, pair, sn, 12u) == 0u);  // would need slot 61
    CHECK(pc::plan_burst(true, true, false, false, pair, sn, 4000000000u) == 0u);
    CHECK(pc::plan_burst(true, true, false, false, pair, dr, 0u) == 0u);   // fits one slot: an ordinary message
    CHECK(pc::plan_burst(true, true, false, false, dr + 1u, dr, 0u) == 2u);
    CHECK(pc::plan_burst(true, true, false, false, sn, sn, 0u) == 0u);
    CHECK(pc::plan_burst(true, true, false, false, sn + 1u, sn, 0u) == 2u);
    CHECK(pc::plan_burst(false, true, false, false, pair, sn, 0u) == 0u);  // off
    CHECK(pc::plan_burst(true, false, false, false, pair, sn, 0u) == 0u);  // no RDMA channel
    CHECK(pc::plan_burst(true, true, true, false, pair, sn, 0u) == 0u);    // must use TCP
    CHECK(pc::plan_burst(true, true, false, true, pair, sn, 0u) == 0u);    // a TCP command is unread
    CHECK(pc::plan_burst(true, true, false, false, 60u * 4064u, sn, 0u) == 60u);
    CHECK(pc::plan_burst(true, true, false, false, 60u * 4064u + 1u, sn, 0u) == 0u);
    for (uint32_t used = 0u; used <= 64u; ++used) { // burst_room() is the exact limit of plan_burst()
        for (const size_t slot : {sn, dr}) {
            const size_t room = pc::burst_room(true, true, false, false, slot, used);
            CHECK((room == 0u) == (used >= 60u));
            CHECK(room <= slot || pc::plan_burst(true, true, false, false, room, slot, used) > 0u);
            CHECK(pc::plan_burst(true, true, false, false, std::max(room, slot) + 1u, slot, used) == 0u);
        }
    }
    CHECK(pc::burst_room(false, true, false, false, sn, 0u) == 0u && pc::burst_room(true, false, false, false, sn, 0u) == 0u);
    CHECK(pc::burst_room(true, true, true, false, sn, 0u) == 0u && pc::burst_room(true, true, false, true, sn, 0u) == 0u);
    std::printf("[PASS] burst plan (32K pair with lookahead: 49 of 60 slots)\n");
}

// ---- 5. Whole path -----------------------------------------------------------------------------------------------

struct Step {
    bool is_forward = false;
    uint32_t serial = 0u;    // short command
    size_t fwd = 0u;         // index into the commands
    bool force_tcp = false;
    bool sync_after = false; // a collective follows
};
struct Script {
    std::vector<Fwd> fwds;
    std::vector<Got> refs;
    std::vector<Step> steps;
    void add(const Fwd& f) {
        fwds.push_back(f);
        refs.push_back(v016_got(f));
    }
};

// Runs the script. Every worker must see every command, in order and unchanged.
void run_script(Cluster& c, const Script& s, uint32_t seed, bool slow_workers) {
    std::vector<std::atomic<size_t>> done(c.workers.size());
    for (auto& d : done) d.store(0u);
    std::vector<std::thread> threads;
    for (size_t wi = 0; wi < c.workers.size(); ++wi) {
        threads.emplace_back([&, wi] {
            Mesh& w = *c.workers[wi];
            std::mt19937 rng(seed + uint32_t(wi) * 7919u);
            for (size_t i = 0; i < s.steps.size();) {
                const Got g = poll_worker(w, 1);
                if (g.st == WorkerPollStatus::Timeout) continue;
                const Step& st = s.steps[i];
                if (st.is_forward) {
                    CHECK(g.st == WorkerPollStatus::CmdForward && same_got(g, s.refs[st.fwd]));
                } else {
                    CHECK(g.st == WorkerPollStatus::CmdPrefillResume && w.short_cmd == st.serial);
                }
                if (slow_workers && rng() % 16u == 0u) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 1500u));
                done[wi].store(++i, std::memory_order_release);
            }
        });
    }
    for (size_t i = 0; i < s.steps.size(); ++i) {
        const Step& st = s.steps[i];
        c.head.force_tcp_next_ctrl_ = st.is_forward && st.force_tcp;
        if (st.is_forward) {
            CHECK(broadcast(c.head, s.fwds[st.fwd]));
        } else {
            const StepCmdHeader h{kCtrlMagic, CMD_PREFILL_RESUME, st.serial, 0u, 0u};
            CHECK(c.head.broadcast_ctrl_packet(&h, sizeof(h), st.force_tcp));
        }
        if (st.sync_after) {
            for (auto& d : done) while (d.load(std::memory_order_acquire) <= i) std::this_thread::yield();
            c.head.note_collective_sync();
        }
    }
    for (auto& t : threads) t.join();
    CHECK(!c.overrun() && !c.head.poisoned_);
    for (auto& w : c.workers) CHECK(!w->poisoned_ && !w->ctrl_rx_buf_.has_buffered());
}

Fwd pair_with_lookahead(uint32_t seed) {
    Fwd f = prefill(32768, true, seed);
    f.pair = WirePaired32k{16384, 16384};
    f.extra_flags |= 4u;
    add_lookahead(f, 16384);
    return f;
}

void test_32k_without_tcp() {
    Script s;
    for (uint32_t i = 0; i < 4u; ++i) s.add(pair_with_lookahead(100u + i));
    uint32_t serial = 0u;
    for (size_t i = 0; i < 12u; ++i) { // as in a long prefill: some short commands, a pair, the collectives of the pair
        for (size_t k = 0; k < i; ++k) s.steps.push_back(Step{false, ++serial, 0u, false, false});
        s.steps.push_back(Step{true, 0u, i % 4u, false, true});
    }
    struct Case { int world; Cluster::Net net; const char* name; uint32_t slots; };
    for (const Case& k : {Case{4, Cluster::Net::Sparknet, "ring of four", 49u}, Case{4, Cluster::Net::DualRail, "switch, four ranks", 1u},
                          Case{3, Cluster::Net::DualRail, "ring of three", 1u}}) {
        Cluster on(k.world, k.net, true);
        on.rings[1]->delay = std::chrono::microseconds(300); // rank 2 of the ring of four sits behind a relay
        run_script(on, s, 1u, false);
        CHECK(on.tcp_bytes() == 0u);
        CHECK(on.rings[0]->posted() == serial + 12u * k.slots);
        Cluster off(k.world, k.net, false);
        run_script(off, s, 1u, false);
        CHECK(off.tcp_bytes() >= 12u * size_t(k.world - 1) * 1179676u);
        std::printf("[PASS] twelve 32K chunks, %s: 0 TCP bytes, was %.1f MB\n", k.name, double(off.tcp_bytes()) / 1e6);
    }
}

void test_random_mix() {
    Script s;
    s.add(pair_with_lookahead(7u));
    for (int m : {2, 300, 1100, 5000, 16384}) s.add(prefill(m, true, uint32_t(m)));
    Fwd sliced = prefill(16384, true, 21u);
    sliced.slice = WirePrefillSlice{5u, 1u << ds41::prefill_slice::kMinCutLayer};
    s.add(sliced);
    Fwd vision = prefill(4096, true, 22u);
    vision.vis_seq = 17u;
    s.add(vision);
    Fwd decode = prefill(300, true, 23u); // not uniform: above one slot of sparknet even while on
    for (size_t i = 0; i < decode.sps.size(); ++i) decode.sps[i].seed = i;
    s.add(decode);
    std::mt19937 rng(4242u);
    uint32_t serial = 0u;
    for (int i = 0; i < 1500; ++i) {
        const uint32_t r = rng() % 100u;
        const bool tcp = rng() % 25u == 0u, sync = rng() % 10u == 0u;
        if (r < 80u) s.steps.push_back(Step{false, ++serial, 0u, tcp, sync});
        else s.steps.push_back(Step{true, 0u, rng() % s.fwds.size(), tcp, sync});
    }
    std::vector<std::thread> runs;
    std::atomic<int> passed{0};
    for (int world : {3, 4}) {
        for (Cluster::Net net : {Cluster::Net::Sparknet, Cluster::Net::DualRail}) {
            for (bool on : {true, false}) {
                runs.emplace_back([&, world, net, on] {
                    Cluster c(world, net, on);
                    c.rings[1]->delay = std::chrono::microseconds(200);
                    run_script(c, s, uint32_t(world), true);
                    CHECK(c.tcp_bytes() > 0u); // the mix has commands that must use TCP
                    ++passed;
                });
            }
        }
    }
    for (auto& t : runs) t.join();
    std::printf("[PASS] %zu mixed commands in order, no ring overflow (%d clusters)\n", s.steps.size(), passed.load());
}

// One burst with a fault at one frame. The worker must fail and must not hand out a command.
void test_faults() {
    const Fwd f = pair_with_lookahead(31u);
    struct Fault { const char* name; std::function<bool(uint32_t, std::vector<uint8_t>&)> fn; };
    auto prev = std::make_shared<std::vector<uint8_t>>();
    const std::vector<Fault> faults = {
        {"cut", [](uint32_t seq, std::vector<uint8_t>& p) { if (seq == 20u) p.resize(p.size() - 1u); return true; }},
        {"header only", [](uint32_t seq, std::vector<uint8_t>& p) { if (seq == 20u) p.resize(16u); return true; }},
        {"bad magic", [](uint32_t seq, std::vector<uint8_t>& p) { if (seq == 20u) p[0] ^= 1u; return true; }},
        {"bad first magic", [](uint32_t seq, std::vector<uint8_t>& p) { if (seq == 0u) p[0] ^= 1u; return true; }},
        {"repeated", [prev](uint32_t seq, std::vector<uint8_t>& p) {
             if (seq == 19u) *prev = p;
             if (seq == 20u) p = *prev;
             return true;
         }},
        {"last one replaced by a short command", [](uint32_t seq, std::vector<uint8_t>& p) {
             if (seq == 48u) {
                 const StepCmdHeader h{kCtrlMagic, CMD_PREFILL_RESUME, 1u, 0u, 0u};
                 p.assign(reinterpret_cast<const uint8_t*>(&h), reinterpret_cast<const uint8_t*>(&h) + sizeof(h));
             }
             return true;
         }},
        {"started in the middle", [](uint32_t seq, std::vector<uint8_t>& p) { const uint16_t i = 1u; if (seq == 0u) std::memcpy(p.data() + 12, &i, 2u); return true; }},
        {"lost", [](uint32_t seq, std::vector<uint8_t>&) { return seq != 20u; }}, // ends after kBurstTimeoutMs
    };
    std::vector<std::thread> runs;
    for (const Fault& ft : faults) {
        runs.emplace_back([&f, &ft] {
            Cluster c(2, Cluster::Net::Sparknet, true);
            c.rings[0]->fault = ft.fn;
            CHECK(broadcast(c.head, f));
            const auto t0 = Clock::now();
            const Got g = poll_worker(*c.workers[0], 50);
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
            CHECK(g.st == WorkerPollStatus::Error && g.tokens.empty() && c.workers[0]->poisoned_);
            CHECK(std::strcmp(ft.name, "lost") != 0 || ms >= pc::kBurstTimeoutMs);
        });
    }
    // The link fails on rank 0 in the middle of a burst: no TCP retry, the workers may hold half of the command.
    runs.emplace_back([&f] {
        Cluster c(3, Cluster::Net::Sparknet, true);
        SimRing small(100u); // refuses the frame
        c.head.sparknet_.peer[2] = &small;
        CHECK(!broadcast(c.head, f) && c.head.poisoned_ && c.head.tcp_tx_bytes == 0u);
        CHECK(!broadcast(c.head, f));
    });
    // A rank with the feature off cannot be in the cluster (startup agreement). If it were, it must fail.
    runs.emplace_back([&f] {
        Cluster c(2, Cluster::Net::Sparknet, true);
        c.workers[0]->roce_prefill_ctrl_ = false;
        CHECK(broadcast(c.head, f));
        CHECK(poll_worker(*c.workers[0], 50).st == WorkerPollStatus::Error && c.workers[0]->poisoned_);
    });
    // A whole burst with bytes after the command.
    runs.emplace_back([&f] {
        Cluster c(2, Cluster::Net::Sparknet, true);
        CHECK(broadcast(c.head, f));
        std::vector<uint8_t> longer = c.head.tx_cmd_buf_;
        longer.push_back(0u);
        Cluster d(2, Cluster::Net::Sparknet, true);
        CHECK(d.head.broadcast_ctrl_packet(longer.data(), longer.size(), false, nullptr, true));
        CHECK(poll_worker(*d.workers[0], 50).st == WorkerPollStatus::Error && d.workers[0]->poisoned_);
    });
    for (auto& t : runs) t.join();
    std::printf("[PASS] %zu faults end in a poisoned mesh, none in a command\n", runs.size());
}

// ---- 6. An agreed channel that failed ------------------------------------------------------------------------------

using ds41::ctrl::RdmaCtrlState;
constexpr struct { int world; Cluster::Net net; const char* name; } kNets[] = {
    {4, Cluster::Net::Sparknet, "ring of four"},
    {4, Cluster::Net::DualRail, "switch, four ranks"},
    {3, Cluster::Net::DualRail, "ring of three"},
};

bool send_short(Cluster& c, uint32_t serial, bool tcp = false) {
    const StepCmdHeader h{kCtrlMagic, CMD_PREFILL_RESUME, serial, 0u, 0u};
    return c.head.broadcast_ctrl_packet(&h, sizeof(h), tcp);
}

// The next command, however late it comes. On a switch a completion channel wakes a sleeping worker. The simulated
// link has none, so poll in short turns, as the engine's loop does anyway after a timeout.
Got next_command(Mesh& w) {
    const auto give_up = Clock::now() + std::chrono::seconds(120);
    Got g = poll_worker(w, 1);
    while (g.st == WorkerPollStatus::Timeout && Clock::now() < give_up) g = poll_worker(w, 1);
    return g;
}

// Rank 0 has closed the sockets: the worker ends its loop without another command.
bool stops(Mesh& w) {
    const WorkerPollStatus st = next_command(w).st;
    return st == WorkerPollStatus::CmdShutdown || st == WorkerPollStatus::Error;
}

// What the workers have not read yet when the channel fails.
enum class InFlight { Nothing, Rdma, TcpBarrier };
constexpr InFlight kInFlight[] = {InFlight::Nothing, InFlight::Rdma, InFlight::TcpBarrier};
uint32_t put_in_flight(Cluster& c, InFlight what) {
    if (what == InFlight::Nothing) return 0u;
    for (uint32_t i = 1u; i <= 3u; ++i) CHECK(send_short(c, i));
    CHECK(c.head.unacked_rdma_ctrl_ == 3u && !c.head.tcp_barrier_needed_ && c.tcp_bytes() == 0u);
    if (what == InFlight::Rdma) return 3u;
    CHECK(send_short(c, 4u, true)); // unread, so the next RDMA message must wait for it
    CHECK(c.head.unacked_rdma_ctrl_ == 3u && c.head.tcp_barrier_needed_ && c.tcp_bytes() > 0u);
    return 4u;
}

struct FailCase {
    const char* name;
    Fwd f;
    bool force_tcp = false; // as for a vision chunk whose features went over TCP
    bool send(Cluster& c) const {
        c.head.force_tcp_next_ctrl_ = force_tcp;
        return broadcast(c.head, f);
    }
};
std::vector<FailCase> fail_cases() {
    Fwd vision = prefill(4096, true, 41u);
    vision.vis_seq = 17u;
    return {{"burst", pair_with_lookahead(40u)}, {"vision over TCP", vision}, {"forced TCP", prefill(300, true, 42u), true},
            {"one message", prefill(300, true, 43u)}};
}

// The same commands while the channel is healthy: they take the paths that the test below closes.
void test_paths_while_healthy() {
    for (const auto& k : kNets) {
        for (const InFlight what : kInFlight) {
            for (const FailCase& fc : fail_cases()) {
                Cluster c(k.world, k.net, true);
                CHECK(c.head.rdma_ctrl_state() == RdmaCtrlState::ActiveHealthy && c.workers[0]->rdma_ctrl_active());
                const uint32_t before = put_in_flight(c, what);
                std::vector<std::thread> readers;
                for (auto& wp : c.workers) {
                    readers.emplace_back([&, w = wp.get()] {
                        for (uint32_t i = 1u; i <= before; ++i) {
                            CHECK(next_command(*w).st == WorkerPollStatus::CmdPrefillResume && w->short_cmd == i);
                        }
                        CHECK(same_got(next_command(*w), v016_got(fc.f)));
                    });
                }
                const uint32_t posted = c.posted();
                const size_t tcp = c.head.tcp_tx_bytes;
                CHECK(fc.send(c));
                for (auto& t : readers) t.join();
                const bool wants_tcp = fc.force_tcp || fc.f.vis_seq != 0u;
                const uint32_t frames = (c.posted() - posted) / uint32_t(k.world - 1);
                CHECK(wants_tcp ? frames == 0u && c.head.tcp_tx_bytes > tcp : frames > 0u || what == InFlight::TcpBarrier);
                if (k.net == Cluster::Net::Sparknet && fc.f.pair.chunk0_tokens != 0 && what != InFlight::TcpBarrier) {
                    CHECK(frames == 49u); // a real burst, not one message
                }
                CHECK(!c.head.poisoned_ && !c.overrun());
            }
        }
    }
    std::printf("[PASS] healthy channel: burst, vision over TCP, forced TCP and one message, with and without commands in flight\n");
}

void test_failed_channel_on_rank0() {
    int cases = 0;
    for (const auto& k : kNets) {
        for (const InFlight what : kInFlight) {
            for (const FailCase& fc : fail_cases()) {
                Cluster c(k.world, k.net, true);
                const uint32_t before = put_in_flight(c, what);
                const uint32_t posted = c.posted(), seq = c.head.rdma_tx_seq_, unacked = c.head.unacked_rdma_ctrl_;
                const size_t tcp = c.head.tcp_tx_bytes;
                const bool barrier = c.head.tcp_barrier_needed_;
                Cluster::health(c.head).failed.store(true);
                CHECK(c.head.rdma_ctrl_state() == RdmaCtrlState::NegotiatedButFailed && !c.head.rdma_ctrl_active());
                CHECK(!fc.send(c) && c.head.poisoned_);
                CHECK(!fc.send(c) && !send_short(c, 99u) && !send_short(c, 99u, true)); // and it stays that way
                CHECK(c.head.tcp_tx_bytes == tcp && c.posted() == posted && Cluster::health(c.head).refused == 0u);
                CHECK(c.head.rdma_tx_seq_ == seq && c.head.unacked_rdma_ctrl_ == unacked && c.head.tcp_barrier_needed_ == barrier);
                // Workers whose own end still works run what was sent before the fault, in order, and then stop.
                for (auto& w : c.workers) {
                    for (uint32_t i = 1u; i <= before; ++i) {
                        CHECK(next_command(*w).st == WorkerPollStatus::CmdPrefillResume && w->short_cmd == i);
                    }
                    CHECK(stops(*w));
                }
                ++cases;
            }
        }
    }
    std::printf("[PASS] failed channel on rank 0: %d commands refused, no TCP byte and no RDMA message after the fault\n", cases);
}

// The channel is healthy when a TCP command starts and has failed when it ends.
void test_channel_fails_during_tcp_forward() {
    for (const auto& k : kNets) {
        for (const InFlight what : kInFlight) {
            for (const FailCase& fc : fail_cases()) {
                if (!fc.force_tcp && fc.f.vis_seq == 0u) continue;
                Cluster c(k.world, k.net, true);
                const uint32_t before = put_in_flight(c, what);
                std::vector<std::thread> readers;
                for (auto& wp : c.workers) {
                    readers.emplace_back([&, w = wp.get()] {
                        for (uint32_t i = 1u; i <= before; ++i) {
                            CHECK(next_command(*w).st == WorkerPollStatus::CmdPrefillResume && w->short_cmd == i);
                        }
                        CHECK(same_got(next_command(*w), v016_got(fc.f))); // whole and in order
                        CHECK(stops(*w));
                    });
                }
                Cluster::health(c.head).looks_left.store(1);
                CHECK(!fc.send(c) && c.head.poisoned_);
                CHECK(c.head.tcp_tx_bytes > 0u && c.head.rdma_ctrl_state() == RdmaCtrlState::NegotiatedButFailed);
                const size_t tcp = c.head.tcp_tx_bytes;
                CHECK(!broadcast(c.head, pair_with_lookahead(44u)) && c.head.tcp_tx_bytes == tcp);
                CHECK(Cluster::health(c.head).refused == 0u);
                for (auto& t : readers) t.join();
            }
        }
    }
    std::printf("[PASS] channel fails during a vision or forced TCP forward: reported, nothing follows it\n");
}

void test_failed_channel_on_worker() {
    for (const auto& k : kNets) {
        for (const InFlight what : kInFlight) {
            for (const bool burst : {false, true}) {
                Cluster c(k.world, k.net, true);
                put_in_flight(c, what);
                if (burst && what != InFlight::TcpBarrier) CHECK(broadcast(c.head, pair_with_lookahead(45u)));
                for (auto& w : c.workers) {
                    Cluster::health(*w).failed.store(true);
                    CHECK(w->rdma_ctrl_state() == RdmaCtrlState::NegotiatedButFailed);
                    for (int again = 0; again < 2; ++again) {
                        CHECK(poll_worker(*w, 50).st == WorkerPollStatus::Error && w->poisoned_);
                    }
                    CHECK(w->short_cmd == 0u && w->rdma_ctrl_sync_.rdma_rx_seq == 0u && !w->ctrl_rx_buf_.has_buffered());
                }
            }
        }
        // It fails while the worker waits.
        Cluster c(k.world, k.net, true);
        std::thread fault([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            Cluster::health(*c.workers[0]).failed.store(true);
        });
        // One long wait where nothing has to wake the worker, and short turns on a switch.
        const WorkerPollStatus st = k.net == Cluster::Net::Sparknet ? poll_worker(*c.workers[0], 60000).st : next_command(*c.workers[0]).st;
        CHECK(st == WorkerPollStatus::Error && c.workers[0]->poisoned_);
        fault.join();
    }
    std::printf("[PASS] failed channel on a worker: stops before the next RDMA or TCP command, also while it waits\n");
}

// Links that are down mean nothing if the ranks never agreed on the channel.
void test_never_agreed_is_tcp() {
    Script s;
    for (const FailCase& fc : fail_cases()) s.add(fc.f);
    for (uint32_t i = 0; i < 12u; ++i) {
        s.steps.push_back(Step{false, i + 1u, 0u, false, false});
        s.steps.push_back(Step{true, 0u, i % s.fwds.size(), i % 3u == 0u, i % 4u == 0u});
    }
    for (const auto& k : kNets) {
        for (const bool on : {false, true}) {
            Cluster c(k.world, k.net, on);
            for (Mesh* m : {&c.head, c.workers[0].get(), c.workers[1].get()}) Cluster::health(*m).failed.store(true);
            c.head.rdma_ctrl_enabled_ = false;
            for (auto& w : c.workers) w->rdma_ctrl_enabled_ = false;
            CHECK(c.head.rdma_ctrl_state() == RdmaCtrlState::DisabledByConfig);
            run_script(c, s, 5u, false);
            CHECK(c.posted() == 0u && !c.head.tcp_barrier_needed_ && c.head.unacked_rdma_ctrl_ == 0u);
        }
    }
    std::printf("[PASS] a channel that was never agreed: everything over TCP, in order\n");
}

// ---- 6. Pair runs ------------------------------------------------------------------------------------------------

using Prompt = std::shared_ptr<const std::vector<int32_t>>;
Prompt make_prompt(int len, uint32_t seed) {
    auto p = std::make_shared<std::vector<int32_t>>(size_t(len));
    std::mt19937 rng(seed);
    for (auto& t : *p) t = int32_t(rng() % 163840u);
    return p;
}

// The pair that rank 0 would run at `pos0`, as src/engine/12_step_tp4.cuh builds it. False if there is none.
bool pair_at(const Prompt& prompt, uint64_t key, int32_t slot, int32_t pos0, Fwd& f, bool has_sp = true, bool lookahead = true) {
    ds41::paired_32k::Paired32kPlanInput in{};
    in.feature_enabled = in.cluster_agreed_ready = in.sp_prefill_enabled = in.ced_prefill_enabled = true;
    in.world_size = 4;
    in.max_prefill_chunk = 16384;
    in.prefill_done = pos0;
    in.prompt_len = int32_t(prompt->size());
    in.first_chunk_planned = std::min(16384, in.prompt_len - pos0);
    const auto plan = ds41::paired_32k::plan_paired_32k(in);
    if (!plan.eligible) return false;
    const int rows = plan.total_tokens, end = pos0 + rows, after = in.prompt_len - end;
    f = Fwd{};
    f.slots.assign(size_t(rows), slot);
    f.tokens.assign(prompt->begin() + pos0, prompt->begin() + end);
    f.positions.resize(size_t(rows));
    for (int i = 0; i < rows; ++i) f.positions[size_t(i)] = pos0 + i;
    if (has_sp) f.sps.assign(size_t(rows), ds41::SampleParams{key * 77u + 5u, 0.7f, 0.95f, 40});
    f.prompt_total_len = uint32_t(in.prompt_len);
    f.pair = WirePaired32k{plan.chunk0_tokens, plan.chunk1_tokens};
    f.extra_flags = after == 0 ? 2u : 4u;
    if (const int n = std::min(after, 16384); lookahead && n >= 128) {
        f.la = WireEngramLookaheadHdr{slot, end, n, 0, 0u, 0u};
        f.la_tokens.assign(prompt->begin() + end, prompt->begin() + end + n);
    }
    f.prompt = prompt;
    f.key = key;
    return true;
}
std::vector<Fwd> pairs_of(const Prompt& prompt, uint64_t key, int32_t slot, bool has_sp = true) {
    std::vector<Fwd> out;
    Fwd f;
    for (int32_t p = 0; pair_at(prompt, key, slot, p, f, has_sp); p += f.rows()) out.push_back(f);
    return out;
}

void test_run_switch_and_split() {
    CHECK(run::parse_env(nullptr) && run::parse_env("") && run::parse_env("1") && run::parse_env("on") &&
          !run::parse_env("0") && !run::parse_env("off") && !run::parse_env("2") && !run::parse_env("1 "));
    ::unsetenv("DS41_PREFILL_MULTI_PAIR_CMD");
    CHECK(run::enabled_from_env());
    ::setenv("DS41_PREFILL_MULTI_PAIR_CMD", "0", 1);
    CHECK(!run::enabled_from_env());
    ::setenv("DS41_PREFILL_MULTI_PAIR_CMD", "1", 1);
    CHECK(run::enabled_from_env());
    ::unsetenv("DS41_PREFILL_MULTI_PAIR_CMD");
    for (const uint64_t d : {0ull, 1ull, 0xcbf29ce484222325ull, ~0ull}) {
        const char tag[4] = {'M', 'P', 'C', '1'};
        CHECK(run::fold_startup_agreement(d, false) == d);
        CHECK(run::fold_startup_agreement(d, true) == engine::fnv1a_update(d, tag, sizeof(tag)));
        // The four settings of both switches give four digests.
        const uint64_t only_rpc = pc::fold_startup_agreement(d, true), only_mpc = run::fold_startup_agreement(d, true);
        const uint64_t both = run::fold_startup_agreement(only_rpc, true);
        CHECK(only_rpc != d && only_mpc != d && only_rpc != only_mpc && both != d && both != only_rpc && both != only_mpc);
    }
    CHECK(run::next_generation(0u) == 1u && run::next_generation(~0u) == 1u);

    // run_end() is where the last pair and its lookahead end, for every length around the limits of the planner.
    int lengths = 0;
    for (int base : {24576, 24577, 32768, 40960, 49152, 57344, 57345, 65536, 98304, 131072, 170030, 262144, 1048576}) {
        for (int d : {-1, 0, 1, 127, 128, 8192, 8193}) {
            const Prompt prompt = std::make_shared<const std::vector<int32_t>>(size_t(base + d));
            const std::vector<Fwd> ps = pairs_of(prompt, 1u, 0);
            for (const Fwd& f : ps) {
                const Fwd& last = ps.back();
                const int32_t last_end = last.positions.back() + 1;
                CHECK(run::run_end(f.positions.back() + 1, base + d) == last_end + std::min(base + d - last_end, 16384));
            }
            ++lengths;
        }
    }
    std::printf("[PASS] multi-pair switch, startup agreement, split of %d prompt lengths\n", lengths);
}

// Every pair of a prompt, over every kind of link. The workers must get what the v0.16.0 command gives them.
void test_run_whole_prompts() {
    constexpr size_t kOldPair = 1179676u; // rows of one pair in the long form, without lookahead
    struct Path { int world; Cluster::Net net; bool burst; const char* name; };
    const std::vector<Path> paths = {{4, Cluster::Net::Sparknet, false, "ring of four"},
                                     {4, Cluster::Net::Sparknet, true, "ring of four, bursts"},
                                     {3, Cluster::Net::Sparknet, false, "ring of three"},
                                     {4, Cluster::Net::DualRail, false, "switch"}};
    std::vector<std::thread> runs;
    std::mutex print;
    for (const Path& path : paths) {
        runs.emplace_back([&path, &print] {
            for (int len : {24577, 32768, 65536, 98304 + 8192, 131072, 170030, 262144, 600001, 1048576}) {
                const Prompt prompt = make_prompt(len, uint32_t(len));
                Script s;
                for (const Fwd& f : pairs_of(prompt, 9u, 3, len != 65536)) s.add(f);
                for (size_t i = 0; i < s.fwds.size(); ++i) s.steps.push_back(Step{true, 0u, i, false, true});
                const size_t n = s.steps.size(), peers = size_t(path.world - 1);
                Cluster c(path.world, path.net, path.burst, /*multi_pair=*/true);
                c.rings[1]->delay = std::chrono::microseconds(200);
                run_script(c, s, 3u, false);
                const size_t tcp = c.tcp_bytes() / peers;
                for (auto& w : c.workers) CHECK(w->pair_run_rx_.held() <= size_t(run::kMaxTokensPerCmd) + 49152u);
                if (path.burst || path.net == Cluster::Net::DualRail) {
                    CHECK(tcp == 0u);
                } else {
                    // One TCP command per 1 MiB of token ids, all others in one control slot each.
                    const size_t want_cmds = (size_t(run::run_end(0, len)) + size_t(run::kMaxTokensPerCmd) - 1u) / size_t(run::kMaxTokensPerCmd);
                    const size_t tcp_cmds = n - c.rings[0]->posted();
                    CHECK(tcp_cmds >= 1u && tcp_cmds <= want_cmds);
                    CHECK(tcp <= size_t(len) * 4u + tcp_cmds * 200u);
                    CHECK(tcp / tcp_cmds <= kOldPair);
                }
                if (len == 131072 || len == 1048576) {
                    const std::lock_guard<std::mutex> lock(print);
                    std::printf("  %-22s %7d tokens, %2zu pairs: %8zu TCP bytes per worker (was %zu), %u control slots\n", path.name,
                                len, n, tcp, n * kOldPair + (n - 1u) * 65560u, c.rings[0]->posted());
                }
            }
        });
    }
    for (auto& t : runs) t.join();
    std::printf("[PASS] pair runs: same worker state as v0.16.0 for prompts up to 1M tokens\n");
}

// Prompts that take turns, stop in the middle, skip pairs, or come back in the same slot with other tokens, between
// ordinary commands of all kinds.
void test_run_random_schedule() {
    std::vector<Prompt> prompts;
    for (int i = 0; i < 4; ++i) prompts.push_back(make_prompt(90000 + 61111 * i, uint32_t(50 + i)));
    { // same length and first pair as prompt 1, other tokens after it
        auto twin = std::make_shared<std::vector<int32_t>>(*prompts[1]);
        for (size_t i = 32768; i < twin->size(); ++i) (*twin)[i] ^= 1;
        prompts.push_back(twin);
    }
    std::vector<std::thread> runs;
    std::atomic<int> continued{0}, started{0};
    for (uint32_t seed = 1u; seed <= 6u; ++seed) {
        runs.emplace_back([&prompts, &continued, &started, seed] {
            std::mt19937 rng(seed * 1237u);
            Script s;
            struct Req { Prompt prompt; uint64_t key; int32_t slot, pos; bool sp; };
            uint64_t key = 0u;
            const auto fresh = [&] {
                return Req{prompts[rng() % prompts.size()], ++key, int32_t(rng() % 2u), 0, rng() % 4u != 0u};
            };
            std::array<Req, 2> reqs{fresh(), fresh()};
            uint32_t serial = 0u;
            for (int i = 0; i < 90; ++i) {
                const uint32_t what = rng() % 100u;
                Req& r = reqs[rng() % 8u == 0u ? 1u : 0u];
                if (what < 60u) {
                    Fwd f;
                    if (!pair_at(r.prompt, r.key, r.slot, r.pos, f, r.sp, rng() % 8u != 0u)) {
                        r = fresh();
                        continue;
                    }
                    if (rng() % 10u == 0u) f.trunc = {{3, 100, -1, 2, 90}};
                    r.pos += f.rows();
                    s.add(f);
                    s.steps.push_back(Step{true, 0u, s.fwds.size() - 1u, rng() % 20u == 0u, rng() % 8u != 0u});
                } else if (what < 70u && r.pos + 16384 < int(r.prompt->size())) { // a chunk that ran alone
                    Fwd f = prefill(16384, true, 1000u + uint32_t(i));
                    s.add(f);
                    s.steps.push_back(Step{true, 0u, s.fwds.size() - 1u, false, true});
                    r.pos += 16384;
                } else if (what < 72u) {
                    r.slot ^= 1; // parked and resumed in another slot
                } else if (what < 75u) {
                    r = fresh(); // cancelled
                } else {
                    s.steps.push_back(Step{false, ++serial, 0u, rng() % 10u == 0u, rng() % 4u == 0u});
                }
            }
            for (const bool burst : {false, true}) {
                Cluster c(int(3u + seed % 2u), seed % 3u == 0u ? Cluster::Net::DualRail : Cluster::Net::Sparknet, burst, true);
                run_script(c, s, seed, true);
            }
            // The plan itself: how often did a pair continue a run?
            run::Sender tx;
            uint32_t gen = 0u;
            for (const Fwd& f : s.fwds) {
                if (!f.prompt) continue;
                const run::Source src{f.key, f.prompt->data(), int32_t(f.prompt->size())};
                const auto p = tx.plan(src, f.slots[0], f.positions[0], f.rows(), int(f.la_tokens.size()), {});
                ++(p.generation == gen ? continued : started);
                gen = p.generation;
                tx.commit(src, f.slots[0], f.positions.back() + 1, p);
            }
        });
    }
    for (auto& t : runs) t.join();
    CHECK(continued.load() > 50 && started.load() > 20);
    std::printf("[PASS] random schedules: %d pairs continued a run, %d started one\n", continued.load(), started.load());
}

// When a pair continues the run of the one before, and how many token ids a command takes along on each path.
void test_run_plan() {
    const Prompt prompt = make_prompt(400000, 8u);
    const run::Source src{7u, prompt->data(), 400000};
    run::Sender tx;
    const auto first = tx.plan(src, 3, 0, 32768, 16384, {});
    CHECK(first.generation == 1u && first.tok_from == 0 && first.tok_count == run::kMaxTokensPerCmd);
    tx.commit(src, 3, 32768, first);
    const auto next = tx.plan(src, 3, 32768, 32768, 16384, {});
    CHECK(next.generation == 1u && next.tok_from == first.tok_count && next.tok_count == 0);
    const auto starts_over = [&](const run::Source& s, int32_t slot, int32_t pos0) {
        const auto p = tx.plan(s, slot, pos0, 32768, 16384, {});
        return p.generation == 2u && p.tok_from == pos0 && p.tok_count >= 49152;
    };
    CHECK(starts_over({8u, src.prompt, src.prompt_len}, 3, 32768)); // another admission
    CHECK(starts_over({7u, src.prompt, 399999}, 3, 32768));
    CHECK(starts_over(src, 2, 32768));                              // the request moved to another slot
    CHECK(starts_over(src, 3, 16384) && starts_over(src, 3, 262145)); // back, or beyond what the workers have
    CHECK(tx.plan(src, 3, 49152, 32768, 16384, {}).generation == 1u); // a chunk ran alone in between

    // A path is taken if the ids that this pair needs fit, and then it is filled up.
    const auto count = [&](size_t slot, size_t burst) { return run::Sender{}.plan(src, 3, 0, 32768, 16384, {100u, slot, burst}).tok_count; };
    const size_t need = 100u + 4u * 49152u;
    CHECK(count(need, 0u) == 49152 && count(need + 3u, 0u) == 49152 && count(need + 4u, 0u) == 49153);
    CHECK(count(4080u, need) == 49152 && count(4080u, need + 400u) == 49252 && count(need, need + 400u) == 49152);
    CHECK(count(4080u, need - 1u) == run::kMaxTokensPerCmd && count(0u, 0u) == run::kMaxTokensPerCmd && count(99u, 100u) == run::kMaxTokensPerCmd);

    // The engine closes a path here exactly when broadcast_ctrl_packet() would not take it. Then a command has the
    // TCP length, not the length of the closed path.
    const std::vector<Fwd> ps = pairs_of(prompt, 1u, 3);
    const auto tokens_sent = [&](Cluster::Net net, bool burst, auto prepare) {
        Cluster c(2, net, burst, true);
        prepare(c.head);
        std::thread drain([&] { CHECK(poll_worker(*c.workers[0], 5000).st == WorkerPollStatus::CmdForward); });
        CHECK(broadcast(c.head, ps[0]));
        drain.join();
        run::RunHead head{};
        std::memcpy(&head, c.head.tx_cmd_buf_.data() + sizeof(StepCmdHeader), sizeof(head));
        CHECK((c.tcp_bytes() != 0u) == (head.tok_count == run::kMaxTokensPerCmd));
        return head.tok_count;
    };
    const auto nothing = [](Mesh&) {};
    const auto grammar_mask = [](Mesh& m) { m.force_tcp_next_ctrl_ = true; };
    const auto unread_tcp = [](Mesh& m) { m.tcp_barrier_needed_ = true; };
    CHECK(tokens_sent(Cluster::Net::Sparknet, true, nothing) < 61440 && tokens_sent(Cluster::Net::DualRail, false, nothing) < 82000);
    CHECK(tokens_sent(Cluster::Net::Sparknet, false, nothing) == run::kMaxTokensPerCmd);
    CHECK(tokens_sent(Cluster::Net::DualRail, false, grammar_mask) == run::kMaxTokensPerCmd);
    CHECK(tokens_sent(Cluster::Net::Sparknet, true, grammar_mask) == run::kMaxTokensPerCmd);
    CHECK(tokens_sent(Cluster::Net::Sparknet, true, unread_tcp) == run::kMaxTokensPerCmd);
    std::printf("[PASS] which pairs continue a run, and how many token ids a command takes along\n");
}

// What does not come from the prompt, or is no pair, keeps the bytes it had.
void test_run_falls_back() {
    const Prompt prompt = make_prompt(131072, 5u);
    Fwd good;
    CHECK(pair_at(prompt, 1u, 3, 32768, good));
    CHECK(engine_bytes(good, false, nullptr, true).size() < v016_bytes(good).size());
    CHECK(same_vec(engine_bytes(good, false), v016_bytes(good))); // switch off
    int n = 0;
    const auto same_as_before = [&](const Fwd& f) {
        for (const bool on : {false, true}) CHECK(same_vec(engine_bytes(f, on, nullptr, true), engine_bytes(f, on)));
        ++n;
    };
    Fwd f = good;
    f.tokens[20000] ^= 1;
    same_as_before(f);
    f = good;
    f.la_tokens.back() ^= 1;
    same_as_before(f);
    f = good;
    f.la.pos0 += 1; // the bytes are compared here, no worker would accept this one
    same_as_before(f);
    f = good;
    f.prompt_total_len += 1u;
    same_as_before(f);
    f = good;
    f.sps[7].seed ^= 1u;
    same_as_before(f);
    f = good;
    f.prompt = nullptr;
    same_as_before(f);
    f = prefill(16384, true, 4u); // single chunk
    f.prompt = prompt;
    same_as_before(f);
    std::printf("[PASS] %d commands that are no pair of the prompt keep their form\n", n);
}

void test_run_broken_commands() {
    const Prompt prompt = make_prompt(400000, 6u);
    std::vector<Fwd> ps = pairs_of(prompt, 1u, 3);
    // The commands as sent over TCP: tokens in the first one, none in the second.
    Cluster c(2, Cluster::Net::Sparknet, false, true);
    std::vector<std::vector<uint8_t>> cmd;
    for (size_t i = 0; i < 2u; ++i) {
        std::thread drain([&] { CHECK(poll_worker(*c.workers[0], 5000).st == WorkerPollStatus::CmdForward); });
        CHECK(broadcast(c.head, ps[i]));
        drain.join();
        c.head.note_collective_sync();
        cmd.push_back(c.head.tx_cmd_buf_);
    }
    CHECK(cmd[0].size() > 4u * 262144u && cmd[1].size() < 128u);
    const size_t kHead = sizeof(StepCmdHeader);
    enum { GEN = 0, SLOT = 4, POS = 8, FROM = 12, COUNT = 16 };
    const auto edit = [&](std::vector<uint8_t> b, size_t off, int32_t v) {
        std::memcpy(b.data() + off, &v, 4u);
        return b;
    };
    const auto accepts = [&](const std::vector<std::vector<uint8_t>>& before, const std::vector<uint8_t>& b, bool on = true) {
        Mesh w(1, 4, true, on);
        for (const auto& p : before) {
            Got g;
            CHECK(parse(w, p, g));
        }
        Got g;
        const bool ok = parse(w, b, g);
        CHECK(ok || (w.poisoned_ && g.st == WorkerPollStatus::Error));
        return ok;
    };
    CHECK(accepts({}, cmd[0]) && accepts({cmd[0]}, cmd[1]));
    CHECK(!accepts({}, cmd[0], false));           // this rank has the feature off
    CHECK(!accepts({}, cmd[1]));                  // the first command never came
    CHECK(!accepts({cmd[0], cmd[1]}, cmd[1]));    // twice
    CHECK(!accepts({cmd[0]}, cmd[0]));
    for (size_t n = kHead; n < cmd[1].size(); ++n) CHECK(!accepts({cmd[0]}, {cmd[1].begin(), cmd[1].begin() + long(n)}));
    for (size_t n : {kHead, kHead + 19u, kHead + 20u, kHead + 43u, kHead + 44u, cmd[0].size() / 2u, cmd[0].size() - 1u}) {
        CHECK(!accepts({}, {cmd[0].begin(), cmd[0].begin() + long(n)}));
    }
    const int32_t top = std::numeric_limits<int32_t>::max(), low = std::numeric_limits<int32_t>::min();
    struct Field { size_t off; std::vector<int32_t> first, later; };
    const std::vector<Field> fields = {
        {GEN, {0, 2, -1}, {0, 2, -1}},
        {SLOT, {-1, ds41::kMaxSlots, top, low}, {-1, 2, 4, ds41::kMaxSlots}},
        {POS, {-1, 1, 32768, top, low}, {-1, 0, 16384, 32767, 262144, 262145, top, low}},
        {FROM, {-1, 1, 262144, top, low}, {-1, 0, 32768, 262143, 262145, top, low}},
        {COUNT, {-1, 0, 32767, 262145, top, low}, {-1, 1, 262144, top, low}},
    };
    int refused = 0;
    for (const Field& f : fields) {
        for (const int32_t v : f.first) { CHECK(!accepts({}, edit(cmd[0], kHead + f.off, v))); ++refused; }
        for (const int32_t v : f.later) { CHECK(!accepts({cmd[0]}, edit(cmd[1], kHead + f.off, v))); ++refused; }
    }
    // Header of the command: rows, flags, prompt length.
    uint32_t flags = 0u;
    std::memcpy(&flags, cmd[1].data() + 12, 4u);
    CHECK((flags & (kFwdFlagPairRun | kFwdFlagPaired32k | kFwdFlagCompactPrefill)) == (kFwdFlagPairRun | kFwdFlagPaired32k));
    for (const uint32_t v : {flags & ~kFwdFlagPaired32k, flags | kFwdFlagCompactPrefill, flags & ~kFwdFlagPairRun}) {
        CHECK(!accepts({cmd[0]}, edit(cmd[1], 12u, int32_t(v))));
    }
    { // The flag of a pair and its trailer are both gone: nothing but the flag of the run is wrong.
        std::vector<uint8_t> b = edit(cmd[1], 12u, int32_t(flags & ~kFwdFlagPaired32k));
        b.resize(b.size() - sizeof(WirePaired32k));
        CHECK(!accepts({cmd[0]}, b));
        // The same with as many rows as a single chunk may have, and the lookahead after them.
        CHECK(!accepts({cmd[0]}, edit(edit(b, 8u, 16384), kHead + sizeof(run::RunHead) + sizeof(WireSampleParams) + 4u, 32768 + 16384)));
    }
    for (const int32_t v : {399999, 400001, 65535, 0, -1}) CHECK(!accepts({cmd[0]}, edit(cmd[1], 16u, v)));
    for (const int32_t v : {32767, 32769, 16384, 0}) CHECK(!accepts({cmd[0]}, edit(cmd[1], 8u, v)));
    // A lookahead that the run does not cover: the pair before the end of what this rank has.
    {
        run::Receiver rx;
        std::vector<int32_t> out;
        CHECK(!rx.copy(0, 1, out));
        Mesh w(1, 4, false, true);
        Got g;
        CHECK(parse(w, cmd[0], g));
        CHECK(w.pair_run_rx_.copy(262144 - 5, 5, out) && out.size() == 5u && out[4] == (*prompt)[262143]);
        CHECK(!w.pair_run_rx_.copy(262144 - 5, 6, out) && !w.pair_run_rx_.copy(-1, 1, out) && !w.pair_run_rx_.copy(0, 0, out));
    }
    std::printf("[PASS] %d wrong fields, cut, repeated and missing commands poison the worker\n", refused);
}

void test_pair_clock() {
    using C = run::PairClock;
    const C::Clock::time_point t0{};
    const auto at = [&](int ms) { return t0 + std::chrono::milliseconds(ms); };
    const auto near = [](double a, double b) { return a > b - 1e-6 && a < b + 1e-6; };
    C clock;
    clock.enter(at(100));
    clock.launch(at(104));
    auto t = clock.done(at(2100), 3, 0, 32768);
    CHECK(t.between_ms < 0.0 && near(t.prepare_ms, 4.0) && near(t.run_ms, 1996.0)); // nothing before it
    clock.enter(at(2160));
    clock.launch(at(2163));
    t = clock.done(at(4163), 3, 32768, 32768);
    CHECK(near(t.between_ms, 60.0) && near(t.prepare_ms, 3.0) && near(t.run_ms, 2000.0));
    clock.enter(at(5000));
    clock.launch(at(5001));
    CHECK(clock.done(at(7000), 4, 65536, 32768).between_ms < 0.0);     // another slot
    clock.enter(at(8000));
    CHECK(clock.done(at(9000), 4, 131072, 32768).between_ms < 0.0);    // not the next pair
    ::unsetenv("DS41_PREFILL_PAIR_TIMES");
    CHECK(!run::pair_times_from_env());
    std::printf("[PASS] pair clock\n");
}

} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_switch_and_agreement();
    test_rows_uniform();
    test_command_matrix();
    test_decode_batches_stay_long();
    test_broken_cold_shield();
    test_broken_layer_major();
    test_broken_compact_commands();
    test_frames();
    test_burst_plan();
    test_32k_without_tcp();
    test_random_mix();
    test_faults();
    test_paths_while_healthy();
    test_failed_channel_on_rank0();
    test_channel_fails_during_tcp_forward();
    test_failed_channel_on_worker();
    test_never_agreed_is_tcp();
    test_run_switch_and_split();
    test_run_whole_prompts();
    test_run_random_schedule();
    test_run_plan();
    test_run_falls_back();
    test_run_broken_commands();
    test_pair_clock();
    std::printf("ALL prefill control tests PASSED\n");
    return 0;
}
