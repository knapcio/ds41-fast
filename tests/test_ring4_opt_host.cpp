// DS41_RING4_BF16_AG_MIN_BYTES and DS41_RING4_SPARSE_SWA (include/ds41_ring4_opt.hpp) on four real
// proxies over a simulated switchless ring.
//
// The wire delivers each queue pair in order and different ones in random order, with one of them held
// back until everything else has arrived. Receive buffers are filled with poison before every op, and
// each part of a payload is compared the moment its flag is up, as the GPU would read it. Checked:
//   1. Every gathered byte, for QKV (448 per row), Engram WKV (6400 per row) and all Wormhole layouts at
//      M = 1 .. 192, against a reference computed here; nothing behind the payload is touched.
//   2. The traffic: no write to rank ^ 2, 3S per rank and 1.5S per cable direction. Off, below the
//      threshold and on a switched cluster the posts are the old ones.
//   3. The sparse SWA exchange: six transfers, 405,504 bytes, the parts nobody asked for stay poisoned, and
//      the rows the scatter kernel writes from them equal those of the full all-gather.
//   4. Mixes of all ops over many slot turns and a sequence wrap; a lost or failed forward never raises
//      the flag it stands for.

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_swa_boundary.hpp"
#include "ds41_ring4_opt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace ds41::comm;
namespace r4  = ds41::ring4_opt;
namespace swa = ds41::prefill_swa_boundary;

namespace {

#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d %s: ", __FILE__, __LINE__, #cond);      \
            std::fprintf(stderr, __VA_ARGS__);                                       \
            std::fprintf(stderr, "\n");                                              \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

constexpr uint8_t kPoison = 0x7F;
constexpr size_t  kGuard  = 4096u;
constexpr size_t  kTxCap  = size_t{4} << 20;
constexpr size_t  kRxCap  = size_t{4} << 20;
constexpr size_t  kAuxCap = size_t{1} << 20;
constexpr int     kRows[] = {1, 4, 8, 9, 32, 33, 64, 65, 128, 129, 160, 192};

struct Post {
    int      src, dst;
    uint32_t rail;
    size_t   from, to, bytes, flag;
    uint64_t seq, wr_id;
    bool operator==(const Post& o) const {
        return src == o.src && dst == o.dst && rail == o.rail && from == o.from && to == o.to &&
               bytes == o.bytes && flag == o.flag && seq == o.seq;
    }
};

// ---------------------------------------------------------------------------------------------------
// The cables. Order holds within one (src, dst, rail) queue only.
// ---------------------------------------------------------------------------------------------------
class Wire {
public:
    ~Wire() { stop(); }
    void start(bool shuffled) {
        stop();
        log_.clear();
        for (auto& c : cq_) c.clear();
        for (auto& n : cq_size_) n.store(0);
        lose = nullptr;
        fail = nullptr;
        shuffled_ = shuffled;
        if (shuffled) thread_ = std::thread([this] { run(); });
    }
    void stop() {
        if (!thread_.joinable()) return;
        { std::lock_guard<std::mutex> lk(m_); quit_ = true; }
        cv_.notify_all();
        thread_.join();
        quit_ = false;
        for (auto& q : q_) q.clear();
        queued_ = 0u;
    }
    void hold_back(int src, int dst, int rail) { // -1: nobody
        std::lock_guard<std::mutex> lk(m_);
        slow_ = src < 0 ? -1 : index(src, dst, static_cast<uint32_t>(rail));
    }
    bool post(const Post& p) {
        CHECK(p.src != p.dst && p.rail < 2u && p.from + p.bytes <= bytes && p.to + p.bytes <= bytes &&
              p.flag + 8u <= bytes && (p.flag % kGpuDirectRingCacheLine) == 0u, "write outside the slab");
        std::lock_guard<std::mutex> lk(m_);
        if (fail && fail(p)) return false;
        log_.push_back(p);
        if (lose && lose(p)) return true;
        if (!shuffled_) {
            deliver(p);
            return true;
        }
        q_[index(p.src, p.dst, p.rail)].push_back(p);
        ++queued_;
        cv_.notify_one();
        return true;
    }
    int poll(int src, int dst, uint32_t rail, uint64_t* out, int cap) {
        const size_t i = index(src, dst, rail);
        if (cq_size_[i].load(std::memory_order_acquire) == 0) return 0; // the proxies poll all the time
        std::lock_guard<std::mutex> lk(cq_m_);
        auto& c = cq_[i];
        int n = 0;
        for (; n < cap && !c.empty(); c.pop_front()) out[n++] = c.front();
        cq_size_[i].fetch_sub(n, std::memory_order_relaxed);
        return n;
    }
    std::vector<Post> take_log() {
        std::lock_guard<std::mutex> lk(m_);
        return std::exchange(log_, {});
    }

    std::array<uint8_t*, 4> slab{};
    size_t bytes = 0u;
    std::function<bool(const Post&)> lose, fail; // set while the ring is quiet

private:
    static size_t index(int src, int dst, uint32_t rail) { return static_cast<size_t>(src * 8 + dst * 2) + rail; }
    void deliver(const Post& p) {
        // The bytes in two pieces, then the flag: nothing may look at them before.
        const size_t a = p.bytes / 3u;
        if (p.bytes) std::memcpy(slab[p.dst] + p.to + a, slab[p.src] + p.from + a, p.bytes - a);
        if (a) std::memcpy(slab[p.dst] + p.to, slab[p.src] + p.from, a);
        ring_host_store_release(reinterpret_cast<uint64_t*>(slab[p.dst] + p.flag), p.seq);
        std::lock_guard<std::mutex> lk(cq_m_);
        const size_t i = index(p.src, p.dst, p.rail);
        cq_[i].push_back(p.wr_id);
        cq_size_[i].fetch_add(1, std::memory_order_release);
    }
    void run() {
        std::mt19937 rng(20261223u);
        for (;;) {
            Post p{};
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return quit_ || queued_ > 0u; });
                if (quit_) return;
                const long held = slow_; // may change while we wait below
                size_t busy[32], n = 0u;
                for (size_t i = 0; i < q_.size(); ++i) {
                    if (!q_[i].empty() && static_cast<long>(i) != held) busy[n++] = i;
                }
                if (n == 0u) {
                    // Only the slow one is left. Let the proxies react to all the rest first.
                    const size_t before = queued_;
                    if (cv_.wait_for(lk, std::chrono::microseconds(60), [&] { return quit_ || queued_ != before; })) continue;
                    busy[n++] = static_cast<size_t>(held);
                }
                auto& q = q_[busy[rng() % n]];
                p = q.front();
                q.pop_front();
                --queued_;
            }
            deliver(p);
        }
    }

    std::mutex m_, cq_m_;
    std::condition_variable cv_;
    std::thread thread_;
    bool quit_ = false, shuffled_ = false;
    long slow_ = -1;
    size_t queued_ = 0u;
    std::array<std::deque<Post>, 32> q_;
    std::array<std::deque<uint64_t>, 32> cq_;
    std::array<std::atomic<int>, 32> cq_size_{};
    std::vector<Post> log_;
};

class Port final : public IRingTransport {
public:
    Port(Wire& w, int rank, bool ring4) : w_(w), rank_(rank), ring4_(ring4) {}
    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return kTxCap; }
    bool   is_ring4() const noexcept override { return ring4_; }
    bool   supports_direct_mr() const noexcept override { return true; }
    bool   exchange_round(const RingPeerTransfer*, size_t) override { CHECK(false, "two-sided path"); return false; }
    bool   post_direct_write_with_flag(int peer, uint32_t rail, size_t from, size_t to, size_t bytes, size_t flag,
                                       uint64_t seq, uint64_t wr_id) override {
        return w_.post({rank_, peer, rail, from, to, bytes, flag, seq, wr_id});
    }
    int poll_direct_send_cq(int peer, uint32_t rail, uint64_t* out, int cap) override {
        return w_.poll(rank_, peer, rail, out, cap);
    }

private:
    Wire& w_;
    int   rank_;
    bool  ring4_;
};

struct Setup {
    const char* name;
    size_t   ag_min        = 0u;
    size_t   rsbal_min     = 4096u; // the engine's default on this ring
    bool     rsbal         = true;
    bool     ring4         = true;
    bool     shuffled      = true;
    uint64_t initial_seq   = 0u;
    size_t   decode_ar_min = 0u;
    bool     wh_paired_rs  = false;
};

struct Cluster {
    Wire wire;
    std::array<GpuDirectRingAllocator, 4> alloc;
    std::array<std::unique_ptr<Port>, 4>  port;
    std::array<GpuDirectRingProxy, 4>     proxy;
    Setup setup{};

    explicit Cluster(const Setup& s) : setup(s) {
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig c{};
            c.rank = r;
            c.slot_tx_bytes = kTxCap;
            c.slot_rx_bytes = kRxCap;
            c.slot_aux_bytes = kAuxCap;
            c.initial_seq = s.initial_seq;
            c.prefer_cu_mem_host_numa = false;
            c.allow_cuda_mapped_fallback = false;
            CHECK(alloc[r].allocate_ring_slab(c), "slab of rank %d", r);
            wire.slab[r] = static_cast<uint8_t*>(alloc[r].slab_host_ptr());
            wire.bytes   = alloc[r].slab_bytes();
        }
        wire.start(s.shuffled);
        for (int r = 0; r < 4; ++r) {
            port[r] = std::make_unique<Port>(wire, r, s.ring4);
            GpuDirectRingProxyConfig c{};
            c.rank = r;
            c.rsbal_enabled = s.rsbal;
            c.rsbal_min_bytes = s.rsbal_min;
            c.initial_seq = s.initial_seq;
            c.ring4_bf16_ag_min_bytes = s.ag_min;
            c.ring4_decode_ar_min_bytes = s.decode_ar_min;
            c.ring4_wormhole_paired_rs = s.wh_paired_rs;
            CHECK(proxy[r].start(ctrl(r), port[r].get(), c), "proxy of rank %d", r);
        }
    }
    ~Cluster() {
        for (auto& p : proxy) p.stop();
        wire.stop();
    }
    GpuDirectRingControl* ctrl(int r) { return alloc[r].control_host(); }
    GpuDirectRingSlot& slot(int r, uint64_t seq) { return ctrl(r)->slots[ring_slot_index(seq, ctrl(r)->initial_seq)]; }
    uint64_t next_seq() { return ctrl(0)->gpu_seq_counter + 1u; }
    bool native(size_t bytes) const { return setup.ring4 && setup.ag_min != 0u && bytes >= std::max<size_t>(setup.ag_min, 64u); }
    bool native_decode_ar(size_t bytes) const { return setup.ring4 && setup.decode_ar_min != 0u && bytes >= std::max<size_t>(setup.decode_ar_min, 64u); }
    bool paired_rs() const { return setup.ring4 && setup.wh_paired_rs; }
    bool dual(size_t bytes) const { return setup.rsbal && bytes >= setup.rsbal_min; }

    // Everyone's slot for the next op, once its last sends are done.
    void open(const std::function<void(int, GpuDirectRingSlot&)>& fill) {
        const uint64_t seq = next_seq();
        for (int r = 0; r < 4; ++r) {
            CHECK(ctrl(r)->gpu_seq_counter + 1u == seq && ring_host_wait_send_credit(ctrl(r), seq), "credit of rank %d", r);
        }
        for (int r = 0; r < 4; ++r) fill(r, slot(r, seq));
    }
};

void poison(GpuDirectRingSlot& s, size_t off, size_t n) {
    for (uint8_t* rx : s.rx_buf) std::memset(rx + off, kPoison, std::min(n, kRxCap - off));
}
bool all_poison(const uint8_t* p, size_t n) {
    return n == 0u || (p[0] == kPoison && std::memcmp(p, p + 1, n - 1u) == 0);
}
void fill_random(uint8_t* p, size_t n, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1u;
    for (size_t i = 0; i < n; i += 8u) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        std::memcpy(p + i, &x, std::min<size_t>(8u, n - i));
    }
}

// Either sign, 24 powers of two: sums that depend on the order of addition.
void fill_floats(std::vector<float>& v, size_t n, uint64_t seed) {
    v.resize(n);
    fill_random(reinterpret_cast<uint8_t*>(v.data()), n * 4u, seed);
    for (size_t i = 0; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, &v[i], 4u);
        b = (b & 0x807FFFFFu) | ((115u + ((b >> 23) & 0xFFu) % 24u) << 23);
        std::memcpy(&v[i], &b, 4u);
    }
}

// Waits like a consumer that takes each part as soon as its flag is up. `expect(origin)` is the payload.
struct Part {
    const RingPeerRxFlag* flag;
    const uint8_t*        got;
    const uint8_t*        want;
    size_t                bytes;
};
void consume(Cluster& c, int r, uint64_t seq, std::vector<Part> parts, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!parts.empty()) {
        for (size_t i = 0; i < parts.size();) {
            const Part& p = parts[i];
            if (!ring_seq_reached(ring_host_load_acquire(&p.flag->seq), seq)) {
                ++i;
                continue;
            }
            CHECK(p.bytes == 0u || std::memcmp(p.got, p.want, p.bytes) == 0, "%s: %s, rank %d, part of %zu bytes differs",
                  c.setup.name, what, r, p.bytes);
            parts.erase(parts.begin() + static_cast<long>(i));
        }
        CHECK(ring_host_load_acquire_u32(&c.ctrl(r)->fault) == 0u, "%s: %s: fault %u on rank %d", c.setup.name, what,
              c.ctrl(r)->fault, r);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20), "%s: %s: rank %d hangs", c.setup.name, what, r);
        std::this_thread::yield();
    }
}
// Rail r carries half r. A single rail has one flag for everything.
void add_parts(std::vector<Part>& v, const RingPeerRxFlag* flags, const uint8_t* got, const uint8_t* want, size_t n, bool dual) {
    if (!dual) {
        v.push_back({&flags[0], got, want, n});
        return;
    }
    v.push_back({&flags[0], got, want, n / 2u});
    v.push_back({&flags[1], got + n / 2u, want + n / 2u, n - n / 2u});
}

// ---------------------------------------------------------------------------------------------------
// Traffic
// ---------------------------------------------------------------------------------------------------
struct Traffic {
    size_t edge[4][4]{}; // posted data bytes
    size_t posts = 0u, tokens = 0u, opposite = 0u, physical = 0u;
};
Traffic traffic(const std::vector<Post>& log, const std::function<bool(const Post&)>& take = nullptr) {
    Traffic t{};
    for (const Post& p : log) {
        if (take && !take(p)) continue;
        const bool far = (p.src ^ p.dst) == 2;
        if (p.bytes == 0u) {
            ++t.tokens;
        } else {
            ++t.posts;
            t.edge[p.src][p.dst] += p.bytes;
        }
        t.opposite += far ? 1u : 0u;
        t.physical += p.bytes * (far ? 2u : 1u); // through a neighbour: two cables
    }
    return t;
}
// `n` bytes per rank gathered by everybody.
void check_gather_traffic_for(const Cluster& c, const Traffic& t, size_t n, bool native, const char* what) {
    CHECK(t.tokens == 0u, "%s: %s sends no tokens", c.setup.name, what);
    CHECK(t.physical == 4u * (native ? 3u : 4u) * n, "%s: %s: %zu bytes on the cables for S=%zu", c.setup.name, what, t.physical, n);
    for (int s = 0; s < 4; ++s) {
        for (int d = 0; d < 4; ++d) {
            const bool far = (s ^ d) == 2;
            // Next rank: our S and the first half of the previous rank's. Previous rank: our S and a second half.
            const size_t want = s == d ? 0u : !native ? n : far ? 0u : n + (d == ((s + 1) & 3) ? n / 2u : n - n / 2u);
            CHECK(t.edge[s][d] == want, "%s: %s: %d->%d carries %zu, not %zu", c.setup.name, what, s, d, t.edge[s][d], want);
        }
    }
    if (native) CHECK(t.opposite == 0u, "%s: %s wrote to the opposite rank", c.setup.name, what);
    if (!native) CHECK(t.posts == (c.dual(n) ? 24u : 12u), "%s: %s: %zu posts", c.setup.name, what, t.posts);
}
void check_gather_traffic(const Cluster& c, const Traffic& t, size_t n, const char* what) {
    check_gather_traffic_for(c, t, n, c.native(n), what);
}

// ---------------------------------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------------------------------
std::mt19937 g_rng(1u);
void random_slow_queue(Cluster& c) {
    const int src = static_cast<int>(g_rng() % 4u);
    if (g_rng() % 5u == 0u) c.wire.hold_back(-1, 0, 0);
    else c.wire.hold_back(src, (src + 1 + static_cast<int>(g_rng() % 3u)) & 3, static_cast<int>(g_rng() & 1u));
}

using Payloads = std::array<std::vector<uint8_t>, 4>;

// ALLGATHER_BF16_1HOP. Returns the posts of the op.
std::vector<Post> run_bf16_ag(Cluster& c, size_t elems, const char* what) {
    const size_t n = elems * 2u;
    static Payloads src;
    random_slow_queue(c);
    const uint64_t seq = c.next_seq();
    c.wire.take_log();
    c.open([&](int r, GpuDirectRingSlot& s) {
        src[r].resize(n);
        fill_random(src[r].data(), n, seq * 4u + static_cast<uint64_t>(r));
        poison(s, 0u, n + kGuard);
    });
    const int first = static_cast<int>(g_rng() % 4u);
    for (int i = 0; i < 4; ++i) {
        const int r = (first + i) & 3;
        CHECK(ring_host_try_stage_and_submit_bf16(c.ctrl(r), reinterpret_cast<const uint16_t*>(src[r].data()),
              GpuDirectRingOp::ALLGATHER_BF16_1HOP, elems, kRingFlagDefault, nullptr), "submit");
    }
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::vector<Part> parts;
        for (int k = 0; k < 3; ++k) {
            add_parts(parts, s.peer_rx_flag[k], s.rx_buf[k], src[ring_peer_rank(r, k)].data(), n, c.dual(n));
        }
        consume(c, r, seq, parts, what);
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "%s: wait", what);
    }
    for (int r = 0; r < 4; ++r) {
        for (const uint8_t* rx : c.slot(r, seq).rx_buf) CHECK(all_poison(rx + n, kGuard), "%s: %s wrote behind the payload", c.setup.name, what);
    }
    auto log = c.wire.take_log();
    check_gather_traffic(c, traffic(log), n, what);
    return log;
}

// Both Wormhole AllReduce ops. w0_cols == 0: four waves. The layout inside a wave does not matter here:
// rank q reduces its part of each wave, and part q of the wave goes to everybody.
std::vector<Post> run_wormhole(Cluster& c, int M, uint32_t w0_cols, const char* what) {
    constexpr size_t H = kRingWormholeHiddenSize;
    const bool   four  = w0_cols == 0u;
    const int    waves = four ? 4 : 2;
    const bool   tail  = !four && ring_wormhole_2wave_tail_1hop(w0_cols);
    size_t part_elems[4]{}, tx_off[4]{}, aux_off[4]{}, r1_off[4]{}; // elements
    for (int w = 0; w < waves; ++w) {
        part_elems[w] = static_cast<size_t>(M) * (four ? H / 16u : (w == 0 ? w0_cols : H - w0_cols) / 4u);
        if (w > 0) {
            tx_off[w]  = tx_off[w - 1] + 4u * part_elems[w - 1];
            aux_off[w] = aux_off[w - 1] + part_elems[w - 1];
            r1_off[w]  = aux_off[w];
        }
    }
    const size_t gathered = static_cast<size_t>(M) * (tail ? w0_cols / 4u : H / 4u) * 2u;
    const size_t r1_base  = (kRxCap / 2u) & ~size_t{127};

    static std::array<std::vector<float>, 4> in;
    static std::vector<uint16_t> ref;
    const size_t total = static_cast<size_t>(M) * H;
    const uint64_t seq = c.next_seq();
    for (int r = 0; r < 4; ++r) {
        fill_floats(in[r], total, seq * 4u + static_cast<uint64_t>(r));
    }
    ref.resize(total);
    for (size_t i = 0; i < total; ++i) ref[i] = float_to_bf16_rn((in[0][i] + in[1][i]) + (in[2][i] + in[3][i]));

    random_slow_queue(c);
    c.wire.take_log();
    c.open([&](int, GpuDirectRingSlot& s) {
        poison(s, 0u, gathered + kGuard);
        poison(s, r1_base, total);
    });
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        s.op          = four ? GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16 : GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
        s.elem_count  = total;
        s.dtype_bytes = 4u;
        s.flags       = kRingFlagDefault;
        s.reserved0   = four ? static_cast<uint32_t>(M) : ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), w0_cols);
        c.ctrl(r)->gpu_seq_counter = seq;
        ring_host_store_release(&s.gpu_ready_seq, seq);
    }
    std::array<int, 16> order{};
    for (int i = 0; i < 16; ++i) order[static_cast<size_t>(i)] = i;
    std::shuffle(order.begin(), order.end(), g_rng);
    for (const int o : order) {
        const int r = o / 4, w = o % 4;
        if (w >= waves) continue;
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::memcpy(reinterpret_cast<float*>(s.tx_buf) + tx_off[w], in[r].data() + tx_off[w], 4u * part_elems[w] * sizeof(float));
        ring_host_store_release(&s.gpu_wave_ready_seq[w].seq, seq);
    }

    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::vector<Part> parts;
        for (int w = 0; w < waves; ++w) {
            const size_t n = part_elems[w] * 2u;
            const bool hop = tail && w == 1;
            if (!hop) {
                parts.push_back({&s.local_wave_aux_ready_seq[w], s.aux_buf + aux_off[w] * 2u,
                                 reinterpret_cast<const uint8_t*>(ref.data() + tx_off[w] + static_cast<size_t>(r) * part_elems[w]), n});
            }
            for (int k = 0; k < 3; ++k) {
                const size_t q = static_cast<size_t>(ring_peer_rank(r, k));
                if (hop) {
                    const size_t f32 = 4u * part_elems[w] * sizeof(float);
                    add_parts(parts, s.peer_wave_rx_flag[k][w], s.rx_buf[k] + r1_base + r1_off[w] * 4u,
                              reinterpret_cast<const uint8_t*>(in[q].data() + tx_off[w]), f32, c.dual(f32));
                } else {
                    add_parts(parts, s.peer_wave_rx_flag[k][w], s.rx_buf[k] + aux_off[w] * 2u,
                              reinterpret_cast<const uint8_t*>(ref.data() + tx_off[w] + q * part_elems[w]), n, c.dual(n));
                }
            }
        }
        consume(c, r, seq, parts, what);
    }
    for (int r = 0; r < 4; ++r) {
        for (const uint8_t* rx : c.slot(r, seq).rx_buf) CHECK(all_poison(rx + gathered, kGuard), "%s: %s wrote behind the payload", c.setup.name, what);
    }

    // Round 1 (and the one-hop tail). Round 2 is told from it by where it lands.
    auto log = c.wire.take_log();
    const auto in_rx_off = [&](const Post& p) {
        const size_t slot0 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[0] - c.wire.slab[p.dst]);
        const size_t slot1 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[1] - c.wire.slab[p.dst]);
        return (p.to - slot0) % (slot1 - slot0);
    };
    const auto rx_place = [&](const Post& p, int w) {
        const size_t in_rx = in_rx_off(p);
        return in_rx >= aux_off[w] * 2u && in_rx < (aux_off[w] + part_elems[w]) * 2u;
    };
    const auto is_tail_rx = [&](const Post& p) {
        if (!tail) return false;
        const size_t in_rx = in_rx_off(p);
        const size_t tail_begin = r1_base + r1_off[1] * 4u;
        const size_t tail_bytes = 4u * part_elems[1] * sizeof(float);
        return in_rx >= tail_begin && in_rx < tail_begin + tail_bytes;
    };
    size_t round2 = 0u;
    for (int w = 0; w < (tail ? 1 : waves); ++w) {
        const Traffic t = traffic(log, [&](const Post& p) { return rx_place(p, w); });
        check_gather_traffic(c, t, part_elems[w] * 2u, what);
        round2 += t.posts;
    }
    size_t tail_posts = 0u;
    if (tail) {
        const size_t tail_bytes = 4u * part_elems[1] * sizeof(float);
        const Traffic tt = traffic(log, is_tail_rx);
        check_gather_traffic_for(c, tt, tail_bytes, c.native_decode_ar(tail_bytes), what);
        tail_posts = tt.posts;
    }
    const Traffic r1 = traffic(log, [&](const Post& p) {
        for (int w = 0; w < (tail ? 1 : waves); ++w) if (rx_place(p, w)) return false;
        if (is_tail_rx(p)) return false;
        return true;
    });
    size_t want_r1 = 0u;
    size_t want_r1_phys = 0u;
    for (int w = 0; w < (tail ? 1 : waves); ++w) {
        const size_t n = part_elems[w] * 4u;
        want_r1 += 4u * 3u * (c.dual(n) ? 2u : 1u);
        want_r1_phys += 4u * (c.paired_rs() ? 3u : 4u) * n;
    }
    CHECK(r1.posts == want_r1 && r1.posts + round2 + tail_posts == log.size(), "%s: %s: %zu round 1 posts", c.setup.name, what, r1.posts);
    CHECK(r1.physical == want_r1_phys, "%s: %s: round 1 physical bytes %zu != %zu", c.setup.name, what, r1.physical, want_r1_phys);
    if (c.paired_rs()) {
        CHECK(r1.opposite == 0u, "%s: %s: paired-RS wrote %zu posts to opposite rank", c.setup.name, what, r1.opposite);
    }
    return log;
}

// ALLREDUCE_F32_1HOP / ALLREDUCE_BF16_1HOP. Returns the posts of the op.
std::vector<Post> run_1hop_ar(Cluster& c, GpuDirectRingOp op, size_t elems, const char* what) {
    const size_t dtype = op == GpuDirectRingOp::ALLREDUCE_F32_1HOP ? sizeof(float) : sizeof(uint16_t);
    const size_t n = elems * dtype;
    static Payloads src;
    random_slow_queue(c);
    const uint64_t seq = c.next_seq();
    c.wire.take_log();
    c.open([&](int r, GpuDirectRingSlot& s) {
        src[r].resize(n);
        fill_random(src[r].data(), n, seq * 4u + static_cast<uint64_t>(r));
        poison(s, 0u, n + kGuard);
    });
    const int first = static_cast<int>(g_rng() % 4u);
    for (int i = 0; i < 4; ++i) {
        const int r = (first + i) & 3;
        if (op == GpuDirectRingOp::ALLREDUCE_F32_1HOP) {
            CHECK(ring_host_try_stage_and_submit_f32(c.ctrl(r), reinterpret_cast<const float*>(src[r].data()),
                  op, elems, kRingFlagDefault, nullptr), "submit f32");
        } else {
            CHECK(ring_host_try_stage_and_submit_bf16(c.ctrl(r), reinterpret_cast<const uint16_t*>(src[r].data()),
                  op, elems, kRingFlagDefault, nullptr), "submit bf16");
        }
    }
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::vector<Part> parts;
        for (int k = 0; k < 3; ++k) {
            add_parts(parts, s.peer_rx_flag[k], s.rx_buf[k], src[ring_peer_rank(r, k)].data(), n, c.dual(n));
        }
        consume(c, r, seq, parts, what);
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "%s: wait", what);
    }
    for (int r = 0; r < 4; ++r) {
        for (const uint8_t* rx : c.slot(r, seq).rx_buf) {
            CHECK(all_poison(rx + n, kGuard), "%s: %s wrote behind the payload", c.setup.name, what);
        }
    }
    auto log = c.wire.take_log();
    check_gather_traffic_for(c, traffic(log), n, c.native_decode_ar(n), what);
    return log;
}

// WORMHOLE_LOW_M_1HOP_AR (4 waves x 1280 FP32 cols). Returns the posts of the op.
std::vector<Post> run_wormhole_low_m(Cluster& c, int M, const char* what) {
    const size_t wave_elems = static_cast<size_t>(M) * kRingWormholeWaveCols;
    const size_t wave_bytes = wave_elems * sizeof(float);
    const size_t total_bytes = wave_bytes * kRingWormholeNumWaves;
    static Payloads src;
    random_slow_queue(c);
    const uint64_t seq = c.next_seq();
    c.wire.take_log();
    c.open([&](int r, GpuDirectRingSlot& s) {
        src[r].resize(total_bytes);
        fill_random(src[r].data(), total_bytes, seq * 4u + static_cast<uint64_t>(r));
        poison(s, 0u, total_bytes + kGuard);
    });
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_wormhole_begin_op(c.ctrl(r), GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR,
              static_cast<uint32_t>(M), kRingFlagDefault, nullptr), "begin low-m");
    }
    std::array<int, 16> order{};
    for (int i = 0; i < 16; ++i) order[static_cast<size_t>(i)] = i;
    std::shuffle(order.begin(), order.end(), g_rng);
    for (const int o : order) {
        const int r = o / 4, w = o % 4;
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::memcpy(s.tx_buf + static_cast<size_t>(w) * wave_bytes,
                    src[r].data() + static_cast<size_t>(w) * wave_bytes, wave_bytes);
        ring_host_wormhole_signal_wave(c.ctrl(r), seq, w);
    }
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        std::vector<Part> parts;
        for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
            const size_t off = static_cast<size_t>(w) * wave_bytes;
            for (int k = 0; k < 3; ++k) {
                add_parts(parts, s.peer_wave_rx_flag[k][w], s.rx_buf[k] + off,
                          src[ring_peer_rank(r, k)].data() + off, wave_bytes, c.dual(wave_bytes));
            }
        }
        consume(c, r, seq, parts, what);
        CHECK(ring_host_wormhole_wait_waves(c.ctrl(r), seq), "%s: wait waves", what);
    }
    for (int r = 0; r < 4; ++r) {
        for (const uint8_t* rx : c.slot(r, seq).rx_buf) {
            CHECK(all_poison(rx + total_bytes, kGuard), "%s: %s wrote behind the payload", c.setup.name, what);
        }
    }
    auto log = c.wire.take_log();
    const auto in_rx_off = [&](const Post& p) {
        const size_t slot0 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[0] - c.wire.slab[p.dst]);
        const size_t slot1 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[1] - c.wire.slab[p.dst]);
        return (p.to - slot0) % (slot1 - slot0);
    };
    size_t accounted = 0u;
    for (int w = 0; w < static_cast<int>(kRingWormholeNumWaves); ++w) {
        const size_t lo = static_cast<size_t>(w) * wave_bytes;
        const size_t hi = lo + wave_bytes;
        const Traffic t = traffic(log, [&](const Post& p) {
            const size_t off = in_rx_off(p);
            return off >= lo && off < hi;
        });
        check_gather_traffic_for(c, t, wave_bytes, c.native_decode_ar(wave_bytes), what);
        accounted += t.posts;
    }
    CHECK(accounted == log.size(), "%s: %s: %zu of %zu posts accounted", c.setup.name, what, accounted, log.size());
    return log;
}

// The other ops of the ring, so that every slot field gets reused by everything.
std::vector<Post> run_rsag(Cluster& c, size_t elems, bool check_traffic = false,
                           const std::array<std::vector<float>, 4>* custom_in = nullptr) {
    static std::array<std::vector<float>, 4> in_buf;
    const uint64_t seq = c.next_seq();
    const RingQuarterPartition q = ring_make_quarter_partition(elems);
    const size_t max_r2 = q.q_len[3] * sizeof(uint16_t);
    random_slow_queue(c);
    c.wire.take_log();
    c.open([&](int r, GpuDirectRingSlot& s) {
        if (!custom_in) fill_floats(in_buf[r], elems, seq * 4u + static_cast<uint64_t>(r));
        poison(s, 0u, std::max(max_r2 + kGuard, elems));
    });
    const auto& in = custom_in ? *custom_in : in_buf;
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_try_stage_and_submit_f32(c.ctrl(r), in[r].data(), GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, elems, kRingFlagDefault, nullptr), "submit");
    }
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "%s: RSAG wait", c.setup.name);
        const GpuDirectRingSlot& s = c.slot(r, seq);
        for (int o = 0; o < 4; ++o) {
            const auto* got = reinterpret_cast<const uint16_t*>(o == r ? s.aux_buf : s.rx_buf[ring_peer_index(r, o)]);
            for (size_t i = 0; i < q.q_len[o]; ++i) {
                const size_t j = q.q_off[o] + i;
                CHECK(got[i] == float_to_bf16_rn((in[0][j] + in[1][j]) + (in[2][j] + in[3][j])), "%s: RSAG differs at %zu", c.setup.name, j);
            }
            if (o != r) {
                CHECK(all_poison(s.rx_buf[ring_peer_index(r, o)] + q.q_len[o] * sizeof(uint16_t), kGuard),
                      "%s: RSAG wrote behind the payload", c.setup.name);
            }
        }
    }
    auto log = c.wire.take_log();
    const bool eq_quarters = q.q_len[0] > 0u && q.q_len[0] == q.q_len[1] && q.q_len[0] == q.q_len[2] && q.q_len[0] == q.q_len[3];
    if (check_traffic) {
        const size_t r1_off = (kRxCap / 2u) & ~static_cast<size_t>(15u);
        const auto is_r2 = [&](const Post& p) {
            const size_t slot0 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[0] - c.wire.slab[p.dst]);
            const size_t slot1 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[1] - c.wire.slab[p.dst]);
            return ((p.to - slot0) % (slot1 - slot0)) < r1_off;
        };
        const bool uniform = q.q_len[0] == q.q_len[1] && q.q_len[1] == q.q_len[2] && q.q_len[2] == q.q_len[3];
        const size_t r2_bytes = q.q_len[0] * sizeof(uint16_t);
        const bool r2_native = uniform && r2_bytes <= r1_off && c.native_decode_ar(r2_bytes);
        const Traffic r2 = traffic(log, is_r2);
        const Traffic r1 = traffic(log, [&](const Post& p) { return !is_r2(p); });
        if (uniform) {
            check_gather_traffic_for(c, r2, r2_bytes, r2_native, "RSAG R2");
        } else {
            CHECK(!r2_native && r2.tokens == 0u, "%s: non-uniform RSAG must stay legacy", c.setup.name);
            size_t want_r2 = 0u;
            for (int r = 0; r < 4; ++r) {
                const size_t b = q.q_len[r] * sizeof(uint16_t);
                if (b > 0u) want_r2 += 3u * (c.dual(b) ? 2u : 1u);
            }
            CHECK(r2.posts == want_r2, "%s: non-uniform RSAG R2 posts %zu != %zu", c.setup.name, r2.posts, want_r2);
        }
        size_t want_r1 = 0u;
        for (int r = 0; r < 4; ++r) {
            for (int peer = 0; peer < 4; ++peer) {
                if (peer == r) continue;
                const size_t b = q.q_len[peer] * sizeof(float);
                if (b > 0u) want_r1 += c.dual(b) ? 2u : 1u;
            }
        }
        CHECK(r1.posts == want_r1 && r1.posts + r2.posts == log.size(), "%s: RSAG R1 posts %zu != %zu", c.setup.name, r1.posts, want_r1);
    }
    if (c.paired_rs() && eq_quarters) {
        const size_t r1_base = (kRxCap / 2u) & ~size_t{127};
        const Traffic r1 = traffic(log, [&](const Post& p) {
            const size_t slot0 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[0] - c.wire.slab[p.dst]);
            const size_t slot1 = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[1] - c.wire.slab[p.dst]);
            const size_t in_rx = (p.to - slot0) % (slot1 - slot0);
            return in_rx >= r1_base;
        });
        CHECK(r1.opposite == 0u, "%s: RSAG paired-RS wrote %zu posts to opposite rank", c.setup.name, r1.opposite);
        CHECK(r1.physical == 4u * 3u * q.q_len[0] * 4u, "%s: RSAG paired-RS physical bytes %zu", c.setup.name, r1.physical);
    }
    return log;
}

std::vector<Post> run_byte_ag(Cluster& c, size_t n, uint32_t extra_flags, Payloads* out = nullptr) {
    static Payloads src;
    const uint64_t seq = c.next_seq();
    const bool sparse = (extra_flags & kRingFlagSwaBoundary) != 0u && c.setup.ring4;
    random_slow_queue(c);
    c.wire.take_log();
    c.open([&](int r, GpuDirectRingSlot& s) {
        if (!out) {
            src[r].resize(n);
            fill_random(src[r].data(), n, seq * 4u + static_cast<uint64_t>(r));
        }
        poison(s, 0u, n + kGuard);
    });
    Payloads& data = out ? *out : src;
    const int first = static_cast<int>(g_rng() % 4u);
    for (int i = 0; i < 4; ++i) {
        const int r = (first + i) & 3;
        CHECK(ring_host_try_stage_and_submit_bytes(c.ctrl(r), data[r].data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP, n,
                                                   kRingFlagDefault | extra_flags, nullptr), "submit");
    }
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "%s: byte AG wait", c.setup.name); // all three peers, as the GPU does
        const GpuDirectRingSlot& s = c.slot(r, seq);
        for (int k = 0; k < 3; ++k) {
            const int o = ring_peer_rank(r, k);
            if (sparse && !r4::swa_boundary_needed(r, o)) {
                CHECK(all_poison(s.rx_buf[k], n), "rank %d got part %d, which it does not need", r, o);
            } else {
                CHECK(std::memcmp(s.rx_buf[k], data[o].data(), n) == 0, "%s: rank %d, part %d differs", c.setup.name, r, o);
            }
            CHECK(all_poison(s.rx_buf[k] + n, kGuard), "%s: byte AG wrote behind the payload", c.setup.name);
        }
    }
    return c.wire.take_log();
}

void run_reduce_scatter(Cluster& c, size_t part_elems) { // paced above 512 KiB per part
    static Payloads src;
    const size_t n = part_elems * sizeof(float);
    const uint64_t seq = c.next_seq();
    random_slow_queue(c);
    c.open([&](int r, GpuDirectRingSlot& s) {
        src[r].resize(3u * n);
        fill_random(src[r].data(), 3u * n, seq * 4u + static_cast<uint64_t>(r));
        std::memcpy(s.tx_buf, src[r].data(), 3u * n);
        poison(s, 0u, n + kGuard);
    });
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::PREFILL_RS_F32_TO_BF16, part_elems, 4u,
                                        kRingFlagDefault | kRingFlagOutputBf16, nullptr), "submit");
    }
    for (int r = 0; r < 4; ++r) {
        CHECK(ring_host_wait_slot(c.ctrl(r), seq), "%s: RS wait", c.setup.name);
        for (int k = 0; k < 3; ++k) {
            const int o = ring_peer_rank(r, k);
            CHECK(std::memcmp(c.slot(r, seq).rx_buf[k], src[o].data() + static_cast<size_t>(ring_peer_index(o, r)) * n, n) == 0,
                  "%s: RS differs", c.setup.name);
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// 1, 2: every size on every setup
// ---------------------------------------------------------------------------------------------------
void test_gathers(const Setup& s) {
    Cluster c(s);
    size_t native = 0u, ops = 0u;
    const auto count = [&](size_t bytes) { native += c.native(bytes) ? 1u : 0u; ++ops; };
    for (const int M : kRows) {
        const size_t m = static_cast<size_t>(M);
        run_bf16_ag(c, 448u * m, "QKV");
        run_bf16_ag(c, 6400u * m, "Engram WKV");
        count(896u * m);
        count(12800u * m);
        run_wormhole(c, M, 0u, "Wormhole 4x1280");
        run_wormhole(c, M, 2560u, "Wormhole 2560+2560");
        run_wormhole(c, M, 4096u, "Wormhole 4096+1024");
        run_wormhole(c, M, 3840u, "Wormhole 3840+1280");
        for (const size_t cols : {320u, 640u, 1024u, 256u, 960u}) count(cols * 2u * m);
    }
    // Sizes that do not divide evenly, around the 64-byte floor and the threshold.
    for (const size_t elems : {1u, 31u, 32u, 33u, 35u, 2047u, 2049u, 8191u, 8192u, 8193u, 16383u, 16384u, 16385u}) {
        run_bf16_ag(c, elems, "odd size");
    }
    for (int r = 0; r < 4; ++r) CHECK(c.proxy[r].stats().fault_count == 0u, "fault");
    std::printf("[PASS] %-34s M=1..192: QKV, WKV and 4 Wormhole layouts, %zu of %zu gathers native, 0 bytes differ\n", s.name, native, ops);
}

// Off, a switched cluster and payloads below the threshold post exactly what the old code posts. The old
// code is the off path, whose posts test_ring_wire_trace_host compares with recorded ones.
void test_off_is_unchanged() {
    const auto trace = [](const Setup& s) {
        Cluster c(s);
        g_rng.seed(5u);
        std::vector<Post> all;
        for (const int M : {1, 8, 33, 192}) {
            for (auto log : {run_bf16_ag(c, 448u * static_cast<size_t>(M), "QKV"), run_wormhole(c, M, 2560u, "2560+2560"), run_wormhole(c, M, 0u, "4x1280")}) {
                // Ranks and waves run side by side: compare the posts, not who came first.
                std::sort(log.begin(), log.end(), [](const Post& a, const Post& b) {
                    return std::tie(a.src, a.to, a.dst, a.rail) < std::tie(b.src, b.to, b.dst, b.rail);
                });
                all.insert(all.end(), log.begin(), log.end());
            }
        }
        return all;
    };
    const auto off = trace({"ring4, off", 0u});
    CHECK(trace({"ring4, high threshold", size_t{1} << 20}) == off, "below the threshold");
    CHECK(trace({"switched, off", 0u, 4096u, true, false}) == off, "the same writes with and without a switch");
    CHECK(trace({"switched, on", 1u, 4096u, true, false}) == off, "a switched cluster ignores the option");
    CHECK(trace({"switched, paired RS on", 0u, 4096u, true, false, true, 0u, true}) == off, "a switched cluster ignores paired RS");
    CHECK(!(trace({"ring4, on", 1u}) == off), "the option does something");
    CHECK(!(trace({"ring4, paired RS on", 0u, 4096u, true, true, true, 0u, 0u, true}) == off), "paired RS changes round 1 posts");
    std::printf("[PASS] off, below the threshold and behind a switch: %zu identical posts\n", off.size());
}

void test_decode_ar(const Setup& s) {
    Cluster c(s);
    size_t native = 0u, ops = 0u;
    const auto count = [&](size_t bytes) { native += c.native_decode_ar(bytes) ? 1u : 0u; ++ops; };
    for (const int M : {1, 2, 4, 5, 6, 7, 8, 9, 12, 16}) {
        const size_t elems = static_cast<size_t>(M) * 5120u;
        run_1hop_ar(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, "F32 1-hop AR");
        count(elems * sizeof(float));
    }
    for (const size_t elems : {16u, 17u, 31u, 32u, 33u, 1024u, 2049u, 4096u, 4097u}) {
        run_1hop_ar(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, elems, "F32 1-hop odd");
    }
    for (const size_t elems : {31u, 32u, 33u, 2049u, 5120u, 20480u, 40960u}) {
        run_1hop_ar(c, GpuDirectRingOp::ALLREDUCE_BF16_1HOP, elems, "BF16 1-hop AR");
    }
    for (const int M : {4, 6, 8, 9, 12, 16, 24, 32}) {
        const size_t elems = static_cast<size_t>(M) * 5120u;
        run_rsag(c, elems, /*check_traffic=*/true);
        count(static_cast<size_t>(M) * 1280u * sizeof(uint16_t));
    }
    // Non-uniform quarters must fall back cleanly to legacy Round 2.
    for (const size_t elems : {17u, 100u, 1025u, 4100u}) {
        run_rsag(c, elems, /*check_traffic=*/true);
    }
    for (const int M : {1, 2, 4, 6, 8}) {
        run_wormhole_low_m(c, M, "Wormhole low-M 1-hop");
        count(static_cast<size_t>(M) * kRingWormholeWaveCols * sizeof(float));
    }
    for (const int M : {4, 6, 8}) {
        run_wormhole(c, M, 3840u, "Wormhole 3840+1280 tail");
        count(static_cast<size_t>(M) * 1280u * sizeof(float));
    }
    for (int r = 0; r < 4; ++r) CHECK(c.proxy[r].stats().fault_count == 0u, "fault");
    std::printf("[PASS] %-34s decode AR (F32/BF16 1-hop, RSAG R2, WH low-M & tail): %zu of %zu native, 0 bytes differ\n",
                s.name, native, ops);
}

void test_decode_ar_off_is_unchanged() {
    const auto trace = [](const Setup& s) {
        Cluster c(s);
        g_rng.seed(9u);
        std::vector<Post> all;
        for (auto log : {run_1hop_ar(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 8u * 5120u, "F32 1-hop"),
                         run_rsag(c, 8u * 5120u, true),
                         run_wormhole_low_m(c, 8, "WH low-M"),
                         run_wormhole(c, 8, 3840u, "WH 3840+1280")}) {
            std::sort(log.begin(), log.end(), [](const Post& a, const Post& b) {
                return std::tie(a.src, a.to, a.dst, a.rail) < std::tie(b.src, b.to, b.dst, b.rail);
            });
            all.insert(all.end(), log.begin(), log.end());
        }
        return all;
    };
    const auto off = trace({"ring4, decode_ar off", 0u, 4096u, true, true, true, 0u, 0u});
    CHECK(trace({"ring4, decode_ar high threshold", 0u, 4096u, true, true, true, 0u, size_t{1} << 20}) == off, "below threshold");
    CHECK(trace({"switched, decode_ar off", 0u, 4096u, true, false, true, 0u, 0u}) == off, "switched off");
    CHECK(trace({"switched, decode_ar on", 0u, 4096u, true, false, true, 0u, 1u}) == off, "switched ignores decode_ar");
    CHECK(!(trace({"ring4, decode_ar on", 0u, 4096u, true, true, true, 0u, 1u}) == off), "decode_ar changes wire");
    std::printf("[PASS] decode AR off, below threshold and behind a switch: %zu identical posts\n", off.size());
}

// Relay-free 2-step Paired-RS for Wormhole (4-wave, 2-wave) and 1-wave RS_F32_AG_BF16_2ROUND:
// exact canonical ((r0+r1)+(r2+r3)) -> RNE BF16, 0 opposite-rank posts in Round 1 (and 0 total
// when combined with native R2 AG), 3S/rank cable bytes, IEEE-754 edge floats, and fail-closed faults.
void test_wormhole_paired_rs() {
    // 1. Full Wormhole & RSAG traffic + 0-ULP checks across dual-rail, single-rail, and wrap.
    const Setup setups[] = {
        {"paired RS + native AG 64B", 1u, 4096u, true, true, true, 0u, 0u, true},
        {"paired RS + native AG 16K, wrap", 16384u, 4096u, true, true, true, UINT64_MAX - 40u, 0u, true},
        {"paired RS + native AG+AR 16K", 16384u, 4096u, true, true, true, 0u, 16384u, true},
        {"paired RS + legacy AG, 1-rail", 0u, 4096u, false, true, true, 0u, 0u, true},
    };
    for (const Setup& s : setups) {
        Cluster c(s);
        for (const int M : {1, 4, 8, 9, 16, 28, 32, 36, 48, 64}) {
            const auto log4 = run_wormhole(c, M, 0u, "Paired-RS 4x1280");
            const auto log2 = run_wormhole(c, M, 2560u, "Paired-RS 2560+2560");
            const auto loga = run_wormhole(c, M, 4096u, "Paired-RS 4096+1024");
            (void)run_wormhole(c, M, 3840u, "Paired-RS 3840+1280");
            if (s.ag_min == 1u) {
                CHECK(traffic(log4).opposite == 0u, "%s: 4-wave M=%d had opposite posts", s.name, M);
                CHECK(traffic(log2).opposite == 0u, "%s: 2-wave 2560 M=%d had opposite posts", s.name, M);
                CHECK(traffic(loga).opposite == 0u, "%s: 2-wave 4096 M=%d had opposite posts", s.name, M);
            }
        }
        // Equal-quarter RSAG (uses Paired-RS) and odd non-multiple-of-4 RSAG (cleanly falls back).
        for (const size_t elems : {4u, 8u, 12u, 16u, 20u, 28u, 32u, 64u, 128u, 5120u, 5120u * 16u, 5120u * 36u,
                                   1u, 3u, 5u, 7u, 13u, 127u}) {
            run_rsag(c, elems);
        }
        // IEEE-754 edge floats: signed zeros, subnormals, RNE ties, overflow/Inf, NaN, and strict
        // ((r0+r1)+(r2+r3)) non-associative cancellation (differs if summed in any other order!).
        {
            constexpr size_t kQ = 32u; // 4 quarters * 32 = 128 elems (exercises NEON 4-wide + tail)
            constexpr size_t kN = 4u * kQ;
            auto fbits = [](uint32_t u) { float f; std::memcpy(&f, &u, 4u); return f; };
            std::array<std::vector<float>, 4> edge;
            for (int r = 0; r < 4; ++r) edge[r].assign(kN, 0.0f);
            const float pat[][4] = {
                {-0.0f, -0.0f, -0.0f, -0.0f},                           // -0.0 preserved
                {-0.0f, -0.0f, +0.0f, -0.0f},                           // +0.0
                {1.0e8f, -1.0e8f, 1.0f, 0.5f},                          // ((1e8-1e8)+(1+0.5))=1.5 (other orders lose 0.5!)
                {1.0e8f, 1.0f, -1.0e8f, 0.5f},                          // ((1e8+1)+(-1e8+0.5))=0 (canonical order matters!)
                {fbits(0x00000001u), fbits(0x00000002u), fbits(0x00000003u), fbits(0x00000004u)}, // subnormals
                {fbits(0x3f808000u), 0.0f, 0.0f, 0.0f},                 // BF16 RNE tie to even (1.00390625 -> 0x3f80)
                {fbits(0x3f818000u), 0.0f, 0.0f, 0.0f},                 // BF16 RNE tie to even (1.01171875 -> 0x3f82)
                {3.0e38f, 3.0e38f, -3.0e38f, -3.0e38f},                 // (+Inf) + (-Inf) = NaN
                {fbits(0x7f800000u), 1.0f, 2.0f, 3.0f},                 // +Inf
                {fbits(0xff800000u), -1.0f, -2.0f, -3.0f},              // -Inf
                {fbits(0x7fc01234u), 1.0f, 2.0f, 3.0f},                 // quiet NaN
            };
            for (size_t i = 0; i < kN; ++i) {
                const auto& row = pat[i % std::size(pat)];
                for (int r = 0; r < 4; ++r) edge[r][i] = row[r];
            }
            run_rsag(c, kN, /*check_traffic=*/false, &edge);
        }
        for (int r = 0; r < 4; ++r) CHECK(c.proxy[r].stats().fault_count == 0u, "%s: fault", s.name);
        std::printf("[PASS] %-34s Paired-RS 4-wave/2-wave/1-wave + edge floats, 0-ULP, 0 opp R1 posts\n", s.name);
    }

    // 2. Fail-closed fault handling when a Step-1 (pair) or Step-2 (cross) paired-RS post fails.
    for (const bool step2 : {false, true}) {
        Cluster c({"paired RS fail", 1u, 4096u, true, true, true, 0u, 0u, true});
        const int M = 16;
        const uint64_t seq = c.next_seq();
        // Rank 0 -> 1 is Step 1 (pair); rank 0 -> 3 is Step 2 (cross).
        const int bad_dst = step2 ? 3 : 1;
        c.wire.fail = [&](const Post& p) { return p.src == 0 && p.dst == bad_dst; };
        c.open([&](int r, GpuDirectRingSlot& s) { std::memset(s.tx_buf, 0x11 * (r + 1), kTxCap); poison(s, 0u, kRxCap / 4u); });
        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlot& s = c.slot(r, seq);
            s.op = GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
            s.elem_count = static_cast<uint64_t>(M) * kRingWormholeHiddenSize;
            s.dtype_bytes = 4u;
            s.flags = kRingFlagDefault;
            s.reserved0 = ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), 2560u);
            for (int w = 0; w < 2; ++w) ring_host_store_release(&s.gpu_wave_ready_seq[w].seq, seq);
            c.ctrl(r)->gpu_seq_counter = seq;
            ring_host_store_release(&s.gpu_ready_seq, seq);
        }
        for (int i = 0; i < 5000 && ring_host_load_acquire_u32(&c.ctrl(0)->fault) == 0u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(ring_host_load_acquire_u32(&c.ctrl(0)->fault) != 0u, "failed paired-RS step %d must fault rank 0", step2 ? 2 : 1);
        for (auto& p : c.proxy) p.stop();
        CHECK(ring_host_load_acquire_u32(&c.ctrl(bad_dst)->fault) != 0u, "stopping after failed paired-RS must fault peer");
    }
    std::printf("[PASS] paired-RS Step-1 and Step-2 post failures raise fault fail-closed\n");
}

// ---------------------------------------------------------------------------------------------------
// 3: sparse SWA boundary exchange
// ---------------------------------------------------------------------------------------------------
// The scatter kernel, element by element (rt_swa_boundary_scatter_mxfp8_kernel, one step per thread).
void scatter(const uint8_t* all, uint8_t* kv, int rank, int M, int stride) {
    constexpr size_t kBnd = static_cast<size_t>(ds41::kSwaWindow) * swa::kKvRowU4;
    const bool prev = rank > 0, tail = rank < 3;
    for (size_t tid = 0; tid < (static_cast<size_t>(prev) + static_cast<size_t>(tail)) * kBnd; ++tid) {
        size_t from, to;
        if (prev && tid < kBnd) {
            from = static_cast<size_t>(rank - 1) * kBnd + tid;
            to   = (static_cast<size_t>(rank) * static_cast<size_t>(stride) - ds41::kSwaWindow) * swa::kKvRowU4 + tid;
        } else {
            const size_t local = prev ? tid - kBnd : tid;
            from = 3u * kBnd + local;
            to   = static_cast<size_t>(M - ds41::kSwaWindow) * swa::kKvRowU4 + local;
        }
        std::memcpy(kv + to * 16u, all + from * 16u, 16u);
    }
}

std::string slurp(const char* path) {
    std::ifstream f(path);
    CHECK(f.good(), "run from the repository root: %s", path);
    std::string s{std::istreambuf_iterator<char>(f), {}};
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char ch) { return std::isspace(ch) != 0; }), s.end());
    return s;
}
size_t count_of(const std::string& s, const std::string& what) {
    size_t n = 0u;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + what.size())) ++n;
    return n;
}

// `scatter` above is only a proof if the kernel reads the same parts and nothing else reads the buffer.
void test_swa_readers() {
    const std::string h = slurp("include/ds41_prefill_cqsp64_enc.cuh");
    const size_t begin = h.find("voidrt_swa_boundary_scatter_mxfp8_kernel(");
    const size_t end   = h.find("inlinecudaError_tlaunch_swa_boundary_scatter_mxfp8(", begin);
    CHECK(begin != std::string::npos && end != std::string::npos, "scatter kernel not found");
    const std::string k = h.substr(begin, end - begin);
    CHECK(count_of(k, "boundary_all") == 2u && count_of(k, "src_base") == 3u && count_of(k, "__ldg(src_base+src_off)") == 2u &&
          count_of(k, "src_off=static_cast<size_t>(rank-1)*kBndU4+tid;") == 1u &&
          count_of(k, "src_off=static_cast<size_t>(W-1)*kBndU4+local_u4;") == 1u, "the scatter kernel reads other parts now");
    size_t sites = 0u;
    for (const char* path : {"src/runtime/28_prefill_pingpong.cuh", "src/runtime/28b_prefill_paired_32k.cuh"}) {
        const std::string s = slurp(path);
        const std::string call = "run_sp_swa_boundary_exchange(tx_tail,rx_bnd,";
        // tx_tail and rx_bnd: declared, filled, scattered. No fourth use.
        CHECK(count_of(s, call) == 2u && count_of(s, "rx_bnd") == 6u, "%s: new reader of the boundary buffer", path);
        for (size_t at = s.find(call); at != std::string::npos; at = s.find(call, at + 1u)) {
            CHECK(s.substr(at, 260u).find("launch_swa_boundary_scatter_mxfp8(rx_bnd,") != std::string::npos, "%s", path);
            ++sites;
        }
    }
    CHECK(sites == 4u, "four call sites");
    std::printf("[PASS] SWA boundary buffer: one reader kernel, two parts, four call sites\n");
}

void check_swa_traffic(Cluster& c, const std::vector<Post>& log, size_t n, uint64_t seq) {
    const Traffic t = traffic(log);
    CHECK(t.opposite == 0u && t.tokens == 12u, "%zu opposite posts, %zu tokens", t.opposite, t.tokens);
    CHECK(t.physical == 6u * n && t.posts == 6u * (c.dual(n) ? 2u : 1u), "%zu bytes", t.physical);
    size_t part[4][4][4]{}; // [cable from][to][whose rows]
    for (const Post& p : log) {
        if (p.bytes == 0u) continue;
        for (int k = 0; k < 3; ++k) {
            const size_t rx = static_cast<size_t>(c.slot(p.dst, seq).rx_buf[k] - c.wire.slab[p.dst]);
            if (p.to >= rx && p.to < rx + n) part[p.src][p.dst][ring_peer_rank(p.dst, k)] += p.bytes;
        }
    }
    for (int s = 0; s < 4; ++s) {
        for (int d = 0; d < 4; ++d) {
            for (int o = 0; o < 4; ++o) {
                const bool want = (s == 0 && d == 1 && o == 0) || (s == 1 && d == 2 && o == 1) || (s == 2 && d == 3 && o == 2) ||
                                  (s == 3 && d == 0 && o == 3) || (s == 3 && d == 2 && o == 3) || (s == 2 && d == 1 && o == 3);
                CHECK(part[s][d][o] == (want ? n : 0u), "%d->%d carries %zu bytes of rank %d", s, d, part[s][d][o], o);
            }
        }
    }
    // Nobody is written to before its token is out.
    for (size_t i = 0; i < log.size(); ++i) {
        if (log[i].bytes == 0u) continue;
        bool token = false;
        for (size_t j = 0; j < i; ++j) token |= log[j].bytes == 0u && log[j].src == log[i].dst && log[j].dst == log[i].src;
        CHECK(token, "%d wrote to %d before its token", log[i].src, log[i].dst);
    }
}

void test_sparse_swa(const Setup& s) {
    Cluster c(s);
    constexpr size_t kPart = swa::kBoundaryQuarterBytes, kRow = swa::kKvRowBytes;
    static_assert(6u * kPart == 405504u && 16u * kPart == 1081344u, "37.5% of the full exchange");

    // Microbatches as the prefill plans them: own rows present, all else poison.
    for (const int m : {516, 2048, 4095, 7040, 8192, 8193, 9344}) {
        const int stride = (m + 3) / 4;
        const auto plan = swa::plan_microbatch(true, true, true, 4, m, static_cast<size_t>(4 * stride) * 2352u);
        CHECK(plan.valid && plan.quarter_bytes == kPart, "plan of %d rows", m);
        const size_t rows = static_cast<size_t>(plan.m_pad);
        std::vector<uint8_t> truth(rows * kRow, kPoison);
        fill_random(truth.data(), static_cast<size_t>(m) * kRow, static_cast<uint64_t>(m));
        Payloads tail;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = truth.data() + static_cast<size_t>(plan.rank_tail0[r]) * kRow;
            tail[r].assign(p, p + kPart);
        }
        std::array<std::vector<uint8_t>, 4> kv[2];
        for (const int sparse : {0, 1}) {
            const uint64_t seq = c.next_seq();
            const auto log = run_byte_ag(c, kPart, sparse ? kRingFlagSwaBoundary : 0u, &tail);
            if (sparse) check_swa_traffic(c, log, kPart, seq);
            else CHECK(traffic(log).physical == 16u * kPart && traffic(log).tokens == 0u, "full exchange");
            for (int r = 0; r < 4; ++r) {
                // The unpack kernel copies all four parts, wanted or not.
                std::vector<uint8_t> all(4u * kPart, 0xEE);
                ring_host_unpack_allgather_bytes(c.slot(r, seq), r, all.data(), kPart, kPart);
                auto& view = kv[sparse][static_cast<size_t>(r)];
                view.assign(rows * kRow, kPoison);
                const size_t own = static_cast<size_t>(plan.rank_row0[r]) * kRow;
                std::memcpy(view.data() + own, truth.data() + own, static_cast<size_t>(plan.rank_valid[r]) * kRow);
                scatter(all.data(), view.data(), r, m, stride);
                for (int row = 0; row < plan.m_pad; ++row) {
                    const uint8_t* got = view.data() + static_cast<size_t>(row) * kRow;
                    if (swa::is_row_required_for_rank(r, row, m, stride)) {
                        CHECK(std::memcmp(got, truth.data() + static_cast<size_t>(row) * kRow, kRow) == 0, "m=%d rank %d row %d", m, r, row);
                    } else {
                        CHECK(all_poison(got, kRow), "m=%d rank %d row %d was written", m, r, row);
                    }
                }
            }
        }
        for (size_t r = 0; r < 4u; ++r) CHECK(kv[0][r] == kv[1][r], "m=%d: rank %zu sees other rows than with the full exchange", m, r);
    }
    // More in a row than there are slots, then ops that write to all peers without asking.
    for (int turn = 0; turn < 12; ++turn) {
        for (int i = 0; i < 1 + turn % 5; ++i) {
            const uint64_t seq = c.next_seq();
            const size_t n = i == 0 ? kPart : size_t{1} + g_rng() % 200000u; // any size works
            check_swa_traffic(c, run_byte_ag(c, n, kRingFlagSwaBoundary), n, seq);
        }
        run_bf16_ag(c, 448u * 8u, "QKV after SWA");
        if (turn % 3 == 0) run_byte_ag(c, 24576u, 0u);
    }
    std::printf("[PASS] %-34s sparse SWA: 6 transfers, %zu of %zu bytes, 12 tokens, other parts still poison\n", s.name, 6u * kPart, 16u * kPart);
}

// The flag means nothing without this ring: the full exchange runs, a superset of what is read.
void test_swa_flag_on_switch() {
    Cluster c({"switched", 0u, 4096u, true, false});
    const auto log = run_byte_ag(c, swa::kBoundaryQuarterBytes, kRingFlagSwaBoundary);
    CHECK(traffic(log).physical == 16u * swa::kBoundaryQuarterBytes && traffic(log).tokens == 0u, "full exchange");
    std::printf("[PASS] SWA flag behind a switch: full all-gather\n");
}

// ---------------------------------------------------------------------------------------------------
// 4: mixes and faults
// ---------------------------------------------------------------------------------------------------
void test_mix(const Setup& s, int ops, uint32_t seed) {
    Cluster c(s);
    g_rng.seed(seed);
    for (int i = 0; i < ops; ++i) {
        const int M = kRows[g_rng() % 8u];
        switch (g_rng() % 13u) {
            case 0: run_bf16_ag(c, 448u * static_cast<size_t>(M), "QKV"); break;
            case 1: run_bf16_ag(c, 6400u * static_cast<size_t>(M), "Engram WKV"); break;
            case 2: run_wormhole(c, M, 0u, "Wormhole 4x1280"); break;
            case 3: run_wormhole(c, M, 2560u, "Wormhole 2560+2560"); break;
            case 4: run_wormhole(c, M, 4096u, "Wormhole 4096+1024"); break;
            case 5: run_wormhole(c, M, 3840u, "Wormhole 3840+1280"); break;
            case 6: run_rsag(c, 5120u * static_cast<size_t>(M)); break;
            case 7: run_byte_ag(c, swa::kBoundaryQuarterBytes, kRingFlagSwaBoundary); break;
            case 8: run_byte_ag(c, 1u + g_rng() % 40000u, 0u); break;
            case 9: run_byte_ag(c, 524289u + g_rng() % 300000u, 0u); break; // paced, native three-step ring
            case 10: run_1hop_ar(c, GpuDirectRingOp::ALLREDUCE_F32_1HOP, 5120u * static_cast<size_t>(std::min(M, 16)), "F32 1-hop"); break;
            case 11: run_wormhole_low_m(c, std::min(M, 8), "WH low-M"); break;
            default: run_reduce_scatter(c, 131073u + g_rng() % 4096u); break;
        }
    }
    for (int r = 0; r < 4; ++r) {
        CHECK(c.proxy[r].wait_direct_sends_drained(), "sends of rank %d", r);
        const auto st = c.proxy[r].stats();
        CHECK(st.fault_count == 0u && st.ops_completed == static_cast<uint64_t>(ops) && st.direct_cqes_reaped == st.direct_sends_posted, "rank %d", r);
    }
    std::printf("[PASS] %-34s %d mixed ops, sequence %llu .. %llu\n", s.name, ops,
                static_cast<unsigned long long>(s.initial_seq + 1u), static_cast<unsigned long long>(c.next_seq() - 1u));
}

// One forward disappears, or cannot be posted. The rank that waits for it must not see its flag.
void test_lost_forward(bool refuse, bool wormhole, bool dual) {
    Cluster c({"lost forward", 1u, dual ? 4096u : (size_t{8} << 20)});
    const int M = 64;
    const size_t n = wormhole ? static_cast<size_t>(M) * 640u * 2u : static_cast<size_t>(M) * 896u; // per wave
    const uint64_t seq = c.next_seq();
    GpuDirectRingSlot& victim = c.slot(2, seq);
    const size_t place = static_cast<size_t>(victim.rx_buf[ring_peer_index(2, 0)] - c.wire.slab[2]);
    // Rank 1 passes the first half of rank 0's data to rank 2. Its last piece is lost.
    const auto is_last_piece = [&](const Post& p) { return p.src == 1 && p.dst == 2 && p.to >= place && p.to < place + n / 2u && p.to + p.bytes == place + n / 2u; };
    (refuse ? c.wire.fail : c.wire.lose) = is_last_piece;
    c.open([&](int r, GpuDirectRingSlot& s) { std::memset(s.tx_buf, 0x11 * (r + 1), kTxCap); poison(s, 0u, n); });
    for (int r = 0; r < 4; ++r) {
        GpuDirectRingSlot& s = c.slot(r, seq);
        if (wormhole) {
            s.op = GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
            s.elem_count = static_cast<uint64_t>(M) * kRingWormholeHiddenSize;
            s.dtype_bytes = 4u;
            s.flags = kRingFlagDefault;
            s.reserved0 = ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), 2560u);
            for (int w = 0; w < 2; ++w) ring_host_store_release(&s.gpu_wave_ready_seq[w].seq, seq);
            c.ctrl(r)->gpu_seq_counter = seq;
            ring_host_store_release(&s.gpu_ready_seq, seq);
        } else {
            CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::ALLGATHER_BF16_1HOP, n / 2u, 2u, kRingFlagDefault, nullptr), "submit");
        }
    }
    const RingPeerRxFlag* flags = wormhole ? victim.peer_wave_rx_flag[ring_peer_index(2, 0)][0] : victim.peer_rx_flag[ring_peer_index(2, 0)];
    if (refuse) {
        // The proxy that could not post reports it.
        for (int i = 0; i < 5000 && ring_host_load_acquire_u32(&c.ctrl(1)->fault) == 0u; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(ring_host_load_acquire_u32(&c.ctrl(1)->fault) != 0u, "a failed forward must raise a fault");
        CHECK(c.slot(1, seq).send_done_seq != seq, "and keep the slot");
    } else if (dual) {
        // The other half arrives as usual.
        for (int i = 0; i < 5000 && ring_host_load_acquire(&flags[1].seq) != seq; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(flags[1].seq == seq, "the second half does not depend on the first");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(ring_host_load_acquire(&flags[0].seq) != seq, "flag raised for data that never came");
    for (auto& p : c.proxy) p.stop();
    CHECK(ring_host_load_acquire(&flags[0].seq) != seq && ring_host_load_acquire_u32(&c.ctrl(2)->fault) != 0u, "stopping must not raise it either");
}

void test_lost_forward_decode_ar(bool refuse, bool rsag, bool dual) {
    Cluster c({"lost forward decode_ar", 0u, dual ? 4096u : (size_t{8} << 20), true, true, true, 0u, 1u});
    const size_t elems = 8u * 5120u;
    const size_t n = rsag ? (elems / 4u) * sizeof(uint16_t) : elems * sizeof(float);
    const uint64_t seq = c.next_seq();
    GpuDirectRingSlot& victim = c.slot(2, seq);
    const size_t place = static_cast<size_t>(victim.rx_buf[ring_peer_index(2, 0)] - c.wire.slab[2]);
    const auto is_last_piece = [&](const Post& p) {
        return p.src == 1 && p.dst == 2 && p.to >= place && p.to < place + n / 2u && p.to + p.bytes == place + n / 2u;
    };
    (refuse ? c.wire.fail : c.wire.lose) = is_last_piece;
    c.open([&](int r, GpuDirectRingSlot& s) { std::memset(s.tx_buf, 0x11 * (r + 1), kTxCap); poison(s, 0u, n); });
    for (int r = 0; r < 4; ++r) {
        const auto op = rsag ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
        CHECK(ring_host_try_submit_slot(c.ctrl(r), op, elems, sizeof(float), kRingFlagDefault, nullptr), "submit");
    }
    const RingPeerRxFlag* flags = victim.peer_rx_flag[ring_peer_index(2, 0)];
    if (refuse) {
        for (int i = 0; i < 5000 && ring_host_load_acquire_u32(&c.ctrl(1)->fault) == 0u; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(ring_host_load_acquire_u32(&c.ctrl(1)->fault) != 0u, "a failed decode_ar forward must raise a fault");
        CHECK(c.slot(1, seq).send_done_seq != seq, "and keep the slot");
    } else if (dual) {
        for (int i = 0; i < 5000 && ring_host_load_acquire(&flags[1].seq) != seq; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(flags[1].seq == seq, "the second half does not depend on the first");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(ring_host_load_acquire(&flags[0].seq) != seq, "flag raised for data that never came");
    for (auto& p : c.proxy) p.stop();
    CHECK(ring_host_load_acquire(&flags[0].seq) != seq && ring_host_load_acquire_u32(&c.ctrl(2)->fault) != 0u, "stopping must not raise it either");
}

// A rank that has not entered the op holds back all writes to it, and nobody leaves before it has come.
void test_swa_waits_for_everybody() {
    for (int late = 0; late < 4; ++late) {
        Cluster c({"late rank", 0u});
        const size_t n = swa::kBoundaryQuarterBytes;
        const uint64_t seq = c.next_seq();
        c.open([&](int r, GpuDirectRingSlot& s) { std::memset(s.tx_buf, r + 1, n); poison(s, 0u, n); });
        const auto submit = [&](int r) {
            CHECK(ring_host_try_submit_slot(c.ctrl(r), GpuDirectRingOp::ALLGATHER_BYTES_1HOP, n, 1u, kRingFlagDefault | kRingFlagSwaBoundary, nullptr), "submit");
        };
        for (int r = 0; r < 4; ++r) if (r != late) submit(r);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (const Post& p : c.wire.take_log()) CHECK(p.bytes == 0u || p.dst != late, "write to rank %d, which is not here", late);
        for (int r = 0; r < 4; ++r) {
            if (r == late) continue;
            bool done = true;
            for (int k = 0; k < 3; ++k) done &= ring_host_load_acquire(&c.slot(r, seq).peer_rx_flag[k][0].seq) == seq;
            CHECK(!done, "rank %d finished without rank %d", r, late);
        }
        submit(late);
        for (int r = 0; r < 4; ++r) CHECK(ring_host_wait_slot(c.ctrl(r), seq), "wait");
    }
    std::printf("[PASS] sparse SWA: no write to a rank before it is ready, nobody finishes before all four have entered\n");
}

void test_environment() {
    CHECK(r4::parse_bf16_ag_min_bytes(nullptr) == r4::kDefaultBf16AgMinBytes &&
          r4::parse_bf16_ag_min_bytes("") == r4::kDefaultBf16AgMinBytes, "default on ring4");
    CHECK(r4::parse_bf16_ag_min_bytes("0") == 0u, "explicit off");
    CHECK(r4::parse_bf16_ag_min_bytes("16384") == 16384u && r4::parse_bf16_ag_min_bytes("16777216") == (size_t{16} << 20), "on");
    CHECK(r4::parse_decode_ar_min_bytes(nullptr) == 0u && r4::parse_decode_ar_min_bytes("") == 0u &&
          r4::parse_decode_ar_min_bytes("0") == 0u, "decode_ar default off");
    CHECK(r4::parse_decode_ar_min_bytes("16384") == 16384u &&
          r4::parse_decode_ar_min_bytes("16777216") == (size_t{16} << 20), "decode_ar on");
    for (const char* bad : {"16k", "-1", "+5", " 16384", "16384 ", "0x4000", "16777217", "99999999999999999999999999", "on"}) {
        CHECK(r4::parse_bf16_ag_min_bytes(bad) == 0u, "malformed '%s' must be off", bad);
        CHECK(r4::parse_decode_ar_min_bytes(bad) == 0u, "malformed decode_ar '%s' must be off", bad);
    }
    CHECK(!r4::parse_wormhole_paired_rs(nullptr) && !r4::parse_wormhole_paired_rs("") && !r4::parse_wormhole_paired_rs("0"), "paired RS default off");
    CHECK(r4::parse_wormhole_paired_rs("1"), "paired RS opt-in");
    for (const char* bad : {"2", "01", "1 ", " 1", "true", "on", "-1"}) {
        CHECK(!r4::parse_wormhole_paired_rs(bad), "malformed '%s' must be off", bad);
    }
    for (int r = 0; r < 4; ++r) {
        const int pair  = r4::paired_rs_pair_peer(r);
        const int cross = r4::paired_rs_cross_peer(r);
        const int opp   = r4::paired_rs_opp_peer(r);
        CHECK(pair != r && cross != r && opp != r && pair != cross && pair != opp && cross != opp, "distinct peers");
        CHECK((r ^ pair) != 2 && (r ^ cross) != 2 && (r ^ opp) == 2, "pair and cross are 1-hop neighbors");
        CHECK(r4::paired_rs_pair_peer(pair) == r && r4::paired_rs_cross_peer(cross) == r, "symmetric edges");
        CHECK(r4::paired_rs_pair_cross_quarter(r) == r4::paired_rs_cross_peer(pair), "pair-cross quarter matches");
    }
    unsetenv("DS41_RING4_BF16_AG_MIN_BYTES");
    unsetenv("DS41_RING4_SPARSE_SWA");
    unsetenv("DS41_RING4_DECODE_AR_MIN_BYTES");
    unsetenv("DS41_RING4_WORMHOLE_PAIRED_RS");
    CHECK(r4::from_env(true).bf16_ag_min_bytes == r4::kDefaultBf16AgMinBytes && r4::from_env(true).sparse_swa &&
          r4::from_env(true).decode_ar_min_bytes == 0u && !r4::from_env(true).wormhole_paired_rs,
          "bf16_ag/swa default on, decode_ar/paired_rs default off on ring4");
    CHECK(!r4::from_env(false).any(), "all off when not ring4");
    setenv("DS41_RING4_BF16_AG_MIN_BYTES", "0", 1);
    setenv("DS41_RING4_SPARSE_SWA", "0", 1);
    setenv("DS41_RING4_DECODE_AR_MIN_BYTES", "0", 1);
    setenv("DS41_RING4_WORMHOLE_PAIRED_RS", "0", 1);
    CHECK(!r4::from_env(true).any(), "all can be explicitly disabled");
    setenv("DS41_RING4_BF16_AG_MIN_BYTES", "32768", 1);
    setenv("DS41_RING4_SPARSE_SWA", "1", 1);
    setenv("DS41_RING4_DECODE_AR_MIN_BYTES", "16384", 1);
    setenv("DS41_RING4_WORMHOLE_PAIRED_RS", "1", 1);
    CHECK(r4::from_env(true).bf16_ag_min_bytes == 32768u && r4::from_env(true).sparse_swa &&
          r4::from_env(true).decode_ar_min_bytes == 16384u && r4::from_env(true).wormhole_paired_rs, "all on");
    CHECK(!r4::from_env(false).any(), "only on a switchless four-rank ring");

    constexpr uint64_t d = 0x123456789ABCDEFull;
    CHECK(r4::fold_startup_agreement(d, {}) == d && r4::fold_startup_agreement(d, r4::from_env(false)) == d, "off keeps the digest");
    CHECK(r4::fold_startup_agreement(d, {16384u, true, 0u, false}) == r4::fold_startup_agreement(d, {16384u, true}), "defaults keep digest");
    const uint64_t all[] = {d, r4::fold_startup_agreement(d, {16384u, false, 0u, false}), r4::fold_startup_agreement(d, {32768u, false, 0u, false}),
                            r4::fold_startup_agreement(d, {0u, true, 0u, false}), r4::fold_startup_agreement(d, {16384u, true, 0u, false}),
                            r4::fold_startup_agreement(d, {0u, false, 16384u, false}), r4::fold_startup_agreement(d, {0u, false, 32768u, false}),
                            r4::fold_startup_agreement(d, {16384u, true, 16384u, false}),
                            r4::fold_startup_agreement(d, {0u, false, 0u, true}), r4::fold_startup_agreement(d, {16384u, true, 0u, true}),
                            r4::fold_startup_agreement(d, {16384u, true, 16384u, true}),
                            swa::fold_startup_agreement(d, true)};
    for (size_t i = 0; i < std::size(all); ++i) {
        for (size_t j = 0; j < i; ++j) CHECK(all[i] != all[j], "ranks with different settings must not agree");
    }
    unsetenv("DS41_RING4_BF16_AG_MIN_BYTES");
    unsetenv("DS41_RING4_SPARSE_SWA");
    unsetenv("DS41_RING4_DECODE_AR_MIN_BYTES");
    unsetenv("DS41_RING4_WORMHOLE_PAIRED_RS");

    // The plan is what the prefill says it needs.
    for (int r = 0; r < 4; ++r) {
        for (int o = 0; o < 4; ++o) {
            const int m = 8192, stride = 2048, tail0 = (o + 1) * stride - swa::kBoundaryRows;
            CHECK(r4::swa_boundary_needed(r, o) == (o != r && swa::is_row_required_for_rank(r, tail0, m, stride)), "rank %d, part %d", r, o);
        }
    }
    std::printf("[PASS] environment, startup agreement, SWA plan\n");
}

// The proxy keeps what it was given at startup. So the SWA hook, the log and the startup agreement must use
// the same copy: with a second read of the environment one rank could agree on settings its proxy does not have.
void test_one_snapshot() {
    size_t reads = 0u;
    for (const auto& e : std::filesystem::recursive_directory_iterator("src")) {
        if (e.is_regular_file()) reads += count_of(slurp(e.path().c_str()), "ring4_opt::from_env(");
    }
    CHECK(reads == 1u, "the environment is read %zu times, want once", reads);

    const std::string mesh = slurp("src/engine/06_cluster_mesh.cuh"), api = slurp("src/engine/14_c_api.cuh");
    const auto at = [&](const char* what, size_t from = 0u) {
        const size_t p = mesh.find(what, from);
        CHECK(p != std::string::npos, "06_cluster_mesh.cuh lacks '%s'", what);
        return p;
    };
    CHECK(count_of(mesh, "ring4_opt_=") == 2u, "one reset and one snapshot");
    const size_t reset = at("ring4_opt_={};"), detected = at("if(sparknet_.ring4()){"),
                 snapshot = at("ring4_opt_=ds41::ring4_opt::from_env(true);"),
                 agreed = at("if(!exchange_and_agree_wire_thresholds()){"), proxy = at("=r4opt.bf16_ag_min_bytes;"),
                 proxy_dar = at("=r4opt.decode_ar_min_bytes;");
    CHECK(reset < at("if(world_size<=1)"), "a new init() must start from 'off', also when it ends early");
    CHECK(detected < snapshot && mesh.find('}', at("read_ring4_ag_env();", detected)) > snapshot, "only on a switchless four-rank ring");
    CHECK(snapshot < agreed && agreed < proxy && proxy < proxy_dar, "taken before the proxy is configured");
    CHECK(at("constds41::ring4_opt::Options&r4opt=ring4_options();") < proxy, "proxy");
    CHECK(count_of(mesh, "ring4_options()constnoexcept{returnring4_opt_;}") == 1u, "the accessor returns the stored copy");
    CHECK(count_of(mesh, "if(ring4_options().sparse_swa&&") == 1u, "SWA hook");
    CHECK(count_of(api, "ring4_opt::fold_startup_agreement(local_agree.binary_digest_u64,eng->cluster.ring4_options());") == 1u, "agreement");
    std::printf("[PASS] one snapshot of the options for proxy, SWA hook and startup agreement\n");
}

} // namespace

// Without an argument everything runs. The groups are independent processes for whoever is in a hurry.
int main(int argc, char** argv) {
    const std::string group = argc > 1 ? argv[1] : "all";
    const auto on = [&](const char* name) { return group == "all" || group == name; };
    CHECK(on("gathers") || on("swa") || on("mix"), "usage: test_ring4_opt_host [gathers|swa|mix]");
    // The pool threads only cost time here: 4 proxies on a shared machine.
    setenv("DS41_RING_RSAG_THREADS", "1", 1);
    const uint64_t wrap = UINT64_MAX - 40u;
    if (on("gathers")) {
        test_gathers({"off"});
        test_gathers({"native from 64 B", 1u});
        test_gathers({"native from 16 KiB, wrap", 16384u, 4096u, true, true, true, wrap});
        test_gathers({"native from 32 KiB, rail split 8K", 32768u, 8192u});
        test_gathers({"native from 64 B, one rail", 1u, 4096u, false});
        test_gathers({"native from 64 B, in order", 1u, 4096u, true, true, false});
        test_gathers({"switched, option set", 1u, 4096u, true, false});
        test_off_is_unchanged();
        test_decode_ar({"decode_ar off", 0u, 4096u, true, true, true, 0u, 0u});
        test_decode_ar({"decode_ar from 64 B", 0u, 4096u, true, true, true, 0u, 1u});
        test_decode_ar({"decode_ar from 16 KiB, wrap", 0u, 4096u, true, true, true, wrap, 16384u});
        test_decode_ar({"decode_ar from 64 B, one rail", 0u, 4096u, false, true, true, 0u, 1u});
        test_decode_ar({"decode_ar switched, set", 0u, 4096u, true, false, true, 0u, 1u});
        test_decode_ar_off_is_unchanged();
        test_wormhole_paired_rs();
    }
    if (on("swa")) {
        test_environment();
        test_one_snapshot();
        test_swa_readers();
        test_sparse_swa({"both on", 16384u});
        test_sparse_swa({"SWA only, one rail, wrap", 0u, 4096u, false, true, true, wrap});
        test_swa_flag_on_switch();
        test_swa_waits_for_everybody();
    }
    if (on("mix")) {
        test_mix({"mix, native from 64 B, wrap", 1u, 4096u, true, true, true, UINT64_MAX - 150u, 1u}, 400, 11u);
        test_mix({"mix, native from 16 KiB", 16384u, 4096u, true, true, true, 0u, 16384u}, 400, 12u);
        test_mix({"mix, paired RS + native 16 KiB", 16384u, 4096u, true, true, true, 0u, 16384u, true}, 300, 15u);
        test_mix({"mix, one rail", 1u, 4096u, false, true, true, 0u, 1u}, 200, 13u);
        test_mix({"mix, option off", 0u}, 200, 14u);
        for (const bool refuse : {false, true}) {
            for (const bool wormhole : {false, true}) {
                for (const bool dual : {false, true}) test_lost_forward(refuse, wormhole, dual);
            }
            for (const bool rsag : {false, true}) {
                for (const bool dual : {false, true}) test_lost_forward_decode_ar(refuse, rsag, dual);
            }
        }
        std::printf("[PASS] a lost or refused forward never raises the flag it stands for\n");
    }
    std::printf("[ALL PASS] test_ring4_opt_host (%s)\n", group.c_str());
    return 0;
}
