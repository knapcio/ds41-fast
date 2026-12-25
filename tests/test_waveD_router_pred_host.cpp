// ============================================================================
// tests/test_waveD_router_pred_host.cpp — Next-layer expert predictor and its read-ahead, on the CPU
//
//   1. Flags and layer list
//   2. Top 6, value over the rows and resident masking against the canonical router (`route_sqrtsoftplus_canonical`)
//   3. The hint in the doorbell
//   4. 5,000 layer steps with the predictor off and on: the same cache directory after every step
//   5. Gating: when a guess may touch the drive, and that a demand read never waits for one
//   6. Hits: only the missing bytes are read, also when the guess is still in flight
//   7. Failed reads, teardown with reads in flight
//   8. DS41_OFFLOAD_ROUTER_PRED_W2 and _REACH=2: the order of the reads, W2 hits, guesses two layers ahead
//   9. DS41_OFFLOAD_READ_AHEAD_TAIL: guesses behind the last W2 bytes of a demand read, 8 chunks in flight
//
// The expert slots have their real size (18 MiB at W=1, 9 MiB at W=2) and the real W13 / W2 split. The fake drive
// writes only a few tagged words per 128 KiB, so the slabs stay mostly untouched.
// ============================================================================

#include "ds41_cpu_ref.hpp"
#include "ds41_nvme_router_pred.hpp"
#include "ds41_tp2_nvme_proxy.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace ds41::tp2;
namespace rp = ds41::router_pred;

std::atomic<int> g_checks{0}; // the fake drive checks on the proxy thread

#define CHECK(cond)                                                                                 \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                  \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

constexpr uint64_t kMiB = 1024ULL * 1024ULL;

template <class Pred>
bool eventually(Pred&& pred) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

// True if `pred` holds for 15 ms, thousands of rounds of the proxy loop.
template <class Pred>
bool stays(Pred&& pred) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(15);
    while (std::chrono::steady_clock::now() < end) {
        if (!pred()) return false;
        std::this_thread::yield();
    }
    return true;
}

// ---------------------------------------------------------------------------
// Fake drive
// ---------------------------------------------------------------------------
// Every word it writes is the file offset of that word, one at both ends of each block. A block that was never read,
// or read for another expert, cannot pass for the right one.
struct Payload {
    uint64_t slot_bytes = 0ULL;
    uint64_t block      = 0ULL;

    explicit Payload(uint64_t slot) : slot_bytes(slot), block(slot < kMiB ? slot / 2u : slot % (128u * 1024u) == 0u ? 128u * 1024u : kPageBytes) {}

    void write(uint64_t file_offset, uint8_t* dst, uint64_t len) const {
        CHECK((file_offset - kTmaAlignBytes) % block == 0u && len % block == 0u);
        for (uint64_t b = 0u; b < len; b += block) {
            const uint64_t first = file_offset + b, last = file_offset + b + block - 8u;
            std::memcpy(dst + b, &first, 8u);
            std::memcpy(dst + b + block - 8u, &last, 8u);
        }
    }
    bool matches(uint64_t file_offset, const uint8_t* src, uint64_t len) const {
        for (uint64_t b = 0u; b < len; b += block) {
            uint64_t first = 0u, last = 0u;
            std::memcpy(&first, src + b, 8u);
            std::memcpy(&last, src + b + block - 8u, 8u);
            if (first != file_offset + b || last != file_offset + b + block - 8u) return false;
        }
        return true;
    }
};

// Bytes reach memory when a read completes, not when it is submitted. A guess is a batch of one SQE of at most
// 512 KiB: with these slot sizes a demand batch always has a W2 read of 3 or 6 MiB.
class FakeDrive final : public INvmeUringBackend {
public:
    struct Read {
        uint64_t       file_offset = 0ULL;
        uint32_t       len         = 0u;
        bool           guess       = false;
        const uint8_t* dst         = nullptr;
    };

    explicit FakeDrive(uint64_t slot_bytes) : payload_(slot_bytes) {}

    std::atomic<bool>     hold_guesses{false};
    std::atomic<bool>     hold_demand{false};
    std::atomic<uint32_t> let_go{0u};          // that many of the held guesses may complete
    std::atomic<uint32_t> let_demand{0u};      // ... of the held demand reads, W13 first
    std::atomic<uint32_t> fail_guesses{0u};    // the next n guesses complete with EIO
    std::atomic<uint32_t> max_delay_polls{0u}; // a guess completes after 0..n polls
    std::function<void()> after_next_guess;    // runs once on the proxy thread; set it while no guess can start

    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>& bufs, int) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!validate_registered_buffers(bufs)) return false;
        entries_ = cfg.ring_entries;
        bufs_    = bufs;
        open_    = true;
        return true;
    }
    void close_ring() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        open_ = false;
        flying_.clear();
        ready_.clear();
        cv_.notify_all();
    }
    bool is_open() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return open_;
    }
    bool     has_registered_files() const noexcept override { return false; }
    uint32_t ring_entries() const noexcept override { return entries_; }

    bool submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& fault) override {
        std::unique_lock<std::mutex> lk(mu_);
        fault = NvmeFaultCode::None;
        const bool guess = count == 1u && sqes[0].len <= kReadAheadChunkBytes && payload_.slot_bytes >= kMiB;
        for (uint32_t i = 0u; i < count; ++i) {
            const UringReadSqe& s = sqes[i];
            CHECK(s.buf_index < bufs_.size());
            const auto* base = static_cast<const uint8_t*>(bufs_[s.buf_index].base);
            const auto* dst  = static_cast<const uint8_t*>(s.dst);
            CHECK(dst >= base && dst + s.len <= base + bufs_[s.buf_index].bytes);
            if (!s.is_pad) log_.push_back({s.file_offset, s.len, guess, dst});
            Flying f{};
            f.sqe   = s;
            f.guess = guess;
            if (guess && fail_guesses.load() > 0u) {
                --fail_guesses;
                f.fails = true;
            }
            const uint32_t delay = max_delay_polls.load();
            f.polls = (guess && delay > 0u) ? static_cast<uint32_t>(rng_() % (delay + 1u)) : 0u;
            flying_.push_back(f);
        }
        cv_.notify_all();
        if (guess && after_next_guess) {
            const auto call = std::exchange(after_next_guess, nullptr);
            lk.unlock();
            call();
        }
        return true;
    }

    bool poll_cqes(uint32_t max_count, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        std::lock_guard<std::mutex> lk(mu_);
        out.clear();
        fault = NvmeFaultCode::None;
        land_locked(/*hurry=*/false);
        take_locked(max_count, out);
        return true;
    }

    bool wait_cqes(uint32_t want, bool, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        std::unique_lock<std::mutex> lk(mu_);
        out.clear();
        fault = NvmeFaultCode::None;
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            land_locked(/*hurry=*/true);
            if (ready_.size() >= want) break;
            if (!open_ || std::chrono::steady_clock::now() > end) {
                fault = open_ ? NvmeFaultCode::Timeout : NvmeFaultCode::RingClosed;
                return false;
            }
            cv_.wait_for(lk, std::chrono::microseconds(50));
        }
        take_locked(want, out);
        return true;
    }

    std::vector<Read> reads() const {
        std::lock_guard<std::mutex> lk(mu_);
        return log_;
    }
    uint32_t guesses() const { return count(true); }
    uint32_t demands() const { return count(false); }
    uint64_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t n = 0ULL;
        for (const Read& r : log_) n += r.len;
        return n;
    }
    size_t in_flight() const { // without the pad reads
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<size_t>(
            std::count_if(flying_.begin(), flying_.end(), [](const Flying& f) { return !f.sqe.is_pad; }) +
            std::count_if(ready_.begin(), ready_.end(), [](const UringCqe& c) { return !user_data_is_pad(c.user_data); }));
    }
    void forget_reads() {
        std::lock_guard<std::mutex> lk(mu_);
        log_.clear();
    }

private:
    struct Flying {
        UringReadSqe sqe{};
        bool         guess = false;
        bool         fails = false;
        uint32_t     polls = 0u;
    };

    uint32_t count(bool guess) const {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<uint32_t>(
            std::count_if(log_.begin(), log_.end(), [guess](const Read& r) { return r.guess == guess; }));
    }
    void land_locked(bool hurry) {
        std::deque<Flying> still;
        uint32_t may_go = let_go.load(); // once per pass: the test sets it at any time, and the oldest guess goes first
        uint32_t may_serve = let_demand.load();
        for (Flying& f : flying_) {
            const bool held = f.guess ? hold_guesses.load() : hold_demand.load();
            uint32_t&  may  = f.guess ? may_go : may_serve;
            if (held && may == 0u) {
                still.push_back(f);
                continue;
            }
            if (held) {
                --may;
                --(f.guess ? let_go : let_demand);
            }
            if (!hurry && f.polls > 0u) {
                --f.polls;
                still.push_back(f);
            } else {
                if (!f.sqe.is_pad && !f.fails) {
                    payload_.write(f.sqe.file_offset, static_cast<uint8_t*>(f.sqe.dst), f.sqe.len);
                }
                ready_.push_back({f.sqe.user_data, f.fails ? -EIO : static_cast<int32_t>(f.sqe.len)});
            }
        }
        flying_.swap(still);
    }
    void take_locked(uint32_t n, std::vector<UringCqe>& out) {
        while (n-- > 0u && !ready_.empty()) {
            out.push_back(ready_.front());
            ready_.pop_front();
        }
    }

    Payload                        payload_;
    mutable std::mutex             mu_;
    std::condition_variable        cv_;
    bool                           open_    = false;
    uint32_t                       entries_ = 0u;
    std::vector<RegisteredBufDesc> bufs_;
    std::deque<Flying>             flying_;
    std::deque<UringCqe>           ready_;
    std::vector<Read>              log_;
    std::mt19937_64                rng_{7u};
};

// ---------------------------------------------------------------------------
// Cache, engine and proxy as the runtime wires them, around the fake drive
// ---------------------------------------------------------------------------
struct RigConfig {
    int             world          = 1;
    PoolBackingMode mode           = PoolBackingMode::HybridCudaMallocHostNuma;
    uint64_t        slot_bytes     = 0ULL; // 0 = the real size of this world
    uint32_t        cap            = 8u;
    uint32_t        staging        = 8u;
    uint32_t        max_candidates = rp::kMaxCandidates; // 0 = predictor off
    bool            whole          = false; // DS41_OFFLOAD_ROUTER_PRED_W2
    bool            two_layers     = false; // DS41_OFFLOAD_ROUTER_PRED_REACH=2
    bool            tail           = false; // DS41_OFFLOAD_READ_AHEAD_TAIL
};

class Rig {
public:
    explicit Rig(const RigConfig& c)
        : cfg(c),
          slot_bytes(c.slot_bytes != 0ULL ? c.slot_bytes : ds41::tp::NvmeOffloadSpec::for_world(c.world).slot_bytes),
          payload(slot_bytes) {
        Tp2ExpertCacheConfig cc{};
        cc.avg_cap           = c.cap;
        cc.nonuniform_caps   = false;
        cc.min_layer_floor   = 6u;
        cc.backing_mode      = c.mode;
        cc.world_size        = static_cast<uint32_t>(c.world);
        cc.expert_slot_bytes = slot_bytes;
        CHECK(cache.init(cc));

        backing.mode             = c.mode;
        backing.slot_bytes       = slot_bytes;
        backing.file_data_offset = kTmaAlignBytes;
        CHECK(dummy_.alloc(kPageBytes, true) && pad_.alloc(kPageBytes, true));

        std::vector<RegisteredBufDesc> bufs;
        const auto add = [&bufs](Tp2HostNumaSlab& s) {
            bufs.push_back({s.data(), s.alloc_bytes()});
            return static_cast<uint16_t>(bufs.size() - 1u);
        };
        if (c.mode == PoolBackingMode::HybridCudaMallocHostNuma) {
            // Resident slots are GPU memory in this mode. No access at all: the proxy must never touch them.
            resident_bytes_ = static_cast<size_t>(kNumLayers) * c.cap * slot_bytes;
            resident_ = ::mmap(nullptr, resident_bytes_, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
            CHECK(resident_ != MAP_FAILED);
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                backing.resident_layer_bases[l] = static_cast<uint8_t*>(resident_) + size_t(l) * c.cap * slot_bytes;
                for (uint32_t s = 0u; s < c.cap; ++s) content_.push_back(expert_key(l, cache.layer(l).eid_of_slot(s)));
            }
            CHECK(staging_.alloc(static_cast<size_t>(c.staging * slot_bytes), false));
            backing.demand_staging_base    = staging_.bytes_ptr();
            backing.demand_staging_slots   = c.staging;
            backing.demand_staging_buf_idx = add(staging_);
            backing.mode_a_promote_fn      = &Rig::promote;
            backing.mode_a_promote_ctx     = this;
        } else {
            slabs_.resize(kNumLayers);
            const uint32_t per_layer = backing.slab_layout().slabs_per_layer;
            CHECK(c.cap <= backing.slab_layout().split_slots);
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                CHECK(slabs_[l].alloc(static_cast<size_t>(c.cap * slot_bytes), false));
                backing.direct_vmm_slabs[l][0] = slabs_[l].bytes_ptr();
                for (uint32_t k = 0u; k < per_layer; ++k) (void)add(k == 0u ? slabs_[l] : dummy_);
                for (uint32_t s = 0u; s < c.cap; ++s) {
                    payload.write(backing.expert_file_offset(l, cache.layer(l).eid_of_slot(s)),
                                  backing.resident_slot_ptr(l, s), slot_bytes);
                }
            }
        }
        if (c.max_candidates > 0u) {
            const uint32_t slots = probation_slots_for(c.max_candidates);
            CHECK(probation_.alloc(static_cast<size_t>(slots * slot_bytes), false));
            backing.probation_base    = probation_.bytes_ptr();
            backing.probation_slots   = slots;
            backing.probation_buf_idx = add(probation_);
        }
        const uint16_t pad_idx = add(pad_);

        auto owned = std::make_unique<FakeDrive>(slot_bytes);
        drive = owned.get();
        Tp2NvmeEngineConfig ec{};
        if (c.tail) ec.read_ahead_chunks = kReadAheadTailChunks;
        CHECK(engine.init(ec, std::move(owned), bufs, pad_idx, pad_.data(), -1, -1, &arbiter));

        doorbell->reset();
        Tp2NvmeProxyConfig pc{};
        pc.pin_cpu        = -1;
        pc.lookahead_max  = c.max_candidates;
        pc.lookahead_whole = c.whole;
        pc.lookahead_tail  = c.tail;
        pc.spin_budget_ns = 50000000ULL;
        CHECK(proxy.init(pc, &cache, &engine, &arbiter, doorbell.get(), slots.get(), backing));
        CHECK(proxy.lookahead_enabled() == (c.max_candidates > 0u));
        CHECK(proxy.start());
    }
    ~Rig() {
        proxy.stop();
        engine.shutdown();
        CHECK(arbiter.total_inflight_bytes() == 0ULL);
        if (resident_ != nullptr) (void)::munmap(resident_, resident_bytes_);
    }

    static uint32_t expert_key(uint32_t layer, uint16_t eid) noexcept { return layer * kNumExperts + eid; }

    // A layer step as the GPU does it: ring, wait, compute (here: check every byte that it would read), promote.
    void step(uint32_t layer, const std::vector<uint16_t>& eids, bool hold_staging = false) {
        CHECK(proxy.submit_and_wait_layer(layer, eids.data(), eids.size(), ++gen_, DOORBELL_FLAG_NONE,
                                          /*execute_mode_a_promotions=*/!hold_staging));
        for (uint16_t e : eids) check_expert(layer, e);
    }
    uint64_t ring(uint32_t layer, const std::vector<uint16_t>& eids) {
        uint64_t seq = 0ULL;
        CHECK(proxy.submit_layer_ring_slot(layer, eids.data(), eids.size(), ++gen_, DOORBELL_FLAG_NONE, &seq));
        return seq;
    }
    bool done(uint64_t seq) const { return doorbell->load_done_seq_acquire() >= seq; }
    bool w13_done(uint64_t seq) const { return doorbell->load_w13_done_seq_acquire() >= seq; }

    void check_expert(uint32_t layer, uint16_t eid) const {
        const uint8_t* p = slot_ref_address(slots->load_ptr_acquire(layer, eid));
        CHECK(p != nullptr);
        if (const int64_t s = resident_index(p); s >= 0) {
            CHECK(content_[static_cast<size_t>(s)] == expert_key(layer, eid));
        } else {
            CHECK(payload.matches(backing.expert_file_offset(layer, eid), p, slot_bytes));
        }
    }
    bool in_probation(uint32_t layer, uint16_t eid) const {
        const uint8_t* p = slots->load_ptr_acquire(layer, eid);
        return p != nullptr && p >= backing.probation_base &&
               p < backing.probation_base + backing.probation_slots * slot_bytes;
    }
    // The first `n` experts from `from` on that are not in RAM at this layer.
    std::vector<uint16_t> cold(uint32_t layer, uint32_t n, uint16_t from = 0u) const {
        std::vector<uint16_t> out;
        for (uint16_t e = from; e < kNumExperts && out.size() < n; ++e) {
            if (!cache.is_expert_resident(layer, e)) out.push_back(e);
        }
        CHECK(out.size() == n);
        return out;
    }
    void hint(uint32_t layer, const std::vector<uint16_t>& eids, uint64_t after = std::numeric_limits<uint64_t>::max()) {
        const std::vector<uint32_t> wide(eids.begin(), eids.end());
        proxy.publish_lookahead_hint(layer, wide.data(), static_cast<uint32_t>(wide.size()), after);
    }
    void hint2(uint32_t layer, const std::vector<uint16_t>& next, const std::vector<uint16_t>& second) {
        std::vector<uint32_t> wide(next.begin(), next.end());
        for (uint16_t e : second) wide.push_back(e | kTp2DoorbellLookaheadLayer2);
        proxy.publish_lookahead_hint(layer, wide.data(), static_cast<uint32_t>(wide.size()));
    }
    bool read_ahead(uint64_t bytes) const {
        return eventually([&] { return engine.stats().read_ahead_bytes >= bytes && drive->in_flight() == 0u; });
    }

    RigConfig                         cfg;
    uint64_t                          slot_bytes;
    Payload                           payload;
    Tp2ExpertCacheDir                 cache;
    NvmeArbiter                       arbiter;
    Tp2PoolBacking                    backing{};
    std::unique_ptr<Tp2ProxyDoorbell> doorbell = std::make_unique<Tp2ProxyDoorbell>();
    std::unique_ptr<Tp2SlotPtrTable>  slots    = std::make_unique<Tp2SlotPtrTable>();
    FakeDrive*                        drive    = nullptr;

private:
    int64_t resident_index(const uint8_t* p) const noexcept {
        const auto* base = static_cast<const uint8_t*>(resident_);
        if (base == nullptr || p < base || p >= base + resident_bytes_) return -1;
        return static_cast<int64_t>(static_cast<uint64_t>(p - base) / slot_bytes);
    }
    static bool promote(uint8_t* dst, const uint8_t* src, size_t bytes, void* ctx) {
        Rig& r = *static_cast<Rig*>(ctx);
        uint64_t off = 0ULL;
        std::memcpy(&off, src, 8u);
        const int64_t s = r.resident_index(dst);
        if (s < 0 || bytes != r.slot_bytes || !r.payload.matches(off, src, bytes)) return false;
        r.content_[static_cast<size_t>(s)] = static_cast<uint32_t>((off - kTmaAlignBytes) / r.slot_bytes);
        return true;
    }

    Tp2HostNumaSlab              dummy_, pad_, staging_, probation_;
    std::vector<Tp2HostNumaSlab> slabs_;
    void*                        resident_       = nullptr;
    size_t                       resident_bytes_ = 0u;
    std::vector<uint32_t>        content_; // which expert each resident slot of Mode A holds
    uint32_t                     gen_ = 0u;

public:
    // Last on purpose: both stop before the memory above goes away.
    Tp2NvmeUringEngine engine;
    Tp2NvmeProxy       proxy;
};

// ---------------------------------------------------------------------------
void test_config() {
    std::printf("[1] Flags and layer list\n");
    const auto cfg = [](int world, const char* on, const char* k = nullptr, const char* skip = nullptr) {
        return rp::resolve_config(world, on, k, skip);
    };
    const rp::Config w1 = cfg(1, nullptr);
    CHECK(w1.enabled && w1.max_candidates == 5u && cfg(2, "1").max_candidates == 3u);
    for (int l = 0; l < ds41::kNumLayers; ++l) {
        const bool want = l >= 2 && l <= 38 && l != 15 && l != 16;
        CHECK(w1.predicts(l, 1) == want && w1.predicts(l, 16) == want);
        CHECK(!w1.predicts(l, 0) && !w1.predicts(l, 17));
    }
    CHECK(!w1.predicts(-1, 1) && !w1.predicts(64, 1));
    CHECK(!cfg(1, "0").enabled && cfg(1, "").enabled && cfg(1, "1").enabled);
    CHECK(!cfg(2, nullptr).enabled && !cfg(2, "").enabled && !cfg(2, "0").enabled && cfg(2, "1").enabled);
    CHECK(!cfg(2, nullptr).predicts(5, 1));
    CHECK(!cfg(3, "1").enabled && !cfg(4, "1").enabled); // all experts in RAM

    for (uint32_t k = 1u; k <= rp::kMaxCandidates; ++k) {
        for (const int w : {1, 2}) CHECK(cfg(w, "1", std::to_string(k).c_str()).max_candidates == k);
    }
    for (const char* bad : {"0", "7", "-1", "x", "", "11"}) {
        CHECK(cfg(1, "1", bad).max_candidates == 5u && cfg(2, "1", bad).max_candidates == 3u);
    }

    CHECK(cfg(1, "1", nullptr, "").predicts(0, 1) && !cfg(1, "1", nullptr, "").predicts(39, 1));
    const rp::Config some = cfg(1, "1", nullptr, "3,7-9");
    CHECK(!some.predicts(3, 1) && !some.predicts(7, 1) && !some.predicts(9, 1));
    CHECK(some.predicts(0, 1) && some.predicts(10, 1));
    for (const char* bad : {"x", "3-", "9-7", "40", "3,,4", "3,", ",3", "3 4", "99999999999999999999"}) {
        CHECK(cfg(1, "1", nullptr, bad).layers == w1.layers);
    }

    ::setenv("DS41_OFFLOAD_ROUTER_PRED", "1", 1);
    ::setenv("DS41_OFFLOAD_ROUTER_PRED_K", "2", 1);
    ::setenv("DS41_OFFLOAD_ROUTER_PRED_SKIP", "5", 1);
    const rp::Config env = rp::config_from_env(2);
    CHECK(env.enabled && env.max_candidates == 2u && !env.predicts(5, 1) && env.predicts(15, 1));
    for (const char* v : {"DS41_OFFLOAD_ROUTER_PRED", "DS41_OFFLOAD_ROUTER_PRED_K", "DS41_OFFLOAD_ROUTER_PRED_SKIP"}) {
        ::unsetenv(v);
    }
    CHECK(rp::config_from_env(1).enabled && !rp::config_from_env(2).enabled);

    // Two layers ahead needs both layers, and there is no layer behind the last one. Only the exact values count.
    CHECK(!w1.two_layers && w1.whole && !w1.predicts_second(5, 1));
    CHECK(!rp::resolve_config(2, "1", nullptr, nullptr).whole && rp::resolve_config(2, "1", nullptr, nullptr, nullptr, "1").whole);
    const rp::Config far = rp::resolve_config(1, nullptr, nullptr, nullptr, "2", "1");
    CHECK(far.two_layers && far.whole);
    for (int l = -1; l < ds41::kNumLayers; ++l) {
        CHECK(far.predicts_second(l, 3) == (far.predicts(l, 3) && far.predicts(l + 1, 3)));
    }
    CHECK(far.predicts_second(2, 1) && far.predicts_second(37, 16) && !far.predicts_second(38, 1));
    CHECK(!far.predicts_second(14, 1) && !far.predicts_second(5, 17));
    CHECK(!rp::resolve_config(3, "1", nullptr, nullptr, "2", "1").two_layers);
    for (const char* bad : {"1", "3", "22", "", "x"}) {
        CHECK(!rp::resolve_config(1, "1", nullptr, nullptr, bad, bad[0] == '1' ? "0" : bad).two_layers);
        CHECK(rp::resolve_config(1, "1", nullptr, nullptr, bad, bad[0] == '1' ? "0" : bad).whole == (bad[0] == '\0'));
    }

    // DS41_OFFLOAD_DOORBELL_FIRST: bits 2 and 4 say when the rest follows, so they mean nothing without bit 1.
    for (const int w : {1, 2}) {
        for (const char* v : {"1", "3", "5", "7"}) CHECK(rp::doorbell_first_from(w, v) == static_cast<unsigned>(v[0] - '0'));
        for (const char* v : {"0", "2", "4", "6", "8", "11", "x", "-1"}) CHECK(rp::doorbell_first_from(w, v) == 0u);
    }
    for (const int w : {3, 4}) CHECK(rp::doorbell_first_from(w, nullptr) == 0u && rp::doorbell_first_from(w, "1") == 0u);

    // Guesses for the next layer keep their places, the others get what is left.
    rp::Prediction a{}, b{};
    a.count = 2u; a.eids[0] = 7u; a.eids[1] = 9u;
    b.count = 5u;
    for (uint32_t i = 0u; i < b.count; ++i) b.eids[i] = 100u + i;
    uint32_t out[rp::kMaxCandidates]{};
    constexpr uint32_t L2 = kTp2DoorbellLookaheadLayer2;
    CHECK(rp::merge_hint(a, b, 5u, L2, out) == 5u);
    CHECK(out[0] == 7u && out[1] == 9u && out[2] == (100u | L2) && out[4] == (102u | L2));
    CHECK(rp::merge_hint(a, b, 1u, L2, out) == 1u && out[0] == 7u);
    CHECK(rp::merge_hint(rp::Prediction{}, b, 3u, L2, out) == 3u && out[0] == (100u | L2));
}

// ---------------------------------------------------------------------------
// What `predict_host` must return, written the slow way from the definition.
std::vector<uint32_t> reference_prediction(
    const std::vector<float>& raw, const std::vector<float>& bias, int rows, uint32_t k, const std::vector<bool>& resident
) {
    std::vector<std::pair<int, int>> order; // (-value, expert)
    std::vector<int> value(kNumExperts, 0);
    const int worth[6] = {464, 332, 232, 164, 106, 74};
    for (int m = 0; m < rows; ++m) {
        std::vector<std::pair<float, int>> row;
        for (int e = 0; e < int(kNumExperts); ++e) row.push_back({-(raw[size_t(m) * kNumExperts + size_t(e)] + bias[size_t(e)]), e});
        std::sort(row.begin(), row.end());
        for (int i = 0; i < 6; ++i) value[size_t(row[size_t(i)].second)] += worth[i];
    }
    for (int e = 0; e < int(kNumExperts); ++e) {
        if (value[size_t(e)] > 0 && !resident[size_t(e)]) order.push_back({-value[size_t(e)], e});
    }
    std::sort(order.begin(), order.end());
    std::vector<uint32_t> out;
    for (size_t i = 0u; i < order.size() && i < k; ++i) out.push_back(uint32_t(order[i].second));
    return out;
}

std::vector<uint32_t> ids(const rp::Prediction& p) { return {p.eids, p.eids + p.count}; }

void test_router_math() {
    std::printf("[2] Top 6, value over the rows, resident mask\n");
    constexpr int E = ds41::kNumRoutedExperts, H = ds41::kHiddenSize, K = ds41::kTopK;
    std::mt19937_64 rng(42u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Against the canonical router at full size: the same experts, and the same weight bits from the same scores.
    std::vector<float> gate(size_t(E) * H), bias(static_cast<size_t>(E)), hidden(static_cast<size_t>(H));
    for (float& w : gate) w = 0.02f * gauss(rng);
    for (float& b : bias) b = 0.05f * gauss(rng);
    for (int trial = 0; trial < 6; ++trial) {
        for (float& h : hidden) h = gauss(rng);
        std::vector<float> raw(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            double dot = 0.0;
            for (int h = 0; h < H; ++h) dot += double(hidden[size_t(h)]) * gate[size_t(e) * H + size_t(h)];
            raw[size_t(e)] = float(std::sqrt(dot > 20.0 ? dot : std::log1p(std::exp(dot))));
        }
        int32_t top[K];
        rp::row_top6(raw.data(), bias.data(), top);
        for (int k = 1; k < K; ++k) {
            CHECK(rp::ranks_before(raw[size_t(top[k - 1])] + bias[size_t(top[k - 1])], top[k - 1],
                                   raw[size_t(top[k])] + bias[size_t(top[k])], top[k]));
        }
        double denom = 0.0;
        for (int32_t e : top) denom += double(raw[size_t(e)]);
        const auto ref = ds41::ref::route_sqrtsoftplus_canonical(hidden.data(), gate.data(), bias.data(), E, H, K,
                                                                     ds41::kRoutedScalingFactor);
        std::sort(top, top + K);
        for (int k = 0; k < K; ++k) {
            CHECK(top[k] == ref.expert_ids[size_t(k)]);
            const float w = float((double(raw[size_t(top[k])]) / denom) * ds41::kRoutedScalingFactor);
            CHECK(std::memcmp(&w, &ref.weights[size_t(k)], sizeof(w)) == 0);
        }
    }

    // Batches of 1..16 rows, scores with and without many ties, 0 to all experts in RAM.
    for (int trial = 0; trial < 600; ++trial) {
        const int      rows  = 1 + trial % 16;
        const bool     ties  = trial % 3 == 0;
        const uint32_t k     = 1u + uint32_t(trial / 7) % rp::kMaxCandidates;
        const uint32_t in_ram = trial % 11 == 0 ? 384u : uint32_t(rng() % 380u);
        std::vector<float> raw(size_t(rows) * E), b(static_cast<size_t>(E));
        const auto score = [&] { return ties ? 0.25f * float(rng() % 5u) : gauss(rng); };
        for (float& s : raw) s = score();
        for (float& s : b) s = score();
        std::vector<bool> resident(static_cast<size_t>(E), false);
        for (uint32_t i = 0u; i < in_ram; ++i) resident[size_t(rng() % uint64_t(E))] = true;
        if (in_ram == 384u) resident.assign(static_cast<size_t>(E), true);
        const auto got = ids(rp::predict_host(raw.data(), b.data(), rows, k, [&](uint16_t e) { return bool(resident[e]); }));
        CHECK(got == reference_prediction(raw, b, rows, k, resident));
        for (uint32_t e : got) CHECK(!resident[e]);
        if (in_ram == 384u) CHECK(got.empty());
    }

    // All scores equal: the lowest ids win, as in the canonical router. No score at all: no guess.
    const auto none = [](uint16_t) { return false; };
    const std::vector<float> flat(static_cast<size_t>(E), 1.0f);
    CHECK(ids(rp::predict_host(flat.data(), nullptr, 1, 3u, none)) == (std::vector<uint32_t>{0u, 1u, 2u}));
    const std::vector<float> nan(static_cast<size_t>(E), std::numeric_limits<float>::quiet_NaN());
    CHECK(rp::predict_host(nan.data(), nullptr, 1, 3u, none).count == 0u);
    CHECK(rp::pack_key(0u, 5) == 0u && rp::key_eid(rp::pack_key(74u, 383)) == 383u && rp::key_eid(rp::pack_key(7424u, 0)) == 0u);
}

// ---------------------------------------------------------------------------
void test_hint_line() {
    std::printf("[3] The hint in the doorbell\n");
    Rig r({});
    r.arbiter.enter_prefill(); // keep the drive out of it
    r.hint(3u, {5u, 70u, 383u}, 9u);
    CHECK(r.doorbell->prefetch_seq == 2ULL && r.doorbell->prefetch_layer == 3u && r.doorbell->prefetch_count == 3u);
    CHECK(r.doorbell->prefetch_after_seq == 9ULL);
    CHECK(r.doorbell->prefetch_eids[0] == 5u && r.doorbell->prefetch_eids[1] == 70u && r.doorbell->prefetch_eids[2] == 383u);
    const uint64_t want[kBitmapWords] = {1ULL << 5, 1ULL << 6, 0u, 0u, 0u, 1ULL << 63};
    CHECK(std::memcmp(r.doorbell->prefetch_bm, want, sizeof(want)) == 0);
    r.hint(4u, {10u, 11u, 12u, 13u, 14u, 15u}, 9u); // the widest one leaves its neighbours alone
    CHECK(r.doorbell->prefetch_seq == 4ULL && r.doorbell->prefetch_count == rp::kMaxCandidates);
    for (uint32_t i = 0u; i < rp::kMaxCandidates; ++i) CHECK(r.doorbell->prefetch_eids[i] == 10u + i);
    CHECK(r.doorbell->prefetch_bm[0] == 0xFC00ULL && r.doorbell->prefetch_after_seq == 9ULL);
    r.arbiter.exit_prefill();
    CHECK(r.drive->guesses() == 0u); // request 9 has not been served
}

// ---------------------------------------------------------------------------
// One simulated decode run. Scores have a fixed popularity per layer, a topic that changes, and noise per step, so
// the cache hits, misses and evicts. The prediction sees the scores of the next layer with some noise on top.
struct Run {
    std::vector<uint64_t> digest;     // cache directory after every step
    std::vector<int32_t>  slot_table; // resident slot of every expert at the end
    Tp2NvmeProxyStats     stats{};
    uint64_t              drive_bytes = 0ULL;
};

struct Step {
    uint32_t              layer = 0u;
    int                   rows  = 1;
    std::vector<float>    scores;
    std::vector<uint16_t> route;
};

Step make_step(uint32_t index, uint32_t max_rows) {
    Step s{};
    s.layer = index % kNumLayers;
    std::mt19937 popularity(1000u + s.layer), topic(5000u + s.layer + 100u * (index / 900u)), fresh(90000u + index);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    s.rows = 1 + int(fresh() % max_rows);
    std::vector<float> base(kNumExperts);
    for (float& b : base) b = 1.2f * gauss(popularity);
    for (float& b : base) b += 0.8f * gauss(topic);
    std::vector<bool> on(kNumExperts, false);
    for (int m = 0; m < s.rows; ++m) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) s.scores.push_back(base[e] + 0.5f * gauss(fresh));
        int32_t top[ds41::kTopK];
        rp::row_top6(s.scores.data() + size_t(m) * kNumExperts, nullptr, top);
        for (int32_t e : top) on[size_t(e)] = true;
    }
    for (uint16_t e = 0u; e < kNumExperts; ++e) {
        if (on[e]) s.route.push_back(e);
    }
    return s;
}

std::vector<Step> make_trace(uint32_t steps, uint32_t max_rows) {
    std::vector<Step> t;
    for (uint32_t i = 0u; i <= steps; ++i) t.push_back(make_step(i, max_rows)); // one more, to predict for
    return t;
}

Run simulate(const RigConfig& cfg, const std::vector<Step>& trace) {
    Rig r(cfg);
    r.drive->max_delay_polls = 6u;
    const bool on = cfg.max_candidates > 0u;
    std::mt19937_64 rng(3u);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    Run run{};
    for (uint32_t i = 0u; i + 1u < trace.size(); ++i) {
        const Step& now  = trace[i];
        const Step& next = trace[i + 1u];
        const auto predict = [&](const Step& of, float noise) {
            std::vector<float> guess = of.scores;
            for (float& g : guess) g += noise * gauss(rng);
            return rp::predict_host(guess.data(), nullptr, of.rows, cfg.max_candidates, [&](uint16_t e) {
                return r.slots->load_ptr_acquire(of.layer, e) != nullptr;
            });
        };
        const auto publish = [&](uint64_t after) {
            const auto p = predict(next, 0.2f);
            rp::Prediction q{};
            if (cfg.two_layers && i + 2u < trace.size() && trace[i + 2u].layer == next.layer + 1u) {
                q = predict(trace[i + 2u], 0.4f);
            }
            uint32_t eids[rp::kMaxCandidates]{};
            const uint32_t n = rp::merge_hint(p, q, cfg.max_candidates, kTp2DoorbellLookaheadLayer2, eids);
            if (n > 0u) r.proxy.publish_lookahead_hint(next.layer, eids, n, after);
        };
        // The kernel may write its hint before or after the proxy has served the request it follows.
        const uint64_t seq = r.doorbell->load_req_seq_acquire() + 1ULL;
        if (on && i % 2u == 0u) publish(seq);
        r.step(now.layer, now.route);
        if (on && i % 2u == 1u) publish(seq);
        // The next request comes at once, after a moment, or once all guesses have landed.
        if (on && i % 4u != 0u) {
            const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(i % 4u == 1u ? 5 : 40);
            while (std::chrono::steady_clock::now() < end) std::this_thread::yield();
        }
        run.digest.push_back(r.cache.state_digest_u64());
    }
    r.proxy.stop();
    CHECK(!r.proxy.is_faulted() && r.cache.verify_all_invariants());
    CHECK(r.arbiter.total_inflight_bytes() == 0ULL);
    run.stats       = r.proxy.stats();
    run.drive_bytes = r.drive->bytes();
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint16_t e = 0u; e < kNumExperts; ++e) run.slot_table.push_back(r.slots->load_slot_id_acquire(l, e));
    }
    return run;
}

void test_same_residency(uint32_t steps) {
    std::printf("[4] %u layer steps, predictor off and on\n", steps);
    struct Case {
        const char* name;
        RigConfig   cfg;
    };
    RigConfig w1{}, w2{}, direct{};
    w1.cap = w2.cap = 24u;
    w1.staging = w2.staging = 24u;
    w2.world          = 2;
    direct.mode       = PoolBackingMode::DirectHostNumaVmm;
    direct.slot_bytes = 4096ULL; // the resident slots are real memory here
    direct.cap        = 48u;
    const std::vector<Step> narrow = make_trace(steps, 24u / 6u), wide = make_trace(steps, 48u / 6u); // rows that fit
    RigConfig w1_far = w1, w2_far = w2, direct_far = direct;
    for (RigConfig* c : {&w1_far, &w2_far, &direct_far}) c->whole = c->two_layers = true;
    RigConfig w1_tail = w1_far, w2_tail = w2, direct_tail = direct;
    for (RigConfig* c : {&w1_tail, &w2_tail, &direct_tail}) c->tail = true;
    for (const Case& c : {Case{"W=1", w1}, Case{"W=2", w2}, Case{"direct", direct}, Case{"W=1 far", w1_far},
                          Case{"W=2 far", w2_far}, Case{"direct far", direct_far}, Case{"W=1 tail", w1_tail},
                          Case{"W=2 tail", w2_tail}, Case{"direct tail", direct_tail}}) {
        RigConfig off_cfg = c.cfg;
        off_cfg.max_candidates = 0u;
        const std::vector<Step>& trace = c.cfg.cap == 24u ? narrow : wide;
        const Run off = simulate(off_cfg, trace);
        const Run on  = simulate(c.cfg, trace);
        CHECK(off.digest.size() == steps && off.digest == on.digest);
        CHECK(off.slot_table == on.slot_table);
        CHECK(off.stats.total_lookups == on.stats.total_lookups);
        CHECK(off.stats.total_cold_misses == on.stats.total_cold_misses);
        CHECK(off.stats.promotions_emitted == on.stats.promotions_emitted);
        CHECK(off.digest.front() != off.digest.back() && off.stats.total_cold_misses > steps / 2u);

        // The drive reads every byte that is missing once, and the guesses. Nothing else.
        CHECK(off.stats.lookahead_bytes == 0ULL && off.stats.probation_hits == 0ULL);
        const uint64_t slot = c.cfg.slot_bytes != 0ULL ? c.cfg.slot_bytes
                                                       : ds41::tp::NvmeOffloadSpec::for_world(c.cfg.world).slot_bytes;
        CHECK(off.drive_bytes == off.stats.total_cold_misses * slot);
        CHECK(on.drive_bytes == off.drive_bytes - on.stats.probation_hit_bytes + on.stats.lookahead_bytes);
        CHECK(on.stats.probation_hits > steps / 20u && on.stats.probation_hits <= on.stats.lookahead_issued);
        const bool far = c.cfg.two_layers, w2_ahead = far && c.cfg.slot_bytes == 0ULL;
        CHECK((on.stats.probation_far_hits > 0ULL) == far && (on.stats.lookahead_w2_bytes > 0ULL) == w2_ahead);
        std::printf("    %-10s %llu misses, %llu read ahead, %llu of them used, %.0f of %.0f MiB\n", c.name,
                    static_cast<unsigned long long>(on.stats.total_cold_misses),
                    static_cast<unsigned long long>(on.stats.lookahead_issued),
                    static_cast<unsigned long long>(on.stats.probation_hits),
                    double(on.stats.probation_hit_bytes) / double(kMiB), double(on.stats.lookahead_bytes) / double(kMiB));
    }
}

// ---------------------------------------------------------------------------
void test_gating(int world, uint64_t w13, uint64_t w2) {
    std::printf("[5] W=%d: when a guess may touch the drive\n", world);
    RigConfig cfg{};
    cfg.world = world;
    Rig r(cfg);
    FakeDrive& d = *r.drive;
    CHECK(r.slot_bytes == w13 + w2);
    const auto guess = r.cold(3u, 3u);

    // Not before the request that the hint follows, and not while that request is on the drive.
    d.hold_demand = true;
    r.hint(3u, {guess[0]}, 1u);
    CHECK(stays([&] { return d.guesses() == 0u; }));
    const uint64_t s1 = r.ring(2u, r.cold(2u, 1u));
    CHECK(eventually([&] { return d.demands() > 0u; }));
    CHECK(stays([&] { return d.guesses() == 0u && !r.done(s1); }));
    d.hold_guesses = true;
    d.hold_demand  = false;
    CHECK(eventually([&] { return r.done(s1); }));

    // Then at most 2 MiB at a time, in order, W13 only.
    CHECK(eventually([&] { return d.guesses() == kReadAheadMaxChunks; }));
    CHECK(stays([&] { return d.guesses() == kReadAheadMaxChunks; }));
    CHECK(r.arbiter.inflight_p2_bytes() == 2u * kMiB);
    d.hold_guesses = false;
    CHECK(r.read_ahead(w13));
    CHECK(stays([&] { return d.guesses() == w13 / kReadAheadChunkBytes; }));
    uint64_t at = r.backing.expert_file_offset(3u, guess[0]);
    for (const FakeDrive::Read& rd : d.reads()) {
        if (!rd.guess) continue;
        CHECK(rd.file_offset == at);
        at += rd.len;
    }
    CHECK(at == r.backing.expert_file_offset(3u, guess[0]) + w13);
    CHECK(r.arbiter.inflight_p2_bytes() == 0ULL);
    r.proxy.release_layer_staging(2u, s1);

    // Not while other work has the drive.
    d.forget_reads();
    void (NvmeArbiter::*const enter[])() noexcept = {&NvmeArbiter::enter_prefill, &NvmeArbiter::enter_engram_critical,
                                                     &NvmeArbiter::enter_p0_w13, &NvmeArbiter::enter_demand};
    void (NvmeArbiter::*const leave[])() noexcept = {&NvmeArbiter::exit_prefill, &NvmeArbiter::exit_engram_critical,
                                                     &NvmeArbiter::exit_p0_w13, &NvmeArbiter::exit_demand};
    for (int i = 0; i < 4; ++i) {
        const uint64_t before = r.engine.stats().read_ahead_bytes;
        (r.arbiter.*enter[i])();
        r.hint(10u + uint32_t(i), r.cold(10u + uint32_t(i), 1u));
        CHECK(stays([&] { return d.guesses() == 0u; }));
        (r.arbiter.*leave[i])();
        CHECK(r.read_ahead(before + w13)); // it keeps the hint and starts once the drive is free
        d.forget_reads();
    }

    // Never for an expert in RAM, one that was read ahead already, or a hint that a newer request has overtaken.
    r.hint(20u, {r.cache.layer(20u).eid_of_slot(0u), r.cache.layer(20u).eid_of_slot(1u)});
    CHECK(stays([&] { return d.guesses() == 0u; }));
    r.hint(13u, r.cold(13u, 1u));
    CHECK(stays([&] { return d.guesses() == 0u; }));
    const uint64_t s2 = r.ring(21u, {r.cache.layer(21u).eid_of_slot(0u)});
    CHECK(eventually([&] { return r.done(s2); }));
    r.hint(22u, r.cold(22u, 1u), s2 - 1ULL);
    CHECK(stays([&] { return d.guesses() == 0u; }));

    // A demand read goes out and completes while wrong guesses hang on the drive.
    d.hold_guesses = true;
    r.hint(23u, r.cold(23u, 1u));
    CHECK(eventually([&] { return d.guesses() == kReadAheadMaxChunks; }));
    const auto other = r.cold(23u, 1u, uint16_t(r.cold(23u, 1u)[0] + 1u));
    r.step(23u, other);
    CHECK(d.guesses() == kReadAheadMaxChunks && d.in_flight() == kReadAheadMaxChunks);
    d.hold_guesses = false;
    CHECK(stays([&] { return d.guesses() == kReadAheadMaxChunks; })); // and the old hint is over
    CHECK(eventually([&] { return d.in_flight() == 0u && r.arbiter.inflight_p2_bytes() == 0ULL; }));
    CHECK(!r.proxy.is_faulted() && r.proxy.stats().probation_hits == 0ULL);

    // A request that comes in the middle of a round ends the round: one more chunk does not start.
    d.forget_reads();
    uint64_t late = 0ULL;
    r.arbiter.enter_prefill();
    d.after_next_guess = [&] { late = r.ring(25u, {r.cache.layer(25u).eid_of_slot(0u)}); };
    r.hint(24u, r.cold(24u, 1u));
    r.arbiter.exit_prefill();
    CHECK(eventually([&] { return d.guesses() > 0u && r.doorbell->load_done_seq_acquire() > s2 + 1ULL; }));
    CHECK(stays([&] { return d.guesses() == 1u; }));
    CHECK(r.done(late) && eventually([&] { return d.in_flight() == 0u; }));

    // Slots that served a hit belong to the GPU until it reports the layer done. Two more hints have to share the rest.
    const uint32_t n    = cfg.max_candidates; // half of the slots
    const auto     held = r.cold(30u, n);
    uint64_t landed = r.engine.stats().read_ahead_bytes;
    r.hint(30u, held);
    CHECK(r.read_ahead(landed += n * w13));
    const uint64_t s3 = r.ring(30u, held);
    CHECK(eventually([&] { return r.done(s3); }));
    for (uint32_t l : {31u, 32u}) {
        r.hint(l, r.cold(l, n));
        CHECK(r.read_ahead(landed += n * w13));
        for (uint16_t e : held) {
            CHECK(r.in_probation(30u, e));
            r.check_expert(30u, e);
        }
    }
    r.proxy.release_layer_staging(30u, s3);
    r.step(32u, r.cold(32u, n)); // the second hint is there, the first one made room for it
    CHECK(r.proxy.stats().probation_hits == 2ULL * n);
    r.step(31u, r.cold(31u, n));
    CHECK(r.proxy.stats().probation_hits == 2ULL * n);
}

// ---------------------------------------------------------------------------
void test_hits(int world, uint64_t w13, uint64_t w2) {
    std::printf("[6] W=%d: a hit reads only what is missing\n", world);
    for (PoolBackingMode mode : {PoolBackingMode::HybridCudaMallocHostNuma, PoolBackingMode::DirectHostNumaVmm}) {
        const bool in_place = mode == PoolBackingMode::HybridCudaMallocHostNuma;
        RigConfig cfg{};
        cfg.world = world;
        cfg.mode  = mode;
        cfg.cap   = 6u;
        Rig r(cfg);
        FakeDrive& d = *r.drive;

        // W13 there in full: the demand read is W2 alone, and the GPU gets W13 before W2 has landed.
        const auto a = r.cold(3u, 2u);
        r.hint(3u, {a[0]});
        CHECK(r.read_ahead(w13));
        d.forget_reads();
        d.hold_demand = true;
        const uint64_t s1 = r.ring(3u, {a[0]});
        CHECK(eventually([&] { return r.w13_done(s1); }));
        CHECK(!r.done(s1));
        if (in_place) CHECK(r.in_probation(3u, a[0]));
        d.hold_demand = false;
        CHECK(eventually([&] { return r.done(s1); }));
        r.check_expert(3u, a[0]);
        CHECK(d.bytes() == w2 && d.reads().front().file_offset == r.backing.expert_file_offset(3u, a[0]) + w13);
        r.proxy.release_layer_staging(3u, s1);

        // One hit and one miss in the same layer.
        const uint64_t before = r.engine.stats().read_ahead_bytes;
        const auto b = r.cold(5u, 2u);
        r.hint(5u, {b[1]});
        CHECK(r.read_ahead(before + w13));
        d.forget_reads();
        r.step(5u, b);
        CHECK(d.bytes() == w13 + 2u * w2);

        // Guess still on the drive when the request comes. The missing bytes go out at once in the staging mode; the
        // W13 signal waits for the guess, because the GPU will read those bytes.
        d.hold_guesses = true;
        d.forget_reads();
        const auto c = r.cold(7u, 1u);
        r.hint(7u, c);
        CHECK(eventually([&] { return d.guesses() == kReadAheadMaxChunks; }));
        const uint64_t s2 = r.ring(7u, c);
        if (in_place) CHECK(eventually([&] { return d.demands() == 2u; }));
        CHECK(stays([&] { return !r.w13_done(s2) && !r.done(s2); }));
        CHECK(d.guesses() == kReadAheadMaxChunks);
        d.hold_guesses = false;
        CHECK(eventually([&] { return r.done(s2); }));
        r.check_expert(7u, c[0]);
        CHECK(d.bytes() == r.slot_bytes);

        const Tp2NvmeProxyStats st = r.proxy.stats();
        CHECK(st.probation_hits == 3ULL && st.probation_hit_bytes == 2u * w13 + 2u * kMiB);
        CHECK(!r.proxy.is_faulted() && r.arbiter.inflight_p2_bytes() == 0ULL);
    }
}

// ---------------------------------------------------------------------------
void test_faults_and_teardown(uint64_t w13) {
    std::printf("[7] Failed reads and teardown\n");
    {
        // A failed guess that nobody has asked for costs the guess. The expert is read in full when it is needed.
        Rig r({});
        const auto e = r.cold(3u, 1u);
        r.drive->fail_guesses = 1u;
        r.hint(3u, e);
        CHECK(eventually([&] { return r.engine.stats().read_ahead_failed == 1ULL && r.drive->in_flight() == 0u; }));
        CHECK(stays([&] { return r.drive->guesses() <= kReadAheadMaxChunks + 1u; })); // no endless retry
        r.drive->forget_reads();
        r.step(3u, e);
        CHECK(r.drive->bytes() == r.slot_bytes && r.proxy.stats().probation_hits == 0ULL);
        CHECK(!r.proxy.is_faulted());
        const uint64_t before = r.engine.stats().read_ahead_bytes;
        r.hint(4u, r.cold(4u, 1u));
        CHECK(r.read_ahead(before + w13)); // the predictor goes on
    }
    {
        // One of four chunks fails while the rest still writes to the slot. The next guess goes elsewhere.
        Rig r({});
        r.drive->hold_guesses = true;
        r.drive->fail_guesses = 1u;
        r.hint(3u, r.cold(3u, 1u));
        CHECK(eventually([&] { return r.drive->guesses() == kReadAheadMaxChunks; }));
        r.drive->let_go = 1u;
        CHECK(eventually([&] { return r.engine.stats().read_ahead_failed == 1ULL; }));
        r.hint(4u, r.cold(4u, 1u));
        CHECK(eventually([&] { return r.drive->guesses() == kReadAheadMaxChunks + 1u; }));
        const auto log = r.drive->reads();
        const auto slot_of = [&](const FakeDrive::Read& rd) {
            return static_cast<uint64_t>(rd.dst - r.backing.probation_base) / r.slot_bytes;
        };
        for (uint32_t i = 1u; i < kReadAheadMaxChunks; ++i) CHECK(slot_of(log[i]) == slot_of(log[0]));
        CHECK(slot_of(log.back()) != slot_of(log[0]));
        r.drive->hold_guesses = false;
        CHECK(r.read_ahead(3u * kReadAheadChunkBytes + w13) && !r.proxy.is_faulted());
        r.step(4u, r.cold(4u, 1u));
        CHECK(r.proxy.stats().probation_hits == 1ULL);
    }
    {
        // A failed read that the running layer needs is a drive error like any other: the layer fails.
        Rig r({});
        const auto e = r.cold(3u, 1u);
        r.drive->hold_guesses = true;
        r.drive->fail_guesses = 1u;
        r.hint(3u, e);
        CHECK(eventually([&] { return r.drive->guesses() == kReadAheadMaxChunks; }));
        const uint64_t seq = r.ring(3u, e);
        CHECK(eventually([&] { return r.drive->demands() == 2u; }));
        r.drive->hold_guesses = false;
        CHECK(eventually([&] { return r.done(seq); }));
        CHECK(r.proxy.is_faulted() && r.proxy.fault_code() == NvmeFaultCode::IoError);
        CHECK(r.doorbell->load_fault_acquire() != kTp2FaultNone);
        const uint32_t n = r.drive->guesses();
        r.hint(4u, r.cold(4u, 1u));
        CHECK(stays([&] { return r.drive->guesses() == n; })); // nothing more after a fault
    }
    {
        // Stop with guesses in flight: their memory stays until the drive is done with it.
        Rig r({});
        r.drive->hold_guesses = true;
        r.hint(3u, r.cold(3u, 3u));
        CHECK(eventually([&] { return r.drive->guesses() == kReadAheadMaxChunks; }));
        std::atomic<bool> stopped{false};
        std::thread stopper([&] {
            r.proxy.stop();
            stopped = true;
        });
        CHECK(stays([&] { return !stopped.load(); }));
        r.drive->hold_guesses = false;
        stopper.join();
        CHECK(r.drive->in_flight() == 0u && r.drive->guesses() == kReadAheadMaxChunks);
        CHECK(!r.proxy.is_faulted() && r.arbiter.inflight_p2_bytes() == 0ULL);
        CHECK(r.proxy.start()); // and it can go on
        r.step(5u, r.cold(5u, 2u));
    }
    {
        // Engine shut down under the proxy: no hang, no budget left behind (checked by ~Rig).
        Rig r({});
        r.drive->hold_guesses = true;
        r.hint(3u, r.cold(3u, 1u));
        CHECK(eventually([&] { return r.drive->guesses() == kReadAheadMaxChunks; }));
        r.engine.shutdown();
        r.proxy.stop();
    }
}

// ---------------------------------------------------------------------------
void test_whole_and_second_layer(int world, uint64_t w13, uint64_t w2) {
    std::printf("[8] W=%d: W2 ahead and two layers ahead\n", world);
    RigConfig cfg{};
    cfg.world      = world;
    cfg.whole      = true;
    cfg.two_layers = true;
    Rig r(cfg);
    FakeDrive& d = *r.drive;
    const uint64_t slot = w13 + w2;

    // W13 of the next layer, best guess first, its W2, then W13 of the layer after. No W2 for that one.
    const auto a = r.cold(3u, 2u), b = r.cold(4u, 1u);
    r.hint2(3u, a, b);
    CHECK(r.read_ahead(2u * slot + w13));
    CHECK(stays([&] { return d.bytes() == 2u * slot + w13; }));
    struct Part { uint32_t layer; uint16_t eid; uint64_t from, to; };
    const Part want[] = {{3u, a[0], 0u, w13}, {3u, a[1], 0u, w13}, {3u, a[0], w13, slot}, {3u, a[1], w13, slot}, {4u, b[0], 0u, w13}};
    size_t part = 0u;
    uint64_t at = 0u;
    for (const FakeDrive::Read& rd : d.reads()) {
        CHECK(rd.guess && part < std::size(want));
        const Part& p = want[part];
        CHECK(rd.file_offset == r.backing.expert_file_offset(p.layer, p.eid) + p.from + at);
        at += rd.len;
        CHECK(p.from + at <= p.to); // no chunk holds bytes of both
        if (p.from + at == p.to) { ++part; at = 0u; }
    }
    CHECK(part == std::size(want));
    Tp2NvmeProxyStats st = r.proxy.stats();
    CHECK(st.lookahead_w2_bytes == 2u * w2 && st.lookahead_issued == 3ULL && st.lookahead_far_issued == 1ULL);

    // Everything there: the layer is served without the drive, from the right bytes.
    d.forget_reads();
    r.step(3u, a);
    CHECK(d.reads().empty());
    // The guess for the layer after survives that request, and the next hint goes on where it ended.
    r.hint2(4u, b, {});
    CHECK(eventually([&] { return d.bytes() == w2 && d.in_flight() == 0u; }));
    CHECK(d.reads().front().file_offset == r.backing.expert_file_offset(4u, b[0]) + w13);
    r.step(4u, b);
    CHECK(d.bytes() == w2);
    st = r.proxy.stats();
    CHECK(st.probation_hits == 3ULL && st.probation_far_hits == 1ULL && st.probation_hit_bytes == 3u * slot);

    // W2 still on its way when the request comes: the GPU gets W13 at once and the end of the layer waits for W2.
    d.forget_reads();
    const auto c = r.cold(7u, 1u);
    d.after_next_guess = nullptr;
    d.hold_guesses = true;
    r.hint(7u, c);
    const uint32_t w13_chunks = static_cast<uint32_t>(w13 / kReadAheadChunkBytes);
    d.let_go = w13_chunks;
    CHECK(eventually([&] { return d.guesses() == w13_chunks + kReadAheadMaxChunks; }));
    CHECK(eventually([&] { return d.let_go.load() == 0u; }));
    const uint64_t s1 = r.ring(7u, c);
    CHECK(eventually([&] { return r.w13_done(s1); }));
    CHECK(stays([&] { return !r.done(s1); }));
    CHECK(eventually([&] { return d.demands() > 0u; }));
    d.hold_guesses = false;
    CHECK(eventually([&] { return r.done(s1); }));
    r.check_expert(7u, c[0]);
    CHECK(d.bytes() == slot);
    r.proxy.release_layer_staging(7u, s1);

    // The same, but all of W2 is on its way: nothing is left to submit, and the layer still waits for it.
    d.forget_reads();
    const auto e = r.cold(9u, 1u);
    const uint32_t all = static_cast<uint32_t>(slot / kReadAheadChunkBytes);
    d.hold_guesses = true;
    r.hint(9u, e);
    d.let_go = all - 2u;
    CHECK(eventually([&] { return d.guesses() == all && d.let_go.load() == 0u; }));
    const uint64_t s2 = r.ring(9u, e);
    CHECK(eventually([&] { return r.w13_done(s2); }));
    CHECK(stays([&] { return !r.done(s2) && d.demands() == 0u; }));
    d.hold_guesses = false;
    CHECK(eventually([&] { return r.done(s2); }));
    r.check_expert(9u, e[0]);
    r.proxy.release_layer_staging(9u, s2);

    // A failed W2 chunk ends that guess only; the reads behind it go on.
    d.forget_reads();
    const auto f = r.cold(11u, 1u), g = r.cold(12u, 1u);
    d.hold_guesses = true;
    r.hint2(11u, f, g);
    d.let_go = w13_chunks;
    CHECK(eventually([&] { return d.guesses() == w13_chunks + kReadAheadMaxChunks && d.let_go.load() == 0u; }));
    const uint64_t failed = r.engine.stats().read_ahead_failed;
    d.fail_guesses = 1u; // the next chunk that is submitted
    d.hold_guesses = false;
    CHECK(eventually([&] { return r.engine.stats().read_ahead_failed == failed + 1u && d.in_flight() == 0u; }));
    CHECK(eventually([&] {
        const auto log = d.reads();
        return std::any_of(log.begin(), log.end(), [&](const FakeDrive::Read& rd) {
            return rd.file_offset == r.backing.expert_file_offset(12u, g[0]) + w13 - kReadAheadChunkBytes;
        });
    }));
    r.step(11u, f);
    r.step(12u, g);

    // A guess of the current plan never loses its slot to another guess of that plan, however old its bytes are.
    const uint32_t n = cfg.max_candidates;
    const auto old = r.cold(20u, 1u);
    uint64_t landed = r.engine.stats().read_ahead_bytes;
    r.hint2(19u, {}, old);
    CHECK(r.read_ahead(landed += w13));
    for (uint32_t l : {25u, 27u}) { // fill the other slots with younger guesses that nobody will use
        r.hint2(l, {}, r.cold(l + 1u, l == 25u ? n : n - 1u));
        CHECK(r.read_ahead(landed += uint64_t(l == 25u ? n : n - 1u) * w13));
    }
    std::vector<uint16_t> plan = r.cold(20u, n - 1u, uint16_t(old[0] + 1u));
    plan.push_back(old[0]); // last in the plan, first in line for eviction
    r.hint(20u, plan);
    CHECK(r.read_ahead(landed += uint64_t(n - 1u) * slot + w2));
    CHECK(stays([&] { return r.engine.stats().read_ahead_bytes == landed && d.in_flight() == 0u; })); // W13 not read again
    CHECK(!r.proxy.is_faulted());

    // Marked guesses for a layer that does not exist are dropped.
    d.forget_reads();
    r.hint2(kNumLayers - 1u, {}, {5u});
    CHECK(stays([&] { return d.reads().empty(); }));
}

// ---------------------------------------------------------------------------
void test_tail(int world, bool compact) {
    const uint64_t raw_slot = ds41::tp::NvmeOffloadSpec::for_world(world).slot_bytes;
    const ds41::tp::ExpertBlobForm form = ds41::tp::expert_blob_form(
        compact ? ds41::tp::compact_slot_layout(world == 1 ? ds41::kInter1 : ds41::kInter2).stride_bytes : raw_slot);
    const uint64_t w13 = form.w13_block_bytes, w2 = form.w2_block_bytes;
    CHECK(form.valid() && form.compact == compact);
    std::printf("[9] W=%d, %s experts: guesses behind the end of a demand read, with more chunks in flight\n", world,
                compact ? "compact" : "raw");
    CHECK(!resolve_read_ahead_tail(nullptr) && !resolve_read_ahead_tail("x") && !resolve_read_ahead_tail("0"));
    CHECK(resolve_read_ahead_tail("1"));

    for (const bool tail : {false, true}) {
        RigConfig cfg{};
        cfg.world = world;
        cfg.slot_bytes = form.slot_bytes;
        cfg.tail  = tail;
        Rig r(cfg);
        FakeDrive& d = *r.drive;
        d.hold_guesses = d.hold_demand = true;

        // Three misses: W13 of all of them, then W2. The hint for the next layer is there from the start.
        const auto a = r.cold(3u, 3u), b = r.cold(4u, 2u);
        const uint64_t seq = r.doorbell->load_req_seq_acquire() + 1ULL;
        r.hint(4u, b, seq);
        const uint64_t s1 = r.ring(3u, a);
        CHECK(s1 == seq && eventually([&] { return d.demands() == 6u; }));
        CHECK(stays([&] { return d.guesses() == 0u && !r.w13_done(s1); }));
        d.let_demand = 3u;
        CHECK(eventually([&] { return r.w13_done(s1); }));
        // 18 MiB of W2 are missing at W=1, 9 MiB at W=2: too early. With 6 MiB left the drive takes more work.
        CHECK(stays([&] { return d.guesses() == 0u && !r.done(s1); }));
        d.let_demand = world == 1 ? 2u : 1u;
        if (tail) CHECK(eventually([&] { return d.guesses() == 8u; }));
        CHECK(stays([&] { return d.guesses() == (tail ? 8u : 0u) && !r.done(s1); }));
        CHECK(r.arbiter.inflight_p2_bytes() == (tail ? 8u * kReadAheadChunkBytes : 0u));
        // A chunk that lands makes room for the next one, also before the demand read is complete.
        if (tail) {
            d.let_go = 2u;
            CHECK(eventually([&] { return d.guesses() == 10u; }));
            CHECK(!r.done(s1));
        }
        // The demand read does not wait for any of them.
        d.hold_demand = false;
        CHECK(eventually([&] { return r.done(s1); }));
        for (uint16_t e : a) r.check_expert(3u, e);
        CHECK(eventually([&] { return d.guesses() == (tail ? 10u : 4u); }));
        d.hold_guesses = false;
        CHECK(r.read_ahead(2u * w13));
        r.proxy.release_layer_staging(3u, s1);
        d.forget_reads();
        r.step(4u, b);
        CHECK(d.bytes() == 2u * w2 && r.proxy.stats().probation_hits == 2ULL);

        // A hint that comes while the end of the read is on its way counts as well, one for a later request does not.
        d.hold_demand = true;
        d.forget_reads();
        const auto c = r.cold(7u, 1u), e = r.cold(8u, 1u);
        const uint64_t s2 = r.ring(7u, c);
        CHECK(eventually([&] { return d.demands() == 2u; }));
        d.let_demand = 1u;
        CHECK(eventually([&] { return r.w13_done(s2); }));
        r.hint(8u, e, s2 + 1ULL);
        CHECK(stays([&] { return d.guesses() == 0u; }));
        r.hint(8u, e, s2);
        // No engine statistics while a demand read is open: they wait for it.
        CHECK(tail ? eventually([&] { return d.guesses() == (w13 + kReadAheadChunkBytes - 1u) / kReadAheadChunkBytes; })
                   : stays([&] { return d.guesses() == 0u; }));
        // Not while Engram needs the drive.
        r.arbiter.enter_engram_critical();
        CHECK(eventually([&] { return d.in_flight() == 1u; })); // W2 of the demand read
        const uint32_t n = d.guesses();
        CHECK(stays([&] { return d.guesses() == n; }));
        r.arbiter.exit_engram_critical();
        d.hold_demand = false;
        CHECK(eventually([&] { return r.done(s2); }));
        r.check_expert(7u, c[0]);
        r.proxy.release_layer_staging(7u, s2);
        r.step(8u, e);

        // A guess that fails behind the demand read costs the guess only.
        d.hold_demand = true;
        const uint64_t failed = r.engine.stats().read_ahead_failed;
        const auto f = r.cold(10u, 1u), g = r.cold(11u, 1u);
        const uint64_t s3 = r.ring(10u, f);
        d.fail_guesses = tail ? 1u : 0u;
        r.hint(11u, g, s3);
        d.let_demand = 1u;
        CHECK(eventually([&] { return r.w13_done(s3); }));
        if (tail) CHECK(eventually([&] { return d.fail_guesses.load() == 0u && d.in_flight() == 1u; }));
        d.hold_demand = false;
        CHECK(eventually([&] { return r.done(s3); }));
        CHECK(eventually([&] { return r.engine.stats().read_ahead_failed == failed + (tail ? 1u : 0u); }));
        r.check_expert(10u, f[0]);
        r.proxy.release_layer_staging(10u, s3);
        r.step(11u, g);
        CHECK(!r.proxy.is_faulted());
        CHECK(eventually([&] { return d.in_flight() == 0u && r.arbiter.inflight_p2_bytes() == 0ULL; }));
    }
}

} // namespace

int main(int argc, char** argv) {
    const uint32_t steps = argc > 1 ? static_cast<uint32_t>(std::atoi(argv[1])) : 5000u;
    std::printf("test_waveD_router_pred_host\n");
    test_config();
    test_router_math();
    test_hint_line();
    test_same_residency(steps);
    test_gating(1, 12u * kMiB, 6u * kMiB);
    test_gating(2, 6u * kMiB, 3u * kMiB);
    test_hits(1, 12u * kMiB, 6u * kMiB);
    test_hits(2, 6u * kMiB, 3u * kMiB);
    test_faults_and_teardown(12u * kMiB);
    test_whole_and_second_layer(1, 12u * kMiB, 6u * kMiB);
    test_whole_and_second_layer(2, 6u * kMiB, 3u * kMiB);
    for (const bool compact : {false, true}) {
        test_tail(1, compact);
        test_tail(2, compact);
    }
    std::printf("PASS (%d checks)\n", g_checks.load());
    return 0;
}
