// The expert stream of a prefill (ds41_tp2_prefill_stream.hpp) around a drive and a GPU that finish whenever they like:
// every wave gets the bytes of its experts and keeps them until it is done, and nothing can stall.
#include "ds41_tp2_prefill_wave_lm.cuh"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>

namespace {
using namespace ds41::tp2;
namespace wl = ds41::tp2_wave_lm;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

constexpr uint64_t kRaw     = kExpbTp2Geometry.slot_bytes;
constexpr uint64_t kCompact = compact_slot_layout(kExpbTp2Geometry).stride_bytes;
uint64_t           g_slot   = kRaw; // one expert in the file
constexpr uint64_t kWord = 64u * 1024u;              // one word per 64 KiB says which byte of the file this is

uint64_t offset_of(uint32_t layer, uint16_t eid) {
    return kTmaAlignBytes + (static_cast<uint64_t>(layer) * 384u + (eid * 7u) % 384u) * g_slot;
}

// Completes its requests in random order, a few per poll.
class LazyDrive final : public INvmeUringBackend {
public:
    explicit LazyDrive(uint32_t seed) : rng_(seed) {}
    std::atomic<int> fail_after{-1};

    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>& bufs, int) override {
        entries_ = cfg.ring_entries;
        bufs_ = bufs;
        open_ = true;
        return true;
    }
    void     close_ring() noexcept override { open_ = false; }
    bool     is_open() const noexcept override { return open_; }
    bool     has_registered_files() const noexcept override { return false; }
    uint32_t ring_entries() const noexcept override { return entries_; }
    bool submit_sqes(const UringReadSqe* s, uint32_t n, NvmeFaultCode& fault) override {
        fault = NvmeFaultCode::None;
        for (uint32_t i = 0u; i < n; ++i) {
            const auto* base = static_cast<const uint8_t*>(bufs_[s[i].buf_index].base);
            const auto* dst  = static_cast<const uint8_t*>(s[i].dst);
            CHECK(dst >= base && dst + s[i].len <= base + bufs_[s[i].buf_index].bytes);
            flying_.push_back(s[i]);
        }
        return true;
    }
    bool poll_cqes(uint32_t max, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        out.clear();
        fault = NvmeFaultCode::None;
        for (uint32_t n = static_cast<uint32_t>(rng_() % 4u); n > 0u && out.size() < max && !flying_.empty(); --n) land(out);
        return true;
    }
    bool wait_cqes(uint32_t want, bool, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        out.clear();
        fault = NvmeFaultCode::None;
        while (out.size() < want && !flying_.empty()) land(out);
        return true;
    }
    size_t in_flight() const { return flying_.size(); }

private:
    void land(std::vector<UringCqe>& out) {
        const size_t i = rng_() % flying_.size();
        const UringReadSqe s = flying_[i];
        flying_.erase(flying_.begin() + static_cast<std::ptrdiff_t>(i));
        const bool bad = fail_after.load() >= 0 && fail_after.fetch_sub(1) == 0;
        for (uint64_t b = 0u; !bad && b < s.len; b += kWord) {
            const uint64_t at = s.file_offset + b;
            std::memcpy(static_cast<uint8_t*>(s.dst) + b, &at, 8u);
        }
        out.push_back({s.user_data, bad ? -5 : static_cast<int32_t>(s.len)});
    }
    std::mt19937                   rng_;
    std::vector<RegisteredBufDesc> bufs_;
    std::vector<UringReadSqe>      flying_;
    uint32_t                       entries_ = 0u;
    bool                           open_ = false;
};

bool holds(const uint8_t* ref, uint32_t layer, uint16_t eid) {
    if (slot_ref_is_compact(ref) != (g_slot == kCompact)) return false;
    const uint8_t* const p = slot_ref_address(ref);
    for (uint64_t b = 0u; b < g_slot; b += kWord) {
        uint64_t v = 0ULL;
        std::memcpy(&v, p + b, 8u);
        if (v != offset_of(layer, eid) + b) return false;
    }
    return true;
}

struct Rig {
    Tp2HostNumaSlab    slab, pad;
    Tp2NvmeUringEngine engine;
    LazyDrive*         drive = nullptr;
    PrefillStream      stream;
    std::atomic<uint64_t> gpu_done{0ULL};

    Rig(uint32_t slots, uint32_t seed, bool thread, uint32_t window = kStreamWindowBytes / kStreamChunkBytes) {
        CHECK(slab.alloc(slots * g_slot, true) && pad.alloc(kPageBytes, true));
        auto d = std::make_unique<LazyDrive>(seed);
        drive = d.get();
        Tp2NvmeEngineConfig c{};
        c.read_ahead_chunk_bytes = kStreamChunkBytes;
        c.read_ahead_chunks      = window;
        c.read_ahead_budget      = false;
        CHECK(engine.init(c, std::move(d), {{slab.data(), slab.alloc_bytes()}, {pad.data(), pad.alloc_bytes()}}, 1u, pad.data()));
        PrefillStream::Config s{};
        for (uint32_t i = 0u; i < slots; ++i) s.slots.push_back({slab.bytes_ptr() + i * g_slot, 0u});
        s.slot_bytes  = g_slot;
        s.file_offset = offset_of;
        s.wave_done   = [this](uint64_t w) { return w <= gpu_done.load(); };
        CHECK(stream.init(std::move(s), &engine, thread));
    }
    ~Rig() { stream.shutdown(); }
};

struct Running {
    uint64_t id;
    uint32_t layer;
    std::vector<std::pair<const uint8_t*, uint16_t>> reads;
};

// Prefills of random layers. `gpu_lag`: how slowly the GPU finishes, in rounds.
void random_layers(uint32_t seed, uint32_t slots, bool thread) {
    std::mt19937 rng(seed);
    Rig rig(slots, seed, thread, 1u + rng() % 16u);
    std::deque<Running> gpu;
    const auto finish = [&](uint64_t upto) {
        while (!gpu.empty() && gpu.front().id <= upto) {
            for (const auto& [p, e] : gpu.front().reads) CHECK(holds(p, gpu.front().layer, e)); // untouched to the end
            rig.gpu_done.store(gpu.front().id);
            gpu.pop_front();
        }
    };
    const StreamWaveRule rule{1u + rng() % (slots / 2u), 1u};
    const StreamWaveRule used{rule.full, 1u + static_cast<uint32_t>(rng() % rule.full)};
    for (int pass = 0; pass < 3; ++pass) {
        for (uint32_t layer = 0u; layer < 12u; ++layer) {
            const uint32_t cold_pct = rng() % 80u, use_pct = 20u + rng() % 81u;
            std::vector<uint16_t> needed, guess;
            for (uint16_t e = 0u; e < 384u; ++e) {
                if (rng() % 100u < cold_pct && rng() % 100u < use_pct) needed.push_back(e);
                if (rng() % 100u < 30u) guess.push_back(e);
            }
            rig.stream.begin_layer(static_cast<int>(layer), needed);
            if (layer + 1u < 12u && rng() % 4u != 0u) rig.stream.guess(static_cast<int>(layer + 1u), guess);
            std::vector<uint16_t> seeds; // copied out after the end of a coarser wave
            for (const uint16_t e : needed) {
                if (seeds.size() < slots / 5u && rng() % 6u == 0u) seeds.push_back(e);
            }
            size_t seeded = 0u;
            std::vector<const uint8_t*> seed_ptr(seeds.size(), nullptr);
            for (size_t at = 0u; at < needed.size();) {
                if (!thread) { // the GPU of a test without threads moves here
                    for (int i = 0; i < 40; ++i) rig.stream.pump();
                    if (rng() % 2u) finish(gpu.empty() ? 0ULL : gpu.front().id);
                }
                // An idle GPU is what lets a small wave go, so the GPU has to end while the sweep waits.
                if (rng() % 3u == 0u || !thread) finish(~0ULL);
                std::thread later;
                if (thread && !gpu.empty()) {
                    later = std::thread([&] {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                        finish(~0ULL);
                    });
                }
                const uint32_t n = rig.stream.next_wave(at, used);
                if (later.joinable()) later.join();
                CHECK(n > 0u && n <= used.full && at + n <= needed.size());
                Running w{rig.stream.next_id(), layer, {}};
                for (size_t i = at; i < at + n; ++i) {
                    const uint8_t* p = rig.stream.slot_ref(static_cast<int>(layer), needed[i]);
                    CHECK(p != nullptr && holds(p, layer, needed[i]));
                    w.reads.push_back({p, needed[i]});
                    for (size_t s = 0u; s < seeds.size(); ++s) {
                        if (seeds[s] == needed[i]) seed_ptr[s] = p;
                    }
                }
                if (w.id >= 2u) finish(w.id - 2u); // the caller waits for the tables of that wave
                const bool last = at + n == needed.size();
                for (; seeded < seeds.size(); ++seeded) {
                    if (!last && (seeds[seeded] / 48u + 1u) * 48u > needed[at + n]) break;
                    CHECK(seed_ptr[seeded] == rig.stream.slot_ref(static_cast<int>(layer), seeds[seeded]));
                    CHECK(holds(seed_ptr[seeded], layer, seeds[seeded]));
                    w.reads.push_back({seed_ptr[seeded], seeds[seeded]});
                    rig.stream.release_hold(static_cast<int>(layer), seeds[seeded]);
                }
                const std::vector<uint16_t> hold(seeds.begin() + static_cast<std::ptrdiff_t>(seeded), seeds.end());
                CHECK(rig.stream.launched(w.id, at, n, hold, [] { return true; }));
                gpu.push_back(std::move(w));
                at += n;
            }
            CHECK(seeded == seeds.size());
        }
        finish(~0ULL);
        CHECK(rig.stream.drain());
        CHECK(rig.drive->in_flight() == 0u);
    }
}

void a_right_guess_is_read_once() {
    Rig rig(16u, 3u, false);
    rig.stream.begin_layer(4, {});
    rig.stream.guess(5, {1, 2, 3, 9, 11});
    for (int i = 0; i < 200; ++i) rig.stream.pump();
    CHECK(rig.stream.stats().read == 5u);
    rig.stream.begin_layer(5, {2, 9, 11, 20});
    CHECK(rig.stream.stats().guess_used == 3u && rig.stream.stats().dropped == 2u);
    CHECK(rig.stream.next_wave(0u, {4u, 3u}) >= 3u);
    for (int i = 0; i < 200; ++i) rig.stream.pump();
    CHECK(rig.stream.stats().read == 6u);
}

void a_failed_read_ends_the_sweep() {
    for (const bool thread : {false, true}) {
        Rig rig(8u, 5u, thread);
        rig.drive->fail_after.store(5);
        rig.stream.begin_layer(0, {1, 2, 3, 4, 5, 6});
        uint32_t n = 1u;
        for (size_t at = 0u; at < 6u && n > 0u; at += n) {
            n = rig.stream.next_wave(at, {1u, 1u});
            if (n > 0u) CHECK(rig.stream.launched(rig.stream.next_id(), at, n, {}, [] { return true; }));
            rig.gpu_done.store(rig.stream.next_id() - 1u);
        }
        CHECK(n == 0u && rig.stream.failed() && !rig.stream.drain());
    }
}

void waves_cover_every_expert() {
    std::mt19937 rng(11u);
    std::array<bool, wl::kNumExperts> resident{}, active{};
    for (auto& r : resident) r = rng() % 3u != 0u;
    for (auto& a : active) a = rng() % 5u != 0u;
    const auto plan = wl::plan_ascending_eid_waves(resident, active, 40);
    std::vector<uint16_t> want, got, want_cold, got_cold;
    for (const auto& w : plan.waves) {
        const auto same = wl::make_eid_wave(resident, active, w.wave_idx, w.e_lo, w.e_hi);
        CHECK(same.active_eids == w.active_eids && same.active_cold_eids == w.active_cold_eids && same.hot_eids == w.hot_eids);
        want.insert(want.end(), w.active_eids.begin(), w.active_eids.end());
    }
    for (int lo = 0, i = 0; lo < wl::kNumExperts; ++i) {
        const int hi = std::min(wl::kNumExperts, lo + 1 + static_cast<int>(rng() % 60u));
        const auto w = wl::make_eid_wave(resident, active, i, lo, hi);
        got.insert(got.end(), w.active_eids.begin(), w.active_eids.end());
        lo = hi;
    }
    CHECK(want == got);
}
} // namespace

int main() {
    waves_cover_every_expert();
    for (const uint64_t slot : {kRaw, kCompact}) {
        g_slot = slot;
        a_right_guess_is_read_once();
        a_failed_read_ends_the_sweep();
        for (uint32_t seed = 1u; seed <= 24u; ++seed) random_layers(seed, 6u + seed, false);
        for (uint32_t seed = 1u; seed <= 8u; ++seed) random_layers(100u + seed, 8u + 3u * seed, true);
    }
    std::puts("test_tp2_prefill_stream_host: ok");
}
