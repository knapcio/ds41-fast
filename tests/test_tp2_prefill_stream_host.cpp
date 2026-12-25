// The expert stream of a prefill (ds41_tp2_prefill_stream.hpp) around a drive and a GPU that finish whenever they like:
// every wave gets the bytes of its experts and keeps them until it is done, and nothing can stall.
#include "ds41_tp2_idle_load.hpp"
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
    uint32_t         asked = 0u; // requests so far
    bool             stuck = false;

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
            ++asked;
        }
        return true;
    }
    bool poll_cqes(uint32_t max, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        out.clear();
        fault = NvmeFaultCode::None;
        for (uint32_t n = stuck ? 2u : static_cast<uint32_t>(rng_() % 4u); n > 0u && out.size() < max && flying_.size() > stuck; --n) land(out);
        return true;
    }
    bool wait_cqes(uint32_t want, bool, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        out.clear();
        fault = NvmeFaultCode::None;
        while (out.size() < want && flying_.size() > stuck) land(out);
        return true;
    }
    size_t in_flight() const { return flying_.size(); }

private:
    void land(std::vector<UringCqe>& out) {
        const size_t i = stuck + rng_() % (flying_.size() - stuck); // the first one never lands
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
    std::atomic<bool>     front_done{true};

    Rig(uint32_t slots, uint32_t seed, bool thread, uint32_t window = kStreamWindowBytes / kStreamChunkBytes,
        uint32_t timeout_ms = kDefaultEnterTimeoutMs) {
        CHECK(slab.alloc(slots * g_slot, true) && pad.alloc(kPageBytes, true));
        auto d = std::make_unique<LazyDrive>(seed);
        drive = d.get();
        Tp2NvmeEngineConfig c{};
        c.read_ahead_chunk_bytes = kStreamChunkBytes;
        c.read_ahead_chunks      = window;
        c.read_ahead_budget      = false;
        c.backend_cfg.enter_timeout_ms = timeout_ms;
        CHECK(engine.init(c, std::move(d), {{slab.data(), slab.alloc_bytes()}, {pad.data(), pad.alloc_bytes()}}, 1u, pad.data()));
        PrefillStream::Config s{};
        for (uint32_t i = 0u; i < slots; ++i) s.slots.push_back({slab.bytes_ptr() + i * g_slot, 0u});
        s.slot_bytes  = g_slot;
        s.file_offset = offset_of;
        s.wave_done   = [this](uint64_t w) { return w <= gpu_done.load(); };
        s.front_done  = [this] { return front_done.load(); };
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
    const StreamWaveRule rule{1u + static_cast<uint32_t>(rng() % (slots / 2u)), 1u};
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

// The GPU still computes what comes before the first wave. A full wave queues up behind it, a small one would only cost
// kernel launches.
void a_small_wave_waits_for_the_work_in_front() {
    Rig rig(16u, 3u, true);
    rig.front_done = false;
    std::vector<uint16_t> needed;
    for (uint16_t e = 0u; e < 12u; ++e) needed.push_back(e);
    rig.stream.begin_layer(7, needed);
    CHECK(rig.stream.next_wave(0u, {8u, 2u}) == 8u && !rig.front_done);
    std::vector<uint16_t> more(20u);
    for (uint16_t e = 0u; e < 20u; ++e) more[e] = static_cast<uint16_t>(100u + e);
    CHECK(rig.stream.launched(rig.stream.next_id(), 0u, 8u, {}, [] { return true; }));
    rig.gpu_done.store(1u);
    rig.stream.begin_layer(8, more); // 16 slots, so the layer cannot be complete
    std::atomic<bool> opened{false};
    std::thread gpu([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        opened = true;
        rig.front_done = true;
    });
    CHECK(rig.stream.next_wave(0u, {17u, 2u}) >= 2u && opened);
    gpu.join();
}

// A chunk in parts: every row once, and each part keeps the kernel of the whole chunk.
void a_split_chunk_has_every_row_once() {
    for (const int rows : {4096, 8192, 12288, 16384}) for (int rank = 0; rank < 2; ++rank) {
        const int own = rows / 2, first = rank * own;
        CHECK(wl::shared_split_ok(rows, first, own));
        std::vector<int> seen(static_cast<size_t>(rows), 0);
        for (int r = first; r < first + own; ++r) ++seen[static_cast<size_t>(r)];
        for (const auto& run : wl::rows_outside(rows, first, own)) {
            for (int r = run.first; r < run.first + run.rows; ++r) ++seen[static_cast<size_t>(r)];
        }
        CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    }
    const auto all = wl::rows_outside(1000, 0, 0); // nothing ran before
    CHECK(all[0].rows == 0 && all[1].first == 0 && all[1].rows == 1000);
    CHECK(!wl::shared_split_ok(4095, 0, 2048) && !wl::shared_split_ok(4000, 2000, 2000));
    CHECK(!wl::shared_split_ok(8192, 1024, 4096) && !wl::shared_split_ok(8192, 0, 8192));
    CHECK(wl::shared_split_ok(4097, 2048, 2049) && wl::shared_split_ok(5000, 0, 2500));
}

// The mHC step behind the reduce-scatter: every row once, only rows whose sum is complete, whole tiles of the kernel.
void a_step_behind_the_reduce_scatter_takes_summed_rows_once() {
    constexpr int kH = 5120;
    for (const size_t round : {size_t(12) << 20, size_t(4) << 20, size_t(1) << 20, size_t(4100) * 4u}) {
        for (const int rows : {8192, 8189, 4096, 1270, 300, 17}) {
            const size_t step = round / sizeof(float), all = static_cast<size_t>(rows) * kH;
            int taken = 0, parts = 0;
            for (size_t done = step; done < all; done += step) {
                const auto run = wl::rows_arrived(done, kH, taken, rows);
                CHECK(run.first == taken && run.rows >= 0);
                if (run.rows == 0) continue;
                CHECK(run.first % wl::kMhcTileRows == 0 && run.rows >= wl::kMhcBehindMinRows);
                CHECK(static_cast<size_t>(run.first + run.rows) * kH <= done);
                CHECK((run.first + run.rows) % wl::kMhcTileRows == 0 || run.first + run.rows == rows);
                taken += run.rows;
                ++parts;
            }
            CHECK(taken <= rows && (taken == rows || taken % wl::kMhcTileRows == 0));
            if (round == size_t(12) << 20 && rows == 8192) CHECK(parts == 13 && rows - taken == 208);
        }
    }
    // The padding behind the last row is summed as well, and it is no row.
    CHECK(wl::rows_arrived(size_t(8192) * kH, kH, 7680, 8189).rows == 509);
}

void a_failed_read_ends_the_sweep() {
    for (const bool thread : {false, true}) for (const bool hook : {false, true}) {
        Rig rig(8u, 5u, thread);
        if (hook) rig.stream.fail_next_read();
        else      rig.drive->fail_after.store(5);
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

// After a failed read that nobody needed, the stream starts from the beginning and reads the right bytes.
void a_reset_takes_back_a_failed_read() {
    for (const bool thread : {false, true}) for (const bool hook : {false, true}) for (int late = 0; late < 2; ++late) {
        Rig rig(8u, 15u, thread);
        const auto read = [&](int layer, const std::vector<uint16_t>& eids) {
            const auto n = static_cast<uint32_t>(eids.size());
            rig.stream.begin_layer(layer, eids);
            if (rig.stream.next_wave(0u, {n, n}) != n) return false;
            for (const uint16_t e : eids) CHECK(holds(rig.stream.slot_ref(layer, e), static_cast<uint32_t>(layer), e));
            const uint64_t id = rig.stream.next_id();
            CHECK(rig.stream.launched(id, 0u, n, {}, [] { return true; }));
            rig.gpu_done.store(id);
            return true;
        };
        if (late) CHECK(read(1, {4, 5}) && rig.stream.reset()); // also without a failure
        if (hook) rig.stream.fail_next_read();
        else      rig.drive->fail_after.store(3);
        CHECK(!read(2, {1, 2, 3, 9}) && rig.stream.failed());
        CHECK(rig.stream.reset() && !rig.stream.failed() && rig.drive->in_flight() == 0u && !rig.engine.is_faulted());
        for (const uint16_t e : {1, 2, 3, 9}) CHECK(rig.stream.slot_ref(2, e) == nullptr);
        for (int layer = 3; layer < 9; ++layer) CHECK(read(layer, {1, 2, 3, 9, 20, 21, 22, 23}));
        CHECK(rig.stream.finish_reads() && rig.stream.drain());
    }
    // The ring is dead, or a read does not come back: the drive may still write, so the stream stays failed.
    for (const bool stuck : {false, true}) {
        Rig rig(8u, 16u, false, 4u, /*timeout_ms=*/30u);
        rig.drive->stuck = stuck;
        rig.stream.begin_layer(0, {1, 2});
        rig.stream.pump();
        if (!stuck) rig.engine.force_fault(NvmeFaultCode::IoError);
        CHECK(!rig.stream.reset() && rig.stream.failed() && !rig.stream.reset() && !rig.stream.drain());
    }
}

// DS41_TP2_IDLE_LOAD takes a whole piece at once. Every piece has to fit, also into the smallest stream there is.
void an_idle_load_fits_into_every_stream() {
    for (const bool thread : {false, true}) for (const uint32_t slots : {PrefillStream::kMinSlots, 6u, 8u, 20u}) {
        Rig rig(slots, 17u, thread);
        ds41::tp2_idle::IdleLoad load;
        load.init(ds41::tp2_idle::kPerLayer, rig.stream.slot_count());
        const std::array<bool, kNumExperts> one{true};
        load.note_prompt(0u, one.data(), 10);
        (void)load.wait_ms(1u, 0u);
        CHECK(load.wait_ms(1u, 1000000000ULL) == 0u);
        uint32_t next[3] = {};
        while (load.layer() < 3u) {
            const uint32_t layer = load.layer(), n = load.piece();
            std::vector<uint16_t> need;
            for (uint32_t i = 0u; i < n; ++i) need.push_back(static_cast<uint16_t>(3u * next[layer]++));
            rig.stream.begin_layer(static_cast<int>(layer), need);
            CHECK(rig.stream.next_wave(0u, {n, n}) == n);
            for (const uint16_t e : need) CHECK(holds(rig.stream.slot_ref(static_cast<int>(layer), e), layer, e));
            const uint64_t id = rig.stream.next_id();
            CHECK(rig.stream.launched(id, 0u, n, {}, [] { return true; }));
            rig.gpu_done.store(id);
            CHECK(rig.stream.reset());
            load.loaded(n);
        }
        for (const uint32_t n : next) CHECK(n == ds41::tp2_idle::kPerLayer);
    }
}

// A read ahead that no layer takes fails after the last wave. The prefill has to see it before it ends.
void a_failed_unused_read_fails_the_prefill() {
    for (const bool thread : {false, true}) for (const bool hook : {false, true}) {
        Rig rig(16u, 6u, thread);
        rig.stream.begin_layer(38, {});
        if (hook) {
            CHECK(rig.stream.start_unused_read_that_fails(39, 7u));
        } else {
            rig.drive->fail_after.store(0);
            rig.stream.guess(39, {7});
            for (int i = 0; !thread && i < 4 && rig.stream.stats().guessed == 0u; ++i) rig.stream.pump();
            while (thread && rig.stream.stats().guessed == 0u) std::this_thread::yield();
        }
        rig.stream.begin_layer(39, {}); // every expert of layer 39 is resident
        CHECK(!rig.stream.finish_reads() && rig.stream.failed() && rig.stream.ready());
        rig.stream.shutdown(); // the next start of the runtime may do without the stream
        CHECK(!rig.stream.failed() && !rig.stream.ready());
    }
}

void the_end_of_a_prefill_waits_for_the_drive_only() {
    for (const bool thread : {false, true}) {
        Rig rig(16u, 9u, thread);
        rig.stream.begin_layer(39, {3, 4});
        CHECK(rig.stream.next_wave(0u, {2u, 2u}) == 2u);
        CHECK(rig.stream.launched(rig.stream.next_id(), 0u, 2u, {}, [] { return true; })); // still on the GPU below
        rig.stream.guess(40, {1, 2, 5, 6, 7, 8});
        CHECK(rig.stream.finish_reads() && rig.drive->in_flight() == 0u);
        CHECK(rig.stream.slot_ref(39, 3) != nullptr && rig.stream.slot_ref(40, 1) == nullptr);
        rig.gpu_done.store(1u);
        CHECK(rig.stream.drain());
    }
}

// A guess that turns out wrong asks the drive for nothing more, and its slot is free only when its reads have landed.
void a_dropped_guess_stops_reading() {
    Rig rig(8u, 4u, false, /*window=*/1u);
    rig.stream.begin_layer(1, {});
    rig.stream.guess(2, {50});
    while (rig.drive->asked == 0u) rig.stream.pump();
    CHECK(rig.drive->asked == 1u && g_slot > kStreamChunkBytes);
    rig.stream.begin_layer(2, {60});
    while (rig.stream.next_wave(0u, {1u, 1u}) == 0u) {}
    CHECK(rig.drive->asked == 1u + (g_slot + kStreamChunkBytes - 1u) / kStreamChunkBytes);
    CHECK(rig.stream.stats().read == 1u && !rig.stream.failed());
    // The same expert again, now needed: read from the start.
    CHECK(rig.stream.launched(1u, 0u, 1u, {}, [] { return true; }));
    rig.gpu_done.store(1u);
    rig.stream.begin_layer(2, {50});
    CHECK(rig.stream.next_wave(0u, {1u, 1u}) == 1u && holds(rig.stream.slot_ref(2, 50), 2u, 50u));
}

// The same layer again while the GPU still reads the slots of its last wave: they come back, so every expert is read again.
void the_same_layer_twice_reads_twice() {
    for (const bool thread : {false, true}) for (const bool gpu_done : {false, true}) {
        Rig rig(8u, 12u, thread);
        for (uint64_t pass = 1u; pass <= 2u; ++pass) {
            if (gpu_done) rig.gpu_done.store(pass - 1u); // done, but the reader may not have seen it yet
            rig.stream.begin_layer(3, {4, 5});
            if (!gpu_done && pass == 2u) {
                CHECK(rig.stream.slot_ref(3, 4) == nullptr);
                rig.gpu_done.store(1u);
            }
            CHECK(rig.stream.next_wave(0u, {2u, 2u}) == 2u);
            CHECK(holds(rig.stream.slot_ref(3, 4), 3u, 4u) && holds(rig.stream.slot_ref(3, 5), 3u, 5u));
            CHECK(rig.stream.launched(pass, 0u, 2u, {}, [] { return true; }));
        }
        CHECK(rig.stream.stats().read == 4u);
    }
}

// The event behind a wave could not be recorded. Nothing waits for that wave.
void a_wave_without_an_event_fails_at_once() {
    Rig rig(8u, 13u, true);
    rig.stream.begin_layer(0, {1});
    CHECK(rig.stream.next_wave(0u, {1u, 1u}) == 1u);
    const uint64_t t0 = steady_now_ns();
    CHECK(!rig.stream.launched(1u, 0u, 1u, {}, [] { return false; }));
    CHECK(!rig.stream.drain() && rig.stream.failed() && steady_now_ns() - t0 < 5000000000ULL);
}

// One read never lands while others keep landing.
void a_stuck_read_does_not_hide_behind_others() {
    Rig rig(16u, 8u, false, 8u, /*timeout_ms=*/30u);
    rig.drive->stuck = true;
    std::vector<uint16_t> needed;
    for (uint16_t e = 0u; e < 384u; ++e) needed.push_back(e);
    const uint64_t t0 = steady_now_ns();
    int layer = 0;
    while (!rig.stream.failed() && steady_now_ns() - t0 < 5000000000ULL) {
        rig.stream.begin_layer(++layer % 40, needed); // drops what has landed, so other reads never end
        for (int i = 0; i < 4; ++i) rig.stream.pump();
    }
    CHECK(rig.stream.failed() && rig.engine.last_fault_code() == NvmeFaultCode::Timeout);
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

// Larger banks read further ahead, in waves of the same size.
static void large_banks_keep_the_wave_sizes() {
    const auto is = [](int bank_slots, uint32_t full, uint32_t idle) {
        const StreamWaveRule r = wl::stream_wave_rule(bank_slots);
        return r.full == full && r.idle == idle;
    };
    CHECK(is(1, 1u, 1u) && is(24, 18u, 4u) && is(40, 30u, 8u) && is(80, 30u, 8u) && is(112, 30u, 8u));
}

int main() {
    large_banks_keep_the_wave_sizes();
    waves_cover_every_expert();
    a_split_chunk_has_every_row_once();
    a_step_behind_the_reduce_scatter_takes_summed_rows_once();
    for (const uint64_t slot : {kRaw, kCompact}) {
        g_slot = slot;
        a_right_guess_is_read_once();
        a_small_wave_waits_for_the_work_in_front();
        a_failed_read_ends_the_sweep();
        a_reset_takes_back_a_failed_read();
        an_idle_load_fits_into_every_stream();
        a_failed_unused_read_fails_the_prefill();
        the_end_of_a_prefill_waits_for_the_drive_only();
        a_dropped_guess_stops_reading();
        the_same_layer_twice_reads_twice();
        a_wave_without_an_event_fails_at_once();
        a_stuck_read_does_not_hide_behind_others();
        for (uint32_t seed = 1u; seed <= 24u; ++seed) random_layers(seed, 6u + seed, false);
        for (uint32_t seed = 1u; seed <= 8u; ++seed) random_layers(100u + seed, 8u + 3u * seed, true);
    }
    std::puts("test_tp2_prefill_stream_host: ok");
}
