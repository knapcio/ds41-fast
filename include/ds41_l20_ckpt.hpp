#pragma once
// ============================================================================
// include/ds41_l20_ckpt.hpp: dense Layer-20 checkpoints (DS41_L20_CKPT, default 0).
//
// DS41_PREFIX_MICRO_CONT continues a cached prompt from its prompt-end checkpoint. A prompt that
// diverges before that end has no usable checkpoint and replays at least 5.1K rows: a thinking chat
// without tools (the final <think> of the old prompt becomes </think>), an edited last message, a side
// request. These checkpoints cover that case. A boundary c is a position in the last 2,176 tokens of a prompt:
//
//   window(c):  sliding-window KV of layers 0..19 for the rows [c - 128, c);
//   frontier:   the residual streams on entry to layer 20 (after the GLP fold of direction 19) for the
//               last rows of the prompt, stored once and shared by all its boundaries.
//
// A new prompt of P tokens that agrees with the donor on [0, c) then
//   1. shares the compressed KV and index pages of [0, c) (c is a multiple of 128: whole pages),
//   2. restores window(c), with empty 2:1 carries (c is even),
//   3. runs layers 20..39 on the frontier rows [P - 2541, c), if there are any,
//   4. prefills [c, P) as an ordinary checkpoint continuation.
// Step 3 is the part of the CED trapezoid that a cold prefill of P computes below c. Its rows run in the
// prefill kernel class, like the cold ones; step 4 is admitted by checkpoint_gate(), so this file adds no
// exactness rule of its own.
//
// Pure C++17 (no CUDA). Rank 0 plans, every rank executes the same plan.
// ============================================================================

#include "ds41_config.h"
#include "ds41_prefix_resume.hpp"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ds41::l20_ckpt {

inline constexpr int32_t kEncLayers = ds41::kNumEncoderLayers;
inline constexpr int32_t kGranule = ds41::prefix_resume::kGranule;            // whole pages, even
inline constexpr int32_t kTrapRows = ds41::prefix_resume::kCedExactTrapRows;  // 2541
inline constexpr int32_t kGeometricStep = 0;                                  // tail-dense geometric schedule
inline constexpr int32_t kDefaultStep = kGeometricStep;
inline constexpr int32_t kMaxBoundaries = 8;                                  // per-capture limit (sizes L20Capture::layers)
// Boundaries reach at most this far below the prompt end: with the geometric default a single prompt
// captures up to six (at offsets 0, 128, 256, 512, 1024, 2048 from newest), taking up to 15 MiB of
// windows on each node. Memory is mostly frontier rows (40 KB each), and a divergence further back
// gains less over DS41_PREFIX_RESUME.
inline constexpr int32_t kMaxReach = 2048 + kGranule;
// Distinct 128-token boundaries retained across chained turns within kMaxReach of the prompt end.
inline constexpr int32_t kMaxStoredWindows = kMaxReach / kGranule;            // 17

inline constexpr size_t kH4RowBytes = static_cast<size_t>(ds41::kHcMult) * ds41::kHiddenSize * sizeof(uint16_t);
inline constexpr size_t kPreMixRowBytes = static_cast<size_t>(ds41::kHcMult) * sizeof(float);
inline constexpr size_t kFrontierRowBytes = kH4RowBytes + kPreMixRowBytes;
inline constexpr size_t kWindowBytes =
    static_cast<size_t>(kEncLayers) * ds41::kSwaWindow * ds41::kHeadDim * sizeof(uint16_t);

static_assert(kEncLayers == 20, "the frontier is the entry of layer 20");
static_assert(kGranule == ds41::kSwaWindow, "a boundary window is one granule");
static_assert(kGranule % 2 == 0, "2:1 pairs stay whole, so the carries of a boundary are empty");

// DS41_L20_CKPT: only "1" turns it on.
inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT");
    return e && std::strcmp(e, "1") == 0;
}
// Checkpoints belong to parked prompts, and step 4 is often a continuation of at most 1,024 rows.
inline bool requirements_in_env() noexcept {
    const char* park = std::getenv("DS41_PREFIX_PARK");
    return (!park || !*park || std::strcmp(park, "1") == 0) && ds41::prefix_resume::micro_cont_enabled_from_env();
}
// DS41_L20_CKPT_STEP: 0 (default) = geometric tail-dense schedule; otherwise fixed distance 128..8192,
// rounded down to a multiple of 128.
inline int32_t step_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT_STEP");
    if (!e || !*e) return kDefaultStep;
    const long v = std::strtol(e, nullptr, 10);
    if (v <= 0) return kDefaultStep;
    return static_cast<int32_t>(std::min<long>(8192, std::max<long>(kGranule, v))) / kGranule * kGranule;
}
// DS41_L20_CKPT_MIB: memory per rank for all of them, 128..8192 MiB, reserved at startup.
inline uint64_t budget_from_env() noexcept {
    const char* e = std::getenv("DS41_L20_CKPT_MIB");
    long v = 512;
    if (e && *e) v = std::strtol(e, nullptr, 10);
    return static_cast<uint64_t>(std::min<long>(8192, std::max<long>(128, v))) << 20;
}

// Startup agreement: ranks with another setting or format refuse to start. 0 when off.
// Version 3: geometric tail-dense default boundary schedule (step == 0).
inline constexpr uint64_t kFormatVersion = 3; // layout, capture rule and resume protocol
inline constexpr uint64_t startup_tag(bool enabled, int32_t step, uint64_t budget) noexcept {
    return !enabled ? 0ULL
                    : (0x4C3230ULL << 40) | (kFormatVersion << 32) |
                          (static_cast<uint64_t>(step / kGranule) << 16) | ((budget >> 20) & 0xFFFFULL);
}

// Boundaries of a prompt of `prompt_len` tokens, newest first. The first is the last page boundary below
// the prompt end (a divergence in the final tokens costs at most 128 rows more). When `step == 0`
// (default geometric schedule), boundaries step back by {0, 128, 256, 512, 1024, 2048} from `newest`
// down to `max(128, prompt_len - kMaxReach)` (at most 6 boundaries, reaching 2,176 tokens below the end).
// When `step >= 128`, the remaining boundaries are multiples of `step` below `newest`.
inline std::vector<int32_t> prompt_boundaries(int32_t prompt_len, int32_t step, int32_t max_count = kMaxBoundaries) {
    std::vector<int32_t> out;
    if (prompt_len <= kGranule || max_count <= 0) return out;
    const int32_t lowest = std::max(kGranule, prompt_len - kMaxReach);
    const int32_t newest = (prompt_len - 1) / kGranule * kGranule;
    if (newest < lowest) return out;
    if (step == kGeometricStep) {
        static constexpr int32_t kGeomOffsets[] = {0, 128, 256, 512, 1024, 2048};
        for (const int32_t off : kGeomOffsets) {
            if (static_cast<int32_t>(out.size()) >= max_count) break;
            const int32_t c = newest - off;
            if (c < lowest) break;
            out.push_back(c);
        }
        return out;
    }
    if (step < kGranule || step % kGranule != 0) return out;
    out.push_back(newest);
    for (int32_t c = (newest - 1) / step * step; c >= lowest && static_cast<int32_t>(out.size()) < max_count; c -= step) {
        out.push_back(c);
    }
    return out;
}
// Those whose window [c - 128, c) lies inside the chunk [start, start + rows) of that prompt.
inline std::vector<int32_t> capture_boundaries(int32_t start, int32_t rows, int32_t prompt_len, int32_t step) {
    std::vector<int32_t> out;
    if (start < 0 || rows <= 0 || start + rows > prompt_len) return out;
    for (const int32_t c : prompt_boundaries(prompt_len, step)) {
        if (c - kGranule >= start && c <= start + rows) out.push_back(c);
    }
    return out;
}

// First frontier row to keep, so that every boundary >= `oldest` serves any longer prompt: a prompt of
// c + 1 tokens needs the rows from c + 1 - 2541 on.
inline constexpr int32_t frontier_start(int32_t oldest, int32_t available_from) noexcept {
    return std::max({0, available_from, oldest + 1 - kTrapRows});
}

// Rows of [lo, hi) that `rank` stores: `world` contiguous parts, the last ones may be shorter.
struct RowRange {
    int32_t lo = 0;
    int32_t hi = 0;
    int32_t rows() const noexcept { return hi > lo ? hi - lo : 0; }
};
inline constexpr RowRange rank_rows(int32_t lo, int32_t hi, int32_t rank, int32_t world) noexcept {
    if (hi <= lo || world <= 0 || rank < 0 || rank >= world) return {};
    const int32_t stride = (hi - lo + world - 1) / world;
    const int32_t a = std::min(hi, lo + rank * stride);
    return {a, std::min(hi, a + stride)};
}

// Which rank holds which rows of a prefill chunk when it enters layer 20. Every rank derives this from the
// chunk alone, so a capture needs no exchange: each rank keeps the rows it has, and a resume gathers them.
//   sharded: two halves (ping-pong, b_rows > 0) or one block, each split as in the prefill (tp::sp_rows,
//            whose stride is even with three ranks);
//   not sharded (chunks below the SP limit): all ranks have all rows, and each keeps an equal part.
struct ChunkShape {
    int32_t start = 0;
    int32_t a_rows = 0;
    int32_t b_rows = 0;
    bool sharded = false;

    int32_t end() const noexcept { return start + a_rows + b_rows; }
    bool operator==(const ChunkShape& o) const noexcept {
        return start == o.start && a_rows == o.a_rows && b_rows == o.b_rows && sharded == o.sharded;
    }
};
// Rows of half 0 or 1 that `rank` keeps, cut to [lo, hi).
inline constexpr RowRange shard_rows(const ChunkShape& s, int32_t half, int32_t rank, int32_t lo, int32_t hi,
                                     int32_t world) noexcept {
    const int32_t h0 = half == 0 ? s.start : s.start + s.a_rows;
    const int32_t h1 = half == 0 ? s.start + s.a_rows : s.end();
    if (!s.sharded) return half == 0 ? rank_rows(std::max(lo, s.start), std::min(hi, s.end()), rank, world) : RowRange{};
    const ds41::tp::Range q = ds41::tp::sp_rows(h1 - h0, rank, world);
    const RowRange c{std::max(h0 + static_cast<int32_t>(q.first), lo), std::min(h0 + static_cast<int32_t>(q.last), hi)};
    return c.rows() > 0 ? c : RowRange{};
}
// The rank that has all of window(c) while its half runs: the one whose shard holds row c - 1. It got the
// rows before its shard with the KV exchange. -1 if no rank has: the window crosses the chunk start or the
// start of half B (both are usually multiples of 128, so this is rare).
inline constexpr int32_t window_owner(const ChunkShape& s, int32_t c, int32_t world) noexcept {
    if (c - ds41::kSwaWindow < s.start || c > s.end()) return -1;
    if (!s.sharded) return 0;
    const int32_t b0 = s.start + s.a_rows;
    if (s.b_rows > 0 && c > b0 && c - ds41::kSwaWindow < b0) return -1;
    for (int32_t half = 0; half < 2; ++half) {
        for (int32_t r = 0; r < world; ++r) {
            if (shard_rows(s, half, r, c - 1, c, world).rows() == 1) return r;
        }
    }
    return -1;
}

// Frontier rows [lo, hi) of one chunk. A slot has a list of them, oldest first and without gaps: a short
// turn adds its own rows to those it takes over from the slot it continued.
struct PieceRange {
    ChunkShape shape{};
    int32_t lo = 0;
    int32_t hi = 0;
};
// First row covered without a gap up to `end`, or `end` if none.
inline int32_t covered_from(const std::vector<PieceRange>& pieces, int32_t end) noexcept {
    int32_t at = end;
    for (auto it = pieces.rbegin(); it != pieces.rend() && it->hi >= at && it->lo < at; ++it) at = it->lo;
    return at;
}
// What a slot that continues at `hit` keeps of its donor: pieces cut to [lo, hit).
inline std::vector<PieceRange> inherited(const std::vector<PieceRange>& donor, int32_t lo, int32_t hit) {
    std::vector<PieceRange> out;
    for (PieceRange p : donor) {
        p.lo = std::max(p.lo, lo);
        p.hi = std::min(p.hi, hit);
        if (p.lo < p.hi) out.push_back(p);
    }
    return out;
}

// What a slot offers to the planner. Rank 0 plans, but every rank has the same one.
struct Boundary {
    int32_t c = 0;
    int32_t frontier_lo = 0;  // frontier rows [frontier_lo, c) are there
};
using Meta = std::vector<Boundary>;

struct Plan {
    bool found = false;
    int32_t boundary = 0;       // c
    int32_t frontier_from = 0;  // step 3 runs rows [frontier_from, c); equal to c: no such rows
    int32_t prompt_len = 0;
    ds41::prefix_resume::CkptGateResult gate{};  // first chunk of step 4 and its kernel class

    int32_t frontier_rows() const noexcept { return found ? boundary - frontier_from : 0; }
    int32_t new_rows() const noexcept { return found ? prompt_len - boundary : 0; }
};

// Latest boundary of `m` that a prompt sharing `lcp` tokens can start from. `chunk` is the engine's prefill
// chunk, which is also the runtime's max_batch_tokens: step 3 is one forward and cannot have more rows.
inline Plan plan(const Meta& m, int32_t lcp, int32_t prompt_len, int32_t chunk,
                 const ds41::prefix_resume::Provenance& prov,
                 const ds41::prefix_resume::DispatchThresholds& th) noexcept {
    Plan best;
    if (prompt_len <= 0 || lcp <= 0 || lcp > prompt_len) return best;
    for (const Boundary& b : m) {
        const int32_t c = b.c;
        if (c <= best.boundary || c < kGranule || c % kGranule != 0 || c > lcp || c >= prompt_len) continue;
        const int32_t from = std::min(c, std::max(0, prompt_len - kTrapRows));
        if (from < c && from < b.frontier_lo) continue;
        if (c - from > chunk) continue;  // every rank would refuse it; an earlier boundary needs fewer rows
        const auto g = ds41::prefix_resume::checkpoint_gate(0, c, prompt_len, chunk, prov, th, /*micro_cont_enabled=*/true);
        if (!g.allowed()) continue;
        best.found = true;
        best.boundary = c;
        best.frontier_from = from;
        best.prompt_len = prompt_len;
        best.gate = g;
    }
    return best;
}

// Layer-rows of a plan, comparable with prefix_resume::prefill_cost_rows(): encoder layers on the new
// rows, the whole trapezoid in the decoder layers.
inline constexpr int64_t cost_rows(int32_t boundary, int32_t prompt_len) noexcept {
    const int64_t n = prompt_len - boundary;
    if (n <= 0) return 0;
    const int64_t reach = std::max<int64_t>(n, std::min<int64_t>(prompt_len, kTrapRows));
    return ds41::prefix_resume::prefill_cost_rows(reach) - static_cast<int64_t>(kEncLayers) * (reach - n);
}

// Use the plan instead of what the parked slots offer otherwise? `other_rows`: rows that path prefills
// (prompt_len for a cold prefill). An exact hit or a longer checkpoint always costs less.
inline bool beats(const Plan& p, int32_t other_rows) noexcept {
    return p.found && cost_rows(p.boundary, p.prompt_len) < ds41::prefix_resume::prefill_cost_rows(other_rows);
}
// For the engine it is one more kind of resume: a new slot shares [0, c) with the donor and prefills from c.
inline ds41::prefix_resume::Plan as_resume_plan(const Plan& p, int32_t lcp) noexcept {
    ds41::prefix_resume::Plan r;
    if (!p.found) return r;
    r.found = true;
    r.level = ds41::prefix_resume::kLevelL20;
    r.replay_start = r.keep_len = p.boundary;
    r.prompt_len = p.prompt_len;
    r.lcp = lcp;
    r.first_chunk = p.gate.first_chunk;
    r.micro = p.gate.micro;
    r.force_prefill_class = p.gate.force_prefill_class;
    return r;
}

// ----------------------------------------------------------------------------
// Memory. One buffer of DS41_L20_CKPT_MIB per rank, allocated at startup. Every rank reserves the size of
// the largest rank share, in the same order, so all ranks keep and evict the same checkpoints.
// ----------------------------------------------------------------------------
class Arena {
public:
    static constexpr uint64_t kNone = ~0ULL;
    static constexpr uint64_t kAlign = 4096;

    void init(uint64_t bytes) {
        capacity_ = bytes / kAlign * kAlign;
        used_ = 0;
        blocks_.clear();
    }
    uint64_t capacity() const noexcept { return capacity_; }
    uint64_t used() const noexcept { return used_; }
    // First fit; kNone if there is no gap of that size.
    uint64_t alloc(uint64_t bytes) {
        const uint64_t n = aligned(bytes);
        if (n == 0 || n > capacity_) return kNone;
        uint64_t at = 0;
        for (const auto& [off, len] : blocks_) {
            if (off - at >= n) break;
            at = off + len;
        }
        if (capacity_ - at < n) return kNone;
        blocks_.emplace(at, n);
        used_ += n;
        return at;
    }
    // Would alloc(bytes) succeed if only the blocks at the offsets `kept` were left?
    bool fits_beside(uint64_t bytes, const std::vector<uint64_t>& kept) const noexcept {
        const uint64_t n = aligned(bytes);
        if (n == 0 || n > capacity_) return false;
        uint64_t at = 0;
        for (const auto& [off, len] : blocks_) {
            if (std::find(kept.begin(), kept.end(), off) == kept.end()) continue;
            if (off - at >= n) return true;
            at = off + len;
        }
        return capacity_ - at >= n;
    }
    void free(uint64_t off) noexcept {
        const auto it = blocks_.find(off);
        if (it == blocks_.end()) return;
        used_ -= it->second;
        blocks_.erase(it);
    }

private:
    static constexpr uint64_t aligned(uint64_t bytes) noexcept { return (bytes + kAlign - 1) / kAlign * kAlign; }

    uint64_t capacity_ = 0;
    uint64_t used_ = 0;
    std::map<uint64_t, uint64_t> blocks_;  // offset -> length
};

// What one chunk left: windows, then its frontier rows. Written once, then shared read-only by the slots
// that continue from it. Layout on every rank:
//   window_slots * kWindowBytes | max_rows * kH4RowBytes | max_rows * kPreMixRowBytes
struct Piece {
    uint64_t off = 0;
    PieceRange range{};
    int32_t world = 0;         // ranks that share it
    int32_t max_rows = 0;      // largest rank share of the frontier rows
    int32_t window_slots = 0;  // largest number of windows on one rank
    std::vector<int32_t> boundaries;
    std::vector<int32_t> owners;

    // Rows of [lo, hi) and half `half` that `rank` stored. The split between the ranks is that of the
    // whole piece, also when a slot uses only a part of it.
    RowRange held(int32_t half, int32_t rank, int32_t lo, int32_t hi) const noexcept {
        const RowRange q = shard_rows(range.shape, half, rank, range.lo, range.hi, world);
        const RowRange c{std::max(q.lo, lo), std::min(q.hi, hi)};
        return c.rows() > 0 ? c : RowRange{};
    }
    RowRange held(int32_t half, int32_t rank) const noexcept { return held(half, rank, range.lo, range.hi); }
    int32_t rows_on(int32_t rank) const noexcept { return held(0, rank).rows() + held(1, rank).rows(); }
    uint64_t bytes() const noexcept {
        return static_cast<uint64_t>(window_slots) * kWindowBytes + static_cast<uint64_t>(max_rows) * kFrontierRowBytes;
    }
    int32_t index_of(int32_t c) const noexcept {
        for (size_t i = 0; i < boundaries.size(); ++i) if (boundaries[i] == c) return static_cast<int32_t>(i);
        return -1;
    }
    // Byte offsets on the owner (window) and on a rank that holds the row (frontier).
    uint64_t window_off(int32_t index) const noexcept {
        int32_t before = 0;
        for (int32_t i = 0; i < index; ++i) before += owners[static_cast<size_t>(i)] == owners[static_cast<size_t>(index)];
        return off + static_cast<uint64_t>(before) * kWindowBytes;
    }
    // Where `rank` stored prompt row `row` of half `half`: half A comes first.
    int32_t storage_row(int32_t half, int32_t rank, int32_t row) const noexcept {
        return (half == 0 ? 0 : held(0, rank).rows()) + (row - held(half, rank).lo);
    }
    uint64_t h4_off(int32_t storage) const noexcept {
        return off + static_cast<uint64_t>(window_slots) * kWindowBytes + static_cast<uint64_t>(storage) * kH4RowBytes;
    }
    uint64_t pre_mix_off(int32_t storage) const noexcept {
        return h4_off(max_rows) + static_cast<uint64_t>(storage) * kPreMixRowBytes;
    }
};
using PieceRef = std::shared_ptr<const Piece>;

// The checkpoints of all slots of one rank. `epoch` is the reset counter of the slot: a reset (eviction,
// cancel, new request) makes its checkpoints unreachable, and the next capture frees them.
class Store {
public:
    struct Part {
        PieceRef piece;
        int32_t lo = 0;  // rows of the piece that belong to this slot's prompt
        int32_t hi = 0;
    };

    void init(int32_t slots, uint64_t bytes, int32_t step, int32_t world) {
        slots_.assign(static_cast<size_t>(std::max(0, slots)), Entry{});
        arena_ = std::make_shared<Arena>();
        arena_->init(bytes);
        step_ = step;
        world_ = world;
    }
    bool ready() const noexcept { return arena_ && arena_->capacity() > 0; }
    uint64_t used() const noexcept { return arena_ ? arena_->used() : 0; }
    uint64_t capacity() const noexcept { return arena_ ? arena_->capacity() : 0; }
    int32_t step() const noexcept { return step_; }
    uint64_t evictions() const noexcept { return evictions_; }

    // Reserve memory for the chunk `shape` of a prompt of `prompt_len` tokens. Null if there is nothing to
    // keep or no room. The slot's own checkpoints above the chunk start are dropped: the chunk replaces
    // those rows. Rows below `valid_from` are not those of a cold prefill and are left out.
    template <class EpochOf>
    std::shared_ptr<Piece> begin(int32_t slot, const ChunkShape& shape, int32_t prompt_len, int32_t valid_from, EpochOf&& epoch_of) {
        if (!ready() || !valid(slot)) return nullptr;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].used() && slots_[i].epoch != epoch_of(static_cast<int32_t>(i))) slots_[i] = Entry{};
        }
        cut(slot, shape.start);
        const auto all = prompt_boundaries(prompt_len, step_);
        if (all.empty()) return nullptr;
        Piece p;
        p.world = world_;
        p.range = {shape, frontier_start(all.back(), std::max(shape.start, valid_from)), std::min(shape.end(), prompt_len)};
        if (p.range.lo >= p.range.hi) return nullptr;
        std::vector<int32_t> n(static_cast<size_t>(world_), 0);
        for (const int32_t c : capture_boundaries(shape.start, shape.a_rows + shape.b_rows, prompt_len, step_)) {
            const int32_t o = window_owner(shape, c, world_);
            if (o < 0 || c - kGranule < valid_from) continue;
            p.boundaries.push_back(c);
            p.owners.push_back(o);
            p.window_slots = std::max(p.window_slots, ++n[static_cast<size_t>(o)]);
        }
        for (int32_t r = 0; r < world_; ++r) p.max_rows = std::max(p.max_rows, p.rows_on(r));
        // Evict only if that makes room: the slot's own pieces stay, and a chunk that ran unsplit can need
        // more than the whole buffer.
        std::vector<uint64_t> own;
        for (const Part& q : slots_[static_cast<size_t>(slot)].parts) own.push_back(q.piece->off);
        for (const Window& w : slots_[static_cast<size_t>(slot)].windows) own.push_back(w.piece->off);
        if (!arena_->fits_beside(p.bytes(), own)) return nullptr;
        slots_[static_cast<size_t>(slot)].lru = ++tick_; // the prompt's earlier chunks go last
        for (;;) {
            p.off = arena_->alloc(p.bytes());
            if (p.off != Arena::kNone) break;
            if (!evict_oldest(slot)) return nullptr;
        }
        return std::shared_ptr<Piece>(new Piece(std::move(p)), [arena = arena_](Piece* x) {
            arena->free(x->off);
            delete x;
        });
    }
    // The chunk completed: its data belongs to the slot now.
    void publish(int32_t slot, uint64_t epoch, std::shared_ptr<Piece> piece) {
        if (!valid(slot) || !piece) return;
        Entry& e = slots_[static_cast<size_t>(slot)];
        if (e.epoch != epoch) e = Entry{};
        e.epoch = epoch;
        e.lru = ++tick_;
        e.parts.push_back({piece, piece->range.lo, piece->range.hi});
        for (const int32_t c : piece->boundaries) e.windows.push_back({c, piece});
        trim(e);
    }
    // The slot goes back to its first `len` tokens.
    void cut(int32_t slot, int32_t len) {
        if (!valid(slot)) return;
        Entry& e = slots_[static_cast<size_t>(slot)];
        e.windows.erase(std::remove_if(e.windows.begin(), e.windows.end(), [&](const Window& w) { return w.c > len; }), e.windows.end());
        for (Part& p : e.parts) p.hi = std::min(p.hi, len);
        e.parts.erase(std::remove_if(e.parts.begin(), e.parts.end(), [](const Part& p) { return p.lo >= p.hi; }), e.parts.end());
    }
    void drop(int32_t slot) {
        if (valid(slot)) slots_[static_cast<size_t>(slot)] = Entry{};
    }
    // Forget all checkpoints and their eviction order.
    void clear() noexcept {
        for (Entry& e : slots_) e = Entry{};
        tick_ = 0;
    }
    // Slots with checkpoints, the next one to evict first. Equal on all ranks.
    std::vector<int32_t> eviction_order() const {
        std::vector<int32_t> s;
        for (size_t i = 0; i < slots_.size(); ++i) if (slots_[i].used()) s.push_back(static_cast<int32_t>(i));
        std::sort(s.begin(), s.end(), [&](int32_t a, int32_t b) { return slots_[static_cast<size_t>(a)].lru < slots_[static_cast<size_t>(b)].lru; });
        return s;
    }
    // `child` took over the first `hit` tokens of `donor`: it gets the donor's checkpoints for them.
    void inherit(int32_t child, uint64_t child_epoch, int32_t donor, uint64_t donor_epoch, int32_t hit) {
        if (!valid(child) || !valid(donor) || child == donor) return;
        Entry e = slots_[static_cast<size_t>(donor)];
        if (!e.used() || e.epoch != donor_epoch) e = Entry{};
        e.epoch = child_epoch;
        e.lru = ++tick_;
        slots_[static_cast<size_t>(child)] = std::move(e);
        cut(child, hit);
    }
    Meta meta(int32_t slot, uint64_t epoch) const {
        Meta m;
        if (!valid(slot)) return m;
        const Entry& e = slots_[static_cast<size_t>(slot)];
        if (!e.used() || e.epoch != epoch) return m;
        const auto r = ranges(e);
        for (const Window& w : e.windows) m.push_back({w.c, covered_from(cut_at(r, w.c), w.c)});
        return m;
    }
    // Everything a resume at `c` reads. False if this rank lacks some of it.
    bool lookup(int32_t slot, uint64_t epoch, int32_t c, int32_t frontier_from, PieceRef* window, std::vector<Part>* rows) {
        if (!valid(slot)) return false;
        Entry& e = slots_[static_cast<size_t>(slot)];
        if (!e.used() || e.epoch != epoch || frontier_from > c) return false;
        const auto w = std::find_if(e.windows.begin(), e.windows.end(), [&](const Window& x) { return x.c == c; });
        if (w == e.windows.end()) return false;
        if (frontier_from < c && covered_from(cut_at(ranges(e), c), c) > frontier_from) return false;
        *window = w->piece;
        rows->clear();
        int32_t at = frontier_from;
        for (const Part& p : e.parts) {
            const Part q{p.piece, std::max(p.lo, at), std::min(p.hi, c)};
            if (q.lo >= q.hi) continue;
            rows->push_back(q);
            at = q.hi;
        }
        e.lru = ++tick_;
        return true;
    }

private:
    struct Window {
        int32_t c = 0;
        PieceRef piece;
    };
    struct Entry {
        uint64_t epoch = 0;
        uint64_t lru = 0;
        std::vector<Part> parts;  // ascending
        std::vector<Window> windows;
        bool used() const noexcept { return !parts.empty() || !windows.empty(); }
    };

    bool valid(int32_t slot) const noexcept { return slot >= 0 && static_cast<size_t>(slot) < slots_.size(); }
    static std::vector<PieceRange> ranges(const Entry& e) {
        std::vector<PieceRange> r;
        for (const Part& p : e.parts) r.push_back({p.piece->range.shape, p.lo, p.hi});
        return r;
    }
    static std::vector<PieceRange> cut_at(const std::vector<PieceRange>& r, int32_t c) { return inherited(r, 0, c); }
    // Keep the newest boundaries, and the frontier rows the oldest of them needs.
    void trim(Entry& e) {
        std::sort(e.windows.begin(), e.windows.end(), [](const Window& a, const Window& b) { return a.c > b.c; });
        e.windows.erase(std::unique(e.windows.begin(), e.windows.end(), [](const Window& a, const Window& b) { return a.c == b.c; }), e.windows.end());
        const int32_t end = e.parts.empty() ? 0 : e.parts.back().hi;
        while (!e.windows.empty() &&
               (static_cast<int32_t>(e.windows.size()) > kMaxStoredWindows || end - e.windows.back().c > kMaxReach)) {
            e.windows.pop_back();
        }
        const int32_t lo = e.windows.empty() ? end - kMaxReach - kTrapRows : frontier_start(e.windows.back().c, 0);
        for (Part& p : e.parts) p.lo = std::max(p.lo, lo);
        e.parts.erase(std::remove_if(e.parts.begin(), e.parts.end(), [](const Part& p) { return p.lo >= p.hi; }), e.parts.end());
    }
    bool evict_oldest(int32_t keep) {
        size_t victim = slots_.size();
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (static_cast<int32_t>(i) == keep || !slots_[i].used()) continue;
            if (victim == slots_.size() || slots_[i].lru < slots_[victim].lru) victim = i;
        }
        if (victim == slots_.size()) return false;
        slots_[victim] = Entry{};
        ++evictions_;
        return true;
    }

    std::vector<Entry> slots_;
    std::shared_ptr<Arena> arena_;  // a piece may outlive the store in a running resume
    int32_t step_ = kDefaultStep;
    int32_t world_ = 0;
    uint64_t tick_ = 0;
    uint64_t evictions_ = 0;
};

// A resume between its rank-local part and the collective one. It holds the pieces it is going to read.
struct Resume {
    int32_t slot = -1, boundary = 0, from = 0, prompt_len = 0;
    PieceRef window;
    std::vector<Store::Part> rows;
};
// A rank voted no. The ranks that voted yes hold pieces and have moved the donor in their eviction order, the
// others have not, and from there on they would evict different checkpoints. Every rank runs this and starts
// over with an empty store: a refusal is rare, and the next prompts fill it again.
inline void rollback(Store& store, Resume& resume) noexcept {
    resume = Resume{};
    store.clear();
}

} // namespace ds41::l20_ckpt
