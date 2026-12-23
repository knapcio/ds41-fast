#pragma once
// Overlapped layer 1 draft reads (DS41_ENGRAM_DRAFT_PF_INFLIGHT).
//
// The layer 1 worker reads the Engram rows of a drafted token while the GPU drafts the next one. The
// shipped loop waits for every read, so a token drafted meanwhile is submitted only after the read before
// it, and the last ones of a draft are often still missing when verification starts. Here each read gets
// a lane: a slot of its own io_uring and its own part of the staging memory. The worker submits, keeps
// looking for drafted tokens, and collects lanes as the drive finishes them.
//
// Nothing here can change a result. A lane only copies rows into the step cache, keyed by their global
// row ID, and only once every read of the lane returned in full. A row that did not arrive is read by the
// batch path as before. At the end of a draft open lanes are left alone: the batch waits for those that
// hold a row it needs, and the others finish on their own. This is local I/O, so ranks need not agree.

#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_uring.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace ds41::engram_dpf {

inline constexpr size_t kLanePages = 256u;   // staging per lane: 1 MiB
inline constexpr size_t kLaneMaxRows = 1024u; // half of GidSet
inline constexpr size_t kSettleMaxRows = 2048u; // larger batches are prefills: no draft came before them

// Depths one lane may take. Rows are spread over the whole shard, so each needs a page of its own.
inline constexpr int lane_depths(int B, int world) noexcept {
    const int rows = B * draft_pf_rows_per_token(world);
    return rows > 0 && rows < static_cast<int>(kLanePages) ? static_cast<int>(kLanePages) / rows : 1;
}

// Exact set of row IDs with an O(1) reset. At most half full, so a probe always ends.
class GidSet {
public:
    static constexpr size_t kSlots = 2048u;
    static_assert(kSlots == 2u * kLaneMaxRows);

    void clear() noexcept {
        size_ = 0u;
        if (++gen_ == 0u) {
            for (auto& s : slots_) s.gen = 0u;
            gen_ = 1u;
        }
    }
    bool contains(uint64_t gid) const noexcept {
        if (size_ == 0u) return false;
        for (size_t i = home(gid);; i = (i + 1u) & (kSlots - 1u)) {
            if (slots_[i].gen != gen_) return false;
            if (slots_[i].gid == gid) return true;
        }
    }
    // False: already there, or full.
    bool add(uint64_t gid) noexcept {
        if (size_ >= kLaneMaxRows) return false;
        for (size_t i = home(gid);; i = (i + 1u) & (kSlots - 1u)) {
            if (slots_[i].gen != gen_) {
                slots_[i] = {gid, gen_};
                ++size_;
                return true;
            }
            if (slots_[i].gid == gid) return false;
        }
    }
    size_t size() const noexcept { return size_; }

private:
    static size_t home(uint64_t gid) noexcept { return static_cast<size_t>(mix_gid_key(1u, gid)) & (kSlots - 1u); }
    struct Slot {
        uint64_t gid = 0u;
        uint32_t gen = 0u;
    };
    std::vector<Slot> slots_ = std::vector<Slot>(kSlots);
    uint32_t gen_  = 1u;
    size_t   size_ = 0u;
};

// One row to read: its global ID, the file offset of its page, and where it starts in that page.
struct LaneRow {
    uint64_t gid;
    uint64_t page_offset;
    uint16_t in_page;
};

// `Reader` is ds41::engram::RawUringEngramReader, or a stand-in with its overlapped-batch calls in tests.
// Not thread-safe: the layer 1 worker owns it, or the engine thread while that worker is idle.
template <class Reader>
class DraftLanes {
public:
    using State = typename Reader::AsyncState;
    static constexpr int kRoot = -1; // `first_depth` of the lane that reads the root tokens

    // `Done` lane, handed to the sink before its staging memory is reused.
    struct Rows {
        const std::vector<uint64_t>& gids;
        const std::vector<uint32_t>& offsets;
        const uint8_t* staging;
        uint64_t drafted_ns;
        uint64_t submitted_ns;
        size_t size() const noexcept { return gids.size(); }
        const uint8_t* row(size_t i) const noexcept { return staging + offsets[i]; }
    };

    // The reader must be open, with at least lanes * kLanePages pages of staging memory, and used by nobody else.
    bool open(std::unique_ptr<Reader> reader, int lanes) {
        close();
        if (!reader || lanes < 1 || lanes > kMaxDraftPfInflight) return false;
        lease_ = reader->acquire_slab_lease();
        if (!lease_ || lease_.bytes() < static_cast<size_t>(lanes) * kLanePages * ds41::engram::kPageBytes) {
            lease_ = {};
            return false;
        }
        reader_ = std::move(reader);
        count_ = lanes;
        return true;
    }
    // Waits for the reads that are still in flight, at most until their completion deadline.
    void close() {
        if (reader_) reader_->close();
        reader_.reset();
        lease_ = {};
        count_ = 0;
        for (auto& l : lanes_) l.open = false;
    }
    ~DraftLanes() { close(); }
    DraftLanes() = default;
    DraftLanes(const DraftLanes&) = delete;
    DraftLanes& operator=(const DraftLanes&) = delete;

    int  size() const noexcept { return count_; }
    bool usable() const noexcept { return reader_ && !reader_->is_ring_poisoned(); }
    bool busy() const noexcept {
        return std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.open; });
    }
    bool has_free() const noexcept { return free_lane() >= 0; }

    // A new draft: rows still in flight belong to the last one. Its lanes finish, but nobody waits for
    // them and their rows are dropped.
    void begin_step() noexcept {
        for (auto& l : lanes_) l.stale = true;
    }

    bool in_flight(uint64_t gid) const noexcept {
        return std::any_of(lanes_.begin(), lanes_.end(), [&](const Lane& l) { return live(l) && l.gids_set.contains(gid); });
    }

    // Picks the rows of the next read: claim() is true once per row ID, and never for one in flight.
    void begin_claims() noexcept { claimed_.clear(); }
    bool claim(uint64_t gid) noexcept { return !in_flight(gid) && claimed_.add(gid); }

    // Starts reading `rows` on a free lane. False: nothing was started, and the caller reads them itself.
    // `first_depth`: the first drafted depth these rows belong to. No row ID may repeat.
    bool submit(const std::vector<LaneRow>& rows, int first_depth, uint32_t gap_pages, uint64_t drafted_ns = 0u) {
        const int id = free_lane();
        if (id < 0 || rows.empty() || rows.size() > kLaneMaxRows || !usable()) return false;
        Lane& lane = lanes_[id];
        auto& tasks = plan_.mutable_tasks();
        tasks.clear();
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].in_page + kRawRowBytes > ds41::engram::kPageBytes) return false;
            tasks.push_back({rows[i].page_offset, static_cast<uint32_t>(i), rows[i].in_page, 0u});
        }
        if (!plan_fits(gap_pages) && !(gap_pages > 0u && plan_fits(0u))) return false;

        const size_t   base  = static_cast<size_t>(id) * kLanePages * ds41::engram::kPageBytes;
        const uint64_t fsize = reader_->file_size();
        lane.gids.resize(rows.size());
        lane.offsets.resize(rows.size());
        lane.gids_set.clear();
        reqs_.clear();
        size_t used = 0u;
        for (const auto& run : plan_.runs()) {
            if (run.byte_len > fsize || run.file_offset > fsize - run.byte_len) return false;
            reqs_.push_back({run.file_offset, lease_.slice(base + used, run.byte_len), run.byte_len});
            for (uint32_t t = run.task_begin; t < run.task_end; ++t) {
                const auto& task = plan_.sorted_tasks()[t];
                lane.gids[task.raw_idx] = rows[task.raw_idx].gid;
                lane.offsets[task.raw_idx] =
                    static_cast<uint32_t>(base + used + (task.page_offset - run.file_offset) + task.in_page);
            }
            used += run.byte_len;
        }
        for (const auto& r : rows) if (!lane.gids_set.add(r.gid)) return false;

        lane.drafted_ns = drafted_ns;
        lane.submitted_ns = ds41::engram_stall::now_ns();
        lane.first_depth = first_depth;
        lane.stale = false;
        lane.open = reader_->submit_async(static_cast<uint32_t>(id), reqs_.data(), static_cast<uint32_t>(reqs_.size()));
        return lane.open;
    }

    // Collects the lanes that finished. Never waits. `sink(const Rows&)` gets the rows of each one that
    // came back complete and belongs to this draft.
    template <class Sink>
    void poll(Sink&& sink) {
        for (uint32_t i = 0; i < kMaxDraftPfInflight; ++i) {
            if (lanes_[i].open) collect(lanes_[i], reader_->poll_async(i), sink);
        }
    }

    // Waits for the lanes that hold one of `gids`, and only for those.
    template <class Sink>
    void settle(const uint64_t* gids, size_t n, Sink&& sink) {
        poll(sink);
        for (uint32_t i = 0; i < kMaxDraftPfInflight; ++i) {
            Lane& lane = lanes_[i];
            if (!live(lane)) continue;
            if (std::none_of(gids, gids + n, [&](uint64_t g) { return lane.gids_set.contains(g); })) continue;
            collect(lane, reader_->wait_async(i), sink);
        }
    }

    // How many depths have all their rows, when `submitted` depths were handed out so far: 0 = the root
    // tokens only, -1 = not even those. Lanes finish in any order, so this is the depth before the oldest open one.
    int finished_depths(int submitted) const noexcept {
        for (const Lane& l : lanes_) {
            if (live(l)) submitted = std::min(submitted, l.first_depth);
        }
        return submitted;
    }
    bool waiting() const noexcept { // for a lane of this draft
        return std::any_of(lanes_.begin(), lanes_.end(), live);
    }

private:
    struct Lane {
        bool open = false;
        bool stale = false;
        int  first_depth = 0;
        uint64_t drafted_ns = 0u;
        uint64_t submitted_ns = 0u;
        std::vector<uint64_t> gids;
        std::vector<uint32_t> offsets;
        GidSet gids_set;
    };
    static bool live(const Lane& l) noexcept { return l.open && !l.stale; }

    int free_lane() const noexcept {
        for (int i = 0; i < kMaxDraftPfInflight && i < count_; ++i) if (!lanes_[i].open) return i;
        return -1;
    }
    bool plan_fits(uint32_t gap_pages) {
        if (!plan_.build_from_scratch(reader_->max_sqe_bytes(), gap_pages)) return false;
        size_t bytes = 0u;
        for (const auto& run : plan_.runs()) bytes += run.byte_len;
        return bytes <= kLanePages * ds41::engram::kPageBytes;
    }
    template <class Sink>
    void collect(Lane& lane, State st, Sink&& sink) {
        if (st == State::Pending) return;
        lane.open = false;
        if (st != State::Done || lane.stale) return; // Failed, or Idle after a close: the batch reads the rows
        sink(Rows{lane.gids, lane.offsets, static_cast<const uint8_t*>(lease_.data()), lane.drafted_ns, lane.submitted_ns});
    }

    std::unique_ptr<Reader> reader_;
    ds41::engram::SlabLease lease_; // keeps the staging memory valid even if the reader gives up on its ring
    int count_ = 0; // lanes in use; the rest are never open
    std::array<Lane, kMaxDraftPfInflight> lanes_{};
    GidSet claimed_;
    ds41::engram::EngramCoalescingPlan plan_;
    std::vector<ds41::engram::ReadRequest> reqs_;
};

// The layer 1 worker's loop over one draft of `depths` tokens per stream, at most `per_lane` depths in one
// read. Hooks:
//   bool stopped()             the draft ended or was cancelled
//   int  published()           depths the GPU has drafted so far (also pumps the queued draft)
//   void poll()                collect finished lanes
//   bool has_free()            a lane can take the next read
//   void read(int from, int to)   start the reads of depths [from, to); from == kRoot: the root tokens;
//                              from == depths: the candidates that were put off until now
//   bool deferred()            there are such candidates
//   int  finished(int submitted), bool waiting()   DraftLanes::finished_depths() and waiting()
//   void done(int depths)      layer 14 may read this many depths; called with rising values
//   void idle()                nothing to do right now
// On stop it returns at once and leaves the open lanes to the batch.
template <class Hooks>
void run_draft_lanes(int depths, int per_lane, Hooks& h) {
    int submitted = -1, reported = -1;
    bool deferred = true;
    while (!h.stopped()) {
        const int published = std::min(h.published(), depths);
        h.poll();
        if (submitted < 0) {
            if (h.has_free()) {
                h.read(-1, 0);
                submitted = 0;
                continue;
            }
        } else {
            const int finished = h.finished(submitted);
            if (finished > reported) h.done(reported = finished);
            if (published > submitted && h.has_free()) {
                const int to = std::min(published, submitted + per_lane);
                h.read(submitted, to);
                submitted = to;
                continue;
            }
            if (submitted == depths) {
                if (deferred && h.has_free()) {
                    deferred = false;
                    if (h.deferred()) {
                        h.read(depths, depths);
                        continue;
                    }
                }
                if (!deferred && !h.waiting()) return;
            }
        }
        h.idle();
    }
}

} // namespace ds41::engram_dpf
