#pragma once
// ============================================================================
// include/ds41_vision_job.hpp: sliced Vision on rank 0 (DS41_VISION_ASYNC, on by default with two and four ranks).
//
// Zero-CUDA header (host-testable on macOS and Linux), the same for 1 to 4 ranks.
//
// With DS41_VISION_ASYNC=0 rank 0 runs the whole ViT inside a submit, and every decode
// stream waits for it. Otherwise the image becomes a job. Rank 0 runs the job in
// units of a few milliseconds, up to DS41_VISION_ASYNC_QUANTUM_MS per engine step,
// between two decode steps:
//
//   ds41_engine_vision_begin   checks memory, copies the patches, queues the job
//   ds41_engine_step           runs one quantum (Quantum) of the oldest job
//   ds41_engine_vision_poll    returns the rows once the whole image is encoded
//   ds41_engine_submit_images  takes them as features_bf16, as from the cache
//
// Workers see nothing of this: no command, no message. They run the same switch
// only so that ranks with different settings do not start together.
//
// The state of a paused encode is the encoder workspace, which nothing else uses,
// so a pause copies nothing. An attention unit is a range of query rows. A row
// reads all keys and values but no other query row, so the cuts never change bits.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_kv_make_room.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <list>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace ds41::vision_job {

// A scheduling hint only. Inspect the borrowed buffers at admission and never
// retain a pointer. Skipped prefix images did not participate in this prefill.
inline bool shares_feature_rows(const ds41_image_ref_t* images, size_t count) noexcept {
    if (count < 2) return false;
    const uint16_t* seen[vision::kVisionMaxNewImages];
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& image = images[i];
        if (image.result != DS41_IMAGE_CACHED || !image.features_bf16) continue;
        if (std::find(seen, seen + used, image.features_bf16) != seen + used) return true;
        if (used == vision::kVisionMaxNewImages) return false;
        seen[used++] = image.features_bf16;
    }
    return false;
}

using Clock = std::chrono::steady_clock;

// ---- Switches ----------------------------------------------------------------------------------------------

inline constexpr const char* kEnv        = "DS41_VISION_ASYNC";
inline constexpr const char* kQuantumEnv = "DS41_VISION_ASYNC_QUANTUM_MS";

inline constexpr int kQuantumDefaultMs = 40;
inline constexpr int kQuantumMinMs     = 8;   // one unit
inline constexpr int kQuantumMaxMs     = 100; // hard cap of what one step may add to a token gap

// Auto (unset or empty): on where TpFeaturePolicy::picture_defaults says so, unless something else encodes the images:
// DS41_VISION_TP, a --shard-vision pack or DS41_VISION_DP. "1" also takes them away from DS41_VISION_DP. Anything else: off.
enum class Setting : uint8_t { Auto, Off, On };
inline Setting setting_from_str(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return Setting::Auto;
    return std::strcmp(v, "1") == 0 ? Setting::On : Setting::Off;
}
inline bool recognised(const char* v) noexcept { return setting_from_str(v) != Setting::Off || std::strcmp(v, "0") == 0; }
inline Setting env_setting() noexcept { return setting_from_str(std::getenv(kEnv)); }

// A value that is not a whole number gives the default; any other is clamped to the range above.
inline int quantum_ms_from_str(const char* v, bool* changed = nullptr) noexcept {
    if (changed) *changed = false;
    if (v == nullptr || v[0] == '\0') return kQuantumDefaultMs;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') {
        if (changed) *changed = true;
        return kQuantumDefaultMs;
    }
    const int out = static_cast<int>(std::clamp<long>(n, kQuantumMinMs, kQuantumMaxMs));
    if (changed) *changed = out != n;
    return out;
}
inline int env_quantum_ms() noexcept { return quantum_ms_from_str(std::getenv(kQuantumEnv)); }

// The job runs on the full weights of rank 0, which a TP4 slice (DS41_VISION_TP=1, --shard-vision) does not have.
inline constexpr bool conflicts_with_tp(Setting s, bool vision_tp_active) noexcept {
    return s == Setting::On && vision_tp_active;
}
// Every rank gets the same answer: the arguments are part of the startup agreement.
inline constexpr bool effective(Setting s, bool on_by_default, bool vision_enabled, bool vision_tp_active,
                                bool vision_dp_active) noexcept {
    return vision_enabled && !vision_tp_active && (s == Setting::On || (s == Setting::Auto && on_by_default && !vision_dp_active));
}

// Startup agreement: unchanged while off.
// The tag digit is the revision of the scheduler. All ranks need the same quantum too: one configuration
// for the cluster.
inline uint64_t fold_startup_agreement(uint64_t digest, bool active, int quantum_ms) noexcept {
    if (!active) return digest;
    for (const uint8_t b : {uint8_t('V'), uint8_t('A'), uint8_t('S'), uint8_t('1'), static_cast<uint8_t>(quantum_ms)}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

// ---- Units -------------------------------------------------------------------------------------------------

enum class UnitKind : uint8_t {
    Embed,    // patches to the GPU, patch projection, rotary tables
    AttnPre,  // norm, QKV projection, split and rotary
    AttnRows, // attention of the query rows [q_begin, q_end) with all keys and values
    AttnPost, // output projection and residual
    Mlp,      // norm, SwiGLU, residual
    Final,    // norm, 3x3 unfold, aligner, span assembly
};
inline constexpr size_t kUnitKinds = 6u;

struct Unit {
    UnitKind kind   = UnitKind::Embed;
    uint32_t layer  = 0u;
    uint32_t q_begin = 0u, q_end = 0u; // AttnRows only
};

inline constexpr uint32_t kQueryAlign   = 128u; // cut on multiples of this: the scalar kernel needs 4, a tensor-core one whole blocks
inline constexpr double   kUnitTargetMs = 8.0;

// The rules of VisionGrid1214::valid(), which needs the encoder header.
inline constexpr bool valid_grid(uint32_t h, uint32_t w) noexcept {
    return h >= 1u && w >= 1u && h <= vision::kVisionMaxVitDim && w <= vision::kVisionMaxVitDim &&
           static_cast<uint64_t>(h) * w <= vision::kVisionMaxPatches &&
           vision::num_image_tokens(vision::ceil_div_u32(h, vision::kVisionDownsampleRatio),
                                    vision::ceil_div_u32(w, vision::kVisionDownsampleRatio)) <= vision::kVisionMaxTokens;
}

// The whole encode of one image as a fixed list of units, addressed by index.
struct UnitPlan {
    uint32_t n_vit_h = 0u, n_vit_w = 0u;
    uint32_t attn_rows = 0u; // query rows per attention unit

    constexpr uint32_t patches() const noexcept { return n_vit_h * n_vit_w; }
    constexpr bool valid() const noexcept { return valid_grid(n_vit_h, n_vit_w) && attn_rows != 0u && attn_rows % 4u == 0u; }
    constexpr uint32_t attn_units() const noexcept { return vision::ceil_div_u32(patches(), attn_rows); }
    constexpr uint32_t units_per_layer() const noexcept { return attn_units() + 3u; }
    constexpr uint32_t count() const noexcept { return 2u + vision::kVisionLayers * units_per_layer(); }

    constexpr Unit at(uint32_t i) const noexcept {
        if (i == 0u) return {UnitKind::Embed};
        if (i + 1u >= count()) return {UnitKind::Final};
        const uint32_t layer = (i - 1u) / units_per_layer(), k = (i - 1u) % units_per_layer(), n = attn_units();
        if (k == 0u) return {UnitKind::AttnPre, layer};
        if (k <= n) return {UnitKind::AttnRows, layer, (k - 1u) * attn_rows, std::min(k * attn_rows, patches())};
        return {k == n + 1u ? UnitKind::AttnPost : UnitKind::Mlp, layer};
    }
};

// One attention unit per layer: what the synchronous encoder runs.
inline constexpr UnitPlan whole_plan(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return {n_vit_h, n_vit_w, vision::ceil_div_u32(n_vit_h * n_vit_w, 4u) * 4u};
}

// As few equal attention units as keep each one under `target_ms`.
inline UnitPlan sliced_plan(uint32_t n_vit_h, uint32_t n_vit_w, double attn_ns_per_pair,
                            double target_ms = kUnitTargetMs) noexcept {
    const uint32_t L = n_vit_h * n_vit_w;
    if (L == 0u) return {};
    const double fit = target_ms * 1e6 / (std::max(attn_ns_per_pair, 1e-6) * L);
    const uint32_t most = fit >= L ? L : static_cast<uint32_t>(fit) / kQueryAlign * kQueryAlign;
    const uint32_t units = vision::ceil_div_u32(L, std::max(most, kQueryAlign));
    return {n_vit_h, n_vit_w, vision::ceil_div_u32(vision::ceil_div_u32(L, units), kQueryAlign) * kQueryAlign};
}

// What rank 0 tells the encoder to run next. The encoder compares every field with its own state, so a gap,
// a repeat or a unit of another image never runs. All rank-0 decisions pass through here.
struct Ticket {
    uint64_t job = 0u;
    uint32_t seq = 0u;                 // index of the unit in the plan
    uint32_t n_vit_h = 0u, n_vit_w = 0u;
    uint32_t attn_rows = 0u;
};

// Position of the encoder in the running job.
struct Cursor {
    uint64_t job = 0u; // 0 = no job
    UnitPlan plan{};
    uint32_t next = 0u;

    bool active() const noexcept { return job != 0u; }
    bool complete() const noexcept { return active() && next == plan.count(); }
    void reset() noexcept { *this = Cursor{}; }

    bool begin(uint64_t id, const UnitPlan& p) noexcept {
        if (active() || id == 0u || !p.valid()) return false;
        job = id;
        plan = p;
        next = 0u;
        return true;
    }
    const char* reject_reason(const Ticket& t) const noexcept {
        if (!active()) return "no vision job is open";
        if (t.job != job) return "unit of another vision job";
        if (t.n_vit_h != plan.n_vit_h || t.n_vit_w != plan.n_vit_w || t.attn_rows != plan.attn_rows) return "grid or row split changed";
        if (t.seq < next) return "vision unit repeated";
        if (t.seq > next) return "vision unit skipped";
        return next < plan.count() ? nullptr : "vision job is already complete";
    }
};

// ---- Time --------------------------------------------------------------------------------------------------

// Nanoseconds per unit of work: query-key pairs (over all 16 heads) for AttnRows, patches for everything else.
// Rank-0 wall clock only: it moves the cuts, never a bit of the result. The attention rate starts with the one of the
// kernel in use, because a job keeps the cuts it starts with: from the scalar rate, the first full HD image after a
// start ran in 1,154 units instead of 130 and took 0.16 s longer. The other rates are estimates.
class CostModel {
public:
    static constexpr double kAttnScalar = 3.5; // 262 ms per layer at 8,649 patches
    static constexpr double kAttnTensor = 0.1; // DS41_VISION_VIT_MMA: 6.7 ms per layer, and 0.16 ms per unit
    static constexpr std::array<double, kUnitKinds> kStart{150.0, 250.0, kAttnScalar, 80.0, 450.0, 450.0};

    explicit CostModel(double attn_ns = kAttnScalar) noexcept { ns_[size_t(UnitKind::AttnRows)] = attn_ns; }

    double attn_ns_per_pair() const noexcept { return ns_[size_t(UnitKind::AttnRows)]; }
    void set_attn_ns_per_pair(double ns) noexcept {
        if (!std::isfinite(ns) || ns <= 0.0) return;
        ns_[size_t(UnitKind::AttnRows)] = std::clamp(ns, kAttnTensor / 256.0, kAttnScalar * 8.0);
    }
    double predict_ms(const UnitPlan& p, const Unit& u) const noexcept { return ns_[size_t(u.kind)] * work(p, u) * 1e-6; }

    void note(const UnitPlan& p, const Unit& u, double ms) noexcept {
        const double w = work(p, u);
        if (!std::isfinite(ms) || ms <= 0.0 || w <= 0.0) return;
        const size_t k = size_t(u.kind);
        // Bounded, so that one stall (a page fault storm, a debugger) cannot shape the plans after it.
        const double seen = std::clamp(ms * 1e6 / w, kStart[k] / 256.0, kStart[k] * 8.0);
        ns_[k] += 0.25 * (seen - ns_[k]);
    }

private:
    static double work(const UnitPlan& p, const Unit& u) noexcept {
        return u.kind == UnitKind::AttnRows ? double(u.q_end - u.q_begin) * p.patches() : double(p.patches());
    }
    std::array<double, kUnitKinds> ns_ = kStart;
};

// The vision time of one engine step. At least one unit runs, so a job always advances.
class Quantum {
public:
    explicit Quantum(double budget_ms) noexcept : budget_ms_(budget_ms) {}
    bool fits(double next_ms) const noexcept { return units_ == 0u || spent_ms_ + next_ms <= budget_ms_; }
    void note(double ms) noexcept { spent_ms_ += std::max(ms, 0.0); ++units_; }
    double spent_ms() const noexcept { return spent_ms_; }
    uint32_t units() const noexcept { return units_; }

private:
    double budget_ms_;
    double spent_ms_ = 0.0;
    uint32_t units_ = 0u;
};

// A step runs a vision quantum or prefill, never both. While both wait they take turns.
class Turn {
public:
    bool vision_next(bool job_waits, bool prefill_waits) const noexcept { return job_waits && (!prefill_waits || !after_vision_); }
    void note_vision() noexcept { after_vision_ = true; }
    void note_prefill() noexcept { after_vision_ = false; }

private:
    bool after_vision_ = false;
};

// ---- Memory ------------------------------------------------------------------------------------------------

inline constexpr size_t patch_elems(uint32_t h, uint32_t w) noexcept { return size_t(h) * w * vision::kVisionPatchDim; }
inline constexpr size_t span_rows(uint32_t h, uint32_t w) noexcept {
    return vision::num_image_tokens(vision::ceil_div_u32(h, vision::kVisionDownsampleRatio),
                                    vision::ceil_div_u32(w, vision::kVisionDownsampleRatio));
}
inline constexpr size_t span_elems(uint32_t h, uint32_t w) noexcept { return span_rows(h, w) * vision::kVisionTextHidden; }
// Host memory of one job: BF16 patches and BF16 rows. The GPU side is the workspace reserved at startup.
inline constexpr size_t job_bytes(uint32_t h, uint32_t w) noexcept { return (patch_elems(h, w) + span_elems(h, w)) * sizeof(uint16_t); }

struct MemoryView {
    bool     known     = false; // MemAvailable could be read
    uint64_t avail_mib = 0u;
    uint64_t floor_mib = 0u;
};
inline constexpr uint64_t kHeadroomMib = 64u; // as image admission in ds41_engine_submit_images

// Fails closed: an unknown MemAvailable is no memory.
inline constexpr bool memory_fits(const MemoryView& m, size_t bytes) noexcept {
    return m.known && m.avail_mib >= m.floor_mib + kHeadroomMib + (bytes + 1048575u) / 1048576u;
}
// MiB above the floor that the images of a request need for their rows: the GPU slab, two copies on the host, the buffer for the
// other ranks, and the headroom. `missing`: rows that are not encoded yet. With slices the server itself will hold them once more.
inline constexpr size_t rows_need_mib(size_t rows, size_t missing, bool slices) noexcept {
    return (rows * 4u + (slices ? missing : 0u) + 1048575u) / 1048576u + static_cast<size_t>(kHeadroomMib);
}
// May the buffers of the loaded encoder grow by `bytes` for a job that starts now? The headroom above is for the time
// between the admission and this check, so only the floor counts here.
inline constexpr bool growth_fits(const MemoryView& m, size_t bytes) noexcept {
    return bytes == 0u || (m.known && m.avail_mib >= m.floor_mib + (bytes + 1048575u) / 1048576u);
}

// ---- Jobs --------------------------------------------------------------------------------------------------

using SourceId = std::array<uint8_t, 32>;

inline constexpr size_t   kMaxJobs           = 4u; // running, waiting or not yet collected: at most ~82 MiB of host memory
inline constexpr uint32_t kDefaultDeadlineMs = 120000u;
inline constexpr uint32_t kMaxDeadlineMs     = 3600000u;

enum class State : uint32_t {
    Queued  = DS41_VISION_JOB_QUEUED,
    Running = DS41_VISION_JOB_RUNNING,
    Done    = DS41_VISION_JOB_DONE,
    Failed  = DS41_VISION_JOB_FAILED,
};

struct Job {
    uint64_t id = 0u;
    SourceId source{};
    uint32_t n_vit_h = 0u, n_vit_w = 0u;
    State state = State::Queued;
    ds41_status_t error = DS41_OK;
    uint32_t refs = 1u; // begin calls that share this job
    UnitPlan plan{};
    uint32_t next_unit = 0u;
    Clock::time_point created{}, deadline{};
    double   gpu_ms = 0.0;
    uint32_t quanta = 0u;
    bool     reported = false; // take_results() has seen the outcome

    std::unique_ptr<uint16_t[]> patches; // until Done or Failed
    std::unique_ptr<uint16_t[]> rows;    // from Running on; readable only when Done

    // Set before a copy to or from the buffers is queued, cleared after a successful stream sync. A job that
    // goes away in between leaks its buffers, because the GPU may still use them.
    bool gpu_busy = false;

    Job() = default;
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;
    ~Job() { drop_buffers(); }

    void drop_buffers() noexcept {
        if (gpu_busy) {
            (void)patches.release();
            (void)rows.release();
        }
        patches.reset();
        rows.reset();
    }
    bool open() const noexcept { return state == State::Queued || state == State::Running; }
    Ticket ticket() const noexcept { return {id, next_unit, n_vit_h, n_vit_w, plan.attn_rows}; }
};

struct Request {
    SourceId source{}; // all-zero = unknown: never shared
    uint32_t n_vit_h = 0u, n_vit_w = 0u;
    uint32_t deadline_ms = 0u; // 0 = kDefaultDeadlineMs
};

// The parked prefixes that image requests continue, from the moment they are asked for new images until their last submit.
// Meanwhile an image of any request may need room, and its prefix may be all that keeps such a request within the limits.
class WaitingPrefixes {
public:
    static constexpr size_t kMax = 64u;
    static constexpr std::chrono::minutes kLongest{10}; // for a request that never comes back
    // `needed`: without this prefix the request has too many new images.
    void put(uint64_t request, int32_t slot, bool needed, Clock::time_point now) {
        drop(request);
        if (slot < 0) return;
        if (all_.size() == kMax) all_.erase(all_.begin());
        all_.push_back({request, slot, needed, now + kLongest});
    }
    void drop(uint64_t request) {
        all_.erase(std::remove_if(all_.begin(), all_.end(), [&](const Entry& e) { return e.request == request; }), all_.end());
    }
    // The prefixes to keep: all of them, or if that leaves too little room, only the needed ones.
    std::vector<int32_t> slots(bool only_needed, Clock::time_point now) const {
        std::vector<int32_t> out;
        for (const Entry& e : all_) {
            if (now < e.until && (e.needed || !only_needed)) out.push_back(e.slot);
        }
        return out;
    }

private:
    struct Entry { uint64_t request; int32_t slot; bool needed; Clock::time_point until; };
    std::vector<Entry> all_; // oldest first
};

// make_room_idle() beside waiting requests. Their prefixes go last, and those that they need never.
//   reclaimable(keep) -> uint64_t   the KV in MiB that can be unmapped without these prefixes
//   evict_lru(keep) -> int          as there, but none of these
template <typename ReclaimableFn, typename AvailFn, typename ShrinkFn, typename EvictFn>
kv_vmm::MakeRoom make_room_beside(const WaitingPrefixes& waiting, Clock::time_point now, uint64_t need_mib, uint64_t spare_mib,
                                  ReclaimableFn&& reclaimable, AvailFn&& avail, ShrinkFn&& shrink, EvictFn&& evict_lru,
                                  uint64_t extra_reclaimable_mib = 0u) {
    for (bool only_needed = false;; only_needed = true) {
        const std::vector<int32_t> keep = waiting.slots(only_needed, now);
        const auto r = kv_vmm::make_room_idle(
            need_mib, spare_mib, reclaimable(keep), avail, shrink, [&] { return evict_lru(keep); },
            extra_reclaimable_mib);
        if (r != kv_vmm::MakeRoom::kShort || only_needed || keep.empty()) return r;
        // If post-KV fallback (e.g. Engram trim) can now cover the remaining deficit after pass 1,
        // stop before pass 2 so waiting prefixes are preserved.
        if (extra_reclaimable_mib > 0u) {
            uint64_t cur_mib = 0u;
            if (avail(cur_mib)) {
                const uint64_t with_extra = (cur_mib > std::numeric_limits<uint64_t>::max() - extra_reclaimable_mib)
                    ? std::numeric_limits<uint64_t>::max()
                    : (cur_mib + extra_reclaimable_mib);
                if (with_extra >= need_mib) return r;
            }
        }
    }
}

// begin() without a way to free memory.
struct NoRoom {
    MemoryView operator()(uint64_t /*need_mib*/) const noexcept { return {}; }
};

// The jobs of rank 0, oldest first. Not thread-safe: the engine calls it under its mutex.
class JobTable {
public:
    // Queues a job, or joins the one that already encodes the same picture. `fill(dst, n)` writes the BF16
    // patches. Order of the checks: arguments, sharing, queue length, memory; only then an allocation.
    // `encoder_mib`: what the encoder still has to load or to grow for this picture. If the memory is short,
    // `make_room(need_mib)` may free some and returns what is there then.
    template <typename Fill, typename MakeRoom = NoRoom>
    ds41_status_t begin(const Request& q, const MemoryView& mem, Clock::time_point now, Fill&& fill, uint64_t& id,
                        size_t encoder_mib = 0u, MakeRoom&& make_room = {}) {
        id = 0u;
        if (!valid_grid(q.n_vit_h, q.n_vit_w)) return DS41_ERR_INVALID_ARG;
        const uint32_t ms = q.deadline_ms == 0u ? kDefaultDeadlineMs : std::min(q.deadline_ms, kMaxDeadlineMs);
        const Clock::time_point deadline = now + std::chrono::milliseconds(ms);
        if (Job* j = same_picture(q)) {
            ++j->refs;
            j->deadline = std::max(j->deadline, deadline);
            id = j->id;
            return DS41_OK;
        }
        if (jobs_.size() >= kMaxJobs) return DS41_ERR_ADMISSION;
        const size_t bytes = job_bytes(q.n_vit_h, q.n_vit_w) + pending_row_bytes();
        const uint64_t need_mib = mem.floor_mib + std::max<uint64_t>(encoder_mib, kHeadroomMib) + (bytes + 1048575u) / 1048576u;
        const auto fits = [&](const MemoryView& m) { return m.known && m.avail_mib >= need_mib; };
        if (!fits(mem) && !(mem.known && fits(make_room(need_mib)))) return DS41_ERR_OOM_FLOOR;
        const size_t n = patch_elems(q.n_vit_h, q.n_vit_w);
        std::unique_ptr<uint16_t[]> patches(new (std::nothrow) uint16_t[n]);
        if (!patches) return DS41_ERR_OOM_FLOOR;
        fill(patches.get(), n);
        Job& j = jobs_.emplace_back();
        j.id = ++last_id_;
        j.source = q.source;
        j.n_vit_h = q.n_vit_h;
        j.n_vit_w = q.n_vit_w;
        j.created = now;
        j.deadline = deadline;
        j.patches = std::move(patches);
        id = j.id;
        return DS41_OK;
    }

    // The job that begin() would join for this request, if there is one. It needs no more memory.
    Job* same_picture(const Request& q) noexcept {
        if (q.source == SourceId{}) return nullptr;
        for (Job& j : jobs_) {
            if (j.state != State::Failed && j.source == q.source && j.n_vit_h == q.n_vit_h && j.n_vit_w == q.n_vit_w) return &j;
        }
        return nullptr;
    }

    // True while a step has vision work to do.
    bool waits() const noexcept {
        return std::any_of(jobs_.begin(), jobs_.end(), [](const Job& j) { return j.open(); });
    }

    // The job that next() looks at first: the running one or the oldest queued one. Jobs past their deadline fail here.
    Job* peek(Clock::time_point now) noexcept {
        for (Job& j : jobs_) {
            if (j.open() && now >= j.deadline) fail(j, DS41_ERR_ADMISSION);
        }
        Job* queued = nullptr;
        for (Job& j : jobs_) {
            if (j.state == State::Running) return &j;
            if (j.state == State::Queued && queued == nullptr) queued = &j;
        }
        return queued;
    }

    // The running job, or the oldest queued one after its own memory check. Jobs past their deadline and jobs
    // without memory fail here, and decode goes on. nullptr = nothing to run.
    Job* next(const MemoryView& mem, const CostModel& cost, Clock::time_point now) {
        Job* const first = peek(now);
        if (first == nullptr || first->state == State::Running) return first;
        for (Job& j : jobs_) {
            if (j.state != State::Queued) continue;
            const size_t n = span_elems(j.n_vit_h, j.n_vit_w);
            if (memory_fits(mem, n * sizeof(uint16_t))) j.rows.reset(new (std::nothrow) uint16_t[n]);
            if (!j.rows) {
                fail(j, DS41_ERR_OOM_FLOOR);
                continue;
            }
            j.plan = sliced_plan(j.n_vit_h, j.n_vit_w, cost.attn_ns_per_pair());
            j.state = State::Running;
            return &j;
        }
        return nullptr;
    }

    // The rows are in `rows` and the stream was synced. Refused if a unit is missing.
    static bool finish(Job& j) noexcept {
        if (j.state != State::Running || j.gpu_busy || j.next_unit != j.plan.count() || !j.rows) return false;
        j.state = State::Done;
        j.patches.reset();
        return true;
    }
    static void fail(Job& j, ds41_status_t why) noexcept {
        if (!j.open()) return;
        j.state = State::Failed;
        j.error = why;
        j.drop_buffers();
    }
    size_t fail_open(ds41_status_t why) noexcept {
        size_t n = 0u;
        for (Job& j : jobs_) {
            if (j.open()) {
                fail(j, why);
                ++n;
            }
        }
        return n;
    }

    Job* find(uint64_t id) noexcept {
        for (Job& j : jobs_) {
            if (j.id == id) return &j;
        }
        return nullptr;
    }
    // One begin call gives its job up. The last one ends the job, in any state.
    bool release(uint64_t id) noexcept {
        for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
            if (it->id != id) continue;
            if (--it->refs == 0u) jobs_.erase(it);
            return true;
        }
        return false;
    }
    // Calls fn(job) once for every job that has finished or failed since the last call.
    template <typename Fn>
    void take_results(Fn&& fn) {
        for (Job& j : jobs_) {
            if (j.open() || j.reported) continue;
            j.reported = true;
            fn(static_cast<const Job&>(j));
        }
    }
    // The GPU may still use the buffers of the running job: from now on they are never freed.
    void mark_gpu_lost() noexcept {
        for (Job& j : jobs_) {
            if (j.state == State::Running) j.gpu_busy = true;
        }
    }
    void clear() noexcept { jobs_.clear(); }
    size_t size() const noexcept { return jobs_.size(); }

private:
    // Rows that queued jobs will still allocate.
    size_t pending_row_bytes() const noexcept {
        size_t n = 0u;
        for (const Job& j : jobs_) {
            if (j.state == State::Queued) n += span_elems(j.n_vit_h, j.n_vit_w) * sizeof(uint16_t);
        }
        return n;
    }

    std::list<Job> jobs_;
    uint64_t last_id_ = 0u; // ids are never reused
};

// ds41_engine_vision_poll: the rows only of a finished job, and only into a buffer of the exact size.
inline ds41_status_t read_job(const Job& j, uint16_t* out, size_t out_elems, ds41_vision_job_status_t& st) noexcept {
    st.state = static_cast<uint32_t>(j.state);
    st.error = j.error;
    st.units_done = j.next_unit;
    st.units_total = j.plan.valid() ? j.plan.count() : 0u;
    st.gpu_ms = j.gpu_ms;
    st.quanta = j.quanta;
    if (out == nullptr || j.state != State::Done) return DS41_OK;
    const size_t n = span_elems(j.n_vit_h, j.n_vit_w);
    if (out_elems != n) return DS41_ERR_INVALID_ARG;
    std::memcpy(out, j.rows.get(), n * sizeof(uint16_t));
    return DS41_OK;
}

// ---- One step ----------------------------------------------------------------------------------------------

enum class Outcome : uint8_t {
    Idle, // no job to run
    Ran,  // at least one unit ran, or a job failed alone: decode goes on
    Lost, // a GPU wait failed: the engine must stop, and the buffers of the job are quarantined
};

// Runs one quantum. The backend is the encoder on its stream (engine) or a stand-in (mock engine, tests):
//
//   bool join()                       waits for everything a decode step left running; false = GPU wait failed
//   bool open(Job&, std::string*)     prepares the encoder for the job; may fail the job itself, with its own reason
//   bool run(Job&, const Ticket&, std::string*)   queues one unit
//   bool copy_rows(Job&, std::string*)            queues the copy of the finished rows into job.rows
//   bool sync()                       waits for the stream; false = GPU wait failed
//   void close()                      forgets the encoder state of the job; nothing is running
//   Clock::time_point now()
//
// Nothing is queued when this returns, unless the outcome is Lost.
template <typename Backend>
Outcome run_quantum(JobTable& table, CostModel& cost, const MemoryView& mem, int quantum_ms, Backend& gpu,
                    std::string* err = nullptr) {
    Job* job = table.next(mem, cost, gpu.now());
    if (job == nullptr) {
        gpu.close();
        return Outcome::Idle;
    }
    const auto lost = [&] {
        job->gpu_busy = true;
        return Outcome::Lost;
    };
    if (!gpu.join()) return lost();
    const auto expire_job = [&] {
        gpu.close();
        JobTable::fail(*job, DS41_ERR_ADMISSION);
        return Outcome::Ran;
    };
    if (gpu.now() >= job->deadline) return expire_job();
    const auto fail_job = [&] {
        if (!gpu.sync()) return lost();
        job->gpu_busy = false;
        gpu.close();
        JobTable::fail(*job, DS41_ERR_INTERNAL);
        return Outcome::Ran;
    };
    if (job->next_unit == 0u) {
        gpu.close(); // state of a job that was cancelled or expired
        if (!gpu.open(*job, err)) return fail_job();
    }
    ++job->quanta;
    Quantum quantum(quantum_ms);
    while (job->next_unit < job->plan.count()) {
        if (gpu.now() >= job->deadline) return expire_job();
        const Unit unit = job->plan.at(job->next_unit);
        if (!quantum.fits(cost.predict_ms(job->plan, unit))) return Outcome::Ran;
        const auto t0 = gpu.now();
        job->gpu_busy = true;
        if (!gpu.run(*job, job->ticket(), err)) return fail_job();
        const bool last = job->next_unit + 1u == job->plan.count();
        if (last && !gpu.copy_rows(*job, err)) return fail_job();
        if (!gpu.sync()) return lost();
        job->gpu_busy = false;
        ++job->next_unit;
        const auto t1 = gpu.now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        cost.note(job->plan, unit, ms);
        quantum.note(ms);
        job->gpu_ms += ms;
        if (t1 >= job->deadline) return expire_job();
    }
    gpu.close();
    if (!JobTable::finish(*job)) JobTable::fail(*job, DS41_ERR_INTERNAL);
    return Outcome::Ran;
}

} // namespace ds41::vision_job
