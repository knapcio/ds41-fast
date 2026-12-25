#pragma once
// Split one large Engram NVMe miss batch over several io_uring readers of the same shard.
//
// One submitting thread tops out near 700K 4 KiB reads/s on GB10. In the first prefill chunk
// nothing hides the L1 read, so the GPU idles after L0 until the slowest rank has its rows.
// Every row goes to the destination the single-reader path uses, so the bytes are identical.
// With NVMe expert offload (one and two nodes) the rows of one page go to one reader, so no page is read twice. Three and
// four nodes give each reader an equal part of the token order, as before: not measured there.
// This is local I/O only: ranks need not agree on it, and any failure returns false so that
// the caller repeats the whole batch on its primary reader.

#include "ds41_engram_uring.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace ds41::engram {

inline constexpr int    kDefaultReadRings = 4;
inline constexpr int    kMaxReadRings = 6;
inline constexpr size_t kReadRingsMinRows = 4096u; // decode (M <= 96) never reaches this

// DS41_ENGRAM_READ_RINGS: 1 = single reader (previous behaviour), default 4, at most 6.
inline int parse_read_rings(const char* v) noexcept {
    if (!v || !*v) return kDefaultReadRings;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return kDefaultReadRings;
    return static_cast<int>(std::clamp<long>(n, 1, kMaxReadRings));
}
inline int read_rings_from_env() noexcept { return parse_read_rings(std::getenv("DS41_ENGRAM_READ_RINGS")); }

// DS41_TP1_ENGRAM_IDLE (default 4), one rank: how many readers share the layer 14 read of a prefill, 1 to 4, which then
// waits while the drive reads experts. The GPU needs those experts now and the rows twelve layers later. 0: one reader
// that does not wait.
inline constexpr int kIdleReadersDefault = 4;
inline int parse_idle_readers(const char* v) noexcept {
    if (!v || !*v) return kIdleReadersDefault;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 0;
    return static_cast<int>(std::clamp<long>(n, 0, 4));
}
inline int idle_readers_from_env() noexcept { return parse_idle_readers(std::getenv("DS41_TP1_ENGRAM_IDLE")); }

// May this read wait for the experts? `layer` is the one whose experts the prefill reads now. Every layer from 1 to 12
// has its share of the rows, and a read that is behind goes on beside the experts. So the rows are there in time even
// if the drive is never idle, and the read of a later chunk, which starts at layer 14, never waits.
inline bool may_wait_for_experts(size_t done, size_t total, int layer) noexcept {
    constexpr size_t kLayers = 12u;
    if (layer < 0 || layer > static_cast<int>(kLayers)) return false;
    return done * kLayers >= total * static_cast<size_t>(layer);
}

class ReadRings {
public:
    // Opens rings - 1 readers next to the caller's primary one. Fewer is fine: size() reports what is usable.
    void open(const std::string& path, const ReaderOptions& opts, int rings, int world_size) {
        extra_.clear();
        by_page_ = ds41::tp::uses_nvme_offload(world_size);
        for (int i = 1; i < std::min(rings, kMaxReadRings); ++i) {
            auto r = std::make_unique<RawUringEngramReader>();
            if (!r->open(path, opts)) break;
            extra_.push_back(std::move(r));
        }
        plans_.resize(extra_.size() + 1u);
    }
    // The caller's primary reader is not included.
    void set_slowest_batch_sink(std::atomic<uint64_t>* sink) noexcept {
        for (auto& r : extra_) r->set_slowest_batch_sink(sink);
    }
    int size() const noexcept { return 1 + static_cast<int>(extra_.size()); }
    bool use_for(size_t rows) const noexcept { return !extra_.empty() && rows >= kReadRingsMinRows; }

    // Reads all tasks. Row raw_idx goes to dst_ptrs[raw_idx], or to dst_base + raw_idx * row_bytes when
    // dst_ptrs is null. On false the destinations are unspecified and must be read again.
    template <typename Pool>
    bool run(RawUringEngramReader& primary, SlabLease& lease, const std::vector<CoalescedPageTask>& tasks,
             uint8_t* const* dst_ptrs, uint8_t* dst_base, size_t dst_rows, uint32_t row_bytes,
             uint32_t gap_pages, Pool& pool, const EngramCoalescingPlan::BatchGate& gate = {}) {
        const size_t rings = plans_.size();
        for (auto& p : plans_) p.set_batch_gate(gate);
        std::atomic<bool> ok{true};
        pool.parallel_for(rings, 1u, [&](size_t s, size_t e) {
            for (size_t i = s; i < e; ++i) {
                if (!run_one(i, rings, primary, lease, tasks, dst_ptrs, dst_base, dst_rows, row_bytes, gap_pages)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    // Pages that the last run() has read.
    uint64_t last_pages() const noexcept {
        uint64_t n = 0u;
        for (const auto& p : plans_) n += p.stats().unique_pages;
        return n;
    }

private:
    bool run_one(size_t i, size_t rings, RawUringEngramReader& primary, SlabLease& primary_lease,
                 const std::vector<CoalescedPageTask>& tasks, uint8_t* const* dst_ptrs, uint8_t* dst_base,
                 size_t dst_rows, uint32_t row_bytes, uint32_t gap_pages) {
        RawUringEngramReader& reader = i == 0u ? primary : *extra_[i - 1u];
        EngramCoalescingPlan& plan = plans_[i];
        auto& mine = plan.mutable_tasks();
        if (by_page_) {
            mine.clear();
            mine.reserve(tasks.size() / rings + tasks.size() / 16u);
            for (const CoalescedPageTask& t : tasks) {
                if ((t.page_offset / kPageBytes) % rings == i) mine.push_back(t);
            }
        } else {
            mine.assign(tasks.begin() + static_cast<std::ptrdiff_t>(tasks.size() * i / rings),
                        tasks.begin() + static_cast<std::ptrdiff_t>(tasks.size() * (i + 1u) / rings));
        }
        if (!plan.build_from_scratch(reader.max_sqe_bytes(), gap_pages)) return false;
        if (plan.empty()) return true;
        auto exec = [&](SlabLease& lease) {
            return dst_ptrs
                ? plan.execute_and_scatter_ptrs(reader, lease, dst_ptrs, row_bytes, ReadMode::Auto, dst_rows)
                : plan.execute_and_scatter(reader, lease, dst_base, row_bytes, row_bytes, ReadMode::Auto, dst_rows);
        };
        if (i == 0u) return exec(primary_lease);
        auto lease = reader.acquire_slab_lease();
        return lease && exec(lease);
    }

    std::vector<std::unique_ptr<RawUringEngramReader>> extra_;
    std::vector<EngramCoalescingPlan> plans_;
    bool by_page_ = false;
};

} // namespace ds41::engram
