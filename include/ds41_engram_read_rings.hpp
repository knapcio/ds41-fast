#pragma once
// Split one large Engram NVMe miss batch over several io_uring readers of the same shard.
//
// One submitting thread tops out near 700K 4 KiB reads/s on GB10. In the first prefill chunk
// nothing hides the L1 read, so the GPU idles after L0 until the slowest rank has its rows.
// Every row goes to the destination the single-reader path uses, so the bytes are identical.
// This is local I/O only: ranks need not agree on it, and any failure returns false so that
// the caller repeats the whole batch on its primary reader.

#include "ds41_engram_uring.hpp"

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

class ReadRings {
public:
    // Opens rings - 1 readers next to the caller's primary one. Fewer is fine: size() reports what is usable.
    void open(const std::string& path, const ReaderOptions& opts, int rings) {
        extra_.clear();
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
             uint32_t gap_pages, Pool& pool) {
        const size_t rings = plans_.size();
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

private:
    bool run_one(size_t i, size_t rings, RawUringEngramReader& primary, SlabLease& primary_lease,
                 const std::vector<CoalescedPageTask>& tasks, uint8_t* const* dst_ptrs, uint8_t* dst_base,
                 size_t dst_rows, uint32_t row_bytes, uint32_t gap_pages) {
        const auto first = tasks.begin() + static_cast<std::ptrdiff_t>(tasks.size() * i / rings);
        const auto last = tasks.begin() + static_cast<std::ptrdiff_t>(tasks.size() * (i + 1u) / rings);
        if (first == last) return true;
        RawUringEngramReader& reader = i == 0u ? primary : *extra_[i - 1u];
        EngramCoalescingPlan& plan = plans_[i];
        plan.mutable_tasks().assign(first, last);
        if (!plan.build_from_scratch(reader.max_sqe_bytes(), gap_pages)) return false;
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
};

} // namespace ds41::engram
