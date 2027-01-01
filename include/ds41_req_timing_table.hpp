#ifndef DS41_REQ_TIMING_TABLE_HPP
#define DS41_REQ_TIMING_TABLE_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ds41 {

// Fixed-size, lock-free table of admission -> prompt-read-start times, keyed and stamped
// by request id. Engine writers (serialized by the engine mutex) publish one slot; the
// HTTP thread looks up without taking the engine mutex, so DS41_EARLY_PUBLISH and the
// next step cannot stall a first token. No heap allocation, and a collision overwrites
// only that single slot. Validity is explicit so every request id (including 0 and
// UINT64_MAX) is usable.
class ReqTimingTable {
public:
    static constexpr size_t kSlots = 4096u;

    void publish(uint64_t request_id, uint64_t admitted_to_read_us) noexcept {
        Slot& s = slots_[request_id % kSlots];
        const uint64_t seq = s.seq.fetch_add(1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        s.request_id.store(request_id, std::memory_order_relaxed);
        s.admitted_to_read_us.store(admitted_to_read_us, std::memory_order_relaxed);
        s.valid.store(1u, std::memory_order_relaxed);
        s.seq.store(seq + 2u, std::memory_order_release);
    }

    void invalidate(uint64_t request_id) noexcept {
        Slot& s = slots_[request_id % kSlots];
        const uint64_t seq = s.seq.fetch_add(1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        if (s.valid.load(std::memory_order_relaxed) != 0u &&
            s.request_id.load(std::memory_order_relaxed) == request_id) {
            s.valid.store(0u, std::memory_order_relaxed);
        }
        s.seq.store(seq + 2u, std::memory_order_release);
    }

    bool lookup(uint64_t request_id, uint64_t* out_admitted_to_read_us) const noexcept {
        const Slot& s = slots_[request_id % kSlots];
        for (int i = 0; i < 64; ++i) {
            const uint64_t seq1 = s.seq.load(std::memory_order_acquire);
            if ((seq1 & 1u) != 0u) continue;
            const uint8_t valid = s.valid.load(std::memory_order_relaxed);
            const uint64_t rid = s.request_id.load(std::memory_order_relaxed);
            const uint64_t us = s.admitted_to_read_us.load(std::memory_order_relaxed);
            // Keep the payload loads above the second sequence read on weakly ordered CPUs.
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t seq2 = s.seq.load(std::memory_order_relaxed);
            if (seq1 != seq2) continue;
            if (valid == 0u || rid != request_id) return false;
            if (out_admitted_to_read_us) *out_admitted_to_read_us = us;
            return true;
        }
        return false;
    }

private:
    struct Slot {
        std::atomic<uint64_t> seq{0};
        std::atomic<uint8_t> valid{0};
        std::atomic<uint64_t> request_id{0};
        std::atomic<uint64_t> admitted_to_read_us{0};
    };
    Slot slots_[kSlots];
};

} // namespace ds41

#endif
