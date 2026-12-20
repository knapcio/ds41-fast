#pragma once

#include <initializer_list>
#include "ds41_prefill_w2_direct_mr_plan.hpp"

namespace ds41::prefill_dual_mb {

inline bool enabled() noexcept {
    const char* v = std::getenv("DS41_W2_DUAL_MB_REUSE");
    return v && std::atoi(v) == 1;
}

inline bool p24a_enabled() noexcept {
    const char* v = std::getenv("DS41_W2_P24A_DUAL_MB");
    return v && std::atoi(v) == 1;
}

constexpr int kTile = 128;
constexpr int kSlots = 6;
constexpr int kHidden = 5120;
constexpr int kSmem = kTile * (576 / 2 + 2 * 128);

// Shared by the scalar host oracle check and the vectorized GPU epilogue.
// Copy slot 0 verbatim without a shared expert, including negative zero.
template<class T, class Add>
#ifdef __CUDACC__
__device__ __forceinline__
#else
inline
#endif
T ordered_sum(const T* slots, int stride, const T* shared, Add add) {
    T sum = shared ? add(*shared, slots[0]) : slots[0];
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int s = 1; s < kSlots; ++s) sum = add(sum, slots[s * stride]);
    return sum;
}

struct Plan {
    bool valid = false;
    bool separate = false;
    bool native_p24a = false;
    int a_cols = 0;
    int bands = 0;
    size_t local_elems = 0;
    prefill_p16b::W2DirectMrBandPlan a{}, b{};

    // Pack the exact wire geometry into the existing scratch-agreement word.
    // Zero is reserved for allocation failure. Ma and Mb each fit in 15 bits.
    uint64_t agreement(int ma, int mb) const {
        if (!valid) return 1;
        return 2u | (uint64_t(separate) << 2) | (uint64_t(bands) << 3) |
               (uint64_t(ma) << 8) | (uint64_t(mb) << 23) | (uint64_t(native_p24a) << 38);
    }
    // A GB10 16K pair fits one 256-column FP32 sweep in L2. Use
    // stream order for scratch reuse, with one counter per sweep.
    bool independent_sweeps() const { return native_p24a && bands == 10 && a_cols == 256; }
    int grids_per_pair() const { return independent_sweeps() ? a.tiles_per_band : 1; }
    int transfers() const { return bands * (separate ? 2 : 1); }
    bool is_b(int i) const { return separate && (i & 1); }
    int band(int i) const { return separate ? i / 2 : i; }
    const prefill_p16b::W2DirectMrBandPlan& wire(int i) const { return is_b(i) ? b : a; }
    size_t local_offset(int i) const {
        return (is_b(i) ? bands * a.q_elems : 0u) + band(i) * wire(i).q_elems;
    }
};

// P34B reserves two independent TX slots. A and B share one cyclic
// accumulator indexed by global token. Bound that working set using the
// *combined* row count, independently of the two NIC quarter sizes.
inline Plan plan_p24a(int ma, int mb, size_t cap, int preferred = 0) noexcept {
    if (ma < 12 || mb < 12 || ma > 16384 || mb > 16384 - ma) return {};
    for (int n : {preferred, 10, 20}) {
        if (n <= 0 || n > 20 || 20 % n) continue;
        Plan p{};
        p.a = prefill_p16b::plan_w2_direct_mr_bands(ma, kHidden, cap, 0, 0, n);
        p.b = prefill_p16b::plan_w2_direct_mr_bands(mb, kHidden, cap, 0, 0, n);
        if (p.a.num_bands != n || p.b.num_bands != n) continue;
        p.bands = n;
        p.local_elems = n * (p.a.q_elems + p.b.q_elems);
        if (p.local_elems > size_t(ma + mb) * kHidden) continue;
        // Use only full ticket groups, including for non-default band counts.
        int group = prefill_p16b::w2_accumulator_tiles(ma + mb);
        while (p.a.tiles_per_band % group != 0) group /= 2;
        p.a_cols = 256 * group;
        p.valid = p.separate = p.native_p24a = true;
        return p;
    }
    return {};
}

inline constexpr bool p24a_lag1_allowed(const Plan& p, size_t pairwise_min_bytes) noexcept {
    return p.valid && p.native_p24a &&
           p.a.q_bytes > pairwise_min_bytes &&
           p.b.q_bytes > pairwise_min_bytes;
}

// A and B credits precede a single producer. Publish in sequence order.
// Drain A before reserving the next B (same physical slot as current A).
// Overlap B's signal with A's reduction (lag=1) only when both wire quarters
// exceed the negotiated proxy pairwise threshold; otherwise drain A (lag=0)
// before signaling B so non-pairwise peers cannot overwrite A's RX slot.
// The next producer can overlap the B reduction. No third live credit.
template<class Reserve, class Produce, class Signal, class Reduce>
bool run_p24a(
    const Plan& p, Reserve reserve, Produce produce, Signal signal, Reduce reduce,
    size_t pairwise_min_bytes = ~static_cast<size_t>(0)
) {
    if (!p.valid || !p.native_p24a || !reserve(0, 1) || !reserve(1, 2)) return false;
    const bool lag1 = p24a_lag1_allowed(p, pairwise_min_bytes);
    for (int i = 0; i < p.transfers(); i += 2) {
        if (!produce(i) || !signal(i)) return false;
        if (lag1) {
            if (!signal(i + 1) || !reduce(i, 1)) return false;
        } else {
            if (!reduce(i, 0) || !signal(i + 1)) return false;
        }
        if (i + 2 < p.transfers() && (!reserve(i + 2, 1) || !reserve(i + 3, 2))) return false;
        if (!reduce(i + 1, 0)) return false;
    }
    return true;
}

// The local quarters occupy the prefix of d_sub_out_. Its unused suffix
// holds B's six FP32 planes until A has published. A uses d_moe_out_band_
// in bounded subpasses. No allocation or ring reservation depends on CSR data.
inline Plan plan(int ma, int mb, size_t cap, bool separate, int preferred = 0) noexcept {
    if (ma < 12 || mb < 12 || ma > 16384 || mb > 16384 - ma) return {};
    const int m = ma + mb;
    for (int n : {preferred, separate ? 5 : 20, 10, 20}) {
        if (n <= 0 || n > 20 || 20 % n) continue;
        Plan p{};
        p.separate = separate;
        p.bands = n;
        if (separate) {
            p.a = prefill_p16b::plan_w2_direct_mr_bands(ma, kHidden, cap, 0, 0, n);
            p.b = prefill_p16b::plan_w2_direct_mr_bands(mb, kHidden, cap, 0, 0, n);
            if (p.a.num_bands != n || p.b.num_bands != n) continue;
        } else {
            p.a = prefill_p16b::plan_h16_unified_w2_bands(m, kHidden, cap, ma, mb, n);
            if (p.a.num_bands != n) continue;
        }
        p.local_elems = n * (p.a.q_elems + p.b.q_elems);
        if (p.local_elems + size_t(mb) * kSlots * p.a.band_cols > size_t(m) * kHidden) continue;
        p.a_cols = p.a.band_cols;
        while (size_t(ma) * kSlots * p.a_cols > size_t(m) * 1024) p.a_cols -= kTile;
        p.valid = true;
        return p;
    }
    return {};
}

// One outstanding reservation. Signal i before reserving i+1. Reservation
// never advances gpu_seq_counter, so the subsequent reduce always uses lag 0.
// Both streams may overlap the reduction with the next producer.
template<class Reserve, class Produce, class Signal, class Reduce>
bool run(const Plan& p, Reserve reserve, Produce produce, Signal signal, Reduce reduce) {
    if (!p.valid || p.native_p24a || !reserve(0)) return false;
    for (int i = 0; i < p.transfers(); ++i) {
        if (!produce(i) || !signal(i)) return false;
        if (i + 1 < p.transfers() && !reserve(i + 1)) return false;
        if (!reduce(i)) return false;
    }
    return true;
}

} // namespace ds41::prefill_dual_mb
