#pragma once
// Prefill MoE waves of one and two nodes on the tensor-core kernels P43A (W1/W3) and P24A (W2), at expert width 2304
// and 1152.
//
// A wave covers the contiguous expert range [e_lo, e_hi) of one layer. Its experts live in resident slots, in
// a prefill bank or in demand staging, so the per-expert tables change with every wave. Tensor maps describe an
// address, not an expert: they are encoded once per physical slot at startup, and each wave copies the maps of
// its experts into a table indexed by expert ID. W1 and W3 lie at the same offsets in raw and in compact slots
// (`ds41_tp2_compact_slot.hpp`). The scale tables do not: their pointers carry the tag of the slot reference.
//
// W2 accumulates straight into the output. All pairs of a wave precede those of the next one in the canonical
// slot order, so the tickets of P24A carry over from wave to wave and return to zero with slot 5.
//
// Host-only code. The launches are in src/runtime/26b_tp2_prefill_waves.cuh.

#include "ds41_config.h"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::tp2_prefill_tma {

inline constexpr int kExperts   = ds41::kNumRoutedExperts;
inline constexpr int kInter     = 1152;                   // expert columns per rank at W=2
inline constexpr int kInterTp1  = 2304;                   // and at W=1
inline constexpr int kW2Bands   = ds41::kHiddenSize / 256; // P24A output tiles of 256 columns
inline constexpr int kTileRows  = 128;                    // rows of one P24A tile
inline constexpr int kW1w3Rows  = 96;                     // rows of one P43A tile
inline constexpr int kW1w3Cols  = 192;                    // columns of one P43A tile

// DS41_TP2_PREFILL_TMA: 1 (default) = P43A + P24A, 0 = the scalar slot kernels. The output is the same.
inline bool parse_enabled(const char* raw) noexcept {
    return !raw || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
}
inline bool enabled_for(int inter_per_rank) noexcept {
    return (inter_per_rank == kInter || inter_per_rank == kInterTp1) && parse_enabled(std::getenv("DS41_TP2_PREFILL_TMA"));
}

// DS41_TP2_PREFILL_TMA_ROWS: the smallest chunk that uses these kernels. The scalar kernels read each expert once per
// 32 of its rows, these once per 96 or 128.
// On their own both take the same time at 512 rows, below that the scalar ones win. Two nodes: with 768 the first token
// of prompts of 1K to 3K tokens came about 1 % earlier. One node: with 768 the kernels of a layer need 33 instead of
// 38 ms at 1,024 rows and 36 instead of 54 ms at 2,048 (`--time-rows` of the wave test), but the first token of such
// prompts came only 0.1 % earlier (8 prompts, 8.1 to 9.9 s, same output). The reads probably hide it, not traced.
inline constexpr int kMinRowsOneNode  = 4096;
inline constexpr int kMinRowsTwoNodes = 768;
inline constexpr int min_rows_default(int inter_per_rank) noexcept { return inter_per_rank == kInterTp1 ? kMinRowsOneNode : kMinRowsTwoNodes; }
inline constexpr int kMinRowsFloor   = 129; // smaller batches take the decode path
inline constexpr int kMinRowsCeiling = 4096;
inline int parse_min_rows(const char* raw, int inter_per_rank) noexcept {
    if (!raw || raw[0] == '\0') return min_rows_default(inter_per_rank);
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (*end != '\0' || v <= 0) return min_rows_default(inter_per_rank);
    return static_cast<int>(std::clamp<long>(v, kMinRowsFloor, kMinRowsCeiling));
}
inline int env_min_rows(int inter_per_rank) noexcept {
    static const int v = parse_min_rows(std::getenv("DS41_TP2_PREFILL_TMA_ROWS"), inter_per_rank); // one width per process
    return v;
}

// DS41_TP2_PREFILL_PIPE: 1 = W1/W3 of a chunk of pipe_min_rows() rows or more run in the pipelined kernel of
// ds41_prefill_w1w3_pipe.cuh, 0 = P43A for every chunk. The output is the same. On at two nodes, off at one.
// Below these rows P43A is faster in one of the slot forms or CUDA versions: at 8,192 rows and width 1152 with raw slots
// and CUDA 13.0, at 12,288 rows and width 2304 with both forms (`--time` of the wave test).
inline constexpr int kPipeMinRowsOneNode  = 16384;
inline constexpr int kPipeMinRowsTwoNodes = 10240;
inline constexpr int pipe_min_rows(int inter_per_rank) noexcept { return inter_per_rank == kInter ? kPipeMinRowsTwoNodes : kPipeMinRowsOneNode; }
inline constexpr bool pipe_default(int inter_per_rank) noexcept { return inter_per_rank == kInter; }
inline bool parse_pipe(const char* raw, int inter_per_rank) noexcept {
    if (!raw || raw[0] == '\0') return pipe_default(inter_per_rank);
    return std::strcmp(raw, "0") != 0;
}
inline bool env_pipe(int inter_per_rank) noexcept {
    static const bool v = parse_pipe(std::getenv("DS41_TP2_PREFILL_PIPE"), inter_per_rank); // one width per process
    return v;
}

// Storage of one CUtensorMap. Opaque here, the runtime checks size and alignment against the driver type.
struct alignas(128) TensorMapBytes {
    uint8_t bytes[128];
};

// Reference of an expert slot -> index over all slabs that can hold experts.
class SlotIndex {
public:
    // `raw`: the layout of the raw slots of this rank's width.
    void clear(const ds41::tp::OffloadBlobOffsets& raw = ds41::tp2::kExpbTp2Geometry) noexcept {
        raw_ = raw;
        slabs_.clear();
        total_ = 0;
    }

    // Slabs may be added in any address order. Overlaps and misaligned slabs are refused.
    bool add_slab(const uint8_t* base, uint32_t slots, bool compact = false) {
        if (slots == 0u) return true;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        const uintptr_t bytes = static_cast<uintptr_t>(slots) * stride_of(compact);
        if (!base || bytes == 0u || (lo & 15u) != 0u || lo + bytes < lo) return false;
        const auto at = std::lower_bound(slabs_.begin(), slabs_.end(), lo,
                                         [](const Slab& s, uintptr_t a) { return s.lo < a; });
        if (at != slabs_.end() && lo + bytes > at->lo) return false;
        if (at != slabs_.begin() && std::prev(at)->hi > lo) return false;
        slabs_.insert(at, Slab{lo, lo + bytes, total_, compact});
        total_ += static_cast<int32_t>(slots);
        return true;
    }

    int32_t size() const noexcept { return total_; }
    const ds41::tp::OffloadBlobOffsets& raw() const noexcept { return raw_; }

    // -1 for a reference that is not the start of a known slot or names the wrong layout.
    int32_t find(const uint8_t* ref) const noexcept {
        const uintptr_t a = reinterpret_cast<uintptr_t>(ds41::tp2::slot_ref_address(ref));
        const auto after = std::upper_bound(slabs_.begin(), slabs_.end(), a,
                                            [](uintptr_t x, const Slab& s) { return x < s.lo; });
        if (after == slabs_.begin()) return -1;
        const Slab& s = *std::prev(after);
        const uintptr_t off = a - s.lo;
        const uintptr_t stride = stride_of(s.compact);
        if (a >= s.hi || off % stride != 0u || ds41::tp2::slot_ref_is_compact(ref) != s.compact) return -1;
        return s.first + static_cast<int32_t>(off / stride);
    }

    // Calls f(index, address) for every slot and stops at the first false.
    template <class F>
    bool for_each(F f) const {
        for (const Slab& s : slabs_) {
            int32_t i = s.first;
            for (uintptr_t a = s.lo; a < s.hi; a += stride_of(s.compact), ++i) {
                if (!f(i, reinterpret_cast<const uint8_t*>(a))) return false;
            }
        }
        return true;
    }

private:
    uintptr_t stride_of(bool compact) const noexcept {
        return compact ? ds41::tp2::compact_slot_layout(raw_).stride_bytes : raw_.slot_bytes;
    }
    struct Slab {
        uintptr_t lo;
        uintptr_t hi;
        int32_t   first;
        bool      compact;
    };
    std::vector<Slab> slabs_; // ascending address
    int32_t           total_ = 0;
    ds41::tp::OffloadBlobOffsets raw_ = ds41::tp2::kExpbTp2Geometry;
};

// Per-expert tables of one wave, uploaded with a single copy. Scale rows have a fixed stride in both slot layouts,
// so there are no hybrid-scale offset tables. s1, s3 and s2 are tagged like the slot: bit 0 is set if the rows are packed.
struct WaveTable {
    TensorMapBytes w1[kExperts];
    TensorMapBytes w3[kExperts];
    const uint8_t* s1[kExperts];
    const uint8_t* s3[kExperts];
    const uint8_t* w2[kExperts];
    const uint8_t* s2[kExperts];
};

// Memory for `slots` expert slots and sweeps of up to `rows` rows: the W1 and W3 maps of every slot (for the pipelined
// kernel once more), the tables of the two banks (pinned and on the device) and the W2 tickets.
inline constexpr uint64_t memory_bytes(uint64_t slots, uint64_t rows, bool pipe = false) noexcept {
    return (pipe ? 4u : 2u) * slots * sizeof(TensorMapBytes) + 4u * sizeof(WaveTable) + rows * kW2Bands * sizeof(uint32_t);
}

// ---------------------------------------------------------------------------------------------------------------------
// DS41_PREFILL_JOIN_CHUNKS: chunks that share a sweep also share the kernel launches of a wave. One CSR holds the rows
// of all of them, so an expert's weights are read once per wave and not once per chunk, and its rows fill the tiles.
//
// A row of the joined CSR is (chunk << kJoinShift) | row of the chunk, and JoinedRows has the buffers of every chunk.
// The bits are those of the launches per chunk: a row of a GEMM does not depend on the rows next to it, and the tickets
// of W2 add the six experts of a row in slot order, whatever tile they come from. The joined pass keeps ascending expert
// waves, so no tile waits for a later launch.

inline constexpr int kJoinShift     = 14; // 16,384 rows per chunk
inline constexpr int kJoinRows      = 1 << kJoinShift;
inline constexpr int kJoinMaxChunks = 8;

// Default: on with one rank, off with two.
inline bool parse_join(const char* raw, int world_size) noexcept {
    return raw && raw[0] != '\0' ? std::strcmp(raw, "0") != 0 : world_size == 1;
}
inline bool join_from_env(int world_size) noexcept { return parse_join(std::getenv("DS41_PREFILL_JOIN_CHUNKS"), world_size); }

// A copy to device memory costs an expert about as much as reading its weights twice, so it pays from the third tile of
// W1/W3 on: with 192 rows a copied expert took 5 % longer, with 256 rows 8 % less, with 1,024 rows 54 % less
// (tests/bench_tp1_super_csr_gpu.cu).
inline constexpr int kCopyMinRows = 2 * kW1w3Rows + 1;

// The cold experts of a wave that go to device memory first: those with the most rows, at most `slots`. `rows[e]` counts
// the rows of expert e in all chunks. The order of `cold` decides between equals. Returns how many are in `out`.
template <class Eids, class Rows>
int plan_copies(const Eids& cold, const Rows& rows, int slots, uint16_t (&out)[kExperts], int min_rows = kCopyMinRows) {
    int n = 0;
    for (const auto e : cold) {
        if (rows[static_cast<size_t>(e)] >= min_rows && n < kExperts) out[n++] = static_cast<uint16_t>(e);
    }
    if (n <= slots) return n;
    std::stable_sort(out, out + n, [&](uint16_t a, uint16_t b) { return rows[a] > rows[b]; });
    return std::max(slots, 0);
}

struct JoinedRows {
    const uint8_t* act[kJoinMaxChunks];
    const uint8_t* scale[kJoinMaxChunks];
    const float*   shared[kJoinMaxChunks];
    float*         out[kJoinMaxChunks];
    uint32_t*      ticket[kJoinMaxChunks];
};

// Where the rows of active expert i of chunk s go in the joined CSR.
using JoinFirst = std::array<std::array<int32_t, kExperts>, kJoinMaxChunks>;

// The tables of the joined CSR. A chunk has n_act, active_exp (ascending) and expert_offs, and so has `out`. False if an
// expert has more than `cap` rows: no launch could take it.
template <class Chunk>
bool plan_join(const Chunk* chunks, int n_chunks, int cap, Chunk& out, JoinFirst& first) noexcept {
    std::array<int32_t, kExperts> next{}; // rows of each expert, then where the next chunk's go
    const auto for_rows = [&](int s, auto&& f) {
        const Chunk& c = chunks[s];
        for (size_t i = 0u; i < static_cast<size_t>(c.n_act); ++i) {
            f(i, next[static_cast<size_t>(c.active_exp[i])], c.expert_offs[i + 1u] - c.expert_offs[i]);
        }
    };
    for (int s = 0; s < n_chunks; ++s) for_rows(s, [](size_t, int32_t& at, int32_t n) { at += n; });
    size_t k = 0u;
    out.expert_offs[0] = 0;
    for (int e = 0; e < kExperts; ++e) {
        int32_t& at = next[static_cast<size_t>(e)];
        const int32_t n = at;
        if (n > cap) return false;
        if (n == 0) continue;
        at = out.expert_offs[k];
        out.active_exp[k]        = e;
        out.expert_offs[k + 1u] = at + n;
        ++k;
    }
    out.n_act = static_cast<int>(k);
    for (int s = 0; s < n_chunks; ++s) {
        for_rows(s, [&](size_t i, int32_t& at, int32_t n) {
            first[static_cast<size_t>(s)][i] = at;
            at += n;
        });
    }
    return true;
}

// How many of the active experts [begin, end) the next launch may take: at most `cap` pairs, the size of the activation
// buffers. At least one, see plan_join().
inline int join_experts(const int32_t* offs, int begin, int end, int cap) noexcept {
    int n = 1;
    while (begin + n < end && offs[begin + n + 1] - offs[begin] <= cap) ++n;
    return n;
}
// The most launches of one wave: two neighbours together exceed the cap, and a chunk has no more pairs than the cap.
inline constexpr int kJoinMaxLaunches = 2 * kJoinMaxChunks;

// Active experts, offsets and JoinFirst, one upload.
inline constexpr size_t kJoinTabWords = 2u * kExperts + 1u + sizeof(JoinFirst) / sizeof(int32_t);

// Memory of the joined CSR for sweeps of up to `rows` rows: row, weight and slot of every pair, and the tables.
inline constexpr uint64_t join_bytes(uint64_t rows) noexcept {
    return rows * ds41::kTopK * (sizeof(int32_t) + sizeof(float) + sizeof(uint8_t)) + 2u * kJoinTabWords * sizeof(int32_t);
}

// `slot_bases[e]` is null for experts outside the wave. `maps` holds the W1 and W3 maps of slot i at 2i and
// 2i + 1. False if a reference is unknown: the wave must not run. `out` is reused from wave to wave, so the entry
// of an absent expert is cleared completely.
inline bool fill_wave_table(const uint8_t* const* slot_bases, const SlotIndex& index,
                            const std::vector<TensorMapBytes>& maps, WaveTable& out) noexcept {
    using namespace ds41::tp2;
    if (!slot_bases || maps.size() != 2u * static_cast<size_t>(index.size())) return false;
    for (int e = 0; e < kExperts; ++e) {
        const uint8_t* const base = slot_bases[e];
        if (!base) {
            std::memset(&out.w1[e], 0, sizeof(out.w1[e]));
            std::memset(&out.w3[e], 0, sizeof(out.w3[e]));
            out.s1[e] = out.s3[e] = out.w2[e] = out.s2[e] = nullptr;
            continue;
        }
        const int32_t i = index.find(base);
        if (i < 0) return false;
        out.w1[e] = maps[2u * static_cast<size_t>(i)];
        out.w3[e] = maps[2u * static_cast<size_t>(i) + 1u];
        const Tp2SlotView v = view_expert_slot(base, index.raw());
        const int tag = v.compact ? 1 : 0;
        out.s1[e] = v.s1 + tag;
        out.s3[e] = v.s3 + tag;
        out.w2[e] = v.w2;
        out.s2[e] = v.s2 + tag;
    }
    return true;
}

// Upper bound of the P43A blocks for `pairs` rows spread over `experts` experts. The launcher sizes its grid
// for a whole chunk, a wave holds a part of it and every surplus block costs a launch.
inline constexpr int w1w3_blocks(int pairs, int experts, int inter = kInter) noexcept {
    return (pairs / kW1w3Rows + experts) * (inter / kW1w3Cols);
}

// Entries of the runtime's tile table. A full 16K chunk needs at most a third of them.
inline constexpr int kTileCap = 4096;
static_assert(16384 * ds41::kTopK / kTileRows + kExperts <= kTileCap);

} // namespace ds41::tp2_prefill_tma
