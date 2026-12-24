#pragma once

// ============================================================================
// include/ds41_split_strips.cuh: the routed experts of a decode pass for the two widths that stream them from the SSD
//   (1,152 columns with two ranks, 2,304 with one), 0-ULP equal to rt_tp2_split_w1w3_kernel followed by
//   rt_tp2_split_w2_partials_kernel.
//
// A pass reads 10 to 60 experts per layer once, far more than the 24 MiB L2 holds, so DRAM sets the time. One GB10
// streams 255 to 260 GB/s if about 2 MB in few contiguous pieces are outstanding, and 160 to 220 GB/s if many warps read
// scattered lines. Therefore:
//   - A warp computes strips of eight output columns. Weights go straight into registers, never through shared memory:
//     lane 4g + t loads blocks t, t + 4, ... (16 bytes each) of row g, and four shuffles turn the blocks of four lanes
//     into the B fragments of four multiplications.
//   - The four warps of a block ask for one contiguous piece together, right behind a barrier: 32 whole rows of W2, or
//     eight whole rows of W1 and of W3. Blocks take the pieces in address order.
//   - Two blocks per SM. More of them only make DRAM slower.
//   - All weights carry the evict_first hint: the activations and partials that are read next stay in the L2.
// Per output value the multiplications and their order (ascending blocks) are the same, so the bits are.
//
//   rt_split_experts_kernel     W1, W3, SwiGLU, quantization and W2 in one launch: the first pieces of W2 are read while
//                               the last ones of W1 and W3 are multiplied. For resident experts.
//   rt_split_w2_strips_kernel   W2 alone. For cold experts, whose W2 comes from the drive after W1 and W3.
// ============================================================================

#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_doorbell_abi.hpp"
#ifdef __CUDACC__
#include "ds41_decode_moe_opt.cuh"
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ds41::split_strips {

inline constexpr int kMaxGroups = 384; // expert row groups of one pass: 64 rows with six experts each
inline constexpr int kTileCols  = 32;  // one strip per warp
inline constexpr int kCtasPerSm = 2;
inline constexpr int kRowsAll   = 8;   // one launch: rows of the A tile for the three matrices. Experts with more take more tasks.

// Words of the counter buffer behind the caller's own: per row group the 32-column tiles of the activations that are
// ready (zero at the start of a pass), then per such tile the strips that are done (starts at zero, a pass adds four).
inline constexpr int kCounterWords = kMaxGroups + kMaxGroups * (2304 / 32);

// W2 alone: rows of the A tile, so that two of them per block and two blocks fit into one SM.
template <int K_DIM> inline constexpr int kRowsW2 = K_DIM == 1152 ? 16 : 8;

struct Group {            // some rows of one expert
    const uint8_t* slot;  // slot reference, see ds41_tp2_compact_slot.hpp
    int32_t        p0;    // first pair row
    int32_t        rows;
};

// May a pass of `rows` rows use the kernels?
constexpr bool supports(int inter_rank, int rows, int hidden) noexcept {
    return (inter_rank == 1152 || inter_rank == 2304) && rows >= 1 && rows * 6 <= kMaxGroups && hidden == 5120;
}

#ifdef __CUDACC__
// A test can hold up single blocks here: 0 = before a block does anything, 1 = floats stored but not announced,
// 2 = activations stored but not announced.
#ifndef DS41_SPLIT_STRIPS_TEST_POINT
#define DS41_SPLIT_STRIPS_TEST_POINT(where) ((void)0)
#endif

namespace detail {

using namespace ds41::decode_moe_opt::detail;

// 4 * kN blocks of eight rows on their way to the registers of one warp.
template <int kN>
struct Chunk {
    uint4    w[kN];             // block 4 j + t of row g
    uint32_t base;              // packed scale row: its base byte
    uint32_t d[(kN + 3) / 4];   // packed: delta byte 4 i + t. Raw: the four scales themselves
};

// The scales of one row of a chunk: groups of four blocks from `skip` on.
struct ScaleRow {
    const uint8_t* row;
    int            skip;
    bool           packed;
};

struct Lane {
    int warp, lane, g, t;
};

template <int kN>
__device__ __forceinline__ void issue_chunk(Chunk<kN>& b, const uint4* row, const ScaleRow& s, const Lane& at, uint64_t pol) {
    #pragma unroll
    for (int j = 0; j < kN; ++j) b.w[j] = ld_u4_l1na_pol(row + 4 * j + at.t, pol);
    if (s.packed) b.base = __ldg(s.row);
    #pragma unroll
    for (int i = 0; i < (kN + 3) / 4; ++i) {
        const int q = 4 * i + at.t;
        if (q < kN) {
            b.d[i] = s.packed ? static_cast<uint32_t>(__ldg(s.row + 1 + s.skip + q))
                              : __ldg(reinterpret_cast<const uint32_t*>(s.row) + s.skip + q);
        }
    }
}

// Lane t of each group of four holds block t of row g (16 bytes, 32 weights). Afterwards q[s] is the B fragment of block
// s for this lane: bytes 2t, 2t + 1, 8 + 2t and 9 + 2t.
__device__ __forceinline__ void blocks_to_fragments(const uint4& v, int lane, uint32_t (&q)[4]) {
    const bool     odd = (lane & 1) != 0, high = (lane & 2) != 0;
    const uint32_t p0 = __byte_perm(v.x, v.z, 0x5410u), p1 = __byte_perm(v.x, v.z, 0x7632u);
    const uint32_t p2 = __byte_perm(v.y, v.w, 0x5410u), p3 = __byte_perm(v.y, v.w, 0x7632u);
    const uint32_t ra = __shfl_sync(0xFFFFFFFFu, odd ? p0 : p1, lane ^ 1);
    const uint32_t rb = __shfl_sync(0xFFFFFFFFu, odd ? p2 : p3, lane ^ 1);
    const uint32_t lo0 = odd ? ra : p0, hi0 = odd ? p1 : ra; // pieces 0 and 1 of the lower and upper block of the pair
    const uint32_t lo2 = odd ? rb : p2, hi2 = odd ? p3 : rb; // pieces 2 and 3
    const uint32_t rc = __shfl_sync(0xFFFFFFFFu, high ? lo0 : lo2, lane ^ 2);
    const uint32_t rd = __shfl_sync(0xFFFFFFFFu, high ? hi0 : hi2, lane ^ 2);
    q[0] = high ? rc : lo0;
    q[1] = high ? rd : hi0;
    q[2] = high ? lo2 : rc;
    q[3] = high ? hi2 : rd;
}

// acc += rows of A * the eight columns of the chunk, block after block. `a` and `sf`: the A rows (row r stores fragment
// column c at c ^ (r & 7)) and their scales from the chunk's first block on. Up to eight rows fill both halves of the
// tile. Tile rows without a row of their own take row 0, and nobody uses their results.
template <int kN, int kStrideA, int kStrideSf>
__device__ __forceinline__ void multiply_chunk(
    float (&acc)[4], const Chunk<kN>& b, const ScaleRow& s, const uint8_t* wide_pool, const uint4* a, const uint32_t* sf_a,
    int rows, const Lane& at
) {
    const uint8_t* wide = nullptr;
    if (s.packed && b.base == 0xFFu) wide = ds41::tp2::wide_scale_row(s.row, b.base, wide_pool); // rare
    uint32_t sf[(kN + 3) / 4];
    #pragma unroll
    for (int i = 0; i < (kN + 3) / 4; ++i) {
        const int q = 4 * i + at.t;
        sf[i] = q >= kN           ? 0u
              : !s.packed         ? b.d[i]
              : wide != nullptr   ? __ldg(reinterpret_cast<const uint32_t*>(wide) + s.skip + q)
                                  : ds41::tp2::unpack_scales4(b.base, b.d[i]);
    }
    int ar = rows <= 8 ? (at.lane & 7) : (at.lane & 15);
    int sr = rows <= 8 ? at.g : ((at.t & 1) ? at.g + 8 : at.g);
    ar = ar < rows ? ar : 0;
    sr = sr < rows ? sr : 0;
    #pragma unroll
    for (int j = 0; j < kN; ++j) {
        const uint32_t sfb = __shfl_sync(0xFFFFFFFFu, sf[j >> 2], at.g * 4 + (j & 3));
        const uint32_t sfa = sf_a[sr * kStrideSf + j];
        uint32_t q[4];
        blocks_to_fragments(b.w[j], at.lane, q);
        auto one = [&](auto tag) {
            constexpr int s4 = decltype(tag)::value;
            uint32_t b0, b1, a0, a1, a2, a3;
            expand_8fp4_to_mxf8f6f4_b(q[s4], b0, b1);
            ldmatrix_x4(a0, a1, a2, a3, a + ar * kStrideA + (((4 * j + s4) * 2 + (at.lane >> 4)) ^ (ar & 7)));
            mma_m16n8k32_e4m3_e2m1_bid<s4>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        };
        one(std::integral_constant<int, 0>{});
        one(std::integral_constant<int, 1>{});
        one(std::integral_constant<int, 2>{});
        one(std::integral_constant<int, 3>{});
    }
}

// The row groups of a pass in shared memory, so that a task costs no dependent loads. A group is stored at its first pair
// row, and `at` lists those rows in ascending order: every block of the grid must number the groups alike.
struct GroupTable {
    const uint8_t* slot[kMaxGroups];
    uint32_t       starts[kMaxGroups / 32]; // bit r: a group starts at pair row r
    uint16_t       at[kMaxGroups];
    uint8_t        rows[kMaxGroups];

    __device__ __forceinline__ Group operator[](int i) const {
        const int r = at[i];
        return Group{slot[r], r, rows[r]};
    }

    // Returns the number of groups. All threads of the block call it; it ends with a barrier.
    template <int kRows, bool DEV_PTR_TABLE>
    __device__ __forceinline__ int read(
        int n_sub, const int32_t* expert_offs, const int32_t* active_exp, const int32_t* ei_map,
        const uint8_t* const* slot_ptrs, uint32_t* d_fault_out
    ) {
        constexpr int kWords = static_cast<int>(sizeof(starts) / sizeof(starts[0]));
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < kWords) starts[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_sub; i += 128) {
            const int ei = ei_map != nullptr ? __ldg(ei_map + i) : i;
            const int p0 = __ldg(expert_offs + ei), p1 = min(__ldg(expert_offs + ei + 1), kMaxGroups);
            const uint8_t* const* const pp = slot_ptrs + __ldg(active_exp + ei);
            const uint8_t* const base = DEV_PTR_TABLE
                ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(__ldg(reinterpret_cast<const unsigned long long*>(pp))))
                : ds41::tp2::abi_dev_ld_acquire_sys_ptr(pp);
            if (base == nullptr) { // fail closed: latch the fault and leave the expert out
                if (d_fault_out != nullptr) {
                    ds41::tp2::abi_dev_atomic_or_sys_u32(d_fault_out, ds41::tp2::kTp2FaultIoError);
                    ds41::tp2::abi_dev_fence_acq_rel_sys();
                }
                continue;
            }
            for (int r = p0; r < p1; r += kRows) {
                slot[r] = base;
                rows[r] = static_cast<uint8_t>(min(p1 - r, kRows));
                atomicOr(&starts[r >> 5], 1u << (r & 31));
            }
        }
        __syncthreads();
        int n = 0;
        #pragma unroll
        for (int w = 0; w < kWords; ++w) n += __popc(starts[w]);
        for (int r = tid; r < kMaxGroups; r += 128) {
            if (((starts[r >> 5] >> (r & 31)) & 1u) == 0u) continue;
            int before = __popc(starts[r >> 5] & ((1u << (r & 31)) - 1u));
            for (int w = 0; w < (r >> 5); ++w) before += __popc(starts[w]);
            at[before] = static_cast<uint16_t>(r);
        }
        __syncthreads();
        return n;
    }
};

} // namespace detail

// The inputs and outputs of a pass. Unused members are null.
struct Pass {
    const uint8_t* x_fp8;                // [M, H]
    const uint8_t* x_scale;              // [M, H/32]
    const int32_t* expert_rows;          // [M*6]
    const float*   pair_rw;              // [M*6]
    const uint8_t* pair_slot;            // [M*6] in {0..5}
    const int32_t* expert_offs;          // [n_act + 1]
    const int32_t* active_exp;           // [n_act]
    const int32_t* ei_map;               // [num_subset] (nullable)
    const int32_t* d_num_subset;         // [1]
    const uint8_t* const* slot_ptrs;     // [384], __ldg if DEV_PTR_TABLE else ld.acquire.sys
    uint8_t*       act_fp8;              // [M*6, I]
    uint8_t*       act_scale;            // [M*6, I/32]
    float*         d_partials;           // [M*6, H] indexed by (tok * 6 + slot)
    uint32_t*      work_ctr;             // [1] or [2], zero
    uint32_t*      counters;             // [kCounterWords], see there
    uint32_t*      d_fault_out;          // [1] (nullable)
    ds41::tp::OffloadBlobOffsets raw;
};

namespace detail {

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// Between blocks, one lane announces what its whole warp has stored: __syncwarp() orders the stores before the atomic of
// that lane, and on the reading side the atomic before the loads of the others.
__device__ __forceinline__ uint32_t atomic_inc_acq_rel_gpu(uint32_t* p) {
    uint32_t v;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void atomic_inc_release_gpu(uint32_t* p) {
    uint32_t v;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");
}
// Loads that skip the L1: another block has written the data during this launch.
__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_partial(float* p, float x, float y, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;" :: "l"(p), "f"(x), "f"(y), "l"(pol) : "memory");
}

struct Task {
    int            group;
    int            col;    // first of the eight output columns
    const uint8_t* slot;   // address without the tag
    bool           packed;
};
__device__ __forceinline__ Task open_task(const GroupTable& groups, int group, int col) {
    const uint8_t* const ref = groups[group].slot;
    return Task{group, col, ds41::tp2::slot_ref_address(ref), ds41::tp2::slot_ref_is_compact(ref)};
}

// ---- W2: act -> partials --------------------------------------------------------------------------------------------
template <int K_DIM, int kRows>
struct SharedW2 {
    struct Rows { // the rows of one group
        uint4    a[kRows][K_DIM / 16];
        uint32_t sf[kRows][K_DIM / 128];
        int32_t  pair[kRows]; // tok * 6 + slot
    };
    Rows    rows[2];
    int32_t next[2];
    int32_t late[2]; // a wait of the step before ran out, see run_w2
};

// Longest wait of W2 for the activations of its group, about two seconds. Their writers have started and wait for nobody.
inline constexpr long long kMaxWaitCycles = 4'400'000'000LL;

// Runs in every thread of the block. kLive: this launch writes the activations, `ready[group]` counts their tiles.
template <int K_DIM, int kRows, bool kLive>
__device__ __forceinline__ void run_w2(
    const Pass& p, const GroupTable& groups, int n_groups, SharedW2<K_DIM, kRows>& sm, uint32_t* work_ctr, const uint32_t* ready
) {
    constexpr int  kBlks   = K_DIM / 32; // 36 or 72
    constexpr int  kChunks = kBlks / 36;
    constexpr auto kPacked = ds41::tp2::compact_slot_layout(K_DIM);
    static_assert(kPacked.w2_split == static_cast<uint32_t>(kChunks));
    using Rows = typename SharedW2<K_DIM, kRows>::Rows;

    const int  tid = static_cast<int>(threadIdx.x);
    const Lane at{tid >> 5, tid & 31, (tid & 31) >> 2, tid & 3};
    const uint64_t el = evict_last_pol(), ef = evict_first_pol();
    const int  H = p.raw.hidden, tiles = H / kTileCols, total = n_groups * tiles;

    auto open = [&](int task) { return open_task(groups, task / tiles, (task % tiles) * kTileCols + at.warp * 8); };
    auto scales = [&](const Task& k, int kc) { // every 36 blocks have a packed row of their own
        const size_t row = static_cast<size_t>(k.col + at.g);
        return ScaleRow{k.packed ? k.slot + kPacked.off_s2 + (row * kChunks + kc) * ds41::tp2::kPackedRowBytesW2
                                 : k.slot + p.raw.off_s2 + row * kBlks + kc * 36, 0, k.packed};
    };
    auto issue = [&](const Task& k, Chunk<9> (&strip)[kChunks]) {
        const uint4* const row = reinterpret_cast<const uint4*>(
            k.slot + (k.packed ? kPacked.off_w2 : p.raw.off_w2) + static_cast<size_t>(k.col + at.g) * (K_DIM / 2));
        #pragma unroll
        for (int kc = 0; kc < kChunks; ++kc) issue_chunk(strip[kc], row + kc * 36, scales(k, kc), at, ef);
    };
    auto stage_rows = [&](int group, Rows& to, int32_t& late) {
        const Group s = groups[group];
        if constexpr (kLive) { // every thread waits for itself, which orders its loads
            for (long long since = clock64(); ld_acquire_gpu_u32(ready + group) != static_cast<uint32_t>(kBlks);) {
                if (clock64() - since > kMaxWaitCycles) { // the combine step writes zeros for a pass with a fault
                    if (p.d_fault_out != nullptr) ds41::tp2::abi_dev_atomic_or_sys_u32(p.d_fault_out, ds41::tp2::kTp2FaultTimeout);
                    atomicExch(&late, 1);
                    return;
                }
                __nanosleep(100);
            }
        }
        for (int u = tid; u < s.rows * kBlks * 2; u += 128) {
            const int r = u / (kBlks * 2), c = u - r * (kBlks * 2);
            const uint4* const from = reinterpret_cast<const uint4*>(p.act_fp8 + static_cast<size_t>(s.p0 + r) * K_DIM) + c;
            to.a[r][c ^ (r & 7)] = kLive ? ld_cg_u4(from) : __ldg(from);
        }
        for (int u = tid; u < s.rows * (kBlks / 4); u += 128) {
            const int r = u / (kBlks / 4), c = u - r * (kBlks / 4);
            const uint32_t* const from = reinterpret_cast<const uint32_t*>(p.act_scale + static_cast<size_t>(s.p0 + r) * kBlks) + c;
            to.sf[r][c] = kLive ? ld_cg_u32(from) : __ldg(from);
        }
        if (tid < s.rows) to.pair[tid] = __ldg(p.expert_rows + s.p0 + tid) * 6 + __ldg(p.pair_slot + s.p0 + tid);
    };
    auto multiply = [&](const Task& k, const Rows& in, const Chunk<9> (&strip)[kChunks]) {
        const int rows = groups[k.group].rows;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kc = 0; kc < kChunks; ++kc) {
            multiply_chunk<9, kBlks * 2, kBlks / 4>(
                acc, strip[kc], scales(k, kc), k.slot + kPacked.off_wide, &in.a[0][kc * 72], &in.sf[0][kc * 9], rows, at);
        }
        float* const out = p.d_partials + k.col + 2 * at.t;
        if (at.g < rows)     st_partial(out + static_cast<size_t>(in.pair[at.g]) * H, acc[0], acc[1], el);
        if (at.g + 8 < rows) st_partial(out + static_cast<size_t>(in.pair[at.g + 8]) * H, acc[2], acc[3], el);
    };

    // The first two tasks of a block are fixed: no other block waits for them. The counter hands out the others.
    const int grid = static_cast<int>(gridDim.x), first = static_cast<int>(blockIdx.x);
    if (first >= total) return;
    if constexpr (kLive) {
        if (tid == 0) sm.late[0] = sm.late[1] = 0;
        __syncthreads();
    }
    Chunk<9> buf[2][kChunks];
    Task     cur  = open(first);
    int      half = 0; // cur's half of `sm.rows`
    issue(cur, buf[0]);
    stage_rows(cur.group, sm.rows[0], sm.late[0]);
    if (tid == 0) sm.next[0] = first + grid;
    auto step = [&](int i) { // multiplies `cur` from buf[i] and fetches its successor
        __syncthreads();
        if constexpr (kLive) {
            if (sm.late[i] != 0) return false; // before anything reads the rows
        }
        const int  next = sm.next[i];
        const bool more = next < total;
        Task       nxt  = cur;
        uint32_t   got  = 0u;
        int        to   = half;
        if (more) {
            nxt = open(next);
            issue(nxt, buf[i ^ 1]);
            if (tid == 0) got = atomicAdd(work_ctr, 1u);
            if (nxt.group != cur.group) {
                to = half ^ 1;
                stage_rows(nxt.group, sm.rows[to], sm.late[i ^ 1]);
            }
        }
        multiply(cur, sm.rows[half], buf[i]);
        if (!more) return false;
        cur  = nxt;
        half = to;
        if (tid == 0) sm.next[i ^ 1] = 2 * grid + static_cast<int32_t>(got);
        return true;
    };
    while (step(0) && step(1)) {}
}

// ---- W1, W3, SwiGLU and quantization: x -> act -----------------------------------------------------------------------
struct SharedW13 {
    uint4    a[kRowsAll][320];
    uint32_t sf[kRowsAll][40];
    float    acc[2][32][4];
    int32_t  next[2];
};

// A task is one strip with whole rows, 20 KiB of W1 and 20 KiB of W3. Every warp holds a quarter of the input range of
// both and multiplies when the accumulators of the quarter below have arrived. The scale of 32 columns needs four tasks:
// each leaves its floats in the row of `d_partials` that W2 fills later, and the last of the four quantizes them.
// W2 of any block waits for these tasks, so a block takes each of them from the queue: one that has not started yet must
// not own any. `sm.next[0]` holds the first.
template <int I>
__device__ __forceinline__ void run_w13(
    const Pass& p, const GroupTable& groups, int n_groups, SharedW13& sm, uint32_t* work_ctr, uint32_t* ready, uint32_t* strips_done
) {
    constexpr int  kH = 5120, kBlks = kH / 32, kWarps = 4, kN = kBlks / (4 * kWarps), kStrips = I / 8, kTiles = I / kTileCols;
    constexpr auto kPacked = ds41::tp2::compact_slot_layout(I);

    const int  tid = static_cast<int>(threadIdx.x);
    const Lane at{tid >> 5, tid & 31, (tid & 31) >> 2, tid & 3};
    const uint64_t el = evict_last_pol(), ef = evict_first_pol();
    const int  total = n_groups * kStrips, first = sm.next[0];
    if (first >= total) return;

    // The quarter of W1 and of W3 that this warp holds: two apart, so both chains run at the same time.
    const int quarter[2] = {at.warp, (at.warp + 2) & 3};
    auto open = [&](int task) { return open_task(groups, task / kStrips, (task % kStrips) * 8); };
    auto scales = [&](const Task& k, int mat) {
        const size_t row = static_cast<size_t>(k.col + at.g);
        return ScaleRow{k.packed ? k.slot + (mat ? kPacked.off_s3 : kPacked.off_s1) + row * ds41::tp2::kPackedRowBytesW13
                                 : k.slot + (mat ? p.raw.off_s3 : p.raw.off_s1) + row * kBlks, quarter[mat] * kN, k.packed};
    };
    Chunk<kN> w1, w3;
    auto issue = [&](const Task& k) {
        const size_t row = static_cast<size_t>(k.col + at.g) * (kH / 2);
        issue_chunk(w1, reinterpret_cast<const uint4*>(k.slot + p.raw.off_w1 + row) + quarter[0] * 4 * kN, scales(k, 0), at, ef);
        issue_chunk(w3, reinterpret_cast<const uint4*>(k.slot + p.raw.off_w3 + row) + quarter[1] * 4 * kN, scales(k, 1), at, ef);
    };
    auto stage_rows = [&](int group) {
        const Group s = groups[group];
        for (int u = tid; u < s.rows * kBlks * 2; u += 128) {
            const int r = u / (kBlks * 2), c = u - r * (kBlks * 2);
            sm.a[r][c ^ (r & 7)] = __ldg(reinterpret_cast<const uint4*>(
                p.x_fp8 + static_cast<size_t>(__ldg(p.expert_rows + s.p0 + r)) * kH) + c);
        }
        for (int u = tid; u < s.rows * (kBlks / 4); u += 128) {
            const int r = u / (kBlks / 4), c = u - r * (kBlks / 4);
            sm.sf[r][c] = __ldg(reinterpret_cast<const uint32_t*>(
                p.x_scale + static_cast<size_t>(__ldg(p.expert_rows + s.p0 + r)) * kBlks) + c);
        }
    };
    auto multiply = [&](const Task& k, int mat, const Chunk<kN>& b) {
        const int q = quarter[mat];
        float acc[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[c] = q > 0 ? sm.acc[mat][at.lane][c] : 0.0f;
        multiply_chunk<kN, kBlks * 2, kBlks / 4>(
            acc, b, scales(k, mat), k.slot + kPacked.off_wide, &sm.a[0][q * 8 * kN], &sm.sf[0][q * kN], groups[k.group].rows, at);
        #pragma unroll
        for (int c = 0; c < 4; ++c) sm.acc[mat][at.lane][c] = acc[c];
    };
    // Row r of a group keeps its floats in the partials of its own pair: nothing else touches them before W2 of the group.
    auto float_row = [&](const Group& s, int r) {
        return p.d_partials + static_cast<size_t>(__ldg(p.expert_rows + s.p0 + r) * 6 + __ldg(p.pair_slot + s.p0 + r)) * kH;
    };
    auto store_floats = [&](const Task& k) { // warp 0
        const Group s = groups[k.group];
        if (at.g >= s.rows) return;
        const float rw = __ldg(p.pair_rw + s.p0 + at.g);
        st_partial(float_row(s, at.g) + k.col + 2 * at.t,
                   exact1214_swiglu_rw(sm.acc[0][at.lane][0], sm.acc[1][at.lane][0], rw),
                   exact1214_swiglu_rw(sm.acc[0][at.lane][1], sm.acc[1][at.lane][1], rw), el);
    };
    auto publish = [&](const Task& k) { // warp 0
        const Group  s    = groups[k.group];
        const int    tile = k.col / kTileCols;
        DS41_SPLIT_STRIPS_TEST_POINT(1);
        __syncwarp();
        uint32_t before = at.lane == 0 ? atomic_inc_acq_rel_gpu(strips_done + k.group * kTiles + tile) : 0u;
        before = __shfl_sync(0xFFFFFFFFu, before, 0);
        if ((before & 3u) != 3u) return;
        __syncwarp();
        for (int r = 0; r < s.rows; ++r) { // as rt_tp2_split_w1w3_kernel does it
            const float v = ld_cg_f32(float_row(s, r) + tile * kTileCols + at.lane);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const uint8_t scale = ue8m0_from_amax_fp8(amax);
            const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * ue8m0_to_inv_float(scale))));
            const size_t  pair = static_cast<size_t>(s.p0 + r);
            st_u8_pol(p.act_fp8 + pair * I + tile * kTileCols + at.lane, q, el);
            if (at.lane == 0) st_u8_pol(p.act_scale + pair * kTiles + tile, scale, el);
        }
        DS41_SPLIT_STRIPS_TEST_POINT(2);
        __syncwarp();
        if (at.lane == 0) atomic_inc_release_gpu(ready + k.group);
    };

    Task cur = open(first), done = cur;
    bool to_publish = false;
    issue(cur);
    stage_rows(cur.group);
    if (tid == 0) sm.next[1] = static_cast<int32_t>(atomicAdd(work_ctr, 1u));
    int i = 1;
    while (true) {
        __syncthreads();
        const int next = sm.next[i];
        uint32_t  got  = 0u;
        if (tid == 0) got = atomicAdd(work_ctr, 1u);
        #pragma unroll 1
        for (int q = 0; q < kWarps; ++q) {
            if (q == quarter[0]) multiply(cur, 0, w1);
            if (q == quarter[1]) multiply(cur, 1, w3);
            // Warp 0 is idle here, and none of its loads are on their way, which the fences would wait for.
            if (q == 1 && at.warp == 0 && to_publish) publish(done);
            __syncthreads();
        }
        if (at.warp == 0) store_floats(cur);
        done       = cur;
        to_publish = true;
        if (next >= total) break;
        cur = open(next);
        issue(cur);
        if (cur.group != done.group) stage_rows(cur.group);
        i ^= 1;
        if (tid == 0) sm.next[i] = static_cast<int32_t>(got);
    }
    if (at.warp == 0) publish(done);
}

} // namespace detail

// W2 alone.
template <int K_DIM, bool DEV_PTR_TABLE>
__global__ __launch_bounds__(128, kCtasPerSm) void rt_split_w2_strips_kernel(Pass p) {
    const int n_sub = *p.d_num_subset;
    if (n_sub <= 0) return;
    __shared__ __align__(16) detail::GroupTable groups;
    __shared__ __align__(16) detail::SharedW2<K_DIM, kRowsW2<K_DIM>> sm;
    const int n = groups.template read<kRowsW2<K_DIM>, DEV_PTR_TABLE>(
        n_sub, p.expert_offs, p.active_exp, p.ei_map, p.slot_ptrs, p.d_fault_out);
    detail::run_w2<K_DIM, kRowsW2<K_DIM>, false>(p, groups, n, sm, p.work_ctr, nullptr);
}

// The three matrices in one launch.
template <int I>
__global__ __launch_bounds__(128, kCtasPerSm) void rt_split_experts_kernel(Pass p) {
    const int n_sub = *p.d_num_subset;
    if (n_sub <= 0) return;
    __shared__ __align__(16) detail::GroupTable groups;
    __shared__ __align__(16) union {
        detail::SharedW13             w13;
        detail::SharedW2<I, kRowsAll> w2;
    } sm;
    DS41_SPLIT_STRIPS_TEST_POINT(0);
    if (threadIdx.x == 0) sm.w13.next[0] = static_cast<int32_t>(atomicAdd(p.work_ctr, 1u)); // read() has the barriers
    const int n = groups.template read<kRowsAll, true>(
        n_sub, p.expert_offs, p.active_exp, p.ei_map, p.slot_ptrs, p.d_fault_out);
    detail::run_w13<I>(p, groups, n, sm.w13, p.work_ctr, p.counters, p.counters + kMaxGroups);
    __syncthreads();
    detail::run_w2<I, kRowsAll, true>(p, groups, n, sm.w2, p.work_ctr + 1, p.counters);
}

namespace detail {
template <class Launch>
inline cudaError_t launch_by_width(int inter_rank, Launch&& launch) noexcept {
    if (inter_rank == 1152)      launch(std::integral_constant<int, 1152>{});
    else if (inter_rank == 2304) launch(std::integral_constant<int, 2304>{});
    else                         return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
} // namespace detail

// `slot_ptrs` in device memory, `work_ctr` two words.
inline cudaError_t launch_split_experts(const Pass& p, int sm_count, cudaStream_t stream) noexcept {
    const int grid = (sm_count > 0 ? sm_count : 48) * kCtasPerSm;
    return detail::launch_by_width(p.raw.inter_per_rank, [&](auto width) {
        rt_split_experts_kernel<decltype(width)::value><<<grid, 128, 0, stream>>>(p);
    });
}

// `dev_ptr_table`: `slot_ptrs` is in device memory, not written by the host while kernels run. `work_ctr`: one word.
inline cudaError_t launch_split_w2_strips(const Pass& p, bool dev_ptr_table, int sm_count, cudaStream_t stream) noexcept {
    const int grid = (sm_count > 0 ? sm_count : 48) * kCtasPerSm;
    return detail::launch_by_width(p.raw.inter_per_rank, [&](auto width) {
        constexpr int I = decltype(width)::value;
        if (dev_ptr_table) rt_split_w2_strips_kernel<I, true><<<grid, 128, 0, stream>>>(p);
        else               rt_split_w2_strips_kernel<I, false><<<grid, 128, 0, stream>>>(p);
    });
}

#endif // __CUDACC__

} // namespace ds41::split_strips
