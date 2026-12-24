#pragma once

// ============================================================================
// include/ds41_split_strips.cuh: W2 of the routed experts in a decode pass, for the two widths that stream experts from
//   the SSD (1,152 columns with two ranks, 2,304 with one), 0-ULP equal to rt_tp2_split_w2_partials_kernel.
//
// A pass reads 10 to 60 experts per layer once, far more than the 24 MiB L2 holds, so DRAM sets the time. One GB10
// streams 255 to 260 GB/s if few, large, contiguous pieces are outstanding, and 160 to 220 GB/s otherwise. Therefore:
//   - A block computes 32 output columns, a warp eight of them (a strip). Weights go straight into registers, never
//     through shared memory: lane 4g + t loads blocks t, t + 4, ... (16 bytes each) of row g, and four shuffles turn the
//     blocks of four lanes into the B fragments of four multiplications.
//   - One barrier per step. Right behind it the four warps ask for the next 32 whole rows together, then they multiply
//     those that the step before has asked for. Blocks take the pieces in address order.
//   - Two blocks per SM. More of them only make DRAM slower.
//   - All weights carry the evict_first hint: the activations and partials that the next kernels read stay in the L2.
// Per output value the multiplications and their order (ascending blocks) are the same, so the bits are.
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

inline constexpr int kMaxGroups = 138; // expert row groups of one pass: 23 rows with six experts each
inline constexpr int kTileCols  = 32;  // one strip per warp
inline constexpr int kCtasPerSm = 2;

// W2: rows of the A tile, so that two of them per block and two blocks fit into one SM.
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
// column c at c ^ (r & 7)) and their scales from the chunk's first block on. `eight`: at most eight rows, which fill both
// halves of the tile.
template <int kN, int kStrideA, int kStrideSf>
__device__ __forceinline__ void multiply_chunk(
    float (&acc)[4], const Chunk<kN>& b, const ScaleRow& s, const uint8_t* wide_pool, const uint4* a, const uint32_t* sf_a,
    bool eight, const Lane& at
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
    const int ar = eight ? (at.lane & 7) : (at.lane & 15);
    const int sr = eight ? at.g : ((at.t & 1) ? at.g + 8 : at.g);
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
    Group    by_row[kMaxGroups];
    uint32_t starts[(kMaxGroups + 31) / 32]; // bit r: a group starts at pair row r
    uint8_t  at[kMaxGroups];

    __device__ __forceinline__ const Group& operator[](int i) const { return by_row[at[i]]; }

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
            const uint8_t* const slot = DEV_PTR_TABLE
                ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(__ldg(reinterpret_cast<const unsigned long long*>(pp))))
                : ds41::tp2::abi_dev_ld_acquire_sys_ptr(pp);
            if (slot == nullptr) { // fail closed: latch the fault and leave the expert out
                if (d_fault_out != nullptr) {
                    ds41::tp2::abi_dev_atomic_or_sys_u32(d_fault_out, ds41::tp2::kTp2FaultIoError);
                    ds41::tp2::abi_dev_fence_acq_rel_sys();
                }
                continue;
            }
            for (int r = p0; r < p1; r += kRows) {
                by_row[r] = Group{slot, r, min(p1 - r, kRows)};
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
            at[before] = static_cast<uint8_t>(r);
        }
        __syncthreads();
        return n;
    }
};

} // namespace detail

// W2: act -> partials.
template <int K_DIM, bool DEV_PTR_TABLE>
__global__ __launch_bounds__(128, kCtasPerSm)
void rt_split_w2_strips_kernel(
    const uint8_t* __restrict__ act_fp8,              // [M*6, K_DIM]
    const uint8_t* __restrict__ act_scale,            // [M*6, K_DIM/32]
    const int32_t* __restrict__ expert_offs,          // [n_act + 1]
    const int32_t* __restrict__ active_exp,           // [n_act]
    const int32_t* __restrict__ ei_map,               // [num_subset] (nullable)
    const int32_t* __restrict__ d_num_subset,         // [1]
    const uint8_t* const* __restrict__ slot_ptrs,     // [384], __ldg if DEV_PTR_TABLE else ld.acquire.sys
    const int32_t* __restrict__ expert_rows,          // [M*6]
    const uint8_t* __restrict__ pair_slot,            // [M*6] in {0..5}
    float* __restrict__ d_partials,                   // [M*6, H] indexed by (tok * 6 + slot)
    int H,
    uint32_t* __restrict__ work_ctr,                  // [1], zero
    uint32_t* __restrict__ d_fault_out,               // [1] (nullable)
    size_t raw_off_w2,
    size_t raw_off_s2
) {
    using namespace detail;
    constexpr int    kBlks     = K_DIM / 32; // 36 or 72
    constexpr int    kChunks   = kBlks / 36;
    constexpr int    kRows     = kRowsW2<K_DIM>;
    constexpr auto   kPacked   = ds41::tp2::compact_slot_layout(K_DIM);
    static_assert(kPacked.w2_split == static_cast<uint32_t>(kChunks));

    const int n_sub = *d_num_subset;
    if (n_sub <= 0) return;

    struct Rows { // the rows of one group
        uint4    a[kRows][kBlks * 2];
        uint32_t sf[kRows][kBlks / 4];
        int32_t  pair[kRows]; // tok * 6 + slot
    };
    __shared__ __align__(16) Rows  sm_rows[2];
    __shared__ __align__(16) GroupTable groups;
    __shared__ int32_t sm_next[2];

    const int  tid = static_cast<int>(threadIdx.x);
    const Lane at{tid >> 5, tid & 31, (tid & 31) >> 2, tid & 3};
    const uint64_t el = evict_last_pol(), ef = evict_first_pol();
    const int  tiles = H / kTileCols;
    const int  total = groups.read<kRows, DEV_PTR_TABLE>(
        n_sub, expert_offs, active_exp, ei_map, slot_ptrs, d_fault_out) * tiles;

    struct Task {
        int            group, col; // `col`: first of the eight output columns of this warp
        const uint8_t* slot;       // address without the tag
        bool           packed;
    };
    auto open = [&](int task) {
        const int group = task / tiles;
        const uint8_t* const ref = groups[group].slot;
        return Task{group, (task - group * tiles) * kTileCols + at.warp * 8, ds41::tp2::slot_ref_address(ref),
                    ds41::tp2::slot_ref_is_compact(ref)};
    };
    auto scales = [&](const Task& k, int kc) { // every 36 blocks have a packed row of their own
        const size_t row = static_cast<size_t>(k.col + at.g);
        return ScaleRow{k.packed ? k.slot + kPacked.off_s2 + (row * kChunks + kc) * ds41::tp2::kPackedRowBytesW2
                                 : k.slot + raw_off_s2 + row * kBlks + kc * 36, 0, k.packed};
    };
    auto issue = [&](const Task& k, Chunk<9> (&strip)[kChunks]) {
        const uint4* const row = reinterpret_cast<const uint4*>(
            k.slot + (k.packed ? kPacked.off_w2 : raw_off_w2) + static_cast<size_t>(k.col + at.g) * (K_DIM / 2));
        #pragma unroll
        for (int kc = 0; kc < kChunks; ++kc) issue_chunk(strip[kc], row + kc * 36, scales(k, kc), at, ef);
    };
    auto stage_rows = [&](int group, Rows& to) {
        const Group& s = groups[group];
        const int end = s.rows <= 8 ? 8 : kRows;
        for (int u = tid; u < end * kBlks * 2; u += 128) {
            const int r = u / (kBlks * 2), c = u - r * (kBlks * 2);
            to.a[r][c ^ (r & 7)] = r < s.rows
                ? __ldg(reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(s.p0 + r) * K_DIM) + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < end * (kBlks / 4); u += 128) {
            const int r = u / (kBlks / 4), c = u - r * (kBlks / 4);
            to.sf[r][c] = r < s.rows
                ? __ldg(reinterpret_cast<const uint32_t*>(act_scale + static_cast<size_t>(s.p0 + r) * kBlks) + c)
                : 0x7F7F7F7Fu;
        }
        if (tid < s.rows) to.pair[tid] = __ldg(expert_rows + s.p0 + tid) * 6 + __ldg(pair_slot + s.p0 + tid);
    };
    auto multiply = [&](const Task& k, const Rows& in, const Chunk<9> (&strip)[kChunks]) {
        const int rows = groups[k.group].rows;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kc = 0; kc < kChunks; ++kc) {
            multiply_chunk<9, kBlks * 2, kBlks / 4>(
                acc, strip[kc], scales(k, kc), k.slot + kPacked.off_wide, &in.a[0][kc * 72], &in.sf[0][kc * 9], rows <= 8, at);
        }
        auto store = [&](int r, float x, float y) {
            if (r < rows) {
                asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                             :: "l"(d_partials + static_cast<size_t>(in.pair[r]) * H + k.col + 2 * at.t), "f"(x), "f"(y), "l"(el)
                             : "memory");
            }
        };
        store(at.g, acc[0], acc[1]);
        store(at.g + 8, acc[2], acc[3]);
    };

    // The first two tasks of a block are fixed, the counter hands out the others.
    const int grid = static_cast<int>(gridDim.x), first = static_cast<int>(blockIdx.x);
    if (first >= total) return;
    Chunk<9> buf[2][kChunks];
    Task     cur  = open(first);
    int      half = 0; // cur's half of `sm_rows`
    issue(cur, buf[0]);
    stage_rows(cur.group, sm_rows[0]);
    if (tid == 0) sm_next[0] = first + grid;
    auto step = [&](int i) { // multiplies `cur` from buf[i] and fetches its successor
        __syncthreads();
        const int  next = sm_next[i];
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
                stage_rows(nxt.group, sm_rows[to]);
            }
        }
        multiply(cur, sm_rows[half], buf[i]);
        if (!more) return false;
        cur  = nxt;
        half = to;
        if (tid == 0) sm_next[i ^ 1] = 2 * grid + static_cast<int32_t>(got);
        return true;
    };
    while (step(0) && step(1)) {}
}

// `dev_ptr_table`: the pointer table is in device memory, not written by the host while kernels run.
inline cudaError_t launch_split_w2_strips(
    const uint8_t* act_fp8, const uint8_t* act_scale, const int32_t* expert_offs, const int32_t* active_exp,
    const int32_t* ei_map, const int32_t* d_num_subset, const uint8_t* const* slot_ptrs, bool dev_ptr_table,
    const int32_t* expert_rows, const uint8_t* pair_slot, float* d_partials, uint32_t* work_ctr, uint32_t* d_fault_out,
    const ds41::tp::OffloadBlobOffsets& raw, int sm_count, cudaStream_t stream
) noexcept {
    const int grid = (sm_count > 0 ? sm_count : 48) * kCtasPerSm;
    auto launch = [&](auto k_dim, auto dev_table) {
        rt_split_w2_strips_kernel<decltype(k_dim)::value, decltype(dev_table)::value><<<grid, 128, 0, stream>>>(
            act_fp8, act_scale, expert_offs, active_exp, ei_map, d_num_subset, slot_ptrs, expert_rows, pair_slot,
            d_partials, raw.hidden, work_ctr, d_fault_out, raw.off_w2, raw.off_s2);
    };
    auto width = [&](auto k_dim) {
        if (dev_ptr_table) launch(k_dim, std::true_type{});
        else               launch(k_dim, std::false_type{});
    };
    if (raw.inter_per_rank == 1152) width(std::integral_constant<int, 1152>{});
    else                            width(std::integral_constant<int, 2304>{});
    return cudaPeekAtLastError();
}

#endif // __CUDACC__

} // namespace ds41::split_strips
