#pragma once

// ============================================================================
// include/ds41_split_w2_strips.cuh: routed-expert W2 of a decode pass for the two widths that stream experts from the
//   SSD (1,152 columns with two ranks, 2,304 with one), 0-ULP equal to rt_tp2_split_w2_partials_kernel.
//
// The partials kernel stages W2 in shared memory, 18 of the 36 or 72 blocks of a row at a time: half rows of 288 bytes
// that split a 64-byte DRAM atom, 9 KiB in flight per block, and three barriers per burst. One GB10 streams about
// 160 GB/s that way and 260 GB/s when it only reads.
//
// Here a warp owns strips of eight output columns, and the weights never touch shared memory:
//   - Lane 4g + t loads blocks t, t + 4, ... of row g whole (16 bytes each), so a strip is eight contiguous rows.
//   - Four shuffles turn the four blocks that four lanes hold into the B fragments of four multiplications.
//   - The next strip, or the first strip of the next task, is on its way while this one is multiplied. The register
//     scoreboard waits for it, so warps need no barrier among each other except when the activations change.
//   - The warp writes its eight columns straight into the partials.
//   - Weights carry the evict_first hint, resident ones too: a pass reads more of them than the 24 MiB L2 holds, and
//     the activations and partials that the next kernels read should stay.
// Same multiplications in the same ascending block order per output value, so the same bits.
// ============================================================================

#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_doorbell_abi.hpp"
#ifdef __CUDACC__
#include "ds41_decode_moe_opt.cuh"
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ds41::split_w2 {

inline constexpr int kMaxGroups = 138; // expert row groups of one pass: 23 rows with six experts each
inline constexpr int kTileCols  = 64;  // two strips per warp

// Rows of the A tile: 16 (width 1,152) or 8 (width 2,304), so that four blocks fit into one SM.
template <int K_DIM> inline constexpr int kRows = K_DIM == 1152 ? 16 : 8;

struct Group {            // up to kRows rows of one expert
    const uint8_t* slot;  // slot reference, see ds41_tp2_compact_slot.hpp
    int32_t        p0;    // first pair row
    int32_t        rows;
};

// May this pass use the kernel? `rows`: rows of the pass, an upper bound of the rows of one expert.
constexpr bool supports(int inter_rank, int rows, int out_cols) noexcept {
    return (inter_rank == 1152 || inter_rank == 2304) && rows >= 1 && rows * 6 <= kMaxGroups && out_cols % kTileCols == 0;
}

#ifdef __CUDACC__
namespace detail {

using namespace ds41::decode_moe_opt::detail;

// 36 blocks of eight rows (32 lanes, 4 rows of 4 lanes each) on their way to the registers of one warp.
struct Chunk {
    uint4    w[9];   // block 4 j + t of row g
    uint32_t base;   // packed scale row: its base byte
    uint32_t d[3];   // packed: delta byte 4 i + t. Raw: the four scales themselves
};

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

} // namespace detail

template <int K_DIM, bool DEV_PTR_TABLE>
__global__ __launch_bounds__(128, 4)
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
    float* __restrict__ d_partials,                   // [M*6, N] indexed by (tok * 6 + slot)
    int N,
    uint32_t* __restrict__ work_ctr,                  // [1]
    uint32_t* __restrict__ d_fault_out,               // [1] (nullable)
    size_t w2_slot_off,                               // raw slots: byte offsets of W2 and S2
    size_t s2_slot_off
) {
    using namespace detail;
    constexpr int kBlks     = K_DIM / 32;       // 36 or 72
    constexpr int kChunks   = kBlks / 36;       // chunks per strip
    constexpr int kRowsA    = kRows<K_DIM>;
    constexpr int kStrips   = kTileCols / 32;   // per warp and task
    constexpr int kSteps    = kStrips * kChunks / 2; // chunk pairs per warp and task
    constexpr size_t kRowBytes = K_DIM / 2;
    constexpr auto     kPacked = ds41::tp2::compact_slot_layout(K_DIM);
    static_assert(kStrips * kChunks % 2 == 0 && kPacked.w2_split == static_cast<uint32_t>(kChunks));

    const int n_sub = *d_num_subset;
    if (n_sub <= 0) return;

    __shared__ __align__(16) uint4    smA[kRowsA][kBlks * 2];
    __shared__ __align__(16) uint32_t smSFA[kRowsA][kBlks / 4];
    __shared__ __align__(16) Group    sm_group[kMaxGroups];
    __shared__ int32_t sm_pair[kRowsA]; // tok * 6 + slot
    __shared__ int32_t sm_n, sm_next;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const uint64_t el = evict_last_pol(), ef = evict_first_pol();

    // One table for the whole pass: no dependent loads per task.
    if (tid == 0) {
        sm_n    = n_sub;
        sm_next = static_cast<int32_t>(atomicAdd(work_ctr, 1u));
    }
    __syncthreads();
    for (int i = tid; i < n_sub && i < kMaxGroups; i += 128) {
        const int ei = ei_map != nullptr ? __ldg(ei_map + i) : i;
        const int p0 = __ldg(expert_offs + ei), m = __ldg(expert_offs + ei + 1) - p0;
        const uint8_t* const* const pp = slot_ptrs + __ldg(active_exp + ei);
        const uint8_t* const slot = DEV_PTR_TABLE
            ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(__ldg(reinterpret_cast<const unsigned long long*>(pp))))
            : ds41::tp2::abi_dev_ld_acquire_sys_ptr(pp);
        if (slot == nullptr) {
            if (d_fault_out != nullptr) {
                ds41::tp2::abi_dev_atomic_or_sys_u32(d_fault_out, ds41::tp2::kTp2FaultIoError);
                ds41::tp2::abi_dev_fence_acq_rel_sys();
            }
            sm_group[i] = Group{nullptr, p0, 0};
            continue;
        }
        sm_group[i] = Group{slot, p0, min(m, kRowsA)};
        for (int off = kRowsA; off < m; off += kRowsA) {
            const int at = atomicAdd(&sm_n, 1);
            if (at < kMaxGroups) sm_group[at] = Group{slot, p0 + off, min(m - off, kRowsA)};
        }
    }
    __syncthreads();
    const int tiles = N / kTileCols;
    const int total = min(static_cast<int>(sm_n), kMaxGroups) * tiles;

    struct Task {
        int            group, col; // `col`: first output column of this warp's strips
        const uint8_t* slot;       // address without the tag
        bool           packed;
    };
    auto open = [&](int task) {
        const int group = task / tiles;
        const uint8_t* const ref = sm_group[group].slot;
        return Task{group, (task - group * tiles) * kTileCols + warp * 8 * kStrips, ds41::tp2::slot_ref_address(ref),
                    ds41::tp2::slot_ref_is_compact(ref)};
    };
    // The scales of the 36 blocks that chunk `c` holds of row `g`.
    auto scale_row = [&](const Task& k, int c) -> const uint8_t* {
        const size_t row = static_cast<size_t>(k.col + (c / kChunks) * 8 + g);
        const int    kc  = c % kChunks;
        return k.packed ? k.slot + kPacked.off_s2 + (row * kChunks + kc) * ds41::tp2::kPackedRowBytesW2
                        : k.slot + s2_slot_off + row * kBlks + kc * 36;
    };
    auto issue = [&](const Task& k, int c, Chunk& b) {
        const uint4* const p = reinterpret_cast<const uint4*>(k.slot + (k.packed ? kPacked.off_w2 : w2_slot_off) +
            static_cast<size_t>(k.col + (c / kChunks) * 8 + g) * kRowBytes) + (c % kChunks) * 36 + t;
        #pragma unroll
        for (int j = 0; j < 9; ++j) b.w[j] = ld_u4_l1na_pol(p + 4 * j, ef);
        const uint8_t* const s = scale_row(k, c);
        if (k.packed) {
            b.base = __ldg(s);
            #pragma unroll
            for (int i = 0; i < 3; ++i) if (4 * i + t < 9) b.d[i] = __ldg(s + 1 + 4 * i + t);
        } else {
            #pragma unroll
            for (int i = 0; i < 3; ++i) if (4 * i + t < 9) b.d[i] = __ldg(reinterpret_cast<const uint32_t*>(s) + 4 * i + t);
        }
    };

    int  rows   = 0;
    bool half   = true;
    auto multiply = [&](const Task& k, int c, Chunk& b, float (&acc)[4]) {
        uint32_t sf[3] = {0u, 0u, 0u};
        const uint8_t* wide = nullptr;
        if (k.packed && b.base == 0xFFu) { // rare
            wide = ds41::tp2::wide_scale_row(scale_row(k, c), b.base, k.slot + kPacked.off_wide);
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            if (4 * i + t < 9) {
                sf[i] = !k.packed         ? b.d[i]
                      : wide != nullptr   ? __ldg(reinterpret_cast<const uint32_t*>(wide) + 4 * i + t)
                                          : ds41::tp2::unpack_scales4(b.base, b.d[i]);
            }
        }
        const int kc  = c % kChunks;
        const int ar  = half ? (lane & 7) : (lane & 15);
        const int sr  = half ? g : ((t & 1) ? g + 8 : g);
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            const uint32_t sfb = __shfl_sync(0xFFFFFFFFu, sf[j >> 2], g * 4 + (j & 3));
            const uint32_t sfa = smSFA[sr][kc * 9 + j];
            uint32_t q[4];
            blocks_to_fragments(b.w[j], lane, q);
            auto one = [&](auto tag) {
                constexpr int s = decltype(tag)::value;
                uint32_t b0, b1, a0, a1, a2, a3;
                expand_8fp4_to_mxf8f6f4_b(q[s], b0, b1);
                const int ac = (kc * 36 + 4 * j + s) * 2 + (lane >> 4);
                ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                mma_m16n8k32_e4m3_e2m1_bid<s>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
            };
            one(std::integral_constant<int, 0>{});
            one(std::integral_constant<int, 1>{});
            one(std::integral_constant<int, 2>{});
            one(std::integral_constant<int, 3>{});
        }
    };
    auto store = [&](const Task& k, int c, const float (&acc)[4]) {
        const int col = k.col + (c / kChunks) * 8 + 2 * t;
        if (g < rows) {
            asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                         :: "l"(d_partials + static_cast<size_t>(sm_pair[g]) * N + col), "f"(acc[0]), "f"(acc[1]), "l"(el) : "memory");
        }
        if (g + 8 < rows) {
            asm volatile("st.global.cg.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                         :: "l"(d_partials + static_cast<size_t>(sm_pair[g + 8]) * N + col), "f"(acc[2]), "f"(acc[3]), "l"(el) : "memory");
        }
    };

    int task = sm_next;
    if (task >= total) return;
    Task  cur = open(task);
    Chunk even, odd;
    issue(cur, 0, even);
    int loaded = -1;
    while (true) {
        if (tid == 0) sm_next = static_cast<int32_t>(atomicAdd(work_ctr, 1u));
        if (cur.group != loaded) { // the last barrier has let every warp finish with the old rows
            loaded = cur.group;
            const Group& s = sm_group[loaded];
            rows = s.rows;
            half = rows <= 8;
            const int end = half ? 8 : kRowsA;
            for (int u = tid; u < end * kBlks * 2; u += 128) {
                const int r = u / (kBlks * 2), c = u - r * (kBlks * 2);
                smA[r][c ^ (r & 7)] = r < rows
                    ? __ldg(reinterpret_cast<const uint4*>(act_fp8 + static_cast<size_t>(s.p0 + r) * K_DIM) + c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            for (int u = tid; u < end * (kBlks / 4); u += 128) {
                const int r = u / (kBlks / 4), c = u - r * (kBlks / 4);
                smSFA[r][c] = r < rows
                    ? __ldg(reinterpret_cast<const uint32_t*>(act_scale + static_cast<size_t>(s.p0 + r) * kBlks) + c)
                    : 0x7F7F7F7Fu;
            }
            if (tid < rows) sm_pair[tid] = __ldg(expert_rows + s.p0 + tid) * 6 + __ldg(pair_slot + s.p0 + tid);
        }
        __syncthreads();
        const int  next = sm_next;
        const bool more = next < total;
        const Task nxt  = more ? open(next) : cur;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int i = 0; i < kSteps; ++i) {
            issue(cur, 2 * i + 1, odd);
            multiply(cur, 2 * i, even, acc);
            if constexpr (kChunks == 1) {
                store(cur, 2 * i, acc);
                acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
            }
            if (i + 1 < kSteps)  issue(cur, 2 * i + 2, even);
            else if (more)       issue(nxt, 0, even);
            multiply(cur, 2 * i + 1, odd, acc);
            store(cur, 2 * i + 1, acc);
            acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
        }
        if (!more) break;
        cur = nxt;
        __syncthreads();
    }
}

// `dev_ptr_table`: the pointer table is in device memory, not written by the host while kernels run.
inline cudaError_t launch_split_w2_strips(
    const uint8_t* act_fp8, const uint8_t* act_scale, const int32_t* expert_offs, const int32_t* active_exp,
    const int32_t* ei_map, const int32_t* d_num_subset, const uint8_t* const* slot_ptrs, bool dev_ptr_table,
    const int32_t* expert_rows, const uint8_t* pair_slot, float* d_partials, int M, int N, int inter_rank,
    uint32_t* work_ctr, uint32_t* d_fault_out, size_t w2_slot_off, size_t s2_slot_off, int sm_count, cudaStream_t stream
) noexcept {
    if (!supports(inter_rank, M, N) || work_ctr == nullptr) return cudaErrorInvalidValue;
    auto launch = [&](auto k_dim, auto dev_table) {
        rt_split_w2_strips_kernel<decltype(k_dim)::value, decltype(dev_table)::value>
            <<<(sm_count > 0 ? sm_count : 48) * 4, 128, 0, stream>>>(
            act_fp8, act_scale, expert_offs, active_exp, ei_map, d_num_subset, slot_ptrs, expert_rows, pair_slot,
            d_partials, N, work_ctr, d_fault_out, w2_slot_off, s2_slot_off);
    };
    auto width = [&](auto k_dim) {
        if (dev_ptr_table) launch(k_dim, std::true_type{});
        else               launch(k_dim, std::false_type{});
    };
    if (inter_rank == 1152) width(std::integral_constant<int, 1152>{});
    else                    width(std::integral_constant<int, 2304>{});
    return cudaPeekAtLastError();
}

#endif // __CUDACC__

} // namespace ds41::split_w2
