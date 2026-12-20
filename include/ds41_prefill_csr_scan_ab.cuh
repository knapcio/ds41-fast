#pragma once
// M128 split prefixes fit in one signed scan. Each half has at most
// 384 + 16384*6/128 = 1152 tiles, so neither field can overflow.
struct SplitM128 {
    int packed;
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr SplitM128 counts(int a, int b) {
        return {((a + 127) >> 7) + (((b + 127) >> 7) << 16)};
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr int a() const { return packed & 65535; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr int b() const { return packed >> 16; }
};

#ifdef __CUDACC__
#include "ds41_prefill_expert_scan.cuh"

// Shared by both packed and contiguous A/B routing and the GB10 harness.
static constexpr int kP16aCsrBlocks = 48;

struct NoCsrWork {
    __device__ void operator()(int, int) const {}
};

template<bool SPLIT = false, class Work = NoCsrWork>
__global__ void rt_moe_pack_csr_scan_ab_kernel(
    int32_t* __restrict__ blk_cnt_a,      // [48, 384] in: counts A; out: global write cursors A
    int32_t* __restrict__ blk_cnt_b,      // [48, 384] in: counts B; out: global write cursors B
    int32_t* __restrict__ active_exp,     // [384]
    int32_t* __restrict__ expert_offs,    // [385]
    int32_t* __restrict__ expert_mid,     // [385]
    int32_t* __restrict__ out_num_active, // [1]
    int m_tile_sz,
    int max_tiles,
    int32_t* __restrict__ out_tile_ei,    // [max_tiles]
    int32_t* __restrict__ out_tile_moff,  // [max_tiles]
    int32_t* __restrict__ out_num_tiles,  // [1]
    uint32_t* __restrict__ w2_counters = nullptr,
    Work work = {},
    // Optional split M128 output, with 64 independent counter words.
    int32_t* __restrict__ b_tile_ei = nullptr,
    int32_t* __restrict__ b_tile_moff = nullptr,
    int32_t* __restrict__ b_num_tiles = nullptr
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int sums[3][12];
    if (w2_counters && tid < (SPLIT ? 64 : 32)) w2_counters[tid] = 0;

    int ta = 0, tb = 0;
    #pragma unroll 4
    for (int b = 0; b < kP16aCsrBlocks; ++b) {
        ta += blk_cnt_a[b * ds41::kNumRoutedExperts + tid];
        tb += blk_cnt_b[b * ds41::kNumRoutedExperts + tid];
    }
    const int count = ta + tb;
    const auto rows = ds41_expert_prefix(count, sums[0]);
    const auto active = ds41_expert_prefix(count != 0, sums[1]);
    if (count) {
        active_exp[active.begin] = tid;
        expert_offs[active.begin] = rows.begin;
        expert_mid[active.begin] = rows.begin + ta;
    }
    // Disjoint compact prefix and padded suffix. The sentinel also
    // supplies M to W2 when the last physical experts are inactive.
    if (tid >= active.total) {
        active_exp[tid] = 0;
        expert_mid[tid] = expert_offs[tid] = rows.total;
    }
    if (tid == 0) {
        expert_offs[ds41::kNumRoutedExperts] = rows.total;
        expert_mid[ds41::kNumRoutedExperts] = rows.total;
        *out_num_active = active.total;
    }
    if (m_tile_sz > 0 && out_tile_ei && out_tile_moff && out_num_tiles) {
        if constexpr (SPLIT) {
            const auto n = SplitM128::counts(ta, tb);
            const auto tiles = ds41_expert_prefix(n.packed, sums[2]);
            const SplitM128 start{tiles.begin}, total{tiles.total};
            for (int j = 0; j < n.a() && start.a() + j < max_tiles; ++j) {
                out_tile_ei[start.a() + j] = active.begin;
                out_tile_moff[start.a() + j] = j * 128;
            }
            for (int j = 0; j < n.b() && start.b() + j < max_tiles; ++j) {
                b_tile_ei[start.b() + j] = active.begin;
                b_tile_moff[start.b() + j] = j * 128;
            }
            if (tid == 0) {
                *out_num_tiles = min(max_tiles, total.a());
                *b_num_tiles = min(max_tiles, total.b());
            }
        } else {
            const int nt = (count + m_tile_sz - 1) / m_tile_sz;
            const auto tiles = ds41_expert_prefix(nt, sums[2]);
            for (int j = 0; j < nt && tiles.begin + j < max_tiles; ++j) {
                out_tile_ei[tiles.begin + j] = active.begin;
                out_tile_moff[tiles.begin + j] = j * m_tile_sz;
            }
            if (tid == 0) *out_num_tiles = min(max_tiles, tiles.total);
        }
    }

    // All threads participate, including inactive physical experts.
    work(active.begin, count);

    int cur_a = rows.begin;
    int cur_b = rows.begin + ta;
    #pragma unroll 4
    for (int b = 0; b < kP16aCsrBlocks; ++b) {
        const int ca = blk_cnt_a[b * ds41::kNumRoutedExperts + tid];
        blk_cnt_a[b * ds41::kNumRoutedExperts + tid] = cur_a;
        cur_a += ca;
        const int cb = blk_cnt_b[b * ds41::kNumRoutedExperts + tid];
        blk_cnt_b[b * ds41::kNumRoutedExperts + tid] = cur_b;
        cur_b += cb;
    }
}

// 4-way CSR scan for Paired 32K W1/W3 across halves [A1 | B1 | A2 | B2].
// Compacts active experts in strictly ascending physical expert ID order
// and emits exact per-expert boundaries [offs, b1) [b1, a2) [a2, b2) [b2, offs+1).
template<class Work = NoCsrWork>
__global__ void rt_moe_pack_csr_scan_ab4_kernel(
    int32_t* __restrict__ blk_cnt_a1,     // [48, 384] in: counts A1; out: write cursors A1
    int32_t* __restrict__ blk_cnt_b1,     // [48, 384] in: counts B1; out: write cursors B1
    int32_t* __restrict__ blk_cnt_a2,     // [48, 384] in: counts A2; out: write cursors A2
    int32_t* __restrict__ blk_cnt_b2,     // [48, 384] in: counts B2; out: write cursors B2
    int32_t* __restrict__ active_exp,     // [384]
    int32_t* __restrict__ expert_offs,    // [385] start of A1 (and Chunk 0)
    int32_t* __restrict__ expert_b1,      // [385] start of B1
    int32_t* __restrict__ expert_a2,      // [385] start of A2 (and Chunk 1, end of Chunk 0)
    int32_t* __restrict__ expert_b2,      // [385] start of B2
    int32_t* __restrict__ out_num_active, // [1]
    uint32_t* __restrict__ w2_counters = nullptr,
    Work work = {}
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int sums[2][12];
    if (w2_counters && tid < 64) w2_counters[tid] = 0;

    int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    #pragma unroll 4
    for (int b = 0; b < kP16aCsrBlocks; ++b) {
        const int idx = b * ds41::kNumRoutedExperts + tid;
        t0 += blk_cnt_a1[idx];
        t1 += blk_cnt_b1[idx];
        t2 += blk_cnt_a2[idx];
        t3 += blk_cnt_b2[idx];
    }
    const int count = t0 + t1 + t2 + t3;
    const auto rows = ds41_expert_prefix(count, sums[0]);
    const auto active = ds41_expert_prefix(count != 0, sums[1]);
    if (count) {
        active_exp[active.begin]  = tid;
        expert_offs[active.begin] = rows.begin;
        expert_b1[active.begin]   = rows.begin + t0;
        expert_a2[active.begin]   = rows.begin + t0 + t1;
        expert_b2[active.begin]   = rows.begin + t0 + t1 + t2;
    }
    if (tid >= active.total) {
        active_exp[tid] = 0;
        expert_b2[tid] = expert_a2[tid] = expert_b1[tid] = expert_offs[tid] = rows.total;
    }
    if (tid == 0) {
        expert_offs[ds41::kNumRoutedExperts] = rows.total;
        expert_b1[ds41::kNumRoutedExperts]   = rows.total;
        expert_a2[ds41::kNumRoutedExperts]   = rows.total;
        expert_b2[ds41::kNumRoutedExperts]   = rows.total;
        *out_num_active = active.total;
    }

    // All 384 threads participate, including inactive physical experts.
    work(active.begin, count);

    int c0 = rows.begin;
    int c1 = rows.begin + t0;
    int c2 = rows.begin + t0 + t1;
    int c3 = rows.begin + t0 + t1 + t2;
    #pragma unroll 4
    for (int b = 0; b < kP16aCsrBlocks; ++b) {
        const int idx = b * ds41::kNumRoutedExperts + tid;
        const int v0 = blk_cnt_a1[idx]; blk_cnt_a1[idx] = c0; c0 += v0;
        const int v1 = blk_cnt_b1[idx]; blk_cnt_b1[idx] = c1; c1 += v1;
        const int v2 = blk_cnt_a2[idx]; blk_cnt_a2[idx] = c2; c2 += v2;
        const int v3 = blk_cnt_b2[idx]; blk_cnt_b2[idx] = c3; c3 += v3;
    }
}
#endif
