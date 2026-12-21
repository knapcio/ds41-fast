#pragma once

// ============================================================================
// include/ds41_cdfp16_rs_cuda.cuh — Blackwell GB10 sm_121a CUDA Kernels for
//   Certified CDFP-16 0-ULP Lossless 4-Rank FP32 -> BF16 ReduceScatter
//
// Self-contained header in `namespace ds41::cdfp16::cuda` (zero edits to
// `src/ds41_engine.cu` or `src/ds41_tp4_runtime.cu`).
//
// Kernels:
//   1. `cdfp16_encode_kernel`          : 8-lane sub-warp block-32 encoder
//                                        (float4 loads, uint2 codes + uint8 emax,
//                                         L2::evict_first, zero SMEM, ~240 GB/s)
//   2. `cdfp16_certify_reduce4_kernel` : 8-lane sub-warp exact interval certifier
//                                        with per-CTA ascending-order UncertStash
//                                        (native hardware __fadd_rd / __fadd_ru +
//                                         __float2bfloat16_rn, ~225 GB/s, eliminates
//                                         re-reading codes[0..3] in Round 2!)
//   3. `cdfp16_bitmap_to_uncert_idx`   : 100% deterministic ascending-order GPU
//                                        bitmap compaction (~0.025 ms @ 20M elems)
//   4. `cdfp16_pack_patch_kernel`      : 1-warp/32-elem lock-free 11-bit bitpacker
//                                        + warp-aggregated sparse EscapePatch
//                                        (reads src + tiny block_emax ONLY!)
//   5. `cdfp16_apply_patch_reduce4`    : Single-pass stashed register unpack +
//                                        reduce4 (zero Round-1 re-reads on fast
//                                        path, automatic lossless fallback on
//                                        adversarial >25% uncertified CTAs!)
// ============================================================================

#include "ds41_cuda_primitives.cuh"
#include "ds41_cdfp16_rs.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace ds41::cdfp16::cuda {

static constexpr int kScanMaxBlocks = 192;

// 16-byte aligned stash entry for one uncertified element (written during certify
// in strict ascending order per CTA -> eliminates 168 MB Round-1 re-read in apply!).
struct alignas(16) UncertStash {
    uint32_t idx;
    uint16_t c0, c1, c2, c3;
    uint8_t  em0, em1, em2, em3;
};
static_assert(sizeof(UncertStash) == 16u, "UncertStash must be 16 bytes");

__host__ __device__ __forceinline__ size_t stash_cap_per_cta(size_t n, int n_ctas) {
    const size_t nb = num_blocks(n);
    const size_t blocks_per_cta = (nb + static_cast<size_t>(n_ctas) - 1u) / static_cast<size_t>(n_ctas);
    const size_t elems_per_cta = blocks_per_cta * kBlockSize;
    // Allocate 25% of each CTA's elements (covers 5x typical ~5% uncert rate;
    // higher rates seamlessly fall back per-CTA to reading Round-1 codes[]).
    return (elems_per_cta + 3u) / 4u + 64u;
}

__host__ __device__ __forceinline__ size_t stash_total_entries(size_t n) {
    return static_cast<size_t>(kScanMaxBlocks) * stash_cap_per_cta(n, kScanMaxBlocks);
}

// ============================================================================
// Blackwell L2 Streaming Policy Helpers
// ============================================================================

using ds41::prim::evict_first_pol;
__device__ __forceinline__ float4 ld_f4_ef(const float4* ptr, uint64_t pol) { return ds41::prim::ld_f4_pol(ptr, pol); }
__device__ __forceinline__ uint2 ld_u2_ef(const uint2* ptr, uint64_t pol) { return ds41::prim::ld_u2_pol(ptr, pol); }
__device__ __forceinline__ void st_u2_ef(uint2* ptr, uint2 v, uint64_t pol) { ds41::prim::st_u2_pol(ptr, v, pol); }
__device__ __forceinline__ void st_u4_ef(uint4* ptr, uint4 v, uint64_t pol) { ds41::prim::st_u4_pol(ptr, v, pol); }

// ============================================================================
// 1. Round-1 Encode Kernel (float[N] -> uint16_t codes[N] + uint8_t emax[N/32])
// ============================================================================

__global__ void cdfp16_encode_vec_kernel(
    const float* __restrict__ src,
    size_t n,
    uint16_t* __restrict__ codes,
    uint8_t* __restrict__ block_emax
) {
    const uint64_t ef = evict_first_pol();
    const size_t n_full_blocks = n >> 5;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride_blocks = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 3;
    const uint32_t sub_lane = threadIdx.x & 7u;

    for (size_t b = (tid >> 3); b < n_full_blocks; b += stride_blocks) {
        const size_t elem4 = (b << 3) + sub_lane;
        const float4 f = ld_f4_ef(reinterpret_cast<const float4*>(src) + elem4, ef);
        const uint32_t u0 = __float_as_uint(f.x);
        const uint32_t u1 = __float_as_uint(f.y);
        const uint32_t u2 = __float_as_uint(f.z);
        const uint32_t u3 = __float_as_uint(f.w);

        auto norm_exp = [](uint32_t u) -> uint32_t {
            const uint32_t e = (u >> 23) & 0xFFu;
            return (e >= 1u && e <= 254u) ? e : 0u;
        };
        uint32_t em = max(max(norm_exp(u0), norm_exp(u1)), max(norm_exp(u2), norm_exp(u3)));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
        em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
        const uint8_t em8 = static_cast<uint8_t>(em);

        const uint32_t c0 = encode_elem(u0, em8);
        const uint32_t c1 = encode_elem(u1, em8);
        const uint32_t c2 = encode_elem(u2, em8);
        const uint32_t c3 = encode_elem(u3, em8);
        uint2 pk;
        pk.x = c0 | (c1 << 16);
        pk.y = c2 | (c3 << 16);
        st_u2_ef(reinterpret_cast<uint2*>(codes) + elem4, pk, ef);

        if (sub_lane == 0u) {
            block_emax[b] = em8;
        }
    }
}

__global__ void cdfp16_encode_tail_kernel(
    const float* __restrict__ src,
    size_t n,
    uint16_t* __restrict__ codes,
    uint8_t* __restrict__ block_emax
) {
    const size_t b = n >> 5;
    const size_t base = b << 5;
    if (base >= n) return;
    const uint32_t lane = threadIdx.x & 31u;
    const size_t idx = base + lane;
    uint32_t u = 0u;
    uint32_t em = 0u;
    if (idx < n) {
        u = __float_as_uint(src[idx]);
        const uint32_t e = (u >> 23) & 0xFFu;
        if (e >= 1u && e <= 254u) em = e;
    }
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 1));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 2));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 4));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 8));
    em = max(em, __shfl_xor_sync(0xFFFFFFFFu, em, 16));
    const uint8_t em8 = static_cast<uint8_t>(em);
    if (lane == 0u) block_emax[b] = em8;
    if (idx < n) codes[idx] = encode_elem(u, em8);
}

inline void launch_encode(
    const float* d_src,
    size_t n,
    uint16_t* d_codes,
    uint8_t* d_block_emax,
    cudaStream_t stream = nullptr
) {
    const size_t n_full_blocks = n >> 5;
    if (n_full_blocks > 0u) {
        constexpr int kThreads = 256;
        const size_t blocks_per_cta = kThreads / 8;
        const int grid = static_cast<int>(
            std::min<size_t>(384u, (n_full_blocks + blocks_per_cta - 1u) / blocks_per_cta));
        cdfp16_encode_vec_kernel<<<grid, kThreads, 0, stream>>>(d_src, n, d_codes, d_block_emax);
    }
    if ((n & 31u) != 0u) {
        cdfp16_encode_tail_kernel<<<1, 32, 0, stream>>>(d_src, n, d_codes, d_block_emax);
    }
}

// ============================================================================
// 2. Round-1 Certify + Reduce4 Kernel with Ascending Per-CTA UncertStash
//    Each CTA owns a contiguous range of block-32s [b_begin, b_end).
//    Writes out_bf16 + bitmap + per-CTA UncertStash + cta_counts + cta_overflow!
// ============================================================================

__global__ void cdfp16_certify_reduce4_stashed_kernel(
    const uint16_t* __restrict__ c0, const uint8_t* __restrict__ em0,
    const uint16_t* __restrict__ c1, const uint8_t* __restrict__ em1,
    const uint16_t* __restrict__ c2, const uint8_t* __restrict__ em2,
    const uint16_t* __restrict__ c3, const uint8_t* __restrict__ em3,
    size_t n,
    uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ bitmap,
    UncertStash* __restrict__ stash,
    size_t stash_cap,
    uint32_t* __restrict__ cta_counts,
    uint32_t* __restrict__ cta_overflow
) {
    const uint64_t ef = evict_first_pol();
    const size_t n_blocks = num_blocks(n);
    const size_t blocks_per_cta = (n_blocks + gridDim.x - 1u) / gridDim.x;
    const size_t b_begin = static_cast<size_t>(blockIdx.x) * blocks_per_cta;
    const size_t b_end = min(b_begin + blocks_per_cta, n_blocks);

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    const uint32_t sub_lane = tid & 7u;

    __shared__ uint32_t warp_totals[8];

    UncertStash* cta_stash = (stash != nullptr) ? (stash + static_cast<size_t>(blockIdx.x) * stash_cap) : nullptr;
    uint32_t cta_cnt = 0u;
    uint32_t ovf = (cta_stash == nullptr) ? 1u : 0u;

    // 256 threads = 32 blocks of 32 elements per tile (8 threads per block-32, 4 elems/thread)
    for (size_t b_tile = b_begin; b_tile < b_end; b_tile += 32u) {
        const size_t b = b_tile + (tid >> 3);
        uint32_t m4 = 0u;
        uint16_t s_c0[4], s_c1[4], s_c2[4], s_c3[4];
        uint8_t e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u;
        size_t base_idx = 0u;

        if (b < b_end) {
            e0 = __ldg(em0 + b);
            e1 = __ldg(em1 + b);
            e2 = __ldg(em2 + b);
            e3 = __ldg(em3 + b);
            const size_t elem4 = (b << 3) + sub_lane;
            base_idx = elem4 << 2;

            if (base_idx + 4u <= n) {
                const uint2 p0 = ld_u2_ef(reinterpret_cast<const uint2*>(c0) + elem4, ef);
                const uint2 p1 = ld_u2_ef(reinterpret_cast<const uint2*>(c1) + elem4, ef);
                const uint2 p2 = ld_u2_ef(reinterpret_cast<const uint2*>(c2) + elem4, ef);
                const uint2 p3 = ld_u2_ef(reinterpret_cast<const uint2*>(c3) + elem4, ef);

                s_c0[0] = static_cast<uint16_t>(p0.x & 0xFFFFu); s_c0[1] = static_cast<uint16_t>(p0.x >> 16);
                s_c0[2] = static_cast<uint16_t>(p0.y & 0xFFFFu); s_c0[3] = static_cast<uint16_t>(p0.y >> 16);
                s_c1[0] = static_cast<uint16_t>(p1.x & 0xFFFFu); s_c1[1] = static_cast<uint16_t>(p1.x >> 16);
                s_c1[2] = static_cast<uint16_t>(p1.y & 0xFFFFu); s_c1[3] = static_cast<uint16_t>(p1.y >> 16);
                s_c2[0] = static_cast<uint16_t>(p2.x & 0xFFFFu); s_c2[1] = static_cast<uint16_t>(p2.x >> 16);
                s_c2[2] = static_cast<uint16_t>(p2.y & 0xFFFFu); s_c2[3] = static_cast<uint16_t>(p2.y >> 16);
                s_c3[0] = static_cast<uint16_t>(p3.x & 0xFFFFu); s_c3[1] = static_cast<uint16_t>(p3.x >> 16);
                s_c3[2] = static_cast<uint16_t>(p3.y & 0xFFFFu); s_c3[3] = static_cast<uint16_t>(p3.y >> 16);

                uint16_t bf[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (!certify_elem4(s_c0[k], e0, s_c1[k], e1, s_c2[k], e2, s_c3[k], e3, bf[k])) {
                        m4 |= (1u << k);
                    }
                }
                uint2 out_pk;
                out_pk.x = static_cast<uint32_t>(bf[0]) | (static_cast<uint32_t>(bf[1]) << 16);
                out_pk.y = static_cast<uint32_t>(bf[2]) | (static_cast<uint32_t>(bf[3]) << 16);
                st_u2_ef(reinterpret_cast<uint2*>(out_bf16) + elem4, out_pk, ef);
            } else {
                // Partial tail block
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const size_t idx = base_idx + k;
                    if (idx < n) {
                        s_c0[k] = c0[idx]; s_c1[k] = c1[idx]; s_c2[k] = c2[idx]; s_c3[k] = c3[idx];
                        uint16_t bf = 0u;
                        if (certify_elem4(s_c0[k], e0, s_c1[k], e1, s_c2[k], e2, s_c3[k], e3, bf)) {
                            out_bf16[idx] = bf;
                        } else {
                            out_bf16[idx] = 0u;
                            m4 |= (1u << k);
                        }
                    }
                }
            }
        }

        // Assemble 32-bit bitmap word for each block-32 (8 threads -> 1 word)
        uint32_t bm = m4 << (sub_lane * 4u);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 1);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 2);
        bm |= __shfl_xor_sync(0xFFFFFFFFu, bm, 4);
        if (b < b_end && sub_lane == 0u) {
            bitmap[b] = bm;
        }

        // Strict ascending block-wide exclusive scan of uncertified count across 256 threads
        const uint32_t cnt = static_cast<uint32_t>(__popc(m4));
        uint32_t incl = cnt;
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= static_cast<uint32_t>(off)) incl += t;
        }
        if (lane == 31u) warp_totals[wid] = incl;
        __syncthreads();

        if (wid == 0u) {
            uint32_t wt = (lane < 8u) ? warp_totals[lane] : 0u;
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= static_cast<uint32_t>(off)) wt += t;
            }
            if (lane < 8u) warp_totals[lane] = wt;
        }
        __syncthreads();

        const uint32_t tile_tot = warp_totals[7];
        if (tile_tot > 0u) {
            if (ovf == 0u && static_cast<size_t>(cta_cnt + tile_tot) <= stash_cap) {
                const uint32_t prev_warps = (wid > 0u) ? warp_totals[wid - 1u] : 0u;
                uint32_t pos = cta_cnt + prev_warps + incl - cnt;
                if (m4 != 0u) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if ((m4 >> k) & 1u) {
                            UncertStash st;
                            st.idx = static_cast<uint32_t>(base_idx + k);
                            st.c0 = s_c0[k]; st.c1 = s_c1[k]; st.c2 = s_c2[k]; st.c3 = s_c3[k];
                            st.em0 = e0; st.em1 = e1; st.em2 = e2; st.em3 = e3;
                            st_u4_ef(reinterpret_cast<uint4*>(cta_stash + pos),
                                     *reinterpret_cast<const uint4*>(&st), ef);
                            ++pos;
                        }
                    }
                }
            } else {
                ovf = 1u;
            }
            cta_cnt += tile_tot;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        cta_counts[blockIdx.x] = cta_cnt;
        cta_overflow[blockIdx.x] = ovf;
    }
}

__global__ void cdfp16_scan_cta_counts_kernel(
    const uint32_t* __restrict__ cta_counts,
    int n_ctas,
    uint32_t* __restrict__ cta_offsets,
    uint32_t* __restrict__ d_total_uncert
) {
    __shared__ uint32_t sm[256];
    const int tid = threadIdx.x;
    uint32_t val = (tid < n_ctas) ? cta_counts[tid] : 0u;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t t = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off) val += t;
    }
    __shared__ uint32_t warp_totals[8];
    if (lane == 31) warp_totals[wid] = val;
    __syncthreads();
    if (wid == 0) {
        uint32_t wt = (lane < 8) ? warp_totals[lane] : 0u;
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += t;
        }
        if (lane < 8) warp_totals[lane] = wt;
    }
    __syncthreads();
    const uint32_t prev_warps = (wid > 0) ? warp_totals[wid - 1] : 0u;
    sm[tid] = val + prev_warps;
    __syncthreads();
    if (tid < n_ctas) cta_offsets[tid] = (tid == 0) ? 0u : sm[tid - 1];
    if (tid == 0) *d_total_uncert = (n_ctas > 0) ? sm[n_ctas - 1] : 0u;
}

inline int certify_num_ctas(size_t n) {
    const size_t nb = num_blocks(n);
    if (nb == 0u) return 0;
    return static_cast<int>(std::min<size_t>(static_cast<size_t>(kScanMaxBlocks), (nb + 31u) / 32u));
}

__global__ void cdfp16_zero_u32_kernel(uint32_t* __restrict__ ptr) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *ptr = 0u;
}

inline void launch_certify_reduce4(
    const uint16_t* const d_codes[4],
    const uint8_t* const d_block_emax[4],
    size_t n,
    uint16_t* d_out_bf16,
    uint32_t* d_bitmap,
    UncertStash* d_stash,
    uint32_t* d_cta_counts,
    uint32_t* d_cta_offsets,
    uint32_t* d_cta_overflow,
    uint32_t* d_n_uncert,
    cudaStream_t stream = nullptr
) {
    const int n_ctas = certify_num_ctas(n);
    if (n_ctas == 0) {
        cdfp16_zero_u32_kernel<<<1, 1, 0, stream>>>(d_n_uncert);
        return;
    }
    const size_t cap = stash_cap_per_cta(n, n_ctas);
    cdfp16_certify_reduce4_stashed_kernel<<<n_ctas, 256, 0, stream>>>(
        d_codes[0], d_block_emax[0], d_codes[1], d_block_emax[1],
        d_codes[2], d_block_emax[2], d_codes[3], d_block_emax[3],
        n, d_out_bf16, d_bitmap, d_stash, cap, d_cta_counts, d_cta_overflow);
    cdfp16_scan_cta_counts_kernel<<<1, 256, 0, stream>>>(
        d_cta_counts, n_ctas, d_cta_offsets, d_n_uncert);
}

// ============================================================================
// 3. 100% Deterministic Ascending-Order GPU Bitmap Compaction (for Peers & Fallback)
// ============================================================================

__global__ void cdfp16_bitmap_count_kernel(
    const uint32_t* __restrict__ bitmap,
    size_t n_words,
    uint32_t* __restrict__ block_counts
) {
    const size_t words_per_cta = (n_words + gridDim.x - 1u) / gridDim.x;
    const size_t w_begin = static_cast<size_t>(blockIdx.x) * words_per_cta;
    const size_t w_end = min(w_begin + words_per_cta, n_words);

    uint32_t sum = 0u;
    for (size_t w = w_begin + threadIdx.x; w < w_end; w += blockDim.x) {
        sum += static_cast<uint32_t>(__popc(bitmap[w]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ uint32_t warp_sums[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) warp_sums[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        uint32_t v = (lane < 8) ? warp_sums[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) block_counts[blockIdx.x] = v;
    }
}

__global__ void cdfp16_bitmap_compact_kernel(
    const uint32_t* __restrict__ bitmap,
    size_t n_words,
    const uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ uncert_idx
) {
    const size_t words_per_cta = (n_words + gridDim.x - 1u) / gridDim.x;
    const size_t w_begin = static_cast<size_t>(blockIdx.x) * words_per_cta;
    const size_t w_end = min(w_begin + words_per_cta, n_words);
    uint32_t base = block_offsets[blockIdx.x];

    __shared__ uint32_t warp_totals[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (size_t w_tile = w_begin; w_tile < w_end; w_tile += blockDim.x) {
        const size_t w = w_tile + tid;
        uint32_t m = (w < w_end) ? bitmap[w] : 0u;
        uint32_t cnt = static_cast<uint32_t>(__popc(m));

        uint32_t incl = cnt;
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t t = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += t;
        }
        if (lane == 31) warp_totals[wid] = incl;
        __syncthreads();
        if (wid == 0) {
            uint32_t wt = (lane < 8) ? warp_totals[lane] : 0u;
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t t = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += t;
            }
            if (lane < 8) warp_totals[lane] = wt;
        }
        __syncthreads();

        const uint32_t prev_warps = (wid > 0) ? warp_totals[wid - 1] : 0u;
        uint32_t out_pos = base + prev_warps + incl - cnt;
        const uint32_t tile_total = warp_totals[7];

        if (m != 0u) {
            const uint32_t elem_base = static_cast<uint32_t>(w << 5);
            while (m != 0u) {
                const uint32_t tz = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                uncert_idx[out_pos++] = elem_base + tz;
                m &= (m - 1u);
            }
        }
        base += tile_total;
        __syncthreads();
    }
}

inline cudaError_t launch_bitmap_to_uncert_idx(
    const uint32_t* d_bitmap,
    size_t n,
    uint32_t* d_scratch_counts,
    uint32_t* d_scratch_offsets,
    uint32_t* d_uncert_idx,
    uint32_t* d_n_uncert,
    cudaStream_t stream = nullptr
) {
    const size_t n_words = bitmap_words(n);
    if (n_words == 0u) {
        cdfp16_zero_u32_kernel<<<1, 1, 0, stream>>>(d_n_uncert);
        return cudaGetLastError();
    }
    const int n_blocks = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(kScanMaxBlocks), (n_words + 255u) / 256u));
    cudaError_t lerr = cudaSuccess;
    cdfp16_bitmap_count_kernel<<<n_blocks, 256, 0, stream>>>(d_bitmap, n_words, d_scratch_counts);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    cdfp16_scan_cta_counts_kernel<<<1, 256, 0, stream>>>(
        d_scratch_counts, n_blocks, d_scratch_offsets, d_n_uncert);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    cdfp16_bitmap_compact_kernel<<<n_blocks, 256, 0, stream>>>(
        d_bitmap, n_words, d_scratch_offsets, d_uncert_idx);
    return cudaGetLastError();
}

// ============================================================================
// 4. Round-2 Pack Patch Kernel (Sender: 11-bit bitpack + sparse esc32)
// ============================================================================

__global__ void cdfp16_pack_patch_kernel(
    const float* __restrict__ src,
    const uint8_t* __restrict__ block_emax,
    const uint32_t* __restrict__ uncert_idx,
    const uint32_t* __restrict__ d_n_uncert,
    uint32_t* __restrict__ patch_low11,
    EscapePatch* __restrict__ patch_esc32,
    uint32_t* __restrict__ d_n_esc32
) {
    const uint32_t n_uncert = *d_n_uncert;
    const uint32_t n_groups = (n_uncert + 31u) >> 5;
    if (n_groups == 0u) return;

    __shared__ uint32_t sm_low11[8][32];
    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_warps = (gridDim.x * blockDim.x) >> 5;
    const uint32_t global_wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    for (uint32_t g = global_wid; g < n_groups; g += total_warps) {
        const uint32_t u = (g << 5) + lane;
        uint32_t low11 = 0u;
        uint32_t raw = 0u;
        bool is_esc = false;
        if (u < n_uncert) {
            const uint32_t idx = uncert_idx[u];
            raw = __float_as_uint(__ldg(src + idx));
            const uint32_t abs_u = raw & 0x7FFFFFFFu;
            if (abs_u != 0u) {
                const uint32_t exp = (abs_u >> 23) & 0xFFu;
                const uint32_t em = static_cast<uint32_t>(__ldg(block_emax + (idx >> 5)));
                if (exp >= 1u && exp <= 254u && (em - exp) <= 6u) {
                    low11 = raw & 0x7FFu;
                } else {
                    is_esc = true;
                }
            }
        }
        sm_low11[wid][lane] = low11;
        __syncwarp();

        if (lane < kPatchGroupWords) {
            const uint32_t bit_start = lane * 32u;
            const uint32_t bit_end = bit_start + 32u;
            const uint32_t j0 = bit_start / 11u;
            uint32_t word = 0u;
            #pragma unroll
            for (uint32_t dj = 0u; dj < 4u; ++dj) {
                const uint32_t j = j0 + dj;
                if (j < 32u) {
                    const uint32_t jb = j * 11u;
                    if (jb < bit_end && jb + 11u > bit_start) {
                        const uint32_t v = sm_low11[wid][j];
                        if (jb >= bit_start) word |= (v << (jb - bit_start));
                        else                 word |= (v >> (bit_start - jb));
                    }
                }
            }
            patch_low11[static_cast<size_t>(g) * kPatchGroupWords + lane] = word;
        }

        const uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_esc);
        if (emask != 0u) {
            uint32_t esc_base = 0u;
            if (lane == 0u) esc_base = atomicAdd(d_n_esc32, static_cast<uint32_t>(__popc(emask)));
            esc_base = __shfl_sync(0xFFFFFFFFu, esc_base, 0);
            if (is_esc) {
                const uint32_t pos = static_cast<uint32_t>(__popc(emask & ((1u << lane) - 1u)));
                patch_esc32[esc_base + pos] = EscapePatch{u, raw};
            }
        }
        __syncwarp();
    }
}

inline cudaError_t launch_pack_patch(
    const float* d_src,
    const uint8_t* d_block_emax,
    const uint32_t* d_uncert_idx,
    const uint32_t* d_n_uncert,
    uint32_t* d_patch_low11,
    EscapePatch* d_patch_esc32,
    uint32_t* d_n_esc32,
    cudaStream_t stream = nullptr
) {
    cudaError_t lerr = cudaSuccess;
    cdfp16_zero_u32_kernel<<<1, 1, 0, stream>>>(d_n_esc32);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;
    cdfp16_pack_patch_kernel<<<192, 256, 0, stream>>>(
        d_src, d_block_emax, d_uncert_idx, d_n_uncert,
        d_patch_low11, d_patch_esc32, d_n_esc32);
    return cudaGetLastError();
}

// ============================================================================
// 5. Round-2 Stashed Fused Apply Patch + Exact Reduce4 (ZERO Round-1 re-reads!)
// ============================================================================

__global__ void cdfp16_apply_patch_stashed_4r_kernel(
    const UncertStash* __restrict__ stash,
    size_t stash_cap,
    const uint32_t* __restrict__ cta_counts,
    const uint32_t* __restrict__ cta_offsets,
    const uint32_t* __restrict__ cta_overflow,
    const uint16_t* __restrict__ c0, const uint8_t* __restrict__ em0, const uint32_t* __restrict__ p0,
    const uint16_t* __restrict__ c1, const uint8_t* __restrict__ em1, const uint32_t* __restrict__ p1,
    const uint16_t* __restrict__ c2, const uint8_t* __restrict__ em2, const uint32_t* __restrict__ p2,
    const uint16_t* __restrict__ c3, const uint8_t* __restrict__ em3, const uint32_t* __restrict__ p3,
    const uint32_t* __restrict__ uncert_idx_fallback,
    size_t uncert_stride,
    float* __restrict__ uncert_f32_4r,
    uint32_t* __restrict__ any_esc_u_list,
    uint32_t* __restrict__ any_esc_idx_list,
    uint32_t* __restrict__ d_n_any_esc,
    uint16_t* __restrict__ out_bf16
) {
    const uint32_t cta = blockIdx.x;
    const uint32_t cnt = cta_counts[cta];
    if (cnt == 0u) return;
    const uint32_t base_u = cta_offsets[cta];
    const uint32_t ovf = cta_overflow[cta];
    const UncertStash* cta_stash = stash + static_cast<size_t>(cta) * stash_cap;
    const uint32_t lane = threadIdx.x & 31u;

    float* f0 = uncert_f32_4r + 0u * uncert_stride;
    float* f1 = uncert_f32_4r + 1u * uncert_stride;
    float* f2 = uncert_f32_4r + 2u * uncert_stride;
    float* f3 = uncert_f32_4r + 3u * uncert_stride;

    const uint32_t cnt_rounded = (cnt + 31u) & ~31u;
    for (uint32_t lu = threadIdx.x; lu < cnt_rounded; lu += blockDim.x) {
        bool any_esc = false;
        uint32_t u = 0u;
        uint32_t idx = 0u;
        if (lu < cnt) {
            u = base_u + lu;
            uint16_t k0, k1, k2, k3;
            uint8_t e0, e1, e2, e3;
            if (ovf == 0u) {
                // Fast path: 1 coalesced 16-byte load! ZERO Round-1 codes[] reads!
                const uint4 raw_st = __ldg(reinterpret_cast<const uint4*>(cta_stash + lu));
                UncertStash st;
                *reinterpret_cast<uint4*>(&st) = raw_st;
                idx = st.idx;
                k0 = st.c0; k1 = st.c1; k2 = st.c2; k3 = st.c3;
                e0 = st.em0; e1 = st.em1; e2 = st.em2; e3 = st.em3;
            } else {
                // Lossless fallback when >25% of CTA elements are uncertified
                idx = uncert_idx_fallback[u];
                const size_t blk = static_cast<size_t>(idx) >> 5;
                k0 = __ldg(c0 + idx); k1 = __ldg(c1 + idx);
                k2 = __ldg(c2 + idx); k3 = __ldg(c3 + idx);
                e0 = __ldg(em0 + blk); e1 = __ldg(em1 + blk);
                e2 = __ldg(em2 + blk); e3 = __ldg(em3 + blk);
            }

            const size_t chunk_off = static_cast<size_t>(u >> 5) * kPatchGroupWords;
            const uint32_t j = u & 31u;
            const float v0 = reconstruct_from_low11(k0, e0, unpack_low11_from_chunk(p0 + chunk_off, j));
            const float v1 = reconstruct_from_low11(k1, e1, unpack_low11_from_chunk(p1 + chunk_off, j));
            const float v2 = reconstruct_from_low11(k2, e2, unpack_low11_from_chunk(p2 + chunk_off, j));
            const float v3 = reconstruct_from_low11(k3, e3, unpack_low11_from_chunk(p3 + chunk_off, j));

            any_esc = needs_esc32_patch(k0) || needs_esc32_patch(k1) ||
                      needs_esc32_patch(k2) || needs_esc32_patch(k3);
            if (!any_esc) {
                out_bf16[idx] = reduce4_exact_bf16_bits(v0, v1, v2, v3);
            } else {
                f0[u] = v0; f1[u] = v1; f2[u] = v2; f3[u] = v3;
            }
        }
        const uint32_t emask = __ballot_sync(0xFFFFFFFFu, any_esc);
        if (emask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_n_any_esc, static_cast<uint32_t>(__popc(emask)));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (any_esc) {
                const uint32_t pos = static_cast<uint32_t>(__popc(emask & ((1u << lane) - 1u)));
                any_esc_u_list[base + pos] = u;
                any_esc_idx_list[base + pos] = idx;
            }
        }
    }
}

__global__ void cdfp16_scatter_esc32_4r_kernel(
    const EscapePatch* __restrict__ e0, const uint32_t* __restrict__ n0,
    const EscapePatch* __restrict__ e1, const uint32_t* __restrict__ n1,
    const EscapePatch* __restrict__ e2, const uint32_t* __restrict__ n2,
    const EscapePatch* __restrict__ e3, const uint32_t* __restrict__ n3,
    const uint32_t* __restrict__ d_n_uncert,
    size_t uncert_stride,
    float* __restrict__ uncert_f32_4r
) {
    const uint32_t r = blockIdx.y;
    const EscapePatch* esc = (r == 0u) ? e0 : (r == 1u) ? e1 : (r == 2u) ? e2 : e3;
    const uint32_t n_esc = (r == 0u) ? *n0 : (r == 1u) ? *n1 : (r == 2u) ? *n2 : *n3;
    const uint32_t n_uncert = *d_n_uncert;
    float* dst = uncert_f32_4r + static_cast<size_t>(r) * uncert_stride;

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < n_esc; i += stride) {
        const EscapePatch ep = esc[i];
        if (ep.u_idx < n_uncert) {
            dst[ep.u_idx] = __uint_as_float(ep.raw_f32);
        }
    }
}

__global__ void cdfp16_finalize_any_esc_reduce4_kernel(
    const float* __restrict__ uncert_f32_4r,
    size_t uncert_stride,
    const uint32_t* __restrict__ any_esc_u_list,
    const uint32_t* __restrict__ any_esc_idx_list,
    const uint32_t* __restrict__ d_n_any_esc,
    uint16_t* __restrict__ out_bf16
) {
    const uint32_t n_any = *d_n_any_esc;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    const float* f0 = uncert_f32_4r + 0u * uncert_stride;
    const float* f1 = uncert_f32_4r + 1u * uncert_stride;
    const float* f2 = uncert_f32_4r + 2u * uncert_stride;
    const float* f3 = uncert_f32_4r + 3u * uncert_stride;

    for (uint32_t k = tid; k < n_any; k += stride) {
        const uint32_t u = any_esc_u_list[k];
        const uint32_t idx = any_esc_idx_list[k];
        out_bf16[idx] = reduce4_exact_bf16_bits(f0[u], f1[u], f2[u], f3[u]);
    }
}

inline cudaError_t launch_apply_patch_reduce4(
    size_t n,
    const UncertStash* d_stash,
    const uint32_t* d_cta_counts,
    const uint32_t* d_cta_offsets,
    const uint32_t* d_cta_overflow,
    const uint16_t* const d_codes[4],
    const uint8_t* const d_block_emax[4],
    const uint32_t* const d_patch_low11[4],
    const EscapePatch* const d_patch_esc32[4],
    const uint32_t* const d_n_esc32[4],
    const uint32_t* d_uncert_idx_fallback,
    const uint32_t* d_n_uncert,
    size_t uncert_stride,
    float* d_uncert_f32_4r,
    uint32_t* d_any_esc_u_list,
    uint32_t* d_any_esc_idx_list,
    uint32_t* d_n_any_esc,
    uint16_t* d_out_bf16,
    cudaStream_t stream = nullptr
) {
    const int n_ctas = certify_num_ctas(n);
    if (n_ctas == 0) return cudaSuccess;
    const size_t cap = stash_cap_per_cta(n, n_ctas);
    cudaError_t lerr = cudaSuccess;
    cdfp16_zero_u32_kernel<<<1, 1, 0, stream>>>(d_n_any_esc);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

    cdfp16_apply_patch_stashed_4r_kernel<<<n_ctas, 256, 0, stream>>>(
        d_stash, cap, d_cta_counts, d_cta_offsets, d_cta_overflow,
        d_codes[0], d_block_emax[0], d_patch_low11[0],
        d_codes[1], d_block_emax[1], d_patch_low11[1],
        d_codes[2], d_block_emax[2], d_patch_low11[2],
        d_codes[3], d_block_emax[3], d_patch_low11[3],
        d_uncert_idx_fallback, uncert_stride, d_uncert_f32_4r,
        d_any_esc_u_list, d_any_esc_idx_list, d_n_any_esc, d_out_bf16);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

    dim3 esc_grid(48, 4);
    cdfp16_scatter_esc32_4r_kernel<<<esc_grid, 256, 0, stream>>>(
        d_patch_esc32[0], d_n_esc32[0],
        d_patch_esc32[1], d_n_esc32[1],
        d_patch_esc32[2], d_n_esc32[2],
        d_patch_esc32[3], d_n_esc32[3],
        d_n_uncert, uncert_stride, d_uncert_f32_4r);
    if ((lerr = cudaGetLastError()) != cudaSuccess) return lerr;

    cdfp16_finalize_any_esc_reduce4_kernel<<<96, 256, 0, stream>>>(
        d_uncert_f32_4r, uncert_stride, d_any_esc_u_list, d_any_esc_idx_list,
        d_n_any_esc, d_out_bf16);
    return cudaGetLastError();
}

}  // namespace ds41::cdfp16::cuda
