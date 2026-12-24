#pragma once

#include "ds41_dspark_gumbel_1ag.hpp"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_gumbel_top8_switch.hpp"
#include <cub/block/block_radix_sort.cuh>

namespace ds41::gumbel_1ag {

// Each tile contributes its exact Top-64, even if all winners belong to
// the same thread stripe. Reuse the idle receive buffer until the gather.
// Grid: tiles, depths, shards of this rank. `vocab` is the length of a logits row.
static __global__ void select_tiles(const float* logits, uint64_t* partial, int vocab) {
    using Sort = cub::BlockRadixSort<uint64_t, 256, kTileSize / 256>;
    __shared__ Sort::TempStorage tmp;
    uint64_t keys[kTileSize / 256];
    const float* row = logits + blockIdx.y * vocab + blockIdx.z * kShardVocab;
    #pragma unroll
    for (int i = 0; i < kTileSize / 256; ++i) {
        const int v = blockIdx.x * kTileSize + threadIdx.x + 256 * i;
        keys[i] = v < kShardVocab ? key(row[v], v) : 0;
    }
    Sort(tmp).SortDescendingBlockedToStriped(keys, 0, 32 + kIdBits);
    if (threadIdx.x < kLocal)
        partial[((blockIdx.z * gridDim.y + blockIdx.y) * kTiles + blockIdx.x) * kLocal + threadIdx.x] = keys[0];
}

// Grid: depths, shards of this rank.
static __global__ void pack_rows(const uint64_t* partial, const int8_t* weights, const float* scale,
                                 ShortlistCandI8* local, int offset) {
    constexpr int n = kTiles * kLocal / 256;
    using Sort = cub::BlockRadixSort<uint64_t, 256, n>;
    __shared__ Sort::TempStorage tmp;
    __shared__ uint64_t top[kLocal];
    uint64_t keys[n];
    const int t = threadIdx.x;
    const int row = blockIdx.y * gridDim.x + blockIdx.x, base = blockIdx.y * kShardVocab;
    #pragma unroll
    for (int i = 0; i < n; ++i)
        keys[i] = partial[row * kTiles * kLocal + t + i * 256];
    Sort(tmp).SortDescendingBlockedToStriped(keys, 0, 32 + kIdBits);
    if (t < kLocal) top[t] = keys[0];
    __syncthreads();
    for (int c = t / 16; c < kLocal; c += 16) {
        const int v = top[c] ? base + token(top[c]) : -1;
        auto& dst = local[row * kLocal + c];
        if ((t & 15) == 0) {
            dst.tok_id = v < 0 ? -1 : offset + v;
            dst.base_logit = v < 0 ? -INFINITY : value(top[c]);
            dst.mk_scale = v < 0 ? 0.f : scale[v];
            dst._pad = 0.f;
        }
        reinterpret_cast<uint4*>(dst.mk_w)[t & 15] = v < 0 ? make_uint4(0,0,0,0) :
            reinterpret_cast<const uint4*>(weights)[v * 16 + (t & 15)];
    }
}

// Shortlist of this rank's shards, ready for the gather.
inline void launch_shortlist(const float* logits, uint64_t* partial, const int8_t* weights, const float* scale,
                             ShortlistCandI8* local, int vocab, int offset, int depth, cudaStream_t stream) {
    const int shards = shards_per_rank(vocab);
    select_tiles<<<dim3(kTiles, depth, shards), 256, 0, stream>>>(logits, partial, vocab);
    pack_rows<<<dim3(depth, shards), 256, 0, stream>>>(partial, weights, scale, local, offset);
}

// One warp per candidate, matching P17F's eight FMAs, halving tree and row scale.
static __global__ void score_rows(const ShortlistCandI8* gathered, const int32_t* prev,
                                  const __nv_bfloat16* embed, int rows, int depth, int j,
                                  float bs, float ms, uint64_t* scores) {
    const int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const auto& c = gathered[((i / kLocal) * depth + j) * kLocal + i % kLocal];
    const int p = *prev;
    float dot = 0.f;
    if (p >= 0 && p < rows) {
        const uint2 w = reinterpret_cast<const uint2*>(c.mk_w)[lane];
        float2 a, b, d, e;
        runtime::dspark_int8::unpack_i8x8_to_float2x4(w, a, b, d, e);
        const float h[] = {a.x,a.y,b.x,b.y,d.x,d.y,e.x,e.y};
        #pragma unroll
        for (int l = 0; l < 8; ++l)
            dot = fmaf(__bfloat162float(embed[p * 256 + lane * 8 + l]), h[l], dot);
        #pragma unroll
        for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    if (!lane) scores[i] = key(fmaf(c.base_logit, bs, (dot * c.mk_scale) * ms), c.tok_id);
}

// The residual is over the proposal support only. The target sampler still
// races the full vocabulary and commits only target-matching tokens.
static __global__ void pack_top16(const uint64_t* scores, const float* temp,
                                  gumbel_top8::RankTop12LseCand* out) {
    using Sort = cub::BlockRadixSort<uint64_t, kUnion, 1>;
    __shared__ Sort::TempStorage tmp;
    __shared__ uint64_t top[17];
    __shared__ float sums[8];
    const int t = threadIdx.x;
    uint64_t k[1] = {scores[t]};
    Sort(tmp).SortDescending(k, 0, 32 + kIdBits);
    if (t <= 16) top[t] = k[0];
    __syncthreads();
    const float inv = gumbel_top8::gt8_effective_inv_t(*temp);
    const float mx = top[16] ? value(top[16]) * inv : -INFINITY;
    float s = t >= 16 && k[0] ? expf(value(k[0]) * inv - mx) : 0.f;
    #pragma unroll
    for (int off = 16; off; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if (!(t & 31)) sums[t / 32] = s;
    __syncthreads();
    if (t < kWorldSize) {
        float total = 0.f;
        if (t == 0) for (float x : sums) total += x;
        out[t] = packet(top, t, inv, mx, total);
    }
}
} // namespace ds41::gumbel_1ag
